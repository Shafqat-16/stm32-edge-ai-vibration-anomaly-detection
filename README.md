# Real-Time Edge AI Vibration Anomaly Detection

A complete edge AI system for real-time vibration-based machine health
monitoring: a DSP and TinyML pipeline that classifies rotating-machinery
vibration into `NORMAL`, `WARNING`, and `ANOMALY`, implemented twice --
once as a Python reference/training pipeline, once as portable
embedded C designed around an ARM Cortex-M / FreeRTOS target.

## Overview

Vibration monitoring is one of the oldest and best-understood
predictive-maintenance techniques: developing mechanical faults
(bearing wear, misalignment, imbalance) show up in an accelerometer
signal's amplitude and frequency content well before they show up as
audible noise or a failure. The engineering problem this repository
solves is not "train a classifier" -- that part is comparatively easy
once features are well chosen -- it is building the *entire* pipeline,
acquisition through alerting, under the constraints an embedded target
actually has: a fixed, small RAM budget, no dynamic allocation, no
floating-point-heavy libraries assumed available, and a real-time
deadline every sampling period.

The system implements that full pipeline in both directions: a Python
side (`simulation/`, `ml/`) that generates a labeled dataset, trains and
evaluates several classifier architectures, and quantizes the winner to
int8; and a C side (`firmware/`) that implements the identical
DSP/feature/inference math with static allocation, wired into a
FreeRTOS task architecture. The two sides are connected by an actual
generated artifact (`firmware/include/model_data.h`), not just a shared
design document, and a cross-language test
(`firmware/tests/test_inference.c`) proves the C fixed-point inference
engine reproduces the Python quantized model's predictions on real data
-- see [Results](#results) below.

## Key Features

- **Real-time signal processing**: a fixed acquire -> filter -> buffer
  -> window -> FFT pipeline sized for a 2 kHz sample rate and a 128 ms
  analysis window, with a documented, measured timing margin for every
  buffering decision.
- **DSP**: a continuously-running causal high-pass filter (2nd-order
  Butterworth biquad), Hann windowing, and a hand-written radix-2 FFT --
  every stage mapped explicitly onto its CMSIS-DSP equivalent.
- **TinyML / Edge inference**: a 179-parameter MLP, quantized
  post-training to per-tensor symmetric int8, exported to a 292-byte C
  header and run through a hand-written fixed-point inference engine --
  no ML framework runtime on the target.
- **Embedded C**: static allocation only, fixed-width integer types,
  explicit status-code error handling, and a hardware abstraction
  boundary (`platform_interface.h`) that isolates every module above it
  from any specific MCU.
- **FreeRTOS architecture**: four tasks (`Sensor`/`Processing`/`Inference`/`Communication`)
  connected by task notifications and queues, with a measured timing
  margin justifying the one synchronization primitive it deliberately
  omits (a mutex on the shared window buffer).
- **Memory-aware design**: every RAM figure in this README and in
  `docs/firmware_architecture.md` is `sizeof()` on the real struct
  definitions, not an estimate.

## System Architecture

```mermaid
flowchart LR
    A[Sensor Data] --> B[Data Acquisition]
    B --> C[Ring Buffer]
    C --> D[Signal Preprocessing]
    D --> E[DSP]
    E --> F[Feature Extraction]
    F --> G[TinyML Inference]
    G --> H[Classification]
    H --> I[Alert / Output]
```

Full module-level and FreeRTOS task diagrams:
[`docs/architecture.md`](docs/architecture.md),
[`docs/firmware_architecture.md`](docs/firmware_architecture.md).

## Data Processing Pipeline

| Stage | Python reference | Firmware (C) |
|---|---|---|
| Signal generation (dataset only) | `simulation/signal_generator.py` | -- |
| Acquisition | -- | `platform_interface.h` |
| Buffering | -- | `data_buffer.c` (circular buffer) |
| DC removal + high-pass | `preprocessing.py` | `dsp_pipeline.c` (continuous causal biquad) |
| Windowing + FFT | `preprocessing.py` | `dsp_pipeline.c` (Hann + radix-2 FFT) |
| Feature extraction | `feature_extraction.py` | `feature_extraction.c` |
| Training / evaluation | `ml/train.py`, `ml/evaluate.py` | -- |
| Quantization + export | `ml/quantization.py`, `ml/export_tflite.py` | -- (produces `model_data.h`) |
| Inference | -- | `inference.c` (int8 fixed-point) |
| Alerting | `simulation/inference.py::AlertStateMachine` | `application.c` (debounced state machine) |

## DSP Pipeline

<img src="results/plots/sample_signals.png" alt="Representative raw vibration windows per class" width="600">
<img src="results/plots/fft_spectrum.png" alt="FFT magnitude spectrum per class" width="600">

- **Sampling**: 2000 Hz, 256-sample (128 ms) windows, 64-sample overlap
  between consecutive windows.
- **High-pass filtering**: a 2nd-order Butterworth biquad at 20 Hz,
  chosen so its ~8 ms settling time stays well inside the 128 ms window
  -- an earlier 5 Hz cutoff had a ~200 ms time constant *longer than the
  window itself* and was caught by a failing unit test, not a design
  review. Running continuously over the sample stream (rather than
  reset per window) means the filter is always past its transient by
  the time a window is extracted, and does the job of both DC removal
  and drift rejection in one pass. Full writeup, including a measured
  98.3% causal-vs-zero-phase classification agreement:
  [`docs/dsp_pipeline.md`](docs/dsp_pipeline.md).
- **Windowing**: Hann, applied only before the FFT (not to the
  amplitude-statistics copy of the signal).
- **FFT**: 256-point radix-2 decimation-in-time, hand-written and unit
  tested against known tones; mapped 1:1 onto `arm_rfft_fast_f32` for a
  CMSIS-DSP port.
- **Spectral analysis**: dominant frequency, total spectral energy, and
  four frequency-band energies (relative to the 50 Hz fundamental).

## Feature Engineering

<img src="results/plots/feature_distributions.png" alt="Deployed feature distributions by class" width="800">

Thirteen features are computed for every window; two measured
redundancy checks (correlation and mutual information against the
class label, both run on the generated dataset) cut that to the 7
actually deployed:

| # | Feature | Why |
|---|---|---|
| 0 | `rms` | Standard vibration severity metric (ISO 10816) |
| 1 | `peak_to_peak` | Sensitive to short high-amplitude events RMS averages away |
| 2 | `crest_factor` | Amplitude-scale-invariant impulsiveness indicator |
| 3 | `dominant_frequency_hz` | Tracks fundamental-frequency drift (see honest caveat in `docs/ml_pipeline.md`) |
| 4 | `spectral_energy` | Frequency-domain amplitude view |
| 5 | `band_energy_2` | 2nd/3rd-harmonic energy -- highest measured mutual information of all 13 features |
| 6 | `band_energy_3` | High-frequency/impulsive energy |

`mean`, `variance`, `std`, `peak`, and two of the four frequency bands
were dropped for measured redundancy (e.g. correlation(`rms`,`std`) =
1.00 once the high-pass filter zeroes the mean). Full analysis:
[`docs/ml_pipeline.md`](docs/ml_pipeline.md).

## Machine Learning

Three architectures were trained and compared on an identical
stratified 70/15/15 split of a 6000-window synthetic dataset:

| Model | Val. accuracy | Val. macro-F1 | Deployed footprint |
|---|---|---|---|
| Logistic regression | 0.9011 | 0.9009 | 96 B |
| Decision tree (depth <= 5) | 0.9367 | 0.9363 | 189 B |
| **Small MLP (7-16-3, selected)** | **0.9467** | **0.9466** | **236 B float / 160 B int8** |

The MLP was selected because the dataset's WARNING/ANOMALY boundary is
a deliberately overlapping, jointly-nonlinear region neither a linear
model nor a shallow axis-aligned tree separates as well -- see
[`docs/ml_pipeline.md`](docs/ml_pipeline.md) for the full reasoning,
including why a *wider* network was tried and rejected (no consistent
accuracy gain for 50-100% more weight memory).

Training: hand-written NumPy forward/backward pass (no autodiff
framework), softmax cross-entropy, 700 epochs, batch size 32.
Reproduce: `python -m ml.train --dataset data/vibration_dataset.npz`.

## Embedded Firmware Architecture

```mermaid
flowchart TB
    APP[application.c] --> DB[data_buffer.c]
    APP --> DSP[dsp_pipeline.c]
    APP --> FE[feature_extraction.c]
    APP --> INF[inference.c]
    FE --> DSP
    INF --> MODEL[model_data.h]
    APP --> PI[platform_interface.h]
```

Portable C99, static allocation only, fixed-width integer types,
explicit status-code returns at every module boundary (`DATA_BUFFER_OK`,
`DSP_ERROR_INVALID_SIZE`, `FEATURE_ERROR_NULL_POINTER`, ...). A single
hardware abstraction header (`platform_interface.h`) is the only thing
`application.c` calls to reach hardware -- proven by the fact that the
entire chain above it runs and passes 38 test cases on a development
machine, with zero hardware, via a 30-line stub implementation
(`firmware/tests/platform_stub.c`). Full detail:
[`docs/firmware_architecture.md`](docs/firmware_architecture.md).

## FreeRTOS Architecture

```mermaid
flowchart LR
    SENSOR["SensorTask (highest)"] -->|task notification| PROC[ProcessingTask]
    PROC -->|queue: feature vector| INFER[InferenceTask]
    INFER -->|queue: alert label| COMM["CommunicationTask (lowest)"]
```

- **Task notification** (not a queue) hands "a window is ready" from
  `SensorTask` to `ProcessingTask`: no payload needs to move, so a
  notification's zero RAM cost beats a queue built to carry data that
  isn't there.
- **Queues** carry the 7-float feature vector and the 1-byte alert
  label downstream, where a slow consumer (a busy UART on
  `CommunicationTask`) must not silently drop a value the way a
  notification would.
- **No mutex** on the shared window buffer -- a measured, documented
  128 ms timing margin (`RING_BUFFER_CAPACITY = 2 * WINDOW_SIZE`) makes
  one unnecessary for a sub-millisecond consumer.
- **Static allocation** for every task, stack, and queue
  (`xTaskCreateStatic`, `xQueueCreateStatic`) -- no heap.

Full reasoning per primitive: [`docs/firmware_architecture.md`](docs/firmware_architecture.md).

## Memory Architecture

| Component | Size | Measured via |
|---|---|---|
| `sizeof(data_buffer_t)` | 2060 B | `gcc`, actual struct |
| `sizeof(application_t)` | 2088 B | `gcc`, actual struct |
| FFT scratch (real + imag) | 2048 B | `WINDOW_SIZE * sizeof(float) * 2` |
| Hann coefficient table | 1024 B | `WINDOW_SIZE * sizeof(float)` |
| Feature-extraction scratch | 2056 B | windowed + magnitude + frequency arrays |
| Quantized model (flash) | 292 B | `model_data.h` |

No dynamic allocation anywhere in `firmware/`; total static RAM across
the application and DSP/feature scratch buffers is ~7.2 KB. Full
breakdown: [`docs/firmware_architecture.md`](docs/firmware_architecture.md).

## Project Structure

```
.
├── simulation/          Signal generation, DSP reference, feature extraction (Python)
├── ml/                   Dataset loading, models, training, evaluation, quantization, export
├── firmware/
│   ├── include/, src/    Portable C99 core (data_buffer, dsp_pipeline, feature_extraction,
│   │                     inference, application) + generated model_data.h
│   ├── platform/         Hardware abstraction interface (declarations only)
│   ├── rtos/             FreeRTOS task wiring (tasks_freertos.c)
│   └── tests/            Host-side C unit tests (gcc + libm, no target needed)
├── tests/                Python unit tests (pytest)
├── docs/                 Architecture, DSP, ML, firmware, and testing documentation
├── results/              Committed metrics, plots, and trained model artifacts
└── .github/workflows/    CI (lint + full pipeline + both test suites)
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python >= 3.10. The firmware test suite additionally requires
only `gcc` and `make` (no cross-compiler, no FreeRTOS install needed to
validate the portable core).

## Running the Project

```bash
# 1. Generate the labeled dataset (reproducible given the seed)
python -m simulation.generate_dataset --samples-per-class 2000 --seed 42 --output data/vibration_dataset.npz

# 2. Train and compare candidate models, select the deployment model
python -m ml.train --dataset data/vibration_dataset.npz

# 3. Evaluate the selected model on the held-out test split
python -m ml.evaluate --dataset data/vibration_dataset.npz

# 4. Quantize to int8 and export firmware/include/model_data.h
python -m ml.export_tflite --dataset data/vibration_dataset.npz

# 5. Generate the plots used in this README/docs
python -m simulation.visualize --dataset data/vibration_dataset.npz

# 6. Run the Python test suite
pytest -v

# 7. Build and run the firmware C test suite
cd firmware/tests && make
```

## Results

All numbers below are read directly from `results/metrics/*.json`,
generated by the commands above -- nothing here is hand-typed
separately from those files.

**Test-split evaluation** (900 held-out windows, `results/metrics/test_metrics.json`):

<img src="results/plots/confusion_matrix.png" alt="Confusion matrix on the test split" width="450">

| Metric | Value |
|---|---|
| Accuracy | 0.9211 |
| Macro F1 | 0.9208 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| NORMAL | 1.000 | 1.000 | 1.000 |
| WARNING | 0.935 | 0.820 | 0.874 |
| ANOMALY | 0.840 | 0.943 | 0.889 |

NORMAL is separated perfectly; remaining error is WARNING/ANOMALY
confusion, which is the expected signature of the intentional severity
continuum built into the dataset (see
[`simulation/signal_generator.py`](simulation/signal_generator.py)),
not a modeling defect.

**Quantization cost** (`results/metrics/quantization_report.json`):

| Metric | Value |
|---|---|
| Float model test accuracy | 0.9211 |
| Quantized (int8) model test accuracy | 0.9211 |
| Accuracy delta | **0.0000** |
| Float/quantized prediction agreement | 0.9933 |

**Test suites** (both currently green; see [`docs/testing.md`](docs/testing.md) for full output):

| Suite | Result |
|---|---|
| `pytest -v` | 73 passed |
| `firmware/tests` (`make`) | 38 test cases passed (`ALL TESTS PASSED`) |

The C suite includes a **cross-language golden-vector test**
(`firmware/tests/test_inference.c`): six real feature vectors from the
test split are run through the C `inference_run()` and checked against
the label the Python `QuantizedMLP.forward_int8()` produces for the
same vectors -- the fixed-point algorithm exported from Python and the
one hand-written in C agree on real data, not just on trivial inputs.

## Engineering Decisions

- **Why this DSP chain, not something more sophisticated**: every stage
  is O(N) or O(N log N) in the window size and maps directly onto a
  CMSIS-DSP primitive; there is no adaptive filtering or resampling
  because the target is a periodic acquire/process/infer loop, not an
  offline analysis workstation. See [`docs/dsp_pipeline.md`](docs/dsp_pipeline.md).
- **Why these 7 features**: measured correlation and mutual-information
  redundancy checks against the class label, not intuition -- see
  [`docs/ml_pipeline.md`](docs/ml_pipeline.md).
- **Why this model**: best measured macro-F1 among three candidates
  trained on identical data, with the smallest deployed footprint of
  any model that hits that accuracy. See [`docs/ml_pipeline.md`](docs/ml_pipeline.md).
- **Why int8 quantization**: measured zero accuracy cost on this model
  (0.9211 -> 0.9211) at 45% less weight memory than float32, which is
  the whole point of quantizing before making the frozen-weight/
  no-arena-needed decision below.
- **Why this RTOS architecture**: each primitive (notification vs.
  queue vs. no mutex) is chosen from what actually needs to move
  between tasks and how much slack the timing budget gives the
  consumer -- see [`docs/firmware_architecture.md`](docs/firmware_architecture.md).
- **Why static allocation everywhere**: every buffer's maximum size is
  known at compile time (`WINDOW_SIZE`, `RING_BUFFER_CAPACITY`,
  `FEATURE_VECTOR_SIZE`); dynamic allocation would buy nothing but an
  unpredictable heap and a new failure mode (allocation failure) that
  static buffers cannot have.

## Testing

```
pytest -v                     # 73 passed
cd firmware/tests && make     # 38 test cases, ALL TESTS PASSED
```

Full breakdown of what each test file covers, the edge cases exercised
(NaN, Inf, zero/constant/short signals, extreme amplitude, ring-buffer
wraparound, mismatched buffer sizes, null pointers), and how the
cross-language golden vectors are regenerated after retraining:
[`docs/testing.md`](docs/testing.md).

## Technology Stack

| Layer | Technologies |
|---|---|
| Embedded target | ARM Cortex-M (M4/M7/M33-class), STM32 |
| Firmware | C (C99), FreeRTOS, CMSIS-DSP (mapping documented; portable fallback implemented) |
| ML runtime concept | TensorFlow Lite Micro (quantization scheme followed; custom minimal interpreter used instead -- see `docs/ml_pipeline.md`) |
| Dataset / training | Python, NumPy, SciPy, scikit-learn |
| Testing | pytest, plain C99 + `gcc` (no external C test framework) |
| Tooling | ruff (lint), matplotlib (plots), joblib (model persistence) |

## License

[MIT](LICENSE)
