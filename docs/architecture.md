# System Architecture

## Overview

The system classifies 128 ms windows of vibration data into `NORMAL`,
`WARNING`, or `ANOMALY` through a fixed eight-stage pipeline. The same
logical pipeline exists twice in this repository: once as a Python
reference implementation (`simulation/`, `ml/`) used for dataset
generation, model training, and evaluation, and once as portable C
(`firmware/`) intended for an ARM Cortex-M target. The two are not two
unrelated projects glued together -- the firmware's feature extraction
and int8 inference are direct, verified ports of the Python
implementation (see `docs/testing.md` for the cross-language golden
vector test), and `ml/export_tflite.py` is the bridge between them:
it takes a trained Python model and emits the exact C header the
firmware inference engine consumes.

## End-to-end pipeline

```mermaid
flowchart LR
    A[Sensor Data] --> B[Data Acquisition]
    B --> C[Ring Buffer]
    C --> D[Signal Preprocessing<br/>DC removal + high-pass]
    D --> E[DSP<br/>Hann window + FFT]
    E --> F[Feature Extraction<br/>8-value vector]
    F --> G[TinyML Inference<br/>int8 quantized MLP]
    G --> H[Classification<br/>NORMAL / WARNING / ANOMALY]
    H --> I[Alert / Output<br/>debounced state machine]
```

## Where each stage lives

| Pipeline stage | Python reference | Firmware (C) |
|---|---|---|
| Signal generation (dev/test only) | `simulation/signal_generator.py` | -- |
| Data acquisition | -- | `platform/platform_interface.h` (`platform_sensor_read`) |
| Ring buffer | -- | `firmware/src/data_buffer.c` |
| DC removal + high-pass | `simulation/preprocessing.py` | `firmware/src/dsp_pipeline.c` |
| Windowing + FFT | `simulation/preprocessing.py` | `firmware/src/dsp_pipeline.c` |
| Feature extraction | `simulation/feature_extraction.py` | `firmware/src/feature_extraction.c` |
| Model training/evaluation | `ml/train.py`, `ml/evaluate.py` | -- |
| Quantization + export | `ml/quantization.py`, `ml/export_tflite.py` | produces `firmware/include/model_data.h` |
| Inference | `ml/quantization.py::QuantizedMLP` | `firmware/src/inference.c` |
| Application state machine | `simulation/inference.py::AlertStateMachine` | `firmware/src/application.c` |
| RTOS task scheduling | -- | `firmware/rtos/tasks_freertos.c` |

## Why the pipeline is split this way

Each stage boundary is also a module boundary with its own header/tests,
so a change to one stage (e.g. swapping the classifier) cannot silently
change another (e.g. the DSP math) without a test failure surfacing it.
The two parallel implementations (Python/C) exist because the parts of
this project that benefit from fast iteration -- dataset generation,
model architecture search, hyperparameter tuning -- are far more
productive in Python/NumPy, while the part that has to run in a few
kilobytes of RAM on a microcontroller has to be C with static
allocation. Every design decision made on the Python side (feature
selection, quantization scheme, model size) was made with the C
implementation's constraints already fixed as a target -- see
`docs/ml_pipeline.md` and `docs/firmware_architecture.md`.

## Related documents

- [`docs/dsp_pipeline.md`](dsp_pipeline.md) -- signal preprocessing and spectral analysis in detail
- [`docs/ml_pipeline.md`](ml_pipeline.md) -- dataset, model selection, quantization
- [`docs/firmware_architecture.md`](firmware_architecture.md) -- module structure, FreeRTOS tasks, memory budget
- [`docs/testing.md`](testing.md) -- what is tested and how, with actual results
