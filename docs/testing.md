# Testing

Two independent test suites cover this repository: a Python suite
(`pytest`, 73 tests) covering the simulation/DSP/ML pipeline, and a C
suite (plain `gcc`, 38 test cases across 5 files, each with multiple
assertions) covering the portable firmware core. Both are run in CI
(`.github/workflows/tests.yml`) on every push and pull request. Neither
suite depends on the other passing first, and both are reproducible
from a clean checkout.

## Python suite

```
pytest -v
```

**Actual result (73 passed):**

```
tests/test_dataset.py ........... (11 tests)
tests/test_features.py .................... (20 tests)
tests/test_model.py ..................... (21 tests)
tests/test_signal_processing.py ..................... (21 tests)

============================== 73 passed in 2.44s ==============================
```

| File | What it covers |
|---|---|
| `test_signal_processing.py` | Signal generator reproducibility and class-overlap properties; DC removal, Hann windowing, high-pass filtering, FFT correctness against known tones; the causal-streaming-vs-batch-filtering classification agreement check (see `docs/dsp_pipeline.md`) |
| `test_features.py` | Every feature formula against analytically-known signals (RMS/crest-factor of a pure sine, dominant frequency of a known tone); edge cases: NaN, Inf, empty/2-D input, extreme amplitude, single-sample and short windows |
| `test_dataset.py` | Dataset generation shapes/balance/reproducibility; feature-column selection; stratified train/val/test splitting and standardization |
| `test_model.py` | `SmallMLP` forward pass and training convergence; baseline model fitting; int8 quantization round-trip error and quantized-vs-float prediction agreement; the `classify_window`/`AlertStateMachine` pipeline used by the Python software-in-the-loop simulation |

Edge cases exercised across the suite: zero signal, constant signal,
short/single-sample signal, NaN, Inf, partial-NaN, 2-D (invalid shape)
input, and extreme (1e12/1e30) amplitude.

## Firmware (C) suite

```
cd firmware/tests && make
```

Builds with `gcc -std=c99 -Wall -Wextra -Werror` and links against
nothing but `libm` -- no FreeRTOS, no CMSIS-DSP, no cross-compiler
toolchain required to validate this layer.

**Actual result (all suites pass):**

```
== data_buffer ==        10 tests
== dsp_pipeline ==       10 tests
== feature_extraction ==  9 tests
== inference ==           5 tests
== application ==         4 tests

ALL TESTS PASSED
```

| File | What it covers |
|---|---|
| `test_data_buffer.c` | Ring buffer fill/ready timing, chronological ordering, overlap/stride behavior, wraparound across the ring boundary (pushing 3x+ the ring capacity), and defensive null-pointer/wrong-size/not-ready rejection |
| `test_dsp_pipeline.c` | DC removal on a constant signal; Hann window edge attenuation; FFT correctness against a zero signal and a known-frequency tone; rejection of non-power-of-two FFT length; high-pass filter DC rejection and above-cutoff pass-through |
| `test_feature_extraction.c` | RMS/crest-factor/dominant-frequency against known signals; crest factor rising for an impulsive signal; zero-signal and extreme-amplitude (1e12) edge cases without NaN/Inf; a settled-filter constant-signal check (see the comment in that test for why a *cold-start* constant-signal window is not the right thing to assert on); defensive rejection of wrong lengths and null pointers |
| `test_inference.c` | **Cross-language golden-vector test**: six real feature vectors from the held-out test split are run through `inference_run()` and checked against the label `ml.quantization.QuantizedMLP.forward_int8()` produces for the same vectors in Python -- see "Cross-language parity" below |
| `test_application.c` | Window-ready timing through `application_on_sample()`; absence of alert-state chatter on a silent, unchanging input over ten windows; defensive null-pointer rejection |

Edge cases exercised: zero signal, constant signal (both cold-start and
settled-filter), extreme (1e12) amplitude, buffer-boundary wraparound,
and out-of-range/mismatched-size/null-pointer inputs at every module
boundary.

## Cross-language parity (the golden-vector test)

`ml/export_tflite.py` and `firmware/src/inference.c` implement the
*same* int8 quantization scheme independently -- one in NumPy, one in
hand-written C -- and nothing automatically checks they agree except a
test. `firmware/tests/test_inference.c` hard-codes six real feature
vectors taken from the held-out test split together with the label
`ml.quantization.QuantizedMLP.forward_int8()` produces for each; the C
suite asserts `inference_run()` produces the identical label for every
one. This is what stands in for hardware validation in this repository:
it does not prove the ARM Cortex-M target behaves identically (that
requires the actual target and is out of scope here), but it does prove
the fixed-point *algorithm* implemented in C matches the algorithm
Python quantized and exported, on real data, not just on hand-picked
trivial inputs.

If `model_data.h` is regenerated (a retrained model, a changed feature
set), these golden vectors go stale and must be regenerated with the
same script used to produce them originally:

```python
import numpy as np
from pathlib import Path
from ml.dataset import make_splits
from ml.model import SmallMLP
from ml.quantization import quantize_mlp

splits = make_splits(Path("data/vibration_dataset.npz"))
data = np.load("results/models/small_mlp.npz")
model = SmallMLP(input_dim=int(data["input_dim"]), hidden_dim=int(data["hidden_dim"]),
                  num_classes=int(data["num_classes"]))
model.w1, model.b1, model.w2, model.b2 = data["w1"], data["b1"], data["w2"], data["b2"]

quantized = quantize_mlp(model, splits.x_train, splits.feature_mean, splits.feature_std, splits.feature_names)

rng = np.random.default_rng(0)
for i in rng.choice(len(splits.y_test), size=6, replace=False):
    normalized = splits.x_test[i]
    raw = normalized * splits.feature_std + splits.feature_mean
    label, _ = quantized.forward_int8(normalized)
    print(list(raw), "->", label)
```

## Linting

```
ruff check simulation ml tests
```

Runs in CI alongside the test suite; the codebase passes with zero
findings under `ruff`'s default rule set.

## What CI validates on every push

`.github/workflows/tests.yml` runs two independent jobs:

1. **`python`**: installs `requirements.txt`, lints with `ruff`,
   regenerates a (smaller, 300-samples-per-class) dataset from scratch,
   runs the full train -> evaluate -> quantize/export -> visualize
   pipeline against it, then runs `pytest`. This validates that the
   *pipeline itself* is reproducible end to end, not just that unit
   tests pass in isolation -- a change that breaks
   `ml.train`/`ml.evaluate`/`ml.export_tflite`'s CLI contract fails CI
   even if every individual function's unit test still passes. (CI uses
   a smaller dataset than the one committed in `results/` purely for
   speed; the metrics in `docs/ml_pipeline.md` and this repository's
   `results/` directory come from the full 2000-samples-per-class run.)
2. **`firmware`**: builds and runs the C test suite with nothing but
   `gcc`/`make` -- no dependency on the Python job's output, since
   `firmware/include/model_data.h` is committed to the repository
   rather than regenerated in that job.
