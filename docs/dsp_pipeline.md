# DSP Pipeline

## Stages

```mermaid
flowchart TB
    A[Raw sample stream] --> B["High-pass filter<br/>(2nd-order Butterworth, 20 Hz)<br/>continuous, causal"]
    B --> C[Ring buffer<br/>WINDOW_SIZE = 256 samples]
    C --> D["Time-domain features<br/>(computed on the filtered, unwindowed signal)"]
    C --> E[Hann window]
    E --> F["FFT (radix-2, 256-point)"]
    F --> G["Frequency-domain features<br/>(dominant freq, spectral/band energy)"]
    D --> H[8-value feature vector]
    G --> H
```

Each stage's purpose:

1. **High-pass filtering (DC removal + drift rejection).** A 2nd-order
   Butterworth high-pass filter, cutoff 20 Hz, running continuously over
   the incoming sample stream. See "Why filtering happens before
   buffering" below for why this single stage replaces the two separate
   stages (mean-subtraction, then a batch filter) used in the Python
   reference.
2. **Windowing.** A Hann window is applied only to the copy of the
   signal that feeds the FFT, not to the copy used for time-domain
   amplitude statistics -- Hann tapering would otherwise bias RMS and
   peak estimates toward zero.
3. **FFT.** A 256-point radix-2 decimation-in-time FFT
   (`firmware/src/dsp_pipeline.c::fft_radix2_in_place`), producing 129
   magnitude bins (`N/2 + 1`) spanning 0-1000 Hz in ~7.8 Hz steps.
4. **Frequency-domain analysis.** Dominant frequency (largest non-DC
   bin), total spectral energy, and per-band energy (see below) are
   computed from the magnitude spectrum in `feature_extraction.c`.

## Sampling and windowing parameters

| Parameter | Value | Rationale |
|---|---|---|
| Sample rate | 2000 Hz | 1000 Hz Nyquist limit covers the 3rd/4th harmonic of a 50 Hz fundamental with margin |
| Window size | 256 samples (128 ms) | Power of two (radix-2 FFT, no padding); short enough for a responsive alert, long enough to contain 6+ cycles of the fundamental |
| Window stride | 192 samples (64-sample / 32 ms overlap) | A transient near a window boundary still falls fully inside the *next* window |

## Why the high-pass cutoff is 20 Hz, not "just above DC"

An early version of this pipeline used a 5 Hz cutoff -- the naive choice
for "reject DC and slow drift, keep everything else." It was wrong for
this window length: a 2nd-order IIR filter's settling time scales as
roughly `1 / cutoff_hz`. At 5 Hz that time constant is ~200 ms, *longer
than the entire 128 ms analysis window*, so the filter's startup
transient never fully decays within a batch-filtered window -- it
distorts the whole window, not just its edges. This was caught by
`tests/test_signal_processing.py` (RMS, peak-to-peak, and dominant
frequency assertions on known synthetic sines all failed by 10-40%) and
diagnosed rather than special-cased away.

At 20 Hz the time constant drops to ~8 ms, decaying well within the
window while still sitting safely below the 50 Hz fundamental being
monitored (a 2nd-order Butterworth high-pass at 20 Hz attenuates a 50 Hz
tone by only about 1.3%). The lesson generalizes: **a filter's cutoff
cannot be chosen from its frequency-domain role alone; its time-domain
settling behavior has to fit inside whatever window it will be applied
to.**

## Why filtering happens before buffering, not after

The Python reference (`simulation/preprocessing.py`) processes each
window as an independent offline batch: subtract the mean, then run
`scipy.signal.filtfilt` (zero-phase, forward-backward) on that window
alone. That is not viable causally -- there is no "backward" pass over
data that has not been sampled yet -- and even a causal filter *reset at
the start of every window* would reintroduce exactly the settling-time
problem above, once per window.

The firmware instead runs one causal biquad
(`dsp_highpass_process_sample`) continuously over the raw sample stream,
with its state persisting across window boundaries. By the time any
window is extracted from the ring buffer, the filter has been running
for the entire acquisition history and is long past its transient. A
correctly designed high-pass filter also has exactly zero gain at DC, so
this single continuously-running stage does the job of *both* Python
stages (`remove_dc` and `butterworth_highpass`) at once; a standalone
`dsp_remove_dc()` block-mode function still exists in `dsp_pipeline.c`
for parity testing against the Python reference, but is not on the
firmware's real-time path.

### Measured impact of causal-streaming vs. zero-phase-batch filtering

Because this is a real difference between the two implementations (not
just an implementation detail), its effect on classification is
measured, not assumed:
`tests/test_signal_processing.py::TestStreamingFilterMatchesBatchReference`
runs a continuous causal filter over a 300-window synthetic stream and
compares the resulting classifications, window by window, against the
same windows processed through the Python batch/zero-phase reference.
Measured agreement: **290 / 295 windows (98.3%)** (the first 5 windows
are skipped to let the streaming filter pass its own brief startup
transient). The features most exposed to filter phase differences
(`peak_to_peak`, `crest_factor`) shift somewhat between the two
implementations; the features the classifier leans on most heavily
(`rms`, `dominant_frequency_hz`, band energies) do not, which is why the
final classification agreement is much higher than a raw per-feature
comparison would suggest.

## Biquad filter coefficients

Generated with `scipy.signal.butter(2, 20.0 / (2000.0 / 2), btype="highpass")`
and hard-coded into `firmware/src/dsp_pipeline.c` (direct-form-II-transposed,
matching CMSIS-DSP's `arm_biquad_cascade_df2T_f32` layout):

| Coefficient | Value |
|---|---|
| `b0` | 0.95654323 |
| `b1` | -1.91308645 |
| `b2` | 0.95654323 |
| `a1` | -1.91119707 |
| `a2` | 0.91497583 |

## Frequency bands

Band-energy features are computed over four bands defined relative to
the 50 Hz fundamental rather than fixed absolute frequencies, so they
track the fundamental/harmonic structure even if `BASE_FREQUENCY_HZ`
changes:

| Band | Range (Hz) | Interpretation |
|---|---|---|
| 0 | 0 - 37.5 | sub-synchronous / DC-adjacent |
| 1 | 37.5 - 75 | fundamental |
| 2 | 75 - 175 | 2nd/3rd harmonic |
| 3 | 175 - 1000 | high-frequency / impulsive energy |

Only bands 2 and 3 are part of the deployed 8-feature vector (see
`docs/ml_pipeline.md` for the feature selection rationale); bands 0 and
1 are computed by both the Python and C pipelines for analysis/plotting
but dropped before the model input.

## CMSIS-DSP mapping

| This repository | CMSIS-DSP equivalent on target |
|---|---|
| `dsp_highpass_process_sample` (hand-written biquad DF2T) | `arm_biquad_cascade_df2T_f32` |
| `build_hann_table` + multiply loop | Precomputed table (identical approach) + `arm_mult_f32` |
| `fft_radix2_in_place` (full complex FFT, real input zero-padded) | `arm_rfft_fast_f32` (real-optimized, ~2x fewer multiply-accumulates) |

The hand-written implementations exist so this repository has no
external dependency and every stage is directly unit-testable
(`firmware/tests/test_dsp_pipeline.c`) with a plain `gcc`. Porting to
CMSIS-DSP is a mechanical swap of the marked functions' bodies, not a
redesign -- the data layout and window size were chosen with that swap
in mind (power-of-two `WINDOW_SIZE`, float32 throughout).
