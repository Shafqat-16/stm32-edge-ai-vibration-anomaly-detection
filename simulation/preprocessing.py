"""DSP preprocessing stages, structured to map directly onto CMSIS-DSP calls.

Each function here has a documented CMSIS-DSP / embedded equivalent so the
mapping from this reference implementation to ``firmware/src/dsp_pipeline.c``
is mechanical rather than a re-design:

============================  ===================================================
Python (this file)            Embedded equivalent
============================  ===================================================
``remove_dc``                  running-mean subtract; ``arm_mean_f32`` + subtract
``apply_hann_window``          precomputed table + ``arm_mult_f32``
``butterworth_highpass``       fixed-coefficient biquad, ``arm_biquad_cascade_df2T_f32``
``compute_fft_magnitude``       ``arm_rfft_fast_f32`` + ``arm_cmplx_mag_f32``
============================  ===================================================

The pipeline is deliberately built from a small number of O(N) / O(N log N)
stages -- no arbitrary-order adaptive filters, no resampling -- because the
target is a periodic acquire/process/infer loop on a Cortex-M core, not an
offline analysis workstation.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as scipy_signal


def remove_dc(window: np.ndarray) -> np.ndarray:
    """Remove the mean (DC bias) from a window.

    Sensor/ADC chains contribute a slowly varying DC bias unrelated to
    vibration content. Removing it per-window is a single pass over the
    buffer (``sum`` then subtract) and is the cheapest possible way to
    prevent that bias from dominating downstream RMS/energy features.
    """
    if window.size == 0:
        return window.copy()
    return window - np.mean(window)


def apply_hann_window(window: np.ndarray) -> np.ndarray:
    """Apply a Hann window to reduce spectral leakage before the FFT.

    The Hann window is chosen over rectangular (no windowing, high
    leakage) and over higher-complexity windows (Blackman-Harris, etc.)
    because it gives a good leakage/resolution trade-off for a fixed,
    precomputable coefficient table -- exactly the kind of table CMSIS-DSP
    expects to be generated once, offline, and stored in flash.
    """
    n = window.size
    if n == 0:
        return window.copy()
    if n == 1:
        return window.copy()
    hann = np.hanning(n)
    return window * hann


def hann_coefficients(window_size: int) -> np.ndarray:
    """Return the precomputed Hann coefficient table used by the firmware.

    Exposed separately from :func:`apply_hann_window` so the exact table
    can be exported once (see ``tools`` usage in ``docs/dsp_pipeline.md``)
    and stored as a ``const float32_t`` array in flash rather than
    recomputed with trigonometric calls at run time.
    """
    return np.hanning(window_size).astype(np.float32)


def butterworth_highpass(
    window: np.ndarray,
    sample_rate_hz: float,
    cutoff_hz: float = 20.0,
    order: int = 2,
) -> np.ndarray:
    """Second-order Butterworth high-pass filter.

    Removes residual low-frequency drift (mounting resonance, slow thermal
    drift) that a single mean-subtraction does not fully reject, without
    attenuating the vibration frequencies of interest (tens to hundreds of
    Hz). A 2nd-order IIR filter is used -- rather than an FIR of comparable
    rejection -- because it needs only two second-order sections
    (``arm_biquad_cascade_df2T_f32`` on target) and O(1) state, instead of
    an FIR filter with tens of taps and O(taps) multiply-accumulates per
    sample.

    The default cutoff (20 Hz) is deliberately well above the naive
    "just above DC" choice: an IIR filter's settling time scales as
    ``~1 / cutoff_hz``, and this pipeline's analysis window is only
    ``WINDOW_SIZE / SAMPLE_RATE_HZ`` = 128 ms long. A 5 Hz cutoff has a
    ~200 ms time constant -- longer than the window itself -- so the
    filter never reaches steady state and distorts the *entire* window
    rather than just its edges. 20 Hz keeps the time constant (~8 ms)
    well under the window length while still sitting safely below the
    50 Hz fundamental being analyzed.
    """
    if window.size < 3 * (order + 1):
        # SciPy's filtfilt requires enough samples for its default padding;
        # short/degenerate windows are returned unfiltered rather than
        # raising, since a firmware caller cannot vary window length.
        return window.copy()
    nyquist = sample_rate_hz / 2.0
    normalized_cutoff = cutoff_hz / nyquist
    b, a = scipy_signal.butter(order, normalized_cutoff, btype="highpass")
    return scipy_signal.filtfilt(b, a, window)


def compute_fft_magnitude(window: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Real-input FFT magnitude spectrum and corresponding frequency bins.

    Uses ``numpy.fft.rfft`` (a real-input FFT), the same computational
    shape as CMSIS-DSP's ``arm_rfft_fast_f32``: an ``N``-point real
    transform producing ``N/2 + 1`` complex bins, avoiding the ~2x memory
    and compute of a full complex FFT on data that has no imaginary part.

    Returns
    -------
    (magnitude, frequencies_hz)
        Both of length ``N // 2 + 1``.
    """
    n = window.size
    spectrum = np.fft.rfft(window)
    magnitude = np.abs(spectrum) / max(n, 1)
    frequencies_hz = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
    return magnitude, frequencies_hz


def preprocess_window(
    window: np.ndarray,
    sample_rate_hz: float,
    highpass_cutoff_hz: float = 20.0,
) -> np.ndarray:
    """Full time-domain preprocessing chain: DC removal -> high-pass -> Hann window.

    This is the single entry point the feature extractor and the dataset
    generator call; keeping the stage order here in one place guarantees
    the C firmware pipeline (``dsp_pipeline_process``) can be verified
    stage-for-stage against this function.
    """
    stage = remove_dc(window)
    stage = butterworth_highpass(stage, sample_rate_hz, cutoff_hz=highpass_cutoff_hz)
    stage = apply_hann_window(stage)
    return stage
