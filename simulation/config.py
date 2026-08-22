"""Canonical pipeline configuration shared by the simulation and ML packages.

Every constant in this module has a direct counterpart in
``firmware/include/config.h``. The two files are kept in numeric lock-step
by hand (there is no code generation step) because they are small, change
rarely, and a single source of truth for embedded constants is a normal
constraint in cross-language firmware/tooling projects. If a value below
changes, the matching ``#define`` in ``config.h`` must change with it, and
``ml/export_tflite.py`` must be re-run so the exported model matches the
feature vector it was trained against.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Acquisition parameters
# ---------------------------------------------------------------------------

#: Accelerometer sample rate. 2 kHz gives a 1 kHz Nyquist limit, enough
#: headroom to observe the 3rd/4th harmonics of a machine running near
#: 3000 RPM (50 Hz fundamental) while keeping the per-sample processing
#: budget realistic for a Cortex-M4 running other tasks under FreeRTOS.
SAMPLE_RATE_HZ: int = 2000

#: Analysis window length, in samples. Fixed at a power of two so the
#: firmware FFT (and CMSIS-DSP's ``arm_rfft_fast_f32`` on target) can use a
#: radix-2 implementation without padding.
WINDOW_SIZE: int = 256

#: Window duration in seconds, derived for readability in logs/docs.
WINDOW_DURATION_S: float = WINDOW_SIZE / SAMPLE_RATE_HZ

#: Consecutive windows overlap by this many samples during streaming
#: acquisition, so a transient near a window boundary is not missed
#: entirely by either window.
WINDOW_OVERLAP: int = 64

#: Nominal rotating-machinery fundamental frequency used to generate
#: synthetic vibration signals.
BASE_FREQUENCY_HZ: float = 50.0

# ---------------------------------------------------------------------------
# Classification labels
# ---------------------------------------------------------------------------

CLASS_NORMAL: int = 0
CLASS_WARNING: int = 1
CLASS_ANOMALY: int = 2

CLASS_NAMES: tuple[str, ...] = ("NORMAL", "WARNING", "ANOMALY")
NUM_CLASSES: int = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Frequency-domain analysis bands (Hz), used for band-energy features.
# Chosen relative to BASE_FREQUENCY_HZ so they track the fundamental and
# its first three harmonics rather than fixed absolute bins.
# ---------------------------------------------------------------------------

FREQUENCY_BANDS_HZ: tuple[tuple[float, float], ...] = (
    (0.0, 0.75 * BASE_FREQUENCY_HZ),          # sub-synchronous / DC-adjacent
    (0.75 * BASE_FREQUENCY_HZ, 1.5 * BASE_FREQUENCY_HZ),   # fundamental
    (1.5 * BASE_FREQUENCY_HZ, 3.5 * BASE_FREQUENCY_HZ),    # 2nd/3rd harmonic
    (3.5 * BASE_FREQUENCY_HZ, SAMPLE_RATE_HZ / 2),         # high-frequency / impulsive energy
)
NUM_FREQUENCY_BANDS: int = len(FREQUENCY_BANDS_HZ)

# ---------------------------------------------------------------------------
# Feature vector
# ---------------------------------------------------------------------------

#: Full set of features computed by ``feature_extraction.py`` for every
#: window. Order is significant: it defines the column order of the
#: feature matrix and must match ``firmware/src/feature_extraction.c``.
FULL_FEATURE_NAMES: tuple[str, ...] = (
    "mean",
    "variance",
    "std",
    "rms",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "dominant_frequency_hz",
    "spectral_energy",
    "band_energy_0",
    "band_energy_1",
    "band_energy_2",
    "band_energy_3",
)

#: Subset of the above selected for the deployed model, decided by the
#: feature-selection analysis in ``docs/ml_pipeline.md``. ``mean``,
#: ``variance``, and ``std`` are all excluded despite being individually
#: informative: ``variance``/``std`` are a deterministic transform of
#: each other (correlation 0.99 in the generated dataset) and, once the
#: high-pass filter drives the window mean near zero, ``std`` is itself
#: numerically almost identical to ``rms`` (correlation 1.00) -- so all
#: three would contribute one real degree of freedom split three ways.
#: ``rms`` is kept as the sole amplitude/spread feature because it is
#: also the industry-standard vibration severity metric (ISO 10816).
#: ``peak`` is similarly dropped in favor of ``peak_to_peak`` (correlation
#: 0.99 between the two in the generated dataset). Order matters and
#: must match the feature order documented in
#: ``firmware/include/feature_extraction.h``.
SELECTED_FEATURE_NAMES: tuple[str, ...] = (
    "rms",
    "peak_to_peak",
    "crest_factor",
    "dominant_frequency_hz",
    "spectral_energy",
    "band_energy_2",
    "band_energy_3",
)

FEATURE_VECTOR_SIZE: int = len(SELECTED_FEATURE_NAMES)


@dataclass(frozen=True)
class SignalGeneratorConfig:
    """Tunable parameters for synthetic vibration signal generation.

    All fields have defaults matching the dataset shipped in ``results/``,
    but every parameter can be overridden to regenerate data with different
    characteristics (e.g. a different base frequency for a different
    machine class) without touching the generator implementation.
    """

    sample_rate_hz: int = SAMPLE_RATE_HZ
    window_size: int = WINDOW_SIZE
    base_frequency_hz: float = BASE_FREQUENCY_HZ

    #: Nominal (unit-less, accelerometer-g-like) amplitude of the
    #: fundamental for a NORMAL window.
    base_amplitude: float = 1.0

    random_seed: int = 42

    #: Relative amplitudes of the 2nd/3rd harmonics for each class, drawn
    #: from ``Uniform(low, high)`` per generated window. Overlap between
    #: classes is intentional -- see module docstring in
    #: ``signal_generator.py``.
    harmonic_ratio_ranges: dict = field(
        default_factory=lambda: {
            "NORMAL": (0.02, 0.08),
            "WARNING": (0.10, 0.30),
            "ANOMALY": (0.15, 0.45),
        }
    )

    noise_std_ranges: dict = field(
        default_factory=lambda: {
            "NORMAL": (0.02, 0.06),
            "WARNING": (0.05, 0.12),
            "ANOMALY": (0.10, 0.25),
        }
    )

    amplitude_scale_ranges: dict = field(
        default_factory=lambda: {
            "NORMAL": (0.9, 1.15),
            "WARNING": (1.2, 1.9),
            "ANOMALY": (1.1, 2.6),
        }
    )

    #: Fractional frequency jitter applied as slow drift within a window,
    #: e.g. 0.01 means the instantaneous frequency wanders +/-1%.
    frequency_jitter_ranges: dict = field(
        default_factory=lambda: {
            "NORMAL": (0.0, 0.01),
            "WARNING": (0.01, 0.05),
            "ANOMALY": (0.03, 0.12),
        }
    )

    #: Probability that a window of the given class contains one or more
    #: impulsive (bearing-fault-like) events.
    impulse_probability: dict = field(
        default_factory=lambda: {
            "NORMAL": 0.0,
            "WARNING": 0.25,
            "ANOMALY": 0.85,
        }
    )

    max_impulses_per_window: int = 3
