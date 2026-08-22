/*
 * config.h -- shared configuration constants for the vibration anomaly
 * detector firmware.
 *
 * Every numeric constant here has a matching constant in
 * simulation/config.py (kept in step by hand -- see the module docstring
 * there). If a value here changes, the Python dataset must be
 * regenerated and the model retrained/re-exported before this firmware
 * will classify consistently with it.
 */
#ifndef CONFIG_H
#define CONFIG_H

#include <stdint.h>

/* --------------------------------------------------------------------- */
/* Acquisition parameters                                                 */
/* --------------------------------------------------------------------- */

/* Accelerometer sample rate, in Hz. 2 kHz gives a 1 kHz Nyquist limit --
 * enough headroom to observe the 3rd/4th harmonics of a 50 Hz fundamental
 * while keeping the per-sample processing budget realistic for a
 * Cortex-M4 running other FreeRTOS tasks. */
#define SAMPLE_RATE_HZ (2000.0f)

/* Analysis window length, in samples. Fixed at a power of two so the
 * radix-2 FFT (dsp_pipeline.c) needs no padding, and so a future port to
 * CMSIS-DSP's arm_rfft_fast_f32 is a drop-in replacement. */
#define WINDOW_SIZE (256u)

/* Consecutive windows advance by (WINDOW_SIZE - WINDOW_OVERLAP) new
 * samples, so a transient near a window boundary is not missed entirely
 * by either window. */
#define WINDOW_OVERLAP (64u)
#define WINDOW_STRIDE (WINDOW_SIZE - WINDOW_OVERLAP)

/* Nominal rotating-machinery fundamental frequency the synthetic dataset
 * and the DSP frequency bands are built around. */
#define BASE_FREQUENCY_HZ (50.0f)

/* High-pass cutoff used by the continuously-running acquisition-time
 * filter (see dsp_pipeline.c). Chosen so its time constant (~8 ms) is
 * short relative to the 128 ms analysis window -- see
 * docs/dsp_pipeline.md for why 5 Hz, the naive "just above DC" choice,
 * is wrong for this window length. */
#define HIGHPASS_CUTOFF_HZ (20.0f)

/* --------------------------------------------------------------------- */
/* Classification                                                         */
/* --------------------------------------------------------------------- */

typedef enum {
    CLASS_NORMAL = 0,
    CLASS_WARNING = 1,
    CLASS_ANOMALY = 2,
    NUM_CLASSES = 3
} classification_label_t;

/* Number of identical consecutive classifications required before the
 * application state machine reports a state change. Prevents a single
 * noisy classification from flipping the reported alert state. */
#define ALERT_DEBOUNCE_COUNT (3u)

/* --------------------------------------------------------------------- */
/* Frequency-domain analysis bands, in Hz, relative to BASE_FREQUENCY_HZ. */
/* --------------------------------------------------------------------- */

#define NUM_FREQUENCY_BANDS (4u)

typedef struct {
    float low_hz;
    float high_hz;
} frequency_band_t;

/* 0: sub-synchronous / DC-adjacent, 1: fundamental, 2: 2nd/3rd harmonic,
 * 3: high-frequency / impulsive energy. Must match
 * simulation.config.FREQUENCY_BANDS_HZ exactly. */
static const frequency_band_t FREQUENCY_BANDS[NUM_FREQUENCY_BANDS] = {
    {0.0f, 37.5f},
    {37.5f, 75.0f},
    {75.0f, 175.0f},
    {175.0f, 1000.0f},
};

/* --------------------------------------------------------------------- */
/* Feature vector                                                         */
/* --------------------------------------------------------------------- */

/* Must match len(simulation.config.SELECTED_FEATURE_NAMES) and
 * MODEL_INPUT_SIZE in the generated model_data.h. Feature order (fixed):
 *   0: rms
 *   1: peak_to_peak
 *   2: crest_factor
 *   3: dominant_frequency_hz
 *   4: spectral_energy
 *   5: band_energy_2
 *   6: band_energy_3
 *
 * ``std`` and ``variance`` are deliberately not part of the deployed
 * vector: once the high-pass filter drives the window mean near zero,
 * ``std`` is numerically almost identical to ``rms`` (measured
 * correlation 1.00 on the generated dataset), and ``variance`` is a
 * deterministic transform of ``std``. See docs/ml_pipeline.md.
 */
#define FEATURE_VECTOR_SIZE (7u)

/* --------------------------------------------------------------------- */
/* Ring buffer                                                             */
/* --------------------------------------------------------------------- */

/* Capacity in samples. Must be a multiple of WINDOW_SIZE and large enough
 * to hold one full window plus headroom for the overlap bookkeeping. */
#define RING_BUFFER_CAPACITY (WINDOW_SIZE * 2u)

#endif /* CONFIG_H */
