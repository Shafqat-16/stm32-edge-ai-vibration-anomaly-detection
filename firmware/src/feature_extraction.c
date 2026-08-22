#include "feature_extraction.h"

#include <math.h>
#include <stddef.h>

#include "dsp_pipeline.h"

#define NUM_SPECTRUM_BINS ((WINDOW_SIZE / 2u) + 1u)

/* Scratch space for the windowed signal and its spectrum. Static (not
 * stack) for a predictable, link-time-visible RAM footprint; not
 * reentrant, consistent with dsp_pipeline.c's FFT scratch buffers and
 * this module's single-task usage (ProcessingTask, see
 * docs/firmware_architecture.md). */
static float s_windowed[WINDOW_SIZE];
static float s_magnitude[NUM_SPECTRUM_BINS];
static float s_frequencies_hz[NUM_SPECTRUM_BINS];

static float compute_rms(const float *x, uint32_t n)
{
    float sum_sq = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        sum_sq += x[i] * x[i];
    }
    return sqrtf(sum_sq / (float)n);
}

static float compute_peak_to_peak(const float *x, uint32_t n)
{
    float min_val = x[0];
    float max_val = x[0];
    for (uint32_t i = 1u; i < n; i++) {
        if (x[i] < min_val) {
            min_val = x[i];
        }
        if (x[i] > max_val) {
            max_val = x[i];
        }
    }
    return max_val - min_val;
}

static float compute_peak(const float *x, uint32_t n)
{
    float peak = fabsf(x[0]);
    for (uint32_t i = 1u; i < n; i++) {
        float abs_val = fabsf(x[i]);
        if (abs_val > peak) {
            peak = abs_val;
        }
    }
    return peak;
}

feature_status_t feature_extraction_compute(const float *filtered_window,
                                             uint32_t window_len,
                                             float sample_rate_hz,
                                             float *out_features,
                                             uint32_t out_features_len)
{
    if (filtered_window == NULL || out_features == NULL) {
        return FEATURE_ERROR_NULL_POINTER;
    }
    if (window_len != WINDOW_SIZE || out_features_len != FEATURE_VECTOR_SIZE) {
        return FEATURE_ERROR_INVALID_SIZE;
    }

    /* --- Time-domain features (on the unwindowed, already-filtered signal) --- */
    float rms = compute_rms(filtered_window, window_len);
    float peak_to_peak = compute_peak_to_peak(filtered_window, window_len);
    float peak = compute_peak(filtered_window, window_len);
    float crest_factor = (rms > 1e-12f) ? (peak / rms) : 0.0f;

    /* --- Frequency-domain features --- */
    dsp_status_t status = dsp_apply_hann_window(filtered_window, s_windowed, window_len);
    if (status != DSP_OK) {
        return FEATURE_ERROR_INVALID_SIZE;
    }
    status = dsp_compute_fft_magnitude(s_windowed, window_len, sample_rate_hz, s_magnitude, s_frequencies_hz);
    if (status != DSP_OK) {
        return FEATURE_ERROR_INVALID_SIZE;
    }

    uint32_t num_bins = (window_len / 2u) + 1u;

    /* Skip bin 0 (DC) when searching for the dominant frequency -- after
     * high-pass filtering it carries no physical information. */
    uint32_t dominant_bin = (num_bins > 1u) ? 1u : 0u;
    float dominant_power = s_magnitude[dominant_bin] * s_magnitude[dominant_bin];
    for (uint32_t k = 2u; k < num_bins; k++) {
        float power = s_magnitude[k] * s_magnitude[k];
        if (power > dominant_power) {
            dominant_power = power;
            dominant_bin = k;
        }
    }
    float dominant_frequency_hz = s_frequencies_hz[dominant_bin];

    float spectral_energy = 0.0f;
    float band_energy[NUM_FREQUENCY_BANDS] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = 0u; k < num_bins; k++) {
        float power = s_magnitude[k] * s_magnitude[k];
        spectral_energy += power;
        for (uint32_t band = 0u; band < NUM_FREQUENCY_BANDS; band++) {
            if (s_frequencies_hz[k] >= FREQUENCY_BANDS[band].low_hz &&
                s_frequencies_hz[k] < FREQUENCY_BANDS[band].high_hz) {
                band_energy[band] += power;
                break;
            }
        }
    }

    out_features[0] = rms;
    out_features[1] = peak_to_peak;
    out_features[2] = crest_factor;
    out_features[3] = dominant_frequency_hz;
    out_features[4] = spectral_energy;
    out_features[5] = band_energy[2];
    out_features[6] = band_energy[3];

    return FEATURE_OK;
}
