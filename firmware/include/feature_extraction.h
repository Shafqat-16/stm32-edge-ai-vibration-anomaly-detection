/*
 * feature_extraction.h -- time + frequency domain feature vector assembly.
 *
 * Mirrors simulation/feature_extraction.py exactly for the deployed
 * feature subset: computing this module's output on the same window
 * simulation.feature_extraction.compute_feature_vector() was given must
 * produce numerically close results (see firmware/tests/test_feature_extraction.c
 * and docs/ml_pipeline.md for the cross-validation methodology).
 *
 * Output feature order (fixed, matches MODEL_INPUT_SIZE in model_data.h):
 *   0: rms
 *   1: peak_to_peak
 *   2: crest_factor
 *   3: dominant_frequency_hz
 *   4: spectral_energy
 *   5: band_energy_2   (2nd/3rd harmonic band, see config.h FREQUENCY_BANDS)
 *   6: band_energy_3   (high-frequency / impulsive band)
 */
#ifndef FEATURE_EXTRACTION_H
#define FEATURE_EXTRACTION_H

#include <stdint.h>

#include "config.h"

typedef enum {
    FEATURE_OK = 0,
    FEATURE_ERROR_NULL_POINTER,
    FEATURE_ERROR_INVALID_SIZE,
} feature_status_t;

/* filtered_window must contain exactly WINDOW_SIZE samples that have
 * already passed through the acquisition-time high-pass filter (see
 * dsp_pipeline.h) -- this function does not re-filter its input.
 *
 * out_features must have space for FEATURE_VECTOR_SIZE floats.
 */
feature_status_t feature_extraction_compute(const float *filtered_window,
                                             uint32_t window_len,
                                             float sample_rate_hz,
                                             float *out_features,
                                             uint32_t out_features_len);

#endif /* FEATURE_EXTRACTION_H */
