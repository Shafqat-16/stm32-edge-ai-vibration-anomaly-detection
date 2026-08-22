#include "feature_extraction.h"
#include "test_framework.h"

#include <math.h>

#include "dsp_pipeline.h"

#ifndef PI
#define PI (3.14159265358979323846f)
#endif

/* Feature vector indices, matching feature_extraction.h's documented order. */
#define FEATURE_RMS (0u)
#define FEATURE_PEAK_TO_PEAK (1u)
#define FEATURE_CREST_FACTOR (2u)
#define FEATURE_DOMINANT_FREQUENCY_HZ (3u)
#define FEATURE_SPECTRAL_ENERGY (4u)

static void fill_sine(float *out, float amplitude, float freq_hz)
{
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        out[i] = amplitude * sinf(2.0f * PI * freq_hz * (float)i / SAMPLE_RATE_HZ);
    }
}

static void test_rms_of_known_sine(void)
{
    float window[WINDOW_SIZE];
    float amplitude = 2.0f;
    fill_sine(window, amplitude, 100.0f);

    float features[FEATURE_VECTOR_SIZE];
    feature_status_t status = feature_extraction_compute(window, WINDOW_SIZE, SAMPLE_RATE_HZ, features, FEATURE_VECTOR_SIZE);
    TEST_CHECK_INT_EQ(status, FEATURE_OK, "feature extraction must succeed on a valid window");
    TEST_CHECK_FLOAT_NEAR(features[FEATURE_RMS], amplitude / sqrtf(2.0f), 0.1f, "RMS of a sine must be amplitude/sqrt(2)");
}

static void test_dominant_frequency_of_known_tone(void)
{
    float window[WINDOW_SIZE];
    fill_sine(window, 1.0f, 100.0f);

    float features[FEATURE_VECTOR_SIZE];
    feature_extraction_compute(window, WINDOW_SIZE, SAMPLE_RATE_HZ, features, FEATURE_VECTOR_SIZE);

    float bin_width_hz = SAMPLE_RATE_HZ / (float)WINDOW_SIZE;
    TEST_CHECK_FLOAT_NEAR(features[FEATURE_DOMINANT_FREQUENCY_HZ], 100.0f, bin_width_hz * 2.0f,
                          "dominant frequency must land within two bins of the true tone frequency");
}

static void test_crest_factor_higher_for_impulsive_signal(void)
{
    float smooth[WINDOW_SIZE];
    float impulsive[WINDOW_SIZE];
    fill_sine(smooth, 1.0f, 50.0f);
    fill_sine(impulsive, 1.0f, 50.0f);
    impulsive[10] += 8.0f;

    float smooth_features[FEATURE_VECTOR_SIZE];
    float impulsive_features[FEATURE_VECTOR_SIZE];
    feature_extraction_compute(smooth, WINDOW_SIZE, SAMPLE_RATE_HZ, smooth_features, FEATURE_VECTOR_SIZE);
    feature_extraction_compute(impulsive, WINDOW_SIZE, SAMPLE_RATE_HZ, impulsive_features, FEATURE_VECTOR_SIZE);

    TEST_CHECK(impulsive_features[FEATURE_CREST_FACTOR] > smooth_features[FEATURE_CREST_FACTOR],
               "a single sharp impulse must raise the crest factor");
}

static void test_zero_signal_has_zero_crest_factor_not_nan(void)
{
    float window[WINDOW_SIZE] = {0};
    float features[FEATURE_VECTOR_SIZE];
    feature_extraction_compute(window, WINDOW_SIZE, SAMPLE_RATE_HZ, features, FEATURE_VECTOR_SIZE);
    TEST_CHECK_FLOAT_NEAR(features[FEATURE_CREST_FACTOR], 0.0f, 1e-6f, "zero signal must give crest factor exactly 0, not NaN");
    for (uint32_t i = 0; i < FEATURE_VECTOR_SIZE; i++) {
        TEST_CHECK(isfinite(features[i]), "every feature of a zero-signal window must be finite");
    }
}

static void test_constant_signal_has_near_zero_rms_once_filter_settles(void)
{
    /* A single WINDOW_SIZE-sample window fed straight into a freshly-
     * reset filter is not representative of real operation: the
     * high-pass filter's step response to a sudden constant input
     * decays over tens of samples, and that decay's own energy would
     * dominate a cold-start window's RMS even though the filter is
     * working correctly (see docs/dsp_pipeline.md -- this is exactly
     * why the real pipeline runs the filter continuously rather than
     * resetting it per window). This test warms the filter up first,
     * matching how application.c actually uses it, then measures RMS
     * on a window taken after settling. */
    dsp_highpass_state_t state;
    dsp_highpass_init(&state);
    for (uint32_t i = 0; i < 500u; i++) {
        dsp_highpass_process_sample(&state, 42.0f);
    }

    float window[WINDOW_SIZE];
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        window[i] = dsp_highpass_process_sample(&state, 42.0f);
    }

    float features[FEATURE_VECTOR_SIZE];
    feature_extraction_compute(window, WINDOW_SIZE, SAMPLE_RATE_HZ, features, FEATURE_VECTOR_SIZE);
    /* A correctly designed high-pass filter has zero gain at DC, so a
     * constant input's RMS must decay toward zero once settled. */
    TEST_CHECK(features[FEATURE_RMS] < 0.1f, "a settled constant input's RMS must be small after high-pass filtering");
}

static void test_extreme_amplitude_does_not_produce_nan_or_inf(void)
{
    float window[WINDOW_SIZE];
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        window[i] = 1.0f;
    }
    window[0] = 1.0e12f;

    float features[FEATURE_VECTOR_SIZE];
    feature_status_t status = feature_extraction_compute(window, WINDOW_SIZE, SAMPLE_RATE_HZ, features, FEATURE_VECTOR_SIZE);
    TEST_CHECK_INT_EQ(status, FEATURE_OK, "an extreme-but-finite input must still be processed successfully");
    for (uint32_t i = 0; i < FEATURE_VECTOR_SIZE; i++) {
        TEST_CHECK(isfinite(features[i]), "no feature may be NaN or infinite for an extreme-amplitude input");
    }
}

static void test_rejects_wrong_window_length(void)
{
    float window[WINDOW_SIZE / 2u] = {0};
    float features[FEATURE_VECTOR_SIZE];
    feature_status_t status =
        feature_extraction_compute(window, WINDOW_SIZE / 2u, SAMPLE_RATE_HZ, features, FEATURE_VECTOR_SIZE);
    TEST_CHECK_INT_EQ(status, FEATURE_ERROR_INVALID_SIZE, "must reject a window shorter than WINDOW_SIZE");
}

static void test_rejects_wrong_output_length(void)
{
    float window[WINDOW_SIZE] = {0};
    float undersized_features[FEATURE_VECTOR_SIZE - 1u];
    feature_status_t status =
        feature_extraction_compute(window, WINDOW_SIZE, SAMPLE_RATE_HZ, undersized_features, FEATURE_VECTOR_SIZE - 1u);
    TEST_CHECK_INT_EQ(status, FEATURE_ERROR_INVALID_SIZE, "must reject an undersized output buffer");
}

static void test_rejects_null_pointers(void)
{
    float window[WINDOW_SIZE] = {0};
    float features[FEATURE_VECTOR_SIZE];
    TEST_CHECK_INT_EQ(feature_extraction_compute(NULL, WINDOW_SIZE, SAMPLE_RATE_HZ, features, FEATURE_VECTOR_SIZE),
                      FEATURE_ERROR_NULL_POINTER, "must reject a NULL input window");
    TEST_CHECK_INT_EQ(feature_extraction_compute(window, WINDOW_SIZE, SAMPLE_RATE_HZ, NULL, FEATURE_VECTOR_SIZE),
                      FEATURE_ERROR_NULL_POINTER, "must reject a NULL output buffer");
}

int run_test_feature_extraction(void)
{
    g_test_failures = 0;
    RUN_TEST(test_rms_of_known_sine);
    RUN_TEST(test_dominant_frequency_of_known_tone);
    RUN_TEST(test_crest_factor_higher_for_impulsive_signal);
    RUN_TEST(test_zero_signal_has_zero_crest_factor_not_nan);
    RUN_TEST(test_constant_signal_has_near_zero_rms_once_filter_settles);
    RUN_TEST(test_extreme_amplitude_does_not_produce_nan_or_inf);
    RUN_TEST(test_rejects_wrong_window_length);
    RUN_TEST(test_rejects_wrong_output_length);
    RUN_TEST(test_rejects_null_pointers);
    return g_test_failures;
}
