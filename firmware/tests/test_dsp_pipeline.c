#include "dsp_pipeline.h"
#include "test_framework.h"

#include <math.h>

#ifndef PI
#define PI (3.14159265358979323846f)
#endif

static void test_remove_dc_zeroes_constant_signal(void)
{
    float in[16];
    float out[16];
    for (uint32_t i = 0; i < 16u; i++) {
        in[i] = 5.0f;
    }
    dsp_status_t status = dsp_remove_dc(in, out, 16u);
    TEST_CHECK_INT_EQ(status, DSP_OK, "dsp_remove_dc must succeed on valid input");
    for (uint32_t i = 0; i < 16u; i++) {
        TEST_CHECK_FLOAT_NEAR(out[i], 0.0f, 1e-6f, "constant signal must become all-zero after DC removal");
    }
}

static void test_remove_dc_rejects_zero_length(void)
{
    float in[1] = {1.0f};
    float out[1];
    dsp_status_t status = dsp_remove_dc(in, out, 0u);
    TEST_CHECK_INT_EQ(status, DSP_ERROR_INVALID_SIZE, "dsp_remove_dc must reject n == 0");
}

static void test_remove_dc_rejects_null(void)
{
    float buf[4];
    TEST_CHECK_INT_EQ(dsp_remove_dc(NULL, buf, 4u), DSP_ERROR_NULL_POINTER, "must reject NULL input");
    TEST_CHECK_INT_EQ(dsp_remove_dc(buf, NULL, 4u), DSP_ERROR_NULL_POINTER, "must reject NULL output");
}

static void test_hann_window_tapers_edges(void)
{
    float in[WINDOW_SIZE];
    float out[WINDOW_SIZE];
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        in[i] = 1.0f;
    }
    dsp_status_t status = dsp_apply_hann_window(in, out, WINDOW_SIZE);
    TEST_CHECK_INT_EQ(status, DSP_OK, "hann window must succeed on a full-size window");
    TEST_CHECK(out[0] < 0.01f, "first sample must be heavily attenuated");
    TEST_CHECK(out[WINDOW_SIZE - 1u] < 0.01f, "last sample must be heavily attenuated");
    TEST_CHECK(out[WINDOW_SIZE / 2u] > 0.9f, "center sample must be near full amplitude");
}

static void test_hann_window_rejects_oversized_n(void)
{
    float in[WINDOW_SIZE] = {0};
    float out[WINDOW_SIZE];
    dsp_status_t status = dsp_apply_hann_window(in, out, WINDOW_SIZE + 1u);
    TEST_CHECK_INT_EQ(status, DSP_ERROR_INVALID_SIZE, "hann window must reject n > WINDOW_SIZE");
}

static void test_fft_zero_signal_has_zero_magnitude(void)
{
    float in[WINDOW_SIZE] = {0};
    float magnitude[WINDOW_SIZE / 2u + 1u];
    float freqs[WINDOW_SIZE / 2u + 1u];
    dsp_status_t status = dsp_compute_fft_magnitude(in, WINDOW_SIZE, SAMPLE_RATE_HZ, magnitude, freqs);
    TEST_CHECK_INT_EQ(status, DSP_OK, "FFT must succeed on a valid power-of-two window");
    for (uint32_t k = 0; k < WINDOW_SIZE / 2u + 1u; k++) {
        TEST_CHECK_FLOAT_NEAR(magnitude[k], 0.0f, 1e-6f, "zero signal must have zero magnitude at every bin");
    }
}

static void test_fft_pure_tone_peak_at_expected_bin(void)
{
    float in[WINDOW_SIZE];
    float target_freq_hz = 100.0f;
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        in[i] = sinf(2.0f * PI * target_freq_hz * (float)i / SAMPLE_RATE_HZ);
    }

    float magnitude[WINDOW_SIZE / 2u + 1u];
    float freqs[WINDOW_SIZE / 2u + 1u];
    dsp_status_t status = dsp_compute_fft_magnitude(in, WINDOW_SIZE, SAMPLE_RATE_HZ, magnitude, freqs);
    TEST_CHECK_INT_EQ(status, DSP_OK, "FFT must succeed on a pure tone");

    uint32_t num_bins = WINDOW_SIZE / 2u + 1u;
    uint32_t peak_bin = 0u;
    float peak_magnitude = magnitude[0];
    for (uint32_t k = 1u; k < num_bins; k++) {
        if (magnitude[k] > peak_magnitude) {
            peak_magnitude = magnitude[k];
            peak_bin = k;
        }
    }

    float bin_width_hz = SAMPLE_RATE_HZ / (float)WINDOW_SIZE;
    TEST_CHECK_FLOAT_NEAR(freqs[peak_bin], target_freq_hz, bin_width_hz, "FFT peak must land within one bin of the true tone frequency");
}

static void test_fft_rejects_non_power_of_two(void)
{
    float in[100] = {0};
    float magnitude[64];
    float freqs[64];
    dsp_status_t status = dsp_compute_fft_magnitude(in, 100u, SAMPLE_RATE_HZ, magnitude, freqs);
    TEST_CHECK_INT_EQ(status, DSP_ERROR_INVALID_SIZE, "FFT must reject a non-power-of-two length");
}

static void test_highpass_filter_rejects_dc(void)
{
    dsp_highpass_state_t state;
    dsp_highpass_init(&state);

    float last_output = 0.0f;
    /* Feed a large number of identical (DC) samples; the filter's output
     * must decay toward zero as its internal state settles. */
    for (uint32_t i = 0; i < 2000u; i++) {
        last_output = dsp_highpass_process_sample(&state, 3.0f);
    }
    TEST_CHECK(fabsf(last_output) < 0.05f, "high-pass filter must reject a sustained DC input after settling");
}

static void test_highpass_filter_passes_tone_above_cutoff(void)
{
    dsp_highpass_state_t state;
    dsp_highpass_init(&state);

    float tone_freq_hz = 100.0f;
    float sum_sq_in = 0.0f;
    float sum_sq_out = 0.0f;
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        float sample = sinf(2.0f * PI * tone_freq_hz * (float)i / SAMPLE_RATE_HZ);
        float filtered = dsp_highpass_process_sample(&state, sample);
        sum_sq_in += sample * sample;
        sum_sq_out += filtered * filtered;
    }
    /* Well above cutoff: energy should survive filtering almost entirely. */
    TEST_CHECK(sum_sq_out > 0.9f * sum_sq_in, "a tone well above the cutoff must pass through with little attenuation");
}

int run_test_dsp_pipeline(void)
{
    g_test_failures = 0;
    RUN_TEST(test_remove_dc_zeroes_constant_signal);
    RUN_TEST(test_remove_dc_rejects_zero_length);
    RUN_TEST(test_remove_dc_rejects_null);
    RUN_TEST(test_hann_window_tapers_edges);
    RUN_TEST(test_hann_window_rejects_oversized_n);
    RUN_TEST(test_fft_zero_signal_has_zero_magnitude);
    RUN_TEST(test_fft_pure_tone_peak_at_expected_bin);
    RUN_TEST(test_fft_rejects_non_power_of_two);
    RUN_TEST(test_highpass_filter_rejects_dc);
    RUN_TEST(test_highpass_filter_passes_tone_above_cutoff);
    return g_test_failures;
}
