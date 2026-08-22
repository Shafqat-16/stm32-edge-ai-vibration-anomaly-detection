#include "dsp_pipeline.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#ifndef PI
#define PI (3.14159265358979323846f)
#endif

/* Coefficients for a 2nd-order Butterworth high-pass filter,
 * cutoff = HIGHPASS_CUTOFF_HZ, fs = SAMPLE_RATE_HZ, generated with:
 *   scipy.signal.butter(2, HIGHPASS_CUTOFF_HZ / (SAMPLE_RATE_HZ / 2), btype="highpass")
 * a0 is normalized to 1 and folded out. Regenerate both of these arrays
 * together if SAMPLE_RATE_HZ or HIGHPASS_CUTOFF_HZ in config.h changes. */
static const float HIGHPASS_B[3] = {0.9565432255568767f, -1.9130864511137533f, 0.9565432255568767f};
static const float HIGHPASS_A[2] = {-1.911197067426073f, 0.9149758348014336f}; /* a1, a2 */

void dsp_highpass_init(dsp_highpass_state_t *state)
{
    if (state == NULL) {
        return;
    }
    state->z1 = 0.0f;
    state->z2 = 0.0f;
}

float dsp_highpass_process_sample(dsp_highpass_state_t *state, float input_sample)
{
    if (state == NULL) {
        return 0.0f;
    }
    /* Direct form II transposed biquad. */
    float output = HIGHPASS_B[0] * input_sample + state->z1;
    state->z1 = HIGHPASS_B[1] * input_sample - HIGHPASS_A[0] * output + state->z2;
    state->z2 = HIGHPASS_B[2] * input_sample - HIGHPASS_A[1] * output;
    return output;
}

dsp_status_t dsp_remove_dc(const float *in, float *out, uint32_t n)
{
    if (in == NULL || out == NULL) {
        return DSP_ERROR_NULL_POINTER;
    }
    if (n == 0u) {
        return DSP_ERROR_INVALID_SIZE;
    }

    float sum = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        sum += in[i];
    }
    float mean = sum / (float)n;

    for (uint32_t i = 0u; i < n; i++) {
        out[i] = in[i] - mean;
    }
    return DSP_OK;
}

/* Precomputed once (first call) and reused for every subsequent window --
 * see dsp_pipeline.h for why a lazily-built static table is used instead
 * of per-sample cosf() calls. */
static float s_hann_table[WINDOW_SIZE];
static bool s_hann_table_ready = false;

static void build_hann_table(uint32_t n)
{
    if (n <= 1u) {
        for (uint32_t i = 0u; i < n; i++) {
            s_hann_table[i] = 1.0f;
        }
        return;
    }
    for (uint32_t i = 0u; i < n; i++) {
        s_hann_table[i] = 0.5f - 0.5f * cosf(2.0f * PI * (float)i / (float)(n - 1u));
    }
}

dsp_status_t dsp_apply_hann_window(const float *in, float *out, uint32_t n)
{
    if (in == NULL || out == NULL) {
        return DSP_ERROR_NULL_POINTER;
    }
    if (n == 0u || n > WINDOW_SIZE) {
        return DSP_ERROR_INVALID_SIZE;
    }

    if (!s_hann_table_ready || n != WINDOW_SIZE) {
        /* Windows shorter than WINDOW_SIZE (e.g. in unit tests) rebuild a
         * scratch table of the right length every call; the common case
         * (n == WINDOW_SIZE) builds the table exactly once. */
        build_hann_table(n);
        s_hann_table_ready = (n == WINDOW_SIZE);
    }

    for (uint32_t i = 0u; i < n; i++) {
        out[i] = in[i] * s_hann_table[i];
    }
    return DSP_OK;
}

/* Internal radix-2 complex FFT scratch space. Sized for the largest
 * window the module supports; dsp_compute_fft_magnitude enforces
 * n <= WINDOW_SIZE before using it. Not reentrant -- see dsp_pipeline.h. */
static float s_fft_real[WINDOW_SIZE];
static float s_fft_imag[WINDOW_SIZE];

static bool is_power_of_two(uint32_t n)
{
    return (n != 0u) && ((n & (n - 1u)) == 0u);
}

static void fft_radix2_in_place(float *real, float *imag, uint32_t n)
{
    /* Bit-reversal permutation. */
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; (j & bit) != 0u; bit >>= 1u) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            float tmp_r = real[i];
            real[i] = real[j];
            real[j] = tmp_r;
            float tmp_i = imag[i];
            imag[i] = imag[j];
            imag[j] = tmp_i;
        }
    }

    /* Iterative Cooley-Tukey butterflies. */
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        float angle_step = -2.0f * PI / (float)len;
        float step_wr = cosf(angle_step);
        float step_wi = sinf(angle_step);
        for (uint32_t i = 0u; i < n; i += len) {
            float cur_wr = 1.0f;
            float cur_wi = 0.0f;
            uint32_t half = len >> 1u;
            for (uint32_t k = 0u; k < half; k++) {
                float ur = real[i + k];
                float ui = imag[i + k];
                float vr = real[i + k + half] * cur_wr - imag[i + k + half] * cur_wi;
                float vi = real[i + k + half] * cur_wi + imag[i + k + half] * cur_wr;

                real[i + k] = ur + vr;
                imag[i + k] = ui + vi;
                real[i + k + half] = ur - vr;
                imag[i + k + half] = ui - vi;

                float next_wr = cur_wr * step_wr - cur_wi * step_wi;
                float next_wi = cur_wr * step_wi + cur_wi * step_wr;
                cur_wr = next_wr;
                cur_wi = next_wi;
            }
        }
    }
}

dsp_status_t dsp_compute_fft_magnitude(const float *in, uint32_t n, float sample_rate_hz,
                                        float *out_magnitude, float *out_frequencies_hz)
{
    if (in == NULL || out_magnitude == NULL || out_frequencies_hz == NULL) {
        return DSP_ERROR_NULL_POINTER;
    }
    if (n == 0u || n > WINDOW_SIZE || !is_power_of_two(n)) {
        return DSP_ERROR_INVALID_SIZE;
    }

    memcpy(s_fft_real, in, n * sizeof(float));
    memset(s_fft_imag, 0, n * sizeof(float));

    fft_radix2_in_place(s_fft_real, s_fft_imag, n);

    uint32_t num_bins = (n / 2u) + 1u;
    for (uint32_t k = 0u; k < num_bins; k++) {
        float magnitude = sqrtf(s_fft_real[k] * s_fft_real[k] + s_fft_imag[k] * s_fft_imag[k]);
        out_magnitude[k] = magnitude / (float)n;
        out_frequencies_hz[k] = (float)k * sample_rate_hz / (float)n;
    }

    return DSP_OK;
}
