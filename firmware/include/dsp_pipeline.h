/*
 * dsp_pipeline.h -- DC/drift rejection, windowing, and spectral analysis.
 *
 * Two distinct processing modes are exposed, matching two different
 * places in the pipeline:
 *
 *  1. dsp_highpass_process_sample() -- called once per incoming ADC
 *     sample, continuously, with persistent filter state
 *     (dsp_highpass_state_t). Because the filter never resets, by the
 *     time any window is extracted from the ring buffer it has long
 *     since reached steady state, which is what makes a single-pass
 *     *causal* filter viable here without the edge transients a
 *     reset-per-window causal filter would suffer (see
 *     docs/dsp_pipeline.md). This single stage performs the combined
 *     role of DC removal and drift rejection: a correctly designed
 *     high-pass filter has zero gain at DC, so no separate mean
 *     subtraction step is needed once the filter is running
 *     continuously.
 *
 *  2. dsp_remove_dc() -- a standalone block-mode mean-subtraction
 *     utility, kept for parity with the offline Python reference
 *     (simulation/preprocessing.py::remove_dc) and used by the firmware
 *     self-test to validate the DSP math independent of filter state.
 *     It is not on the real-time acquisition path.
 *
 * dsp_apply_hann_window() and dsp_compute_fft_magnitude() operate on a
 * complete WINDOW_SIZE block (the output of data_buffer_get_window()) and
 * have no persistent state.
 */
#ifndef DSP_PIPELINE_H
#define DSP_PIPELINE_H

#include <stdint.h>

#include "config.h"

typedef enum {
    DSP_OK = 0,
    DSP_ERROR_NULL_POINTER,
    DSP_ERROR_INVALID_SIZE,
} dsp_status_t;

/* Persistent state for the continuously-running high-pass filter.
 * Direct-form-II-transposed biquad: exactly the structure
 * CMSIS-DSP's arm_biquad_cascade_df2T_f32 expects on target. */
typedef struct {
    float z1;
    float z2;
} dsp_highpass_state_t;

/* Resets filter state to zero (silence). Call once at startup and again
 * if acquisition is intentionally restarted (e.g. after a fault). */
void dsp_highpass_init(dsp_highpass_state_t *state);

/* Filters one sample and updates state in place. O(1), five
 * multiply-accumulates, no division, no transcendental functions --
 * safe to call from an ISR or a tight acquisition loop. */
float dsp_highpass_process_sample(dsp_highpass_state_t *state, float input_sample);

/* Block-mode mean subtraction (DC removal). See file header for why this
 * is not used on the real-time path. Writes n samples to out; in and out
 * may alias. */
dsp_status_t dsp_remove_dc(const float *in, float *out, uint32_t n);

/* Multiplies in[0..n) by a Hann window and writes the result to out. in
 * and out may alias. Applied only before the FFT -- time-domain
 * amplitude features are computed on the unwindowed signal so Hann
 * tapering does not distort RMS/peak statistics. */
dsp_status_t dsp_apply_hann_window(const float *in, float *out, uint32_t n);

/* Computes the FFT magnitude spectrum of an n-sample real input. n must
 * be a power of two and must not exceed WINDOW_SIZE (the module's
 * internal scratch buffers are sized for WINDOW_SIZE; this bound is
 * enforced, not assumed).
 *
 * out_magnitude and out_frequencies_hz must each have space for
 * (n / 2 + 1) entries. Magnitude is normalized by n, matching
 * numpy.fft.rfft(...)/n in the Python reference, so the two are directly
 * comparable.
 *
 * Uses an iterative radix-2 decimation-in-time FFT over a full complex
 * buffer (the real input's imaginary part is zero); CMSIS-DSP's
 * arm_rfft_fast_f32 on target performs the equivalent real-optimized
 * transform in roughly half the multiply-accumulates by exploiting
 * conjugate symmetry instead of transforming a redundant zero
 * imaginary half. Not reentrant (uses internal static scratch buffers) --
 * call only from one task/context at a time, which matches this
 * pipeline's single ProcessingTask usage (see docs/firmware_architecture.md).
 */
dsp_status_t dsp_compute_fft_magnitude(const float *in, uint32_t n, float sample_rate_hz,
                                        float *out_magnitude, float *out_frequencies_hz);

#endif /* DSP_PIPELINE_H */
