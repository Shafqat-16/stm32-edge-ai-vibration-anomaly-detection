#include "inference.h"

#include <math.h>
#include <stddef.h>

#include "model_data.h"

#define INT8_QMAX (127)

static int8_t quantize_symmetric_int8(float value, float scale)
{
    float scaled = roundf(value / scale);
    if (scaled > (float)INT8_QMAX) {
        scaled = (float)INT8_QMAX;
    } else if (scaled < -(float)INT8_QMAX) {
        scaled = -(float)INT8_QMAX;
    }
    return (int8_t)scaled;
}

inference_status_t inference_run(const float *feature_vector,
                                  uint32_t feature_vector_len,
                                  classification_label_t *out_label)
{
    if (feature_vector == NULL || out_label == NULL) {
        return INFERENCE_ERROR_NULL_POINTER;
    }
    if (feature_vector_len != MODEL_INPUT_SIZE) {
        return INFERENCE_ERROR_INVALID_SIZE;
    }

    /* --- Normalize (z-score, using training-set statistics) then quantize --- */
    int8_t input_q[MODEL_INPUT_SIZE];
    for (uint32_t i = 0u; i < MODEL_INPUT_SIZE; i++) {
        float normalized = (feature_vector[i] - MODEL_FEATURE_MEAN[i]) / MODEL_FEATURE_STD[i];
        input_q[i] = quantize_symmetric_int8(normalized, MODEL_INPUT_SCALE);
    }

    /* --- Layer 1: int8 x int8 -> int32 accumulate, rescale, ReLU, requantize --- */
    int8_t hidden_q[MODEL_HIDDEN_SIZE];
    for (uint32_t h = 0u; h < MODEL_HIDDEN_SIZE; h++) {
        int32_t acc = MODEL_B1[h];
        for (uint32_t i = 0u; i < MODEL_INPUT_SIZE; i++) {
            acc += (int32_t)MODEL_W1[h * MODEL_INPUT_SIZE + i] * (int32_t)input_q[i];
        }
        float hidden_float = (float)acc * (MODEL_INPUT_SCALE * MODEL_W1_SCALE);
        float hidden_relu = (hidden_float > 0.0f) ? hidden_float : 0.0f;
        hidden_q[h] = quantize_symmetric_int8(hidden_relu, MODEL_HIDDEN_SCALE);
    }

    /* --- Layer 2: int8 x int8 -> int32 accumulate. No requantization needed:
     * argmax of a positively-scaled int32 accumulator is identical to
     * argmax of the true logits, so the output layer is never
     * dequantized back to float. --- */
    int32_t best_score = 0;
    uint32_t best_class = 0u;
    for (uint32_t c = 0u; c < MODEL_OUTPUT_SIZE; c++) {
        int32_t acc = MODEL_B2[c];
        for (uint32_t h = 0u; h < MODEL_HIDDEN_SIZE; h++) {
            acc += (int32_t)MODEL_W2[c * MODEL_HIDDEN_SIZE + h] * (int32_t)hidden_q[h];
        }
        if (c == 0u || acc > best_score) {
            best_score = acc;
            best_class = c;
        }
    }

    *out_label = (classification_label_t)best_class;
    return INFERENCE_OK;
}
