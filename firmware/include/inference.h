/*
 * inference.h -- int8 fixed-point forward pass for the quantized MLP.
 *
 * This is the firmware counterpart of ml.quantization.QuantizedMLP.forward_int8
 * (Python) -- same per-tensor symmetric int8 quantization scheme, same
 * two-layer accumulate/rescale/ReLU/requantize structure, same
 * argmax-only output layer (see model_data.h and docs/ml_pipeline.md for
 * the quantization scheme and the reasoning for not shipping a full
 * TensorFlow Lite Micro interpreter for a network this small).
 */
#ifndef INFERENCE_H
#define INFERENCE_H

#include <stdint.h>

#include "config.h"

typedef enum {
    INFERENCE_OK = 0,
    INFERENCE_ERROR_NULL_POINTER,
    INFERENCE_ERROR_INVALID_SIZE,
} inference_status_t;

/* feature_vector must contain exactly FEATURE_VECTOR_SIZE raw (not yet
 * normalized or quantized) float features, in the order documented in
 * feature_extraction.h. Normalization and quantization are performed
 * internally using the constants exported in model_data.h.
 *
 * On success, *out_label is one of CLASS_NORMAL/CLASS_WARNING/CLASS_ANOMALY. */
inference_status_t inference_run(const float *feature_vector,
                                  uint32_t feature_vector_len,
                                  classification_label_t *out_label);

#endif /* INFERENCE_H */
