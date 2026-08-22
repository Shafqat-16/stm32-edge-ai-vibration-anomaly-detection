/*
 * data_buffer.h -- fixed-capacity circular sample buffer.
 *
 * Owns raw acquisition storage only: it knows nothing about DSP or
 * filtering. The acquisition path (application.c) is responsible for
 * filtering a sample before pushing it in, so every sample that reaches
 * this buffer is already in its final, analysis-ready form.
 *
 * All storage is static (embedded in the struct); there is no dynamic
 * allocation, so a data_buffer_t can be placed in a static variable, a
 * FreeRTOS task's stack, or the .bss of any translation unit with an
 * entirely predictable memory footprint: sizeof(data_buffer_t) ==
 * RING_BUFFER_CAPACITY * sizeof(float) + a few bytes of bookkeeping.
 */
#ifndef DATA_BUFFER_H
#define DATA_BUFFER_H

#include <stdbool.h>
#include <stdint.h>

#include "config.h"

typedef enum {
    DATA_BUFFER_OK = 0,
    DATA_BUFFER_ERROR_NULL_POINTER,
    DATA_BUFFER_ERROR_INVALID_SIZE,
    DATA_BUFFER_ERROR_NOT_READY,
} data_buffer_status_t;

typedef struct {
    float samples[RING_BUFFER_CAPACITY];
    uint32_t write_index;            /* next slot to write, mod RING_BUFFER_CAPACITY */
    uint32_t total_samples_pushed;   /* monotonically increasing (wraps at UINT32_MAX) */
    uint32_t samples_since_last_window;
} data_buffer_t;

/* Zero-initializes the buffer. Must be called once before any other
 * data_buffer_* function is used on a given instance. */
void data_buffer_init(data_buffer_t *buf);

/* Appends one sample. O(1), no allocation, never fails on a valid
 * pointer -- the ring buffer silently overwrites the oldest sample once
 * full, which is the correct behavior for a continuously-running
 * acquisition stream where only the most recent WINDOW_SIZE samples
 * matter. */
data_buffer_status_t data_buffer_push(data_buffer_t *buf, float sample);

/* Returns true once at least one full WINDOW_SIZE window of new samples
 * (respecting WINDOW_STRIDE overlap) is available to read. */
bool data_buffer_window_ready(const data_buffer_t *buf);

/* Copies the most recent WINDOW_SIZE samples into out_window, oldest
 * sample first, and resets the "ready" countdown. out_len must equal
 * WINDOW_SIZE exactly -- this is a defensive check against a caller
 * using a mismatched local buffer, not a general-purpose resize.
 *
 * Returns DATA_BUFFER_ERROR_NOT_READY without modifying out_window if
 * data_buffer_window_ready() would return false. */
data_buffer_status_t data_buffer_get_window(data_buffer_t *buf, float *out_window, uint32_t out_len);

#endif /* DATA_BUFFER_H */
