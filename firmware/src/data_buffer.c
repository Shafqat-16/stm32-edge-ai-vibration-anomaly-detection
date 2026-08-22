#include "data_buffer.h"

#include <stddef.h>
#include <string.h>

void data_buffer_init(data_buffer_t *buf)
{
    if (buf == NULL) {
        return;
    }
    memset(buf->samples, 0, sizeof(buf->samples));
    buf->write_index = 0u;
    buf->total_samples_pushed = 0u;
    buf->samples_since_last_window = 0u;
}

data_buffer_status_t data_buffer_push(data_buffer_t *buf, float sample)
{
    if (buf == NULL) {
        return DATA_BUFFER_ERROR_NULL_POINTER;
    }

    buf->samples[buf->write_index] = sample;
    buf->write_index = (buf->write_index + 1u) % RING_BUFFER_CAPACITY;
    buf->total_samples_pushed++;

    if (buf->samples_since_last_window < WINDOW_STRIDE) {
        buf->samples_since_last_window++;
    }

    return DATA_BUFFER_OK;
}

bool data_buffer_window_ready(const data_buffer_t *buf)
{
    if (buf == NULL) {
        return false;
    }
    return (buf->total_samples_pushed >= WINDOW_SIZE) &&
           (buf->samples_since_last_window >= WINDOW_STRIDE);
}

data_buffer_status_t data_buffer_get_window(data_buffer_t *buf, float *out_window, uint32_t out_len)
{
    if (buf == NULL || out_window == NULL) {
        return DATA_BUFFER_ERROR_NULL_POINTER;
    }
    if (out_len != WINDOW_SIZE) {
        return DATA_BUFFER_ERROR_INVALID_SIZE;
    }
    if (!data_buffer_window_ready(buf)) {
        return DATA_BUFFER_ERROR_NOT_READY;
    }

    /* The most recent WINDOW_SIZE samples end just before write_index. */
    uint32_t start_index = (buf->write_index + RING_BUFFER_CAPACITY - WINDOW_SIZE) % RING_BUFFER_CAPACITY;

    if (start_index + WINDOW_SIZE <= RING_BUFFER_CAPACITY) {
        memcpy(out_window, &buf->samples[start_index], WINDOW_SIZE * sizeof(float));
    } else {
        uint32_t first_chunk_len = RING_BUFFER_CAPACITY - start_index;
        uint32_t second_chunk_len = WINDOW_SIZE - first_chunk_len;
        memcpy(out_window, &buf->samples[start_index], first_chunk_len * sizeof(float));
        memcpy(out_window + first_chunk_len, &buf->samples[0], second_chunk_len * sizeof(float));
    }

    buf->samples_since_last_window = 0u;
    return DATA_BUFFER_OK;
}
