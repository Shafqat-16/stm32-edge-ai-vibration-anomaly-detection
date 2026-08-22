/*
 * application.h -- top-level acquire -> DSP -> feature -> infer -> alert
 * state machine.
 *
 * This is the one module that owns the full per-sample and per-window
 * control flow; everything below it (data_buffer, dsp_pipeline,
 * feature_extraction, inference) is a stateless-per-call or
 * explicitly-stated library the application drives. In the FreeRTOS
 * build (rtos/tasks_freertos.c), SensorTask calls
 * application_on_sample() once per acquired sample; the window
 * processing, feature extraction, and inference it triggers internally
 * are what ProcessingTask/InferenceTask represent conceptually (see
 * docs/firmware_architecture.md for why they are modeled as one
 * synchronous call chain here rather than three separately-scheduled
 * tasks: the whole chain is a bounded, sub-millisecond amount of work
 * per window, well under one sample period at SAMPLE_RATE_HZ, so
 * splitting it across tasks would add IPC overhead without improving
 * responsiveness).
 */
#ifndef APPLICATION_H
#define APPLICATION_H

#include <stdbool.h>
#include <stdint.h>

#include "config.h"
#include "data_buffer.h"
#include "dsp_pipeline.h"

typedef enum {
    APPLICATION_OK = 0,
    APPLICATION_ERROR_NULL_POINTER,
    APPLICATION_ERROR_PIPELINE_FAILURE,
} application_status_t;

typedef struct {
    data_buffer_t buffer;
    dsp_highpass_state_t highpass_state;

    /* Debounced alert state machine (mirrors simulation.inference.AlertStateMachine). */
    classification_label_t reported_state;
    classification_label_t pending_label;
    uint32_t pending_count;

    /* Diagnostics, not used for control flow. */
    uint32_t windows_processed;
    classification_label_t last_raw_classification;
} application_t;

/* Zero-initializes app, including the ring buffer and filter state.
 * Must be called once before any other application_* function. */
application_status_t application_init(application_t *app);

/* Acquisition-only primitive: applies the streaming high-pass filter to
 * raw_sample and pushes the result into app->buffer. Does not run
 * feature extraction or inference, and does not touch the debounced
 * alert state -- this is the function an RTOS SensorTask calls, leaving
 * window processing to a separately-scheduled task (see
 * rtos/tasks_freertos.c). application_on_sample() below is the
 * synchronous, all-in-one alternative for builds that do not split
 * acquisition and processing across tasks. */
application_status_t application_push_sample(application_t *app, float raw_sample);

/* Feeds one new raw (unfiltered) sample into the pipeline: applies the
 * streaming high-pass filter, buffers it, and -- if a full window has
 * become available -- runs feature extraction and inference on it and
 * updates the debounced alert state.
 *
 * *out_window_processed is set to true iff a window was processed on
 * this call (i.e. the DSP/feature/inference chain actually ran); it is
 * always written when this function returns APPLICATION_OK. Callers
 * that only care about state changes should compare *out_reported_state
 * to the previous call's value. */
application_status_t application_on_sample(application_t *app,
                                            float raw_sample,
                                            bool *out_window_processed,
                                            classification_label_t *out_reported_state);

#endif /* APPLICATION_H */
