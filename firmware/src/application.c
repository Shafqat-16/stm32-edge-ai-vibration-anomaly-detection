#include "application.h"

#include <stddef.h>

#include "feature_extraction.h"
#include "inference.h"
#include "platform_interface.h"

static void reset_alert_state(application_t *app)
{
    app->reported_state = CLASS_NORMAL;
    app->pending_label = CLASS_NORMAL;
    app->pending_count = 0u;
}

application_status_t application_init(application_t *app)
{
    if (app == NULL) {
        return APPLICATION_ERROR_NULL_POINTER;
    }

    data_buffer_init(&app->buffer);
    dsp_highpass_init(&app->highpass_state);
    reset_alert_state(app);
    app->windows_processed = 0u;
    app->last_raw_classification = CLASS_NORMAL;

    return APPLICATION_OK;
}

/* Debounce: mirrors simulation.inference.AlertStateMachine exactly.
 * Returns true if the reported (debounced) state changed. */
static bool update_alert_state(application_t *app, classification_label_t raw_label)
{
    if (raw_label == app->reported_state) {
        app->pending_label = app->reported_state;
        app->pending_count = 0u;
        return false;
    }

    if (raw_label == app->pending_label) {
        app->pending_count++;
    } else {
        app->pending_label = raw_label;
        app->pending_count = 1u;
    }

    if (app->pending_count >= ALERT_DEBOUNCE_COUNT) {
        app->reported_state = raw_label;
        app->pending_label = app->reported_state;
        app->pending_count = 0u;
        return true;
    }

    return false;
}

static application_status_t process_ready_window(application_t *app)
{
    static float s_window[WINDOW_SIZE];
    static float s_features[FEATURE_VECTOR_SIZE];

    data_buffer_status_t buffer_status = data_buffer_get_window(&app->buffer, s_window, WINDOW_SIZE);
    if (buffer_status != DATA_BUFFER_OK) {
        return APPLICATION_ERROR_PIPELINE_FAILURE;
    }

    feature_status_t feature_status = feature_extraction_compute(
        s_window, WINDOW_SIZE, SAMPLE_RATE_HZ, s_features, FEATURE_VECTOR_SIZE);
    if (feature_status != FEATURE_OK) {
        return APPLICATION_ERROR_PIPELINE_FAILURE;
    }

    classification_label_t raw_label = CLASS_NORMAL;
    inference_status_t inference_status = inference_run(s_features, FEATURE_VECTOR_SIZE, &raw_label);
    if (inference_status != INFERENCE_OK) {
        return APPLICATION_ERROR_PIPELINE_FAILURE;
    }

    app->last_raw_classification = raw_label;
    app->windows_processed++;

    if (update_alert_state(app, raw_label)) {
        platform_alert_notify(app->reported_state);
    }

    return APPLICATION_OK;
}

application_status_t application_push_sample(application_t *app, float raw_sample)
{
    if (app == NULL) {
        return APPLICATION_ERROR_NULL_POINTER;
    }

    float filtered_sample = dsp_highpass_process_sample(&app->highpass_state, raw_sample);
    data_buffer_push(&app->buffer, filtered_sample);
    return APPLICATION_OK;
}

application_status_t application_on_sample(application_t *app,
                                            float raw_sample,
                                            bool *out_window_processed,
                                            classification_label_t *out_reported_state)
{
    if (app == NULL || out_window_processed == NULL || out_reported_state == NULL) {
        return APPLICATION_ERROR_NULL_POINTER;
    }

    application_status_t push_status = application_push_sample(app, raw_sample);
    if (push_status != APPLICATION_OK) {
        return push_status;
    }

    *out_window_processed = false;
    if (data_buffer_window_ready(&app->buffer)) {
        application_status_t status = process_ready_window(app);
        if (status != APPLICATION_OK) {
            return status;
        }
        *out_window_processed = true;
    }

    *out_reported_state = app->reported_state;
    return APPLICATION_OK;
}
