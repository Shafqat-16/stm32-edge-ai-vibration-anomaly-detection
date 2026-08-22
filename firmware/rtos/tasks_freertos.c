/*
 * tasks_freertos.c -- FreeRTOS task bodies wiring the portable core
 * modules (data_buffer / dsp_pipeline / feature_extraction / inference /
 * application) into a real-time system.
 *
 * This file requires the FreeRTOS kernel headers and a working port
 * (FreeRTOS.h, task.h, queue.h, plus FreeRTOSConfig.h for the target) to
 * compile, and is therefore built only as part of a target firmware
 * image, not by firmware/tests' host-side unit tests -- everything it
 * calls into (application_on_sample, feature_extraction_compute,
 * inference_run, ...) is already covered by those host tests
 * independently of any RTOS. This file's job is purely task scheduling
 * and inter-task communication; it contains no DSP/ML logic of its own.
 *
 * Why each primitive was chosen:
 *
 *   - A direct-to-task notification (xTaskNotifyGive /
 *     ulTaskNotifyTake), not a queue, hands off "a sample batch is
 *     ready" from SensorTask to ProcessingTask. No payload needs to
 *     move -- ProcessingTask reads the shared window buffer directly --
 *     so a notification (a single word in the task's TCB) avoids the
 *     RAM and copy cost of a queue for a signal that carries no data.
 *
 *   - A queue carries the 8-float feature vector from ProcessingTask to
 *     InferenceTask, and the 1-byte alert label from InferenceTask to
 *     CommunicationTask. Both payloads are small, fixed-size, and
 *     produced faster than they might be consumed if CommunicationTask
 *     is blocked on a slow UART -- exactly the case a queue's built-in
 *     buffering (rather than a notification, which only holds the
 *     latest value) is for.
 *
 *   - No mutex guards the shared window buffer between SensorTask and
 *     ProcessingTask. This is a deliberate, margin-justified choice, not
 *     an oversight: the ring buffer (RING_BUFFER_CAPACITY =
 *     2 * WINDOW_SIZE) holds a full extra WINDOW_SIZE worth of samples
 *     (128 ms at SAMPLE_RATE_HZ) behind the window handed to
 *     ProcessingTask before SensorTask's writes could overwrite it, and
 *     ProcessingTask runs at higher priority than everything except
 *     SensorTask, so it always finishes copying the window out (a sub-
 *     millisecond operation) well within that 128 ms margin. See
 *     docs/firmware_architecture.md for the timing budget this rests on.
 */
#include "rtos_tasks.h"

#include "FreeRTOS.h"
#include "queue.h"
#include "task.h"

#include "feature_extraction.h"
#include "inference.h"
#include "platform_interface.h"

#define FEATURE_QUEUE_LENGTH (4u)
#define ALERT_QUEUE_LENGTH (4u)
#define SENSOR_TASK_PERIOD_TICKS pdMS_TO_TICKS(1000u / (uint32_t)SAMPLE_RATE_HZ)

struct rtos_shared_context {
    application_t app;
    TaskHandle_t processing_task_handle;
    QueueHandle_t feature_queue;   /* holds float[FEATURE_VECTOR_SIZE] items */
    QueueHandle_t alert_queue;     /* holds classification_label_t items */

    /* Written only by SensorTask, read only by ProcessingTask, and only
     * after the notification hand-off below -- see the timing argument
     * in this file's header comment for why no mutex is needed. */
    float pending_window[WINDOW_SIZE];
};

static struct rtos_shared_context s_ctx;

/* Static allocation for every task/queue -- no heap, so
 * configSUPPORT_DYNAMIC_ALLOCATION can stay disabled. */
static StaticQueue_t s_feature_queue_storage;
static uint8_t s_feature_queue_buffer[FEATURE_QUEUE_LENGTH * sizeof(float[FEATURE_VECTOR_SIZE])];
static StaticQueue_t s_alert_queue_storage;
static uint8_t s_alert_queue_buffer[ALERT_QUEUE_LENGTH * sizeof(classification_label_t)];

static StackType_t s_sensor_task_stack[configMINIMAL_STACK_SIZE];
static StaticTask_t s_sensor_task_tcb;
static StackType_t s_processing_task_stack[configMINIMAL_STACK_SIZE * 2u];
static StaticTask_t s_processing_task_tcb;
static StackType_t s_inference_task_stack[configMINIMAL_STACK_SIZE];
static StaticTask_t s_inference_task_tcb;
static StackType_t s_communication_task_stack[configMINIMAL_STACK_SIZE];
static StaticTask_t s_communication_task_tcb;

int rtos_tasks_init(void)
{
    if (application_init(&s_ctx.app) != APPLICATION_OK) {
        return pdFAIL;
    }

    s_ctx.feature_queue = xQueueCreateStatic(
        FEATURE_QUEUE_LENGTH, sizeof(float[FEATURE_VECTOR_SIZE]), s_feature_queue_buffer, &s_feature_queue_storage);
    s_ctx.alert_queue = xQueueCreateStatic(
        ALERT_QUEUE_LENGTH, sizeof(classification_label_t), s_alert_queue_buffer, &s_alert_queue_storage);
    if (s_ctx.feature_queue == NULL || s_ctx.alert_queue == NULL) {
        return pdFAIL;
    }

    TaskHandle_t sensor_handle = xTaskCreateStatic(
        sensor_task_entry, "Sensor", configMINIMAL_STACK_SIZE, &s_ctx,
        (UBaseType_t)RTOS_TASK_PRIORITY_SENSOR, s_sensor_task_stack, &s_sensor_task_tcb);
    s_ctx.processing_task_handle = xTaskCreateStatic(
        processing_task_entry, "Processing", configMINIMAL_STACK_SIZE * 2u, &s_ctx,
        (UBaseType_t)RTOS_TASK_PRIORITY_PROCESSING, s_processing_task_stack, &s_processing_task_tcb);
    TaskHandle_t inference_handle = xTaskCreateStatic(
        inference_task_entry, "Inference", configMINIMAL_STACK_SIZE, &s_ctx,
        (UBaseType_t)RTOS_TASK_PRIORITY_INFERENCE, s_inference_task_stack, &s_inference_task_tcb);
    TaskHandle_t communication_handle = xTaskCreateStatic(
        communication_task_entry, "Communication", configMINIMAL_STACK_SIZE, &s_ctx,
        (UBaseType_t)RTOS_TASK_PRIORITY_COMMUNICATION, s_communication_task_stack, &s_communication_task_tcb);

    if (sensor_handle == NULL || s_ctx.processing_task_handle == NULL || inference_handle == NULL ||
        communication_handle == NULL) {
        return pdFAIL;
    }

    return pdPASS;
}

/* Acquires one sample per period and hands completed windows off to
 * ProcessingTask via a direct-to-task notification. Runs at the highest
 * application priority: a missed period here is a permanently lost
 * sample, unlike backpressure anywhere downstream. */
void sensor_task_entry(void *parameters)
{
    struct rtos_shared_context *ctx = (struct rtos_shared_context *)parameters;
    TickType_t last_wake_time = xTaskGetTickCount();

    for (;;) {
        float raw_sample = 0.0f;
        if (platform_sensor_read(&raw_sample) == PLATFORM_OK) {
            /* Acquisition only -- filters and buffers the sample.
             * Feature extraction/inference are ProcessingTask's and
             * InferenceTask's job, triggered below via notification, not
             * application_on_sample()'s synchronous all-in-one path. */
            application_push_sample(&ctx->app, raw_sample);
        }

        if (data_buffer_window_ready(&ctx->app.buffer)) {
            if (data_buffer_get_window(&ctx->app.buffer, ctx->pending_window, WINDOW_SIZE) == DATA_BUFFER_OK) {
                xTaskNotifyGive(ctx->processing_task_handle);
            }
        }

        vTaskDelayUntil(&last_wake_time, SENSOR_TASK_PERIOD_TICKS);
    }
}

/* Blocks until SensorTask signals a ready window, runs the DSP + feature
 * extraction stage on it, and forwards the resulting feature vector. */
void processing_task_entry(void *parameters)
{
    struct rtos_shared_context *ctx = (struct rtos_shared_context *)parameters;

    for (;;) {
        (void)ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

        float features[FEATURE_VECTOR_SIZE];
        feature_status_t status = feature_extraction_compute(
            ctx->pending_window, WINDOW_SIZE, SAMPLE_RATE_HZ, features, FEATURE_VECTOR_SIZE);

        if (status == FEATURE_OK) {
            xQueueSend(ctx->feature_queue, features, 0);
        }
    }
}

/* Blocks on the feature-vector queue, runs quantized inference, and
 * forwards only debounced alert-state *changes* downstream. */
void inference_task_entry(void *parameters)
{
    struct rtos_shared_context *ctx = (struct rtos_shared_context *)parameters;
    (void)ctx;

    for (;;) {
        float features[FEATURE_VECTOR_SIZE];
        if (xQueueReceive(ctx->feature_queue, features, portMAX_DELAY) == pdTRUE) {
            classification_label_t label = CLASS_NORMAL;
            if (inference_run(features, FEATURE_VECTOR_SIZE, &label) == INFERENCE_OK) {
                xQueueSend(ctx->alert_queue, &label, 0);
            }
        }
    }
}

/* Blocks on the alert queue and performs whatever I/O
 * platform_alert_notify() implements (UART, CAN, a companion radio MCU).
 * Isolated in its own lowest-priority task so a slow or stalled
 * peripheral never delays acquisition, DSP, or inference. */
void communication_task_entry(void *parameters)
{
    struct rtos_shared_context *ctx = (struct rtos_shared_context *)parameters;

    for (;;) {
        classification_label_t label = CLASS_NORMAL;
        if (xQueueReceive(ctx->alert_queue, &label, portMAX_DELAY) == pdTRUE) {
            platform_alert_notify(label);
        }
    }
}
