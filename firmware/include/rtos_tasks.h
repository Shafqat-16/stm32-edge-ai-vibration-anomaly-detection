/*
 * rtos_tasks.h -- FreeRTOS task wiring for the vibration anomaly detector.
 *
 * See docs/firmware_architecture.md for the full task/data-flow diagram
 * and the reasoning behind each synchronization primitive used in
 * rtos/tasks_freertos.c. Summary:
 *
 *   SensorTask       --(task notification: "sample batch ready")-->  ProcessingTask
 *   ProcessingTask   --(queue: feature vector, 8 floats)-->           InferenceTask
 *   InferenceTask    --(queue: alert label, 1 enum)-->                CommunicationTask
 *
 * This header only declares the entry points FreeRTOS's xTaskCreate()
 * needs and the handles the tasks share; it has no dependency on the
 * portable core modules' internals beyond application_t.
 */
#ifndef RTOS_TASKS_H
#define RTOS_TASKS_H

#include "application.h"
#include "config.h"

/* Task priorities, expressed relative to each other rather than as
 * absolute FreeRTOS priority numbers -- map onto whatever priority range
 * the target's FreeRTOSConfig.h defines. SensorTask is highest because a
 * missed sample cannot be recovered; CommunicationTask is lowest because
 * it is the only task that can legitimately block for an unbounded time
 * (a busy UART/CAN peripheral) without harming acquisition. */
typedef enum {
    RTOS_TASK_PRIORITY_COMMUNICATION = 1,
    RTOS_TASK_PRIORITY_INFERENCE = 2,
    RTOS_TASK_PRIORITY_PROCESSING = 3,
    RTOS_TASK_PRIORITY_SENSOR = 4,
} rtos_task_priority_t;

/* Shared application state and RTOS handles, allocated statically (no
 * heap) by rtos_tasks_init() and used by all four task entry points. */
typedef struct rtos_shared_context rtos_shared_context_t;

/* Creates the queues/notification state and the four tasks. Must be
 * called once, before vTaskStartScheduler(). Returns pdPASS/pdFAIL
 * (FreeRTOS convention) via the underlying BaseType_t; declared here as
 * int to avoid pulling FreeRTOS headers into this header itself. */
int rtos_tasks_init(void);

void sensor_task_entry(void *parameters);
void processing_task_entry(void *parameters);
void inference_task_entry(void *parameters);
void communication_task_entry(void *parameters);

#endif /* RTOS_TASKS_H */
