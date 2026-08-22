/*
 * platform_interface.h -- hardware abstraction boundary.
 *
 * Every function below is declared, never defined, in this repository.
 * Application logic (application.c) and the FreeRTOS task wiring
 * (rtos/tasks_freertos.c) call only these functions to reach hardware,
 * so porting to a different MCU/board means writing one new .c file
 * that implements this interface -- nothing above this layer changes.
 *
 * A real STM32 port implements this against the HAL/LL drivers (e.g.
 * platform_sensor_read() reads the latest converted sample from an
 * ADC-in-DMA circular buffer or an SPI/I2C accelerometer's FIFO;
 * platform_get_tick_ms() wraps HAL_GetTick() or FreeRTOS's
 * xTaskGetTickCount()). A host-side unit test implements it against a
 * plain array and a software clock (see firmware/tests/), which is how
 * this repository validates the layers above it without target
 * hardware.
 */
#ifndef PLATFORM_INTERFACE_H
#define PLATFORM_INTERFACE_H

#include <stdbool.h>
#include <stdint.h>

#include "config.h"

typedef enum {
    PLATFORM_OK = 0,
    PLATFORM_ERROR_NOT_READY,
    PLATFORM_ERROR_IO,
} platform_status_t;

/* Monotonic milliseconds since boot. Used for RTOS-independent timing
 * (e.g. logging, watchdog bookkeeping). */
uint32_t platform_get_tick_ms(void);

/* Reads the single most recent vibration sample (already unit-converted
 * to the accelerometer's physical scale) into *out_sample.
 * Returns PLATFORM_ERROR_NOT_READY if no new sample is available yet
 * (the caller should not treat this as fatal -- it happens routinely
 * when polling faster than SAMPLE_RATE_HZ). */
platform_status_t platform_sensor_read(float *out_sample);

/* Reports a (possibly unchanged) classification result to the outside
 * world -- an LED, a UART/CAN message, an MQTT publish via a companion
 * MCU. Called only on a debounced state *change*, not on every window,
 * by application.c. */
platform_status_t platform_alert_notify(classification_label_t label);

/* Best-effort diagnostic log; implementations may route this to a UART,
 * a semihosting channel, or /dev/null in a minimal-size release build.
 * Never assumed to succeed and never on any timing-critical path. */
void platform_log(const char *message);

#endif /* PLATFORM_INTERFACE_H */
