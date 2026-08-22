/*
 * platform_stub.c -- host-side implementation of platform_interface.h.
 *
 * Lets application.c and the DSP/ML modules above it link and run on a
 * development machine for unit testing, with no ADC, UART, or RTOS
 * available. This file (or one like it) is exactly what a real board
 * port replaces -- see firmware/platform/platform_interface.h.
 */
#include "platform_interface.h"

#include <stdio.h>

static uint32_t s_fake_tick_ms = 0u;
uint32_t g_platform_stub_alert_count = 0u;
classification_label_t g_platform_stub_last_alert = CLASS_NORMAL;

uint32_t platform_get_tick_ms(void)
{
    return s_fake_tick_ms++;
}

platform_status_t platform_sensor_read(float *out_sample)
{
    if (out_sample == NULL) {
        return PLATFORM_ERROR_IO;
    }
    *out_sample = 0.0f;
    return PLATFORM_OK;
}

platform_status_t platform_alert_notify(classification_label_t label)
{
    g_platform_stub_alert_count++;
    g_platform_stub_last_alert = label;
    return PLATFORM_OK;
}

void platform_log(const char *message)
{
    (void)message; /* silenced during test runs; a real port could route this to a UART */
}
