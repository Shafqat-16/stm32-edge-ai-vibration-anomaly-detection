#include "data_buffer.h"
#include "test_framework.h"

static void test_init_sets_zero_state(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    TEST_CHECK(!data_buffer_window_ready(&buf), "fresh buffer must not report a ready window");
    TEST_CHECK_INT_EQ(buf.total_samples_pushed, 0, "fresh buffer must have zero samples pushed");
}

static void test_not_ready_before_full_window(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    for (uint32_t i = 0; i < WINDOW_SIZE - 1u; i++) {
        data_buffer_push(&buf, (float)i);
    }
    TEST_CHECK(!data_buffer_window_ready(&buf), "buffer must not be ready with one sample short of a window");
}

static void test_ready_after_full_window(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        data_buffer_push(&buf, (float)i);
    }
    TEST_CHECK(data_buffer_window_ready(&buf), "buffer must be ready after exactly WINDOW_SIZE pushes");
}

static void test_get_window_returns_chronological_order(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        data_buffer_push(&buf, (float)i);
    }

    float window[WINDOW_SIZE];
    data_buffer_status_t status = data_buffer_get_window(&buf, window, WINDOW_SIZE);
    TEST_CHECK_INT_EQ(status, DATA_BUFFER_OK, "get_window must succeed once ready");
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        TEST_CHECK_FLOAT_NEAR(window[i], (float)i, 1e-6f, "window samples must be in chronological (push) order");
    }
}

static void test_ready_resets_after_get_window(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        data_buffer_push(&buf, (float)i);
    }
    float window[WINDOW_SIZE];
    data_buffer_get_window(&buf, window, WINDOW_SIZE);
    TEST_CHECK(!data_buffer_window_ready(&buf), "window-ready flag must clear immediately after consumption");
}

static void test_ready_again_after_one_stride(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        data_buffer_push(&buf, (float)i);
    }
    float window[WINDOW_SIZE];
    data_buffer_get_window(&buf, window, WINDOW_SIZE);

    for (uint32_t i = 0; i < WINDOW_STRIDE - 1u; i++) {
        data_buffer_push(&buf, 0.0f);
    }
    TEST_CHECK(!data_buffer_window_ready(&buf), "must not be ready one sample short of the next stride");

    data_buffer_push(&buf, 0.0f);
    TEST_CHECK(data_buffer_window_ready(&buf), "must be ready exactly WINDOW_STRIDE samples after the last window");
}

static void test_wraparound_across_ring_boundary(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    /* Invariant maintained throughout: exactly `total_pushes` samples
     * have been pushed so far, with values 0 .. total_pushes-1. Push
     * well past RING_BUFFER_CAPACITY to force multiple wraps, then
     * verify the most recent WINDOW_SIZE samples are still exactly right. */
    uint32_t total_pushes = RING_BUFFER_CAPACITY * 3u + 17u;
    for (uint32_t i = 0; i < total_pushes; i++) {
        data_buffer_push(&buf, (float)i);
        if (data_buffer_window_ready(&buf)) {
            float window[WINDOW_SIZE];
            data_buffer_get_window(&buf, window, WINDOW_SIZE);
        }
    }

    /* Force one final window, preserving the same invariant, and check
     * its contents match the tail of the push sequence exactly. */
    while (!data_buffer_window_ready(&buf)) {
        data_buffer_push(&buf, (float)total_pushes);
        total_pushes++;
    }
    float window[WINDOW_SIZE];
    data_buffer_get_window(&buf, window, WINDOW_SIZE);
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        float expected = (float)(total_pushes - WINDOW_SIZE + i);
        TEST_CHECK_FLOAT_NEAR(window[i], expected, 1e-3f, "wraparound window must preserve chronological values");
    }
}

static void test_defensive_null_pointer_handling(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        data_buffer_push(&buf, (float)i);
    }

    TEST_CHECK_INT_EQ(data_buffer_push(NULL, 1.0f), DATA_BUFFER_ERROR_NULL_POINTER, "push(NULL, ...) must be rejected");
    TEST_CHECK_INT_EQ(
        data_buffer_get_window(&buf, NULL, WINDOW_SIZE), DATA_BUFFER_ERROR_NULL_POINTER, "get_window(NULL out) must be rejected");
    TEST_CHECK(!data_buffer_window_ready(NULL), "window_ready(NULL) must return false, not crash");
}

static void test_defensive_wrong_size_handling(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    for (uint32_t i = 0; i < WINDOW_SIZE; i++) {
        data_buffer_push(&buf, (float)i);
    }
    float undersized[WINDOW_SIZE / 2u];
    data_buffer_status_t status = data_buffer_get_window(&buf, undersized, WINDOW_SIZE / 2u);
    TEST_CHECK_INT_EQ(status, DATA_BUFFER_ERROR_INVALID_SIZE, "get_window must reject a mismatched out_len");
}

static void test_get_window_before_ready_is_rejected(void)
{
    data_buffer_t buf;
    data_buffer_init(&buf);
    float window[WINDOW_SIZE];
    data_buffer_status_t status = data_buffer_get_window(&buf, window, WINDOW_SIZE);
    TEST_CHECK_INT_EQ(status, DATA_BUFFER_ERROR_NOT_READY, "get_window must reject reads before any window is ready");
}

int run_test_data_buffer(void)
{
    g_test_failures = 0;
    RUN_TEST(test_init_sets_zero_state);
    RUN_TEST(test_not_ready_before_full_window);
    RUN_TEST(test_ready_after_full_window);
    RUN_TEST(test_get_window_returns_chronological_order);
    RUN_TEST(test_ready_resets_after_get_window);
    RUN_TEST(test_ready_again_after_one_stride);
    RUN_TEST(test_wraparound_across_ring_boundary);
    RUN_TEST(test_defensive_null_pointer_handling);
    RUN_TEST(test_defensive_wrong_size_handling);
    RUN_TEST(test_get_window_before_ready_is_rejected);
    return g_test_failures;
}
