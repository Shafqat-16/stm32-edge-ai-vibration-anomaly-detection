#include "application.h"
#include "test_framework.h"

static void test_init_defaults(void)
{
    application_t app;
    application_status_t status = application_init(&app);
    TEST_CHECK_INT_EQ(status, APPLICATION_OK, "application_init must succeed");
    TEST_CHECK_INT_EQ(app.reported_state, CLASS_NORMAL, "initial reported state must be NORMAL");
    TEST_CHECK_INT_EQ(app.windows_processed, 0, "no windows must have been processed at init");
}

static void test_window_processed_flag_timing(void)
{
    application_t app;
    application_init(&app);

    bool window_processed = false;
    classification_label_t reported_state = CLASS_NORMAL;

    for (uint32_t i = 0; i < WINDOW_SIZE - 1u; i++) {
        application_on_sample(&app, 0.0f, &window_processed, &reported_state);
        TEST_CHECK(!window_processed, "window must not be reported ready before WINDOW_SIZE samples");
    }

    application_on_sample(&app, 0.0f, &window_processed, &reported_state);
    TEST_CHECK(window_processed, "window must be reported ready on exactly the WINDOW_SIZE-th sample");
    TEST_CHECK_INT_EQ(app.windows_processed, 1, "exactly one window must have been processed");

    for (uint32_t i = 0; i < WINDOW_STRIDE - 1u; i++) {
        application_on_sample(&app, 0.0f, &window_processed, &reported_state);
        TEST_CHECK(!window_processed, "no new window should be ready before the next full stride");
    }
    application_on_sample(&app, 0.0f, &window_processed, &reported_state);
    TEST_CHECK(window_processed, "a second window must become ready exactly one stride later");
    TEST_CHECK_INT_EQ(app.windows_processed, 2, "exactly two windows must have been processed by now");
}

static void test_quiet_signal_classifies_consistently_without_chatter(void)
{
    application_t app;
    application_init(&app);

    bool window_processed = false;
    classification_label_t reported_state = CLASS_NORMAL;
    uint32_t state_changes = 0;
    classification_label_t previous_state = CLASS_NORMAL;

    /* Ten windows' worth of silence: a well-behaved pipeline must settle
     * on one class and never chatter between classes on an unchanging input. */
    uint32_t total_samples = WINDOW_SIZE + 10u * WINDOW_STRIDE;
    for (uint32_t i = 0; i < total_samples; i++) {
        application_on_sample(&app, 0.0f, &window_processed, &reported_state);
        if (window_processed && reported_state != previous_state) {
            state_changes++;
            previous_state = reported_state;
        }
    }

    TEST_CHECK(state_changes <= 1, "a silent, unchanging input must not repeatedly flip the reported alert state");
    TEST_CHECK(app.last_raw_classification == CLASS_NORMAL || app.last_raw_classification == CLASS_WARNING ||
               app.last_raw_classification == CLASS_ANOMALY, "the raw classification must always be a defined class");
}

static void test_rejects_null_pointers(void)
{
    application_t app;
    application_init(&app);
    bool window_processed;
    classification_label_t reported_state;

    TEST_CHECK_INT_EQ(application_init(NULL), APPLICATION_ERROR_NULL_POINTER, "init must reject a NULL app pointer");
    TEST_CHECK_INT_EQ(application_on_sample(NULL, 0.0f, &window_processed, &reported_state),
                      APPLICATION_ERROR_NULL_POINTER, "on_sample must reject a NULL app pointer");
    TEST_CHECK_INT_EQ(application_on_sample(&app, 0.0f, NULL, &reported_state), APPLICATION_ERROR_NULL_POINTER,
                      "on_sample must reject a NULL window_processed output pointer");
    TEST_CHECK_INT_EQ(application_on_sample(&app, 0.0f, &window_processed, NULL), APPLICATION_ERROR_NULL_POINTER,
                      "on_sample must reject a NULL reported_state output pointer");
}

int run_test_application(void)
{
    g_test_failures = 0;
    RUN_TEST(test_init_defaults);
    RUN_TEST(test_window_processed_flag_timing);
    RUN_TEST(test_quiet_signal_classifies_consistently_without_chatter);
    RUN_TEST(test_rejects_null_pointers);
    return g_test_failures;
}
