/*
 * test_framework.h -- minimal assert-based test harness.
 *
 * No external dependency (no Unity/CMock/CppUTest) so these tests build
 * with nothing but a C99 compiler and libm/libc -- the same constraint
 * the production firmware code itself is written under. Each test file
 * exposes one `int run_test_<suite>(void)` returning the number of
 * failed assertions in that suite; tests/main.c sums them and sets the
 * process exit code, which is what the CI workflow checks.
 */
#ifndef TEST_FRAMEWORK_H
#define TEST_FRAMEWORK_H

#include <math.h>
#include <stdio.h>

static int g_test_failures = 0;

#define TEST_CHECK(condition, message)                                                                     \
    do {                                                                                                    \
        if (!(condition)) {                                                                                 \
            printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, message);                                      \
            g_test_failures++;                                                                              \
        }                                                                                                   \
    } while (0)

#define TEST_CHECK_INT_EQ(actual, expected, message)                                                        \
    do {                                                                                                    \
        long long _a = (long long)(actual);                                                                 \
        long long _e = (long long)(expected);                                                               \
        if (_a != _e) {                                                                                     \
            printf("  FAIL %s:%d: %s (actual=%lld expected=%lld)\n", __FILE__, __LINE__, message, _a, _e);   \
            g_test_failures++;                                                                              \
        }                                                                                                   \
    } while (0)

#define TEST_CHECK_FLOAT_NEAR(actual, expected, tolerance, message)                                         \
    do {                                                                                                    \
        double _a = (double)(actual);                                                                       \
        double _e = (double)(expected);                                                                     \
        if (fabs(_a - _e) > (double)(tolerance)) {                                                           \
            printf("  FAIL %s:%d: %s (actual=%f expected=%f tolerance=%f)\n", __FILE__, __LINE__, message,   \
                   _a, _e, (double)(tolerance));                                                             \
            g_test_failures++;                                                                              \
        }                                                                                                   \
    } while (0)

#define RUN_TEST(fn)                                                                                        \
    do {                                                                                                    \
        printf("RUN  %s\n", #fn);                                                                           \
        fn();                                                                                                \
    } while (0)

#endif /* TEST_FRAMEWORK_H */
