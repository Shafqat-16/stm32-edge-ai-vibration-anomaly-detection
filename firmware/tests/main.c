/*
 * main.c -- host-side test runner. Builds and runs entirely with a
 * standard C compiler and libc/libm; see firmware/tests/Makefile.
 */
#include <stdio.h>

#include "test_suites.h"

int main(void)
{
    int total_failures = 0;

    printf("== data_buffer ==\n");
    total_failures += run_test_data_buffer();
    printf("== dsp_pipeline ==\n");
    total_failures += run_test_dsp_pipeline();
    printf("== feature_extraction ==\n");
    total_failures += run_test_feature_extraction();
    printf("== inference ==\n");
    total_failures += run_test_inference();
    printf("== application ==\n");
    total_failures += run_test_application();

    if (total_failures == 0) {
        printf("\nALL TESTS PASSED\n");
    } else {
        printf("\n%d ASSERTION(S) FAILED\n", total_failures);
    }

    return (total_failures == 0) ? 0 : 1;
}
