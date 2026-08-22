# Builds and runs the host-side C unit tests for the portable firmware
# core (data_buffer, dsp_pipeline, feature_extraction, inference,
# application). Requires nothing beyond a C99 compiler and libm --
# no FreeRTOS, no CMSIS-DSP, no cross-compiler. That is the whole point:
# the modules under test are hardware-independent by construction, and
# rtos/tasks_freertos.c (which does need FreeRTOS headers) is
# intentionally excluded from this build.

CC ?= gcc
CFLAGS = -std=c99 -Wall -Wextra -Werror -O2 \
         -I../include -I../platform -I.
LDLIBS = -lm

SOURCES = main.c \
          test_data_buffer.c \
          test_dsp_pipeline.c \
          test_feature_extraction.c \
          test_inference.c \
          test_application.c \
          platform_stub.c \
          ../src/data_buffer.c \
          ../src/dsp_pipeline.c \
          ../src/feature_extraction.c \
          ../src/inference.c \
          ../src/application.c

BUILD_DIR = build
BINARY = $(BUILD_DIR)/run_tests

.PHONY: all test clean

all: test

$(BINARY): $(SOURCES)
	mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) $(SOURCES) -o $(BINARY) $(LDLIBS)

test: $(BINARY)
	./$(BINARY)

clean:
	rm -rf $(BUILD_DIR)
