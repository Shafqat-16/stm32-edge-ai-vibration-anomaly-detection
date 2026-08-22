# Firmware Architecture

## Module architecture

```mermaid
flowchart TB
    subgraph Application
        APP[application.c<br/>state machine + debounce]
    end
    subgraph Core["Portable core (C99, no MCU headers)"]
        DB[data_buffer.c<br/>circular sample buffer]
        DSP[dsp_pipeline.c<br/>high-pass filter, Hann window, FFT]
        FE[feature_extraction.c<br/>7-value feature vector]
        INF[inference.c<br/>int8 MLP forward pass]
        MODEL[model_data.h<br/>generated quantized weights]
    end
    subgraph HAL["Hardware abstraction"]
        PI[platform_interface.h<br/>declarations only]
    end
    subgraph RTOS["FreeRTOS integration (target-only)"]
        TASKS[rtos/tasks_freertos.c]
    end

    APP --> DB
    APP --> DSP
    APP --> FE
    APP --> INF
    APP --> PI
    FE --> DSP
    INF --> MODEL
    TASKS --> APP
    TASKS --> FE
    TASKS --> INF
    TASKS --> PI
```

Every arrow is a compile-time `#include`, not a runtime dependency
injected at startup -- there is no vtable/callback registration layer.
This keeps the call graph fully static and analyzable, at the cost of
needing a new build (not a new binary swap) to change, e.g., the
inference backend; for a system this size, that trade favors
analyzability.

`rtos/tasks_freertos.c` is the only file that depends on
`FreeRTOS.h`/`task.h`/`queue.h`; everything it calls into
(`application_push_sample`, `feature_extraction_compute`,
`inference_run`, ...) is unit-tested independently of any RTOS (see
`docs/testing.md`), so the RTOS layer's job is purely scheduling and
inter-task communication.

## FreeRTOS task architecture

```mermaid
flowchart LR
    SENSOR["SensorTask<br/>(highest priority)<br/>reads platform_sensor_read()<br/>every 1/SAMPLE_RATE_HZ"]
    PROC["ProcessingTask<br/>DSP + feature extraction"]
    INFER["InferenceTask<br/>int8 forward pass + debounce"]
    COMM["CommunicationTask<br/>(lowest priority)<br/>platform_alert_notify()"]

    SENSOR -->|"task notification<br/>(no payload -- window buffer is shared)"| PROC
    PROC -->|"queue: float[7] feature vector"| INFER
    INFER -->|"queue: 1-byte alert label<br/>(only on debounced state change)"| COMM
```

| Task | Priority | Blocks on | Why this priority |
|---|---|---|---|
| `SensorTask` | Highest | `vTaskDelayUntil` (periodic) | A missed sample cannot be recovered; every other task's input depends on this one running on schedule |
| `ProcessingTask` | High | `ulTaskNotifyTake` | Must drain the shared window buffer before `SensorTask` writes far enough to overwrite it (see timing margin below) |
| `InferenceTask` | Medium | `xQueueReceive` (feature queue) | Bounded, fast, fixed-size int8 arithmetic -- no reason to run above `ProcessingTask` |
| `CommunicationTask` | Lowest | `xQueueReceive` (alert queue) | The only task that can legitimately block for an unbounded time (a busy UART/CAN peripheral) without harming acquisition |

### Why each synchronization primitive was chosen

- **Direct-to-task notification** (`xTaskNotifyGive` / `ulTaskNotifyTake`),
  not a queue, for "a window is ready": no payload needs to move --
  `ProcessingTask` reads the shared window buffer directly -- so a
  notification (a single word already built into every task's TCB)
  avoids the RAM and copy cost of a queue for a signal that carries no
  data.
- **Queues** for the feature vector (`ProcessingTask` -> `InferenceTask`)
  and the alert label (`InferenceTask` -> `CommunicationTask`): both
  payloads are small and fixed-size, and a queue's built-in buffering
  matters if `CommunicationTask` is ever blocked on a slow peripheral
  while a new alert is ready -- a notification would only preserve the
  *latest* value, silently dropping one if two arrived before it was read.
- **No mutex** on the shared window buffer between `SensorTask` and
  `ProcessingTask` -- see the timing argument below; this is a
  margin-justified choice, not an oversight.
- **Static allocation only** for every task, stack, and queue
  (`xTaskCreateStatic`, `xQueueCreateStatic`) -- no heap, so
  `configSUPPORT_DYNAMIC_ALLOCATION` can stay disabled and the whole
  system's RAM footprint is knowable at link time.

### Timing margin behind the "no mutex" decision

`RING_BUFFER_CAPACITY` is `2 * WINDOW_SIZE` (512 samples). Once
`SensorTask` hands a window off to `ProcessingTask`, the ring buffer
still holds a full extra `WINDOW_SIZE` (256 samples = 128 ms at
`SAMPLE_RATE_HZ`) of headroom before `SensorTask`'s continued writes
could reach back around and overwrite the samples `ProcessingTask` is
reading. `ProcessingTask` runs at higher priority than everything except
`SensorTask` and the DSP + feature-extraction chain it runs is a fixed,
small amount of float32 arithmetic (one 256-point FFT, a handful of
O(N) passes) -- sub-millisecond on any Cortex-M4 clocked above a few
tens of MHz. Sub-millisecond work finishing within a 128 ms budget is
not a close call, which is what makes skipping the mutex a justified
simplification rather than a race condition waiting to happen.

## Application state machine

```mermaid
stateDiagram-v2
    [*] --> Acquiring
    Acquiring --> Acquiring: sample pushed, window not yet full
    Acquiring --> Processing: window full (WINDOW_SIZE samples)
    Processing --> Classifying: features extracted
    Classifying --> Debouncing: raw label produced
    Debouncing --> Acquiring: state unchanged or debounce count not reached
    Debouncing --> Alerting: ALERT_DEBOUNCE_COUNT consecutive matching labels
    Alerting --> Acquiring: platform_alert_notify() called
```

Implemented in `application.c`/`application_on_sample()`
(`application_push_sample()` for the RTOS build, which splits
acquisition from processing across tasks -- see above). The debounce
logic is intentionally identical to
`simulation.inference.AlertStateMachine` in the Python reference: three
consecutive matching classifications are required before the *reported*
state changes, so one noisy window cannot flip an alert on its own.

## Memory architecture

Every figure below is `sizeof()` on the actual struct, or a size
computed directly from the actual array declaration and `config.h`
constants -- not estimated:

| Component | Size | Source |
|---|---|---|
| `sizeof(data_buffer_t)` | **2060 B** | measured (`RING_BUFFER_CAPACITY * sizeof(float)` = 2048 B of samples + 12 B bookkeeping) |
| `sizeof(application_t)` | **2088 B** | measured (`data_buffer_t` + `dsp_highpass_state_t` (8 B) + alert/diagnostic fields) |
| FFT scratch (`dsp_pipeline.c`: `s_fft_real` + `s_fft_imag`) | 256 x 4 B x 2 = 2048 B | `WINDOW_SIZE * sizeof(float) * 2` |
| Hann coefficient table (`dsp_pipeline.c`: `s_hann_table`) | 256 x 4 B = 1024 B | `WINDOW_SIZE * sizeof(float)` |
| Feature-extraction scratch (`feature_extraction.c`: windowed + magnitude + frequencies) | 256x4 + 129x4 + 129x4 = 2056 B | `WINDOW_SIZE + 2*(WINDOW_SIZE/2+1)` floats |
| Quantized model (`model_data.h`, flash) | 292 B | see `docs/ml_pipeline.md` |

None of the above is dynamically allocated -- every buffer is a
file-scope `static` array or a field of a struct the caller owns, sized
entirely from `config.h` constants at compile time. Static RAM use
scales with `WINDOW_SIZE` and `RING_BUFFER_CAPACITY` alone; nothing
grows with runtime or acquisition duration. Total static RAM across
`application_t` plus the DSP/feature-extraction scratch buffers is
approximately 7.2 KB -- comfortably inside a Cortex-M4's typical
32-128 KB of SRAM alongside the FreeRTOS kernel, task stacks, and
whatever else an application built on this shares the device with.

**Stack usage per task** is bounded by the deepest call chain that
task drives: `ProcessingTask`'s chain (`feature_extraction_compute` ->
`dsp_apply_hann_window`/`dsp_compute_fft_magnitude`) is the largest, and
every array in that chain is `static`, not stack-allocated, so its stack
depth is just the (small) sum of each function's local scalars and
call-frame overhead -- consistent with running each task on
`configMINIMAL_STACK_SIZE` (or `2x` for `ProcessingTask`, as configured
in `rtos/tasks_freertos.c`) rather than a size tuned per-function.

## Hardware abstraction

`platform/platform_interface.h` declares four functions
(`platform_get_tick_ms`, `platform_sensor_read`, `platform_alert_notify`,
`platform_log`) and nothing else -- no macros encoding a specific MCU,
no conditional compilation on a chip family. Everything above this
boundary (`application.c`, `rtos/tasks_freertos.c`) calls only these
four functions to reach hardware. Porting to a new board means writing
one new `.c` file implementing them against that board's HAL/LL/BSP;
`firmware/tests/platform_stub.c` is the implementation this repository
ships for host-side testing, and is proof by construction that the
boundary is real (the entire application above it runs and is tested
without any hardware present).
