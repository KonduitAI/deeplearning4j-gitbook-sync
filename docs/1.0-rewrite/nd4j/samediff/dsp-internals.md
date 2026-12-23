---
title: DSP Engine Internals
description: Conceptual architecture and Java-to-C++ code walkthrough of the Dynamic Shape Plan (DSP) execution engine — tiered JIT lifecycle, PlanDefinition vs ExecutionState, slots, segments, GraphNodePhase, buffer coloring, and hardware replay.
---

# DSP Engine Internals (Conceptual & Code Overview)

The **Dynamic Shape Plan (DSP)** execution engine is Deeplearning4j's compiled graph runtime for SameDiff inference and autoregressive decode (ADR 0061). This page explains **how the underlying engine works** conceptually and walks through the exact Java and C++ code structures that implement it.

For the lowering IR and code generation layer inside DSP, see:
- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md)
- [DSP Lowering & Delegation Backends](./dsp-backends.md)
- [DSP Framework Overview](./dsp-framework.md) and [DSP Execution Engine API Reference](./dsp.md)

---

## 1. Conceptual Model: DSP as a Tiered JIT

Think of DSP as a **tiered Just-In-Time (JIT) compiler and graph runtime** for dynamic-shape neural network graphs:

```text
Tier 0: Interpreter / Semantic Oracle (SLOT_BY_SLOT)
   │  Executes each NativeSlot directly through native ND4J kernels.
   │  Computes exact shapes, populates shape caches, serves as numerical golden reference.
   ▼
Tier 1: Profiling & Shape Stabilization (BUILDING / WARMUP)
   │  Records external input shape infos, element offsets, and shape-control values.
   │  Stabilizes slot shapes and builds lifetime/aliasing intervals for buffer coloring.
   ▼
Tier 2: Optimizing Compilation & Lowering (BUILDING / COMPILING)
   │  Freezes shapes, resegments the graph around backend capabilities, runs buffer coloring,
   │  and lowers each GraphSegment through GraphBackendResolver into compiled kernels or
   │  delegated vendor subgraphs (Triton, NVRTC, PTX, Vulkan SPIR-V, OpenVINO, MLX, etc.).
   ▼
Tier 3: Hardware Capture & Steady-State Replay (BUILDING / CAPTURING → SEALED)
      Records the entire segment (compiled kernels + native gap ops) into a hardware replay
      handle (CUDA Graph, Vulkan command buffer, Level Zero mutable command list, PJRT, Hexagon).
      Steady-state calls bind external pointers and replay with near-zero host/JNI overhead.
```

### Core Architectural Invariants

1. **One engine, deterministic fallback:** DSP replaces the legacy static `ExecutionPlan` and old graph executors. When a graph or op cannot be lowered by a compiled lane, DSP routes it deterministically to the next eligible backend or native slot execution — never via silent recovery after a runtime crash.
2. **Plans are keyed by shape:** A per-thread, shape-keyed `NativePlanCache` holds compiled plans in memory; `DspPlanDiskCache` persists serialized plan metadata on disk so new JVMs skip Java-side compilation.
3. **Immutable structure vs. mutable execution state:** `PlanDefinition` holds everything invariant across calls (slot wiring, arguments, release schedule, liveness, control-flow regions) and is reference-counted so multiple threads can share it safely. Each thread's `NativeDynamicShapePlan` owns its own `ExecutionState`, output buffers, and captured handles.
4. **Pointer stability under replay:** Hardware replay (CUDA Graphs, Vulkan command buffers, etc.) bakes capture-time device addresses into the recorded command stream. Therefore DSP enforces strict pointer stability, single-stream execution per plan call, and fail-closed drift detection: if an external shape or pointer contract changes, the sealed node is invalidated and rebuilt rather than replaying stale addresses.
5. **No workarounds on lifecycle state:** DSP stays enabled across prefill and decode (the shape-keyed cache isolates different sequence lengths), `GraphExecutionMode` is never forced to `SLOT_BY_SLOT` mid-inference, and the plan cache is cleared only at true generation boundaries.

---

## 2. Unified Lifecycle State Machine (`GraphNodePhase`)

Earlier iterations of DSP tracked plan, segment, slot, and replay states with separate, overlapping enums. The engine unifies all four levels around a single 3-state machine defined in `libnd4j/include/graph/DspGraphTypes.h`:

```text
                  warmup + compile + capture succeed
  ┌────────────┐ ───────────────────────────────────► ┌────────┐
  │  BUILDING  │                                      │ SEALED │  (immutable steady-state
  └─────┬──────┘                                      └────────┘   replay only)
        │  sub-phases inside BUILDING:
        │    WARMUP → COMPILING → CAPTURING
        │
        │  terminal failure (permanent)
        ▼
  ┌────────────┐
  │   FAILED   │  (slot-by-slot native fallback for this node)
  └────────────┘
```

| Level | Native Type (`DspGraphTypes.h` / `GraphReplayHandle.h`) | `BUILDING` Meaning | `SEALED` Meaning | `FAILED` Meaning |
|---|---|---|---|---|
| **Plan** | `PlanLifecycle` | Any child segment still building | All segments sealed and steady-state | Plan-level terminal failure |
| **Segment** | `SegmentPhase` (`phase` + `BuildSubPhase`) | `WARMUP` → `COMPILING` → `CAPTURING` | Lowered and/or hardware-captured; replay-ready | Segment falls back to native slot-by-slot |
| **Slot** | `SlotPhase` | Shape inference active | Output shape and buffer assignment frozen | Slot cannot freeze/capture |
| **Replay Handle** | `ReplayState` (`EMPTY`, `CAPTURING`, `CAPTURED`, `READY`, `ERRORED`) | Recording and instantiating hardware graph | `READY` for single-call replay | `ERRORED`; handle discarded |

- **Shape drift on a `SEALED` node:** Destroy the sealed state and transition cleanly back to a fresh `BUILDING` cycle (or switch to another shape-keyed plan in `NativePlanCache`).
- **Properties vs. states:** `FROZEN_CONSTANT`, `VIEW_PRODUCER`, and `oomRetryPending` are orthogonal property flags, never extra lifecycle states. Every phase transition emits a structured `DSP_DIAG` trace event into `DspExecutionTrace`.

---

## 3. End-to-End Code Architecture (Java → JNI → C++)

```text
Java (nd4j-api)
  org.nd4j.autodiff.samediff.internal.InferenceSession
    │  checks org.nd4j.inference.dynamicShapePlan (default: true)
    ▼
  org.nd4j.autodiff.samediff.execution.DynamicShapePlanCompiler
    │  compiles SameDiff graph → flat slot wiring, constants, placeholders,
    │  control-flow regions, liveness, and release schedule
    ▼
  org.nd4j.autodiff.samediff.execution.DynamicShapePlan  ◄──► DspPlanDiskCache
    │  holds immutable compiled plan bytes & Java metadata
    ▼
  org.nd4j.autodiff.samediff.execution.DynamicShapePlanExecutor
    │  binds external INDArray handles once per execute() over JNI
    ▼
═══════════════════════════════ JNI Boundary ═══════════════════════════════
Native C++ (libnd4j/include/graph/)
  NativePlanCache.h
    │  per-thread, shape-keyed lookup of NativeDynamicShapePlan instances
    ▼
  NativeDynamicShapePlan.h  (impl: NativeDynamicShapePlan*.cpp / *.cu)
    ├── PlanDefinition.h        (ref-counted immutable wiring, NativeSlot[], liveness)
    ├── ExecutionState.h        (per-execute context, live output slots, stream state)
    ├── DspBufferColorMap.h     (Tier 1: intra-plan lifetime buffer coloring)
    ├── DspBufferPool.h         (Tier 2: cross-plan buffer pooling + Tier 3 passivation)
    ├── GraphSegment[]          (contiguous slot ranges partitioned for lowering/capture)
    │     │
    │     ├──► GraphBackendResolver.h → GraphBackend.h
    │     │      selects & runs compiled/delegation backends per segment
    │     │      (see KernelSpec IR & Meta Emitter guide)
    │     │
    │     ├──► GraphReplayHandle.h
    │     │      CUDA / Vulkan / Level Zero / TPU / Hexagon hardware replay
    │     │
    │     └──► NativeSlotExecutor
    │            runs uncaptured gap ops or native fallback slots
    └── DspDiagnostics.h / DspExecutionTrace.h
           structured diagnostics & lock-free event ring buffer
```

### 3.1 Java Compilation & Execution Layer (`nd4j-api`)

| Component | Package / File | Responsibility |
|---|---|---|
| `InferenceSession` | `org.nd4j.autodiff.samediff.internal` | Entry point for `SameDiff.output(...)`. Routes eligible graphs to `DynamicShapePlanExecutor` automatically when DSP is enabled. |
| `DynamicShapePlanCompiler` | `org.nd4j.autodiff.samediff.execution` | Topologically orders ops, assigns flat slot indices (`0..N-1`), resolves external inputs (constants, variables, placeholders), encodes `ArgMapping` indices, computes liveness and release points, and serializes the plan descriptor for native ingestion. |
| `DynamicShapePlan` | `org.nd4j.autodiff.samediff.execution` | Immutable Java representation of the compiled plan; exposes introspection (`PlanIntrospection`) and serializes to/from `DspPlanDiskCache`. |
| `DynamicShapePlanExecutor` | `org.nd4j.autodiff.samediff.execution` | Manages native plan handles, passes `GraphExecutionMode` and cache directories (`NativePlanCompileOptions`), marshals external `INDArray` buffer pointers in a single JNI call, and returns requested outputs. |
| `GraphExecutionMode` | `org.nd4j.autodiff.samediff.execution` | Java enum matching `sd::graph::GraphExecutionMode` native codes (`0..20`), controlling `AUTO` vs. pinned backend execution modes. |
| `DspPlanDiskCache` | `org.nd4j.autodiff.samediff.execution` | Tier-0 disk cache persisting compiled plan bytes keyed by graph structure + backend ABI. |

### 3.2 Native Plan Data Structures (`libnd4j/include/graph/`)

#### `PlanDefinition` (`PlanDefinition.h`)
Constructed once by `NativePlanCompiler` (or `fromSerializedPlan`) and shared via atomic ref-counting (`addRef()` / `release()`):
- **Slot table (`numSlots_`, `NativeSlot[]`):** Each slot stores its op hash, `DeclarableOp*`, scalar arguments (`tArgs`, `iArgs`, `bArgs`, `dArgs`), input `ArgMapping` entries (negative `-(idx + 1)` for external inputs, non-negative `slotIdx` for internal producer slots), output slot indices, and op traits (`OP_TRAIT_DYNAMIC_OUTPUT_SIZE`, `OP_TRAIT_HOST_READBACK`, `OP_TRAIT_OFFSET_READ`, etc.).
- **Liveness (`SlotLivenessData`):** Producer step and last-consumer step for every internal output slot, driving both early buffer release and `DspBufferColorMap` lifetime coloring.
- **Control flow (`LoopRegion[]`):** Loop headers, `Switch`/`Merge` branch wiring, and dead-value propagation metadata so conditional graphs compile without disqualifying the entire plan.
- **Requested outputs & external inputs:** Names, variable flags (`externalInputIsVariable_`), and backend priority order (`backendPriority_`).

#### `NativeDynamicShapePlan` (`NativeDynamicShapePlan.h`)
Owns the per-thread runtime state for executing a `PlanDefinition`:
- **Shape caches (`lastExternalInputRecords_`, `slots[s].shapeCache.cachedOutputShapes`):** Stores owned copies of external shape infos, element offsets, and recorded values of shape-control inputs (such as slice indices, reshape targets, and graph constants). Crucially, **backend admission reads only these owned shape records — never raw caller `NDArray*` pointers** — so segmentation and admission remain completely safe between `execute()` calls.
- **Segmentation (`GraphSegment[]`):** Cuts the flat slot array into contiguous ranges `[startSlot, endSlot]` based on:
  1. Backend capability boundaries (`GraphBackend::canResolveSegment()` / `GraphBackendPlanningPolicy`).
  2. Hardware capturability boundaries (`NativeSlot::isCapturable()`).
  3. Explicit backend overrides (`setSegmentBackendOverride()`) or backend structural hints (`separateMatrixMultiplySegments`, `preferredMaxSegmentOps`, `partitionsRangesByLiveStorage`).
- **Execution dispatch (`execute()`):**
  - On warmup calls (`BUILDING / WARMUP`), executes slots natively to populate `cachedOutputShapes` and verify shape stability.
  - On freeze (`resegmentForFreeze()` / `precompilePlan()`), computes `DspBufferColorMap` buffer assignments, re-partitions segments with full shape knowledge, and transitions each segment into `COMPILING`.
  - In `COMPILING`, `GraphBackendResolver` selects the highest-priority backend that admits the segment and invokes `GraphBackend::compileSegment()`.
  - In `CAPTURING`, if the backend/platform supports hardware graph capture (`GraphReplayHandle`), DSP captures the segment (including compiled islands and native gap ops on the same stream) and calls `finalize()`, transitioning the segment to `SEALED`.
  - In `SEALED`, every subsequent `execute()` validates boundary shape/extent keys (`BakedExtentDeclaration`), refreshes external input bindings, and replays the segment directly.

---

## 4. Key Runtime Subsystems

### 4.1 `GraphBackendRequest` and `GraphBackend` Contract (`GraphBackend.h`)

`NativeDynamicShapePlan` contains **no backend-specific switch statements**. Instead, it constructs a backend-neutral `GraphBackendRequest` and talks to every compiler/delegation backend through the `GraphBackend` virtual interface:

```cpp
// libnd4j/include/graph/GraphBackend.h (abbreviated)
class SD_LIB_EXPORT GraphBackend {
 public:
  virtual bool isAvailable() const = 0;
  virtual bool isResolvable(const GraphBackendRequest& request) const;
  virtual int  resolutionPriority(const GraphBackendRequest& request) const;
  virtual GraphBackendPlanningPolicy  planningPolicy(const GraphBackendRequest& request) const;
  virtual GraphBackendExecutionPolicy executionPolicy(const GraphBackendRequest& request) const;
  virtual BakedExtentDeclaration      bakedExtents(const GraphSegment& segment,
                                                   const std::vector<int>& crossInputBindings) const;

  virtual bool canResolveSegment(const GraphBackendRequest& request,
                                 const GraphSegment& segment, ...) const;
  virtual Status compileSegment(const GraphBackendRequest& request,
                                GraphSegment& segment, ...);
  virtual Status executeSegment(const GraphBackendRequest& request,
                                const GraphSegment& segment,
                                NativeSlotExecutor nativeExecutor,
                                DynamicOutputResizer* resizer, ...);
};
```

Each backend declares its lifecycle needs declaratively through `GraphBackendPlanningPolicy`:
- `requiresShapePrePass` / `precompileBeforeFirstExecution` — whether the plan must infer all shapes before invoking `compileSegment()`.
- `artifactKind` — `DIRECT_COMPILED`, `BACKEND_REPLAY_HANDLE`, or `PLATFORM_REPLAY_REQUIRED`.
- `materializesAllFrameworkSlots` — whether island-internal intermediates stay in registers/local memory (only boundary outputs materialized).
- `supportsDataDependentExtents` — declares ADR-0144 capability independently of CUDA-graph capturability.
- `lowersEverySlotOnDevice` — true for per-slot device recorders (such as Vulkan) where no host helper readback ever runs.
- `partitionsRangesByLiveStorage` — cuts fused ranges whenever live slot storage aliases (`rangeStorageHazard`).

### 4.2 Baked Extents & Runtime Shape Tables (`BakedExtentDeclaration`)

A recurring pitfall in compiled graph runtimes is serving a compiled kernel whose generated code specialized an extent, stride, alignment, or tile width to a different input shape. DSP prevents this centrally via `BakedExtentDeclaration` (`GraphBackend.h`, ADR-0194):

- Every compiled segment artifact declares which `(input, axis)` pairs have a baked extent (`kExtent`) or baked stride (`kStride`).
- By default, a backend reports `BakedExtentDeclaration::every()` (conservative: every extent and stride is part of the segment shape key).
- As backends lower ops to read extents and strides dynamically from the shared runtime shape table (`RuntimeShapeTable.h`), they narrow `bakedExtents()` with audited proof so **one compiled kernel serves arbitrary sizes without recompilation**.
- Host-shaped data-dependent extents are also included in the segment shape key so a compiled artifact is never silently reused for a different output extent.

### 4.3 Dynamic Output Extents, Guards, Lists & Control Flow

DSP treats dynamic graph features as first-class capabilities rather than excuses to bail out of compilation:

- **Data-dependent output extents (`DynamicOutputResizer`, ADR-0144):** Ops such as `NonZero` / `where_np` carry `OP_TRAIT_DYNAMIC_OUTPUT_SIZE`. A backend that sets `supportsDataDependentExtents = true` compiles and executes the op as a compiled island and resizes the output slot via `DynamicOutputResizer::resizeDynamicOutputSlot(slotIdx, newShapeInfo)`. The plan retains sole ownership of `planOwnedArrays_` and buffer reallocation — backends never `new`/`delete` slot `NDArray*` entries directly.
- **Runtime operand guards (`LayoutRuntimeGuard`, ADR-0145):** Value-dependent preconditions checked by native kernels (e.g. out-of-range gather indices, invalid reshape dimensions) are declared once on the layout contract and evaluated by every lowering lane before any output write, failing closed via `KernelStatusRecord`.
- **List-valued slots (ADR-0152) & `If`/`Else` control flow (ADR-0153):** TensorArray/list slots have a native list-slot representation, and dead-value propagation + `Switch`/`Merge` dispatch run generically inside `NativeDynamicShapePlan`.

### 4.4 Three-Tier Buffer Management (`DspBufferColorMap` & `DspBufferPool`)

Large transformer plans (e.g. 28–80 layers, 1,000+ slots) would waste gigabytes of VRAM/RAM if every slot owned a dedicated buffer:
1. **Tier 1 — Intra-plan Buffer Coloring (`DspBufferColorMap.h`):** Uses `SlotLivenessData` (producer step → last-consumer step) to graph-color non-overlapping internal buffers onto shared physical slots, respecting dtype/size compatibility, view producers, and `OP_TRAIT_OFFSET_READ` aliasing vetoes.
2. **Tier 2 — Cross-plan Buffer Pool (`DspBufferPool.h`):** Shares backing allocations across multiple shape-keyed plans in the same process (e.g. prefill plan vs. decode plan).
3. **Tier 3 — Passivation:** Releases backing buffers of idle plans under memory pressure without discarding their compiled metadata or disk-cached artifacts.

### 4.5 Portable Hardware Replay (`GraphReplayHandle.h`)

Hardware capture/replay is abstracted behind `GraphReplayHandle` and `ReplayCapabilityMatrix`:

- `ReplayBackend`: `FUNCTIONAL`, `CUDA`, `LEVEL_ZERO`, `VULKAN`, `TPU`, `HEXAGON` (`HIP` and `METAL` are reserved and never executable as separate replay handles — AMD runs via ZLUDA on CUDA, and Apple GPU runs via the MLX compiled lane).
- Each backend reports two separate booleans: `handleAvailable` and `recorderAvailable`. Only backends where `executable() == (handleAvailable && recorderAvailable)` can be selected by `ReplayCapabilityMatrix::preferredExecutable()`, preventing partially built scaffolds from ever being chosen at runtime.
- On CUDA, mixed segments record both compiled kernels (Triton/NVRTC/PTX) and native gap ops (cuBLAS matmul, FlashAttention, custom kernels) onto the same capture stream so the entire segment replays in a single `cudaGraphLaunch`.

---

## See Also

- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md)
- [DSP Lowering & Delegation Backends](./dsp-backends.md)
- [DSP Framework Overview](./dsp-framework.md)
- [DSP Execution Engine API Reference](./dsp.md)
