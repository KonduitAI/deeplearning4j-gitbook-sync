---
title: DSP Framework Overview
description: End-to-end overview of the Dynamic Shape Plan (DSP) framework — Java plan compilation, KernelSpec IR & dual-path lowering (compiled vs. delegation backends), cross-vendor Vulkan & multi-architecture execution, state management, disk/artifact caching, LLM decode, and DSP_DIAG.
---

# DSP Framework — End-to-End Overview

The **Dynamic Shape Plan (DSP)** framework is the unified graph compilation, lowering, caching, and replay substrate for Deeplearning4j 1.0.0-rewrite. It turns a [SameDiff](./overview) graph (or an imported ONNX / TensorFlow / GGUF / SafeTensors / TorchScript model) into a compiled, shape-keyed native plan that runs across every supported hardware target — CPU, NVIDIA CUDA, cross-vendor Vulkan GPUs, Apple Metal/MLX, Intel Level Zero, AMD ROCm via ZLUDA, Google Cloud TPU, and Qualcomm Hexagon — as well as standalone `.sdz` / AOT SDX runtimes.

DSP spans five coordinated layers:

1. **Java Plan Compiler & Graph Capabilities** (`org.nd4j.autodiff.samediff.execution`) — lowers a SameDiff DAG into a flat, integer-indexed `DynamicShapePlan` with liveness, control flow, list slots, and `DSP1` v7 binary serialization.
2. **Multi-Tier Plan & Artifact Caching** (`SameDiff`, `NativePlanCache`, `DspPlanDiskCache`, `DiskCaches`) — caches compiled plans by shape signature in memory and on disk, alongside per-backend compiled kernel caches (Triton PTX, Triton CPU, OpenVINO, Vulkan SPIR-V & pipeline binaries) and AOT read-only artifact bundles.
3. **KernelSpec IR & Dual-Path Lowering** (`libnd4j/include/graph/kernelspec`, `dispatch`) — one central op catalog and meta-emitter that lowers primitives to compiled backends (Triton, NVRTC, PTX, Vulkan SPIR-V/MLIR, Metal, Level Zero, OpenVINO, MLX, StableHLO/TPU, Hexagon) and translates vendor op lists to delegation libraries (cuBLAS/cuDNN, MIOpen, oneDNN, ACL, NNAPI, Accelerate).
4. **Native Execution Engine & Memory Management** (`NativeDynamicShapePlan`, `DspBufferColorMap`) — explicit phase state machines, pointer-stable hardware graph replay, buffer coloring/pooling/passivation, and multi-device placement.
5. **Diagnostics & Validation** (`DSP_DIAG`, `DspHandle`, op timing, regression suites) — structured observability, differential reference verification against `SLOT_BY_SLOT`, and steady-state benchmarking.

This page is the architectural map of the complete DSP stack and how all layers align across hardware targets. The companion page [DSP Execution Engine](./dsp) is the deep reference for individual engine components (the 26-pass graph optimizer, buffer coloring tiers, op timing export, and the standalone SDX runtime C API & language bindings). For published platform lanes and Maven backend setup, see [Hardware Backends](../backends/hardware-backends).

---

## Why DSP Exists

Classic SameDiff execution (`InferenceSession`) is an interpreter: every call re-walks the graph, resolves variables through string-keyed maps, allocates outputs, and dispatches ops one at a time over JNI. For workloads such as autoregressive LLM/VLM decode, TTS synthesis, or diffusion denoising — which run the same topology thousands of times — interpreter and per-op launch overhead dominate actual compute.

DSP replaces per-call interpretation with a **compile-once, lower-once, replay-many** architecture:

- **Flat integer-indexed plans:** Graph wiring, op descriptors, and liveness schedules are compiled once with zero string lookups on the hot path.
- **Shape-keyed plan caching:** Dynamic shapes are handled by caching one native plan per shape signature (for example, prefill at `seq=512` and decode at `seq=1` live side by side as two independently frozen plans, never mutating each other).
- **One semantic catalog (`KernelSpec`), many backends:** Instead of each backend maintaining its own diverging op table and per-op emitter, ops are described once in `KernelSpec` and lowered cleanly onto compiled lanes or delegated directly to vendor libraries, with native execution as the numeric oracle.
- **Hardware replay + memory reuse:** Frozen plans color and share intermediate buffers across non-overlapping lifetimes and replay whole segments via native hardware mechanisms (CUDA graphs, Vulkan command buffers, Metal indirect command buffers, Level Zero mutable command lists, PJRT executables, Hexagon command lists) with near-zero host launch overhead.

---

## The Big Picture

```
Frontends:  SameDiff (sd.output / sd.outputDirect)  |  LLM/VLM/Audio/Diffusion  |  SDX (.sdz / sdx-aot)
                                          │
                                          ▼
  [Layer 1: Java Plan Compiler]   DynamicShapePlanCompiler.compile()  (once per output set)
     • Flat slots, input classification (CONSTANT / VARIABLE / PLACEHOLDER), liveness
     • Graph capabilities: loops, Switch/Merge if/else, list-valued TensorArray slots,
       data-dependent output extents, LayoutRuntimeGuard
     • Serializes to DSP1 v7 binary  ⇄  Tier-0 plan disk cache (~/.kompile/cache/dsp)
                                          │
                                          ▼
  [Layer 2: Plan & Artifact Cache] NativeOps.dispatchNativePlan()  (every call)
     • NativePlanCache keyed by (output set, input shapes, execution mode, thread, plan hash)
     • DiskCaches manages Tier-0 plans + Tier-1/2 backend caches (Triton, OpenVINO, Vulkan SPIR-V/pipelines)
     • Optional AOT bundle policy via sd.dsp().setArtifactPolicy(false, artifactDir, null)
                                          │
                                          ▼
  [Layer 3: KernelSpec IR & Lowering / Delegation]   (per segment, admission == build)
     ┌────────────────────────────────────┴────────────────────────────────────┐
     ▼                                                                         ▼
  Compiled Lowering Lanes (KernelSpec primitives → target code)     Delegation Backends (vendor op list)
   • CUDA / ZLUDA: TRITON → NVRTC_JIT → PTX_JIT                      • NVIDIA: cuBLAS / cuDNN
   • Vulkan (cross-vendor meta-backend): SPIR-V / MLIR               • AMD (ZLUDA): MIOpen / rocBLAS
       (NVIDIA, AMD, Intel, Broadcom V3D Pi, Adreno/Mali, MoltenVK)  • CPU x86/ARM: oneDNN, ACL, Accelerate
   • Apple: METAL (ICB), MLX  |  Intel: LEVEL_ZERO                   • Android: NNAPI
   • CPU: TRITON CPU, OPENVINO, MLIR CPU
   • TPU: PJRT / StableHLO    |  NPU: HEXAGON (HVX/QNN)
     └────────────────────────────────────┬────────────────────────────────────┘
                                          ▼
  [Layer 4: Native Execution & Replay]   NativeDynamicShapePlan.execute()
     • Phase machine: SLOT_BY_SLOT ──► SHAPES_FROZEN ──► REPLAYING (pointer-stable)
     • Memory tiers (ADR 0094): buffer coloring (in-plan) → buffer pool (cross-plan) → passivation
     • Hardware replay: CUDA Graphs (monolithic & islands+gaps), Vulkan CBs, Metal ICBs,
       Level Zero mutable lists, PJRT executables, Hexagon command lists, PORTABLE_REPLAY
                                          │
                                          ▼
                        Outputs (optionally zero-copy via sd.outputDirect())
```

### How DSP Aligns with Hardware Backends

Running a model aligns three layers — the physical silicon & driver, the ND4J Maven backend/classifier on your classpath, and the DSP execution/lowering tier selected inside `NativeDynamicShapePlan`:

| Silicon / Platform | ND4J Backend Artifact & Classifier | Active DSP `GraphExecutionMode` & Lowering / Delegation | Persistent Artifact Cache Tier |
|---|---|---|---|
| **NVIDIA GPU** (`linux-x86_64`, `windows-x86_64`, `linux-arm64` CUDA 13.1) | `nd4j-cuda-12.9-platform` (also `12.6`, `13.1`); base or `-compile` | `TRITON → NVRTC_JIT → PTX_JIT → CUDA_GRAPHS → SLOT_BY_SLOT`; cuBLAS/cuDNN gap ops | Tier-0 `dsp_plan` + `triton_kernel` (PTX) |
| **Cross-vendor Vulkan GPU** (NVIDIA, AMD RADV/AMDVLK, Intel ANV, **Broadcom V3D 4.2+** Raspberry Pi 4B/5, Adreno/Mali/Tensor, MoltenVK) | `nd4j-vulkan-platform` (`nd4j-vulkan` base or `-compile`) | `VULKAN` (SPIR-V compute & MLIR fusion, simultaneous-use CB replay, single-CB fused eager batching) | Tier-0 `dsp_plan` + Tier-1 `VulkanSpirvDiskCache` + Tier-2 `VulkanPipelineCache` |
| **AMD ROCm GPU** (`linux-x86_64`, `windows-x86_64`) | `nd4j-zluda-12.9-platform` (ROCm `6.2.4`/`7.2.4`/`10.0.0`, base or `-compile`) or `nd4j-vulkan-platform` | CUDA stack over ZLUDA (`TRITON`/`CUDA_GRAPHS` + MIOpen) or `VULKAN` | `dsp_plan` + `triton_kernel` (or Vulkan Tier-1/2) |
| **Apple Silicon** (`macos-arm64` / `macosx-arm64`) | `nd4j-metal` (GPU) or `nd4j-native` (CPU/Accelerate/MLX) | `METAL` (Metal ICB), `MLX`, `SLOT_BY_SLOT`; Accelerate/MPS delegation | `dsp_plan` (+ Metal/MLX compiled artifacts) |
| **Intel GPU** (`linux-x86_64`, `windows-x86_64`) | `nd4j-levelzero-platform` or `nd4j-vulkan-platform` | `LEVEL_ZERO` (mutable command lists) or `VULKAN` | `dsp_plan` (+ SPIR-V / pipeline cache) |
| **x86_64 & ARM64 CPU** (Linux, AlmaLinux 8 `-compat`, Windows, Android) | `nd4j-native-platform` / `nd4j-native` (base, `-onednn`, `-armcompute`, `-nnapi`, `-avx2`, `-compile`) | `TRITON` (CPU), `OPENVINO`, `ONEDNN`, `ARM_HYBRID`, `NNAPI`, `SLOT_BY_SLOT`; OpenBLAS / oneDNN / ACL delegation | `dsp_plan` + `jit_triton-cpu` + `openvino_model` |
| **Google Cloud TPU** (`linux-x86_64`) | `nd4j-tpu` | `TPU` (StableHLO compiled & replayed via PJRT C API) | `dsp_plan` + PJRT executables |
| **Qualcomm Hexagon NPU** (Snapdragon / Android) | `nd4j-hexagon` | `HEXAGON` (Hexagon-MLIR + HVX/QNN TCM command lists) | `dsp_plan` + Hexagon artifacts |

> **Classifier rule:** Base backend classifiers include DSP plan compilation, shape freezing, hardware graph capture/replay (`CUDA_GRAPHS`, `VULKAN`, `METAL`, `LEVEL_ZERO`), buffer coloring, and vendor delegation. Adding `-compile` bundles the backend's on-device JIT compiler stack (Triton/LLVM, NVRTC/PTX, MLIR) for fused kernel generation. See [Backend Classifiers & `-compile` Variants](../backends/classifiers.md) for the complete classifier reference.

Four invariants govern everything below:

- **One plan per `(requested outputs, input-shape signature, execution mode)`.** Shape changes never mutate a plan; they select or create a different one.
- **Admission equals build (no silent divergence).** Lowering and delegation lanes decide admission from the same tables used to emit code, and every lane is held to native as the numeric oracle.
- **Replay bakes device pointers.** Once a hardware graph or command buffer is captured, every buffer address it references must stay stable — DSP's state machines and capture identity keys enforce this.
- **State advances through explicit phases** and only demotes deliberately (for error recovery), never silently.

---

## Layer 1: Java — From Graph to Plan

### The InferenceSession gate

`sd.output(...)` routes into DSP when the system property `org.nd4j.inference.dynamicShapePlan` is `true` (the default) and the call does not use a secondary placeholder map. Everything else — and any graph the compiler declines — falls back to the legacy interpreter transparently. Runtime toggles:

- `InferenceSession.setDynamicShapePlanEnabled(boolean)` — global kill switch (primarily for tests).
- `SameDiff.dspAutoCompileEnabled` (default `true`) — when `false`, DSP is only used if a plan was already compiled; nothing is compiled implicitly.

### Plan compilation and graph capabilities

`DynamicShapePlanCompiler.compile()` translates the forward execution DAG into a `DynamicShapePlan`:

- **Slots.** Every op becomes a `DynamicShapeSlot` with pre-wired integer indices. Inputs are encoded as `inputSourceIndices[]`: values `>= 0` reference a prior slot's output; negative values reference an **external input** (encoded `-(index+1)`). Op arguments (`iArgs`/`tArgs`/`bArgs`/`dArgs`/`sArgs`) are frozen into the slot.
- **External inputs** are classified by source type: `SOURCE_CONSTANT` (weights), `SOURCE_VARIABLE` (mutable model state), `SOURCE_PLACEHOLDER` (per-call inputs). This classification drives all later staging, mutability, and freezing behavior.
- **Op traits.** For each op the compiler queries the native trait table via JNI (`getOpTraits(opName)`). `libnd4j/include/ops/impl/OpTraitTable.cpp` is the single source of truth (~650 ops) for properties such as `OP_TRAIT_VALUE_DEPENDENT_SHAPE` (shape depends on tensor *values*, not just input shapes), `OP_TRAIT_FULLY_WRITING`, `OP_TRAIT_ATTENTION`, `OP_TRAIT_DYNAMIC_OUTPUT_SIZE`, and elementwise/offset-read traits. The compiler additionally promotes or demotes `outputShapeDependsOnInputValues` for specific forms (`reshape` with one input is demoted; `concat` with axis-in-last-array, `expand_dims` without iArgs, multi-input `argmax`/`argmin` are promoted).
- **Liveness analysis** produces `releaseAtStep[][]` so intermediate buffers are freed at their last consumer — feeding directly into native **buffer coloring** (ADR 0094).
- **Backend-declared graph capabilities (ADR 0144, 0145, 0152, 0153).** Features that previously forced an entire graph to bail out to the interpreter are handled as explicit capabilities inside DSP:
  - **Loops & if/else control flow:** `While` loops (`Switch`/`Merge`/`Enter`/`Exit`/`NextIteration`) are recorded as `LoopRegion` metadata, and standalone `Switch`/`Merge` conditionals execute via dead-value propagation inside the native plan.
  - **List-valued slots:** `TensorArray` and list ops execute through a dedicated native list-slot kind instead of rejecting the graph.
  - **Data-dependent output extents:** Backends declare support for value-dependent output extents separately from CUDA-graph capturability, so non-capturable ops split segments cleanly rather than disabling compilation everywhere.
  - **Runtime operand guards (`LayoutRuntimeGuard`):** Value checks enforced by native ops are described once on the layout contract and checked fail-closed before any output write.

The compiler returns `null` (falling back to the interpreter) only for forms genuinely outside the plan model, such as external Java error callbacks, `invoke` sub-graphs, UTF string inputs, self-referencing inputs, or malformed control flow.

### Plan serialization and the disk cache

Plans serialize to a compact binary (`DSP1` magic, version 7) consumed directly by C++. `DspPlanDiskCache` persists serialized plans under `~/.kompile/cache/dsp/dsp_plan_cache`, keyed by an FNV-1a hash of the plan bytes and validated against the native build fingerprint — a rebuilt native library invalidates stale plans automatically. An **override directory** (`nd4j.dsp.planCache.overrideDir`) can pre-seed plans (highest priority, never overwritten), `nd4j.dsp.planCache.forceRecompile=true` bypasses reads while still writing, and `DspPlanDiskCache.invalidate(structureHash)` clears a single cached entry.

### Unified Disk Cache Reporting & Stale Purge (`DiskCaches`)

Across all persistent cache tiers (Java `dsp_plan` plus native backend tiers such as `triton_kernel`, `jit_triton-cpu`, `openvino_model`, and Vulkan SPIR-V / pipeline binaries), `org.nd4j.linalg.factory.DiskCaches` provides size reporting and safe stale-entry cleanup:

```java
import org.nd4j.linalg.factory.DiskCaches;

// Print entries, bytes, and stale bytes across every active cache tier
System.out.print(DiskCaches.formatReport(10));

// Remove only stale entries (old ABI / old .so fingerprint / dangling indexes / temp files)
long freedBytes = DiskCaches.purge(DiskCaches.ALL, DiskCaches.SCOPE_STALE, null);
```

The same operations are available via CLI:

```bash
java -cp ... org.nd4j.linalg.factory.DiskCaches report 10
java -cp ... org.nd4j.linalg.factory.DiskCaches purge all stale
```

For pre-compiled bundle-only AOT serving (disabling runtime JIT compilation and loading pre-built artifacts from a read-only directory), configure `sd.dsp().setArtifactPolicy(false, runtimeArtifactDir, null)` after `sd.compileNativeDynamicShapePlan(...)` and before the first `sd.output(...)`. See `DSPModesAndCachingExample` in `deeplearning4j-examples` for a complete runnable walkthrough.

---

## Layer 2: Plan Caching and Dispatch

DSP has three caches with different lifetimes:

| Cache | Keyed by | Lives | Purpose |
|---|---|---|---|
| Java model-level cache (`SameDiff.dynamicShapePlanCache`) | set of requested output names | with the `SameDiff` instance | avoid recompiling the Java plan |
| Native plan cache (`NativePlanCache`) | output-set hash + placeholder shape-content hash + placeholder count + execution mode + thread id + plan content hash | native, LRU with pinning | one live native plan per shape signature |
| Disk cache (`DspPlanDiskCache`) | FNV-1a of serialized plan + native build fingerprint | across JVM runs | skip Java compilation on restart |

Every execution starts with `redispatchForCurrentShapes()`: the executor hands the cached plan bytes plus the **shape-info pointers of all external inputs** to `dispatchNativePlan(...)`. The native cache then returns:

- the **same handle** (same shapes — the normal steady-state case),
- a **different cached handle** (a shape signature seen before — e.g. switching between prefill and decode plans), or
- a **new plan** (first time this shape signature is seen).

Cache hits **pin** the plan against LRU eviction; `unpinNativePlan` releases it. Eviction respects pins, and cache capacity is bounded (`ND4J_DSP_PLAN_CACHE_MAX_PLANS`, default 64 on GPU, 4 on CPU; budgeted at a fraction of free GPU memory, default 0.25).

> **Rule: never clear the plan cache mid-inference.** `SameDiff.clearDynamicShapePlanCache()` destroys compiled plans, frozen shapes, and captured CUDA graphs. Call it only at genuine generation boundaries (new model, new page/prompt with structurally different shapes), and always **after** `resetSession()`. Between steps of the same workload, the shape-keyed cache is designed to handle shape changes by itself.

---

## Layer 3: KernelSpec Lowering, Delegation, and Native Execution

### KernelSpec IR: Compiled Lowering Lanes vs. Delegation Backends

DSP does **not** let each hardware backend invent its own op catalog or semantics. Instead, segment lowering is split cleanly around **KernelSpec** (`libnd4j/include/graph/kernelspec`, ADR 0141) and **Delegation Backends** (`libnd4j/include/graph/dispatch`, ADR 0159):

- **One central op catalog (`KernelSpecOpTable`):** Every op is described once as a composition over three token tiers — scalar `ExprOp` tokens, tensor tokens (`MAP`, `REDUCE`, `CONTRACT`, `LAYOUT`, data movement, `FILL`/`IOTA`/`RNG`), and `RowGraph` compositions — dispatched through one central `RowDispatch` selector.
- **Compiled lowering lanes:** Target backends (`TRITON`, `NVRTC_JIT`, `PTX_JIT`, `VULKAN` SPIR-V/MLIR, `METAL`, `LEVEL_ZERO`, `OPENVINO`, `MLX`, `TPU`/StableHLO, `HEXAGON`) supply token tables, device capability profiles (`DeviceProfile`), and lowering mechanics only — no backend owns per-op semantic switches. Device limits (such as missing FP64 or storage widths) are legalized in lowering rather than narrowing dtypes or silently declining at admission.
- **Delegation backends (ADR 0159):** Vendor math libraries (**cuBLAS/cuDNN**, **MIOpen**, **oneDNN / oneDNN Graph**, **ARM Compute Library**, **Android NNAPI**, **Apple Accelerate/MPS**) register their vendor op lists against central semantic regions via derived registration and capability certificates. Vendor lanes admit only what the vendor library executes natively — no software emulation or post-hoc native repair.
- **Admission equals build, and native is the oracle:** Every lowering lane derives admission from the exact same tables used for emission, and outputs are held to native execution bit-for-bit (apart from centrally declared ULP bounds for transcendentals, contractions, and ordered reductions).

### Slots

The native `NativeDynamicShapePlan` mirrors the Java plan as an array of `NativeSlot` structures — op identity (hash + resolved op pointer), wiring, frozen args, flags (`outputShapeDependsOnInputValues`, view/identity capability, fused-chain membership, control-flow role, list-slot role), and a cached shape key. Slot outputs are the plan's working set; a per-slot `generation` counter increments on every write so readers can detect staleness.

### Segments, islands, and gaps

The slot array is partitioned into **segments** — maximal runs of ops that can execute under one backend. Segment boundaries are forced by non-capturable slots:

- ops with **dynamic output sizes** (`where`, `unique`, `non_max_suppression`, ... — anything requiring a host sync to learn its output shape; backends that declare data-dependent extent support can still compile these ranges separately from CUDA capture), and
- **control-flow** ops.

Within a capturable segment, `IslandCapturePolicy` further partitions slots into **islands** (captured into a hardware graph or compiled into a fused JIT kernel) and **gaps** (executed eagerly between islands — typically vendor-delegated cuBLAS/MIOpen matmuls and ops excluded from capture). Capture profiles are per-platform: CUDA has no island node limit; ZLUDA/ROCm caps islands at 128 nodes and excludes attention; Metal caps at 64.

Gap ops run on a dedicated thread-local stream (`tl_dspGapStream`) unified with the island replay stream, so no per-op synchronization is needed. Contiguous gap matmuls with identical geometry are grouped into **batched GEMM** calls (`cublasGemmBatchedEx`), and cuBLAS/cuBLASLt handles use a pre-allocated capture-safe workspace.

### Execution backends and `GraphExecutionMode`

`GraphExecutionMode` expresses the user's backend preference. The important values:

| Mode | Meaning |
|---|---|
| `AUTO` (default) | resolve the best available backend per segment |
| `SLOT_BY_SLOT` | interpret op-by-op inside the plan; no fusion, no capture — the correctness reference |
| `PORTABLE_REPLAY` | recorder-backed hardware/functional replay without selecting Triton/NVRTC/PTX compilers |
| `CUDA_GRAPHS` | CUDA graph capture/replay only (no JIT kernels) |
| `TRITON`, `NVRTC_JIT`, `PTX_JIT` | force a specific JIT backend (`TRITON` also supports Triton CPU) |
| `ONEDNN`, `OPENVINO`, `MLX`, `ARM_HYBRID`, `NNAPI` | CPU / mobile / Apple Silicon graph backends (`ONEDNN` and `NNAPI` fail closed on unsupported ops) |
| `VULKAN`, `METAL`, `LEVEL_ZERO`, `TPU`, `HEXAGON` | cross-vendor Vulkan GPU meta-backend, Apple Metal ICB, Intel Level Zero, Google TPU (PJRT/StableHLO), and Qualcomm Hexagon NPU |
| `EMULATED_REPLAY` | slot-by-slot execution that still walks the full replay lifecycle (CPU & GPU diagnostics) |
| `SHAPE_INFERENCE_ONLY` | propagate shapes without executing kernels |
| `HIP_GRAPHS` (`@Deprecated`), `TVM` (`@Deprecated`) | removed/reserved codes; AMD GPUs run via `nd4j-zluda-12.9-platform` or `nd4j-vulkan-platform` |

`AUTO` resolves per segment through a fallback chain — on CUDA/ZLUDA: **Triton → NVRTC → PTX → CUDA graphs → slot-by-slot**; on CPU: Triton(-CPU) → MLX → oneDNN → OpenVINO → ACL → NNAPI → ARM hybrid → MLIR CPU JIT → slot-by-slot; on dedicated accelerator builds (`nd4j-vulkan-platform`, `nd4j-metal`, `nd4j-levelzero-platform`, `nd4j-tpu`, `nd4j-hexagon`), DSP selects that backend's native lowering and replay path directly. Set the mode with `sd.setGraphExecutionMode(...)` or `-Dnd4j.dsp.graphExecutionMode=<NAME>`, or select a compilation preset via `sd.setDspCompilationMode(...)`:

- `DspCompilationMode.REDUCE_OVERHEAD`: maps to `PTX_JIT` (CUDA fast-compile path) with low startup overhead.
- `DspCompilationMode.SPLIT_STITCH`: maps to `TRITON` with split-and-stitch compilation for balanced compile time and runtime throughput.
- `DspCompilationMode.MAX_AUTOTUNE`: maps to `TRITON` prioritizing steady-state throughput.

Each mode carries a **mode contract** (`ModeContract`): notably, every mode that participates in replay requires **deterministic cuBLAS** (`CUBLAS_PEDANTIC_MATH`), which disables tensor-core accumulation reordering so that `SLOT_BY_SLOT` reference runs and replayed runs are bit-comparable. TF32 is opt-in via two independent flags: `nd4j.cublas.tf32` (gap-op GEMMs) and `nd4j.triton.tf32` (Triton kernels).

### Hardware Capture, Replay, and Multi-Backend Execution

#### CUDA graph capture and replay

For a capturable CUDA segment the lifecycle is: run slot-by-slot during warmup, then wrap execution in `cudaStreamBeginCapture`/`EndCapture`, instantiate the graph, and from then on `cudaGraphLaunch` replays the whole segment in one call. Key mechanics:

- **Capture serialization.** `DeviceCaptureGuard` allows only one plan to capture per device at a time (5-second timeout), because capture is process-global per stream.
- **Capture-safe allocation.** Allocations inside capture come from dedicated bump workspaces (default 512 MB device / 32 MB host) and the pooled allocator; a capture that OOMs is deferred (`OOM_DEFERRED`) and retried up to 3 times, every 4 executions.
- **Stream authority.** Capture stream state (`tl_graphExecutionActive`, `tl_compositeCaptureStream`, `tl_dspExecutionStream`, ...) is routed through `DebugHelper` so async work during capture stays on the active capture stream.
- **Replay shapes.** A segment can replay as one **monolithic** graph, or as a **composite** schedule alternating captured islands and eager gaps; adjacent islands merged at freeze time share a merged replay handle.

Replay validity is enforced by identity keys — see [Capture identity and recapture](#capture-identity-and-recapture) below.

#### Vulkan (cross-vendor GPU meta-backend) and other accelerator replay

DSP extends the same plan/segment/replay model beyond CUDA:

- **Vulkan (`VULKAN`, ADR 0110):** A standalone, vendor-neutral GPU backend that lowers `KernelSpec` primitives to portable SPIR-V compute shaders (plus dedicated Linux `-compile` MLIR-to-SPIR-V fusion) and runs across **NVIDIA, AMD (RADV/AMDVLK), Intel (ANV), Broadcom VideoCore V3D 4.2+ (Raspberry Pi 4B/5 via Mesa V3DV), mobile GPUs (Adreno/Mali/Tensor on Android API 24+), and Apple MoltenVK**. Recorded compute dispatches replay through simultaneous-use `VkCommandBuffer`s and single-CB fused eager batching. Compiled shaders persist across three disk tiers: Tier 0 (`DspPlanDiskCache`), Tier 1 (`VulkanSpirvDiskCache`, keyed by lowering ABI + device capability key + carrier text), and Tier 2 (`VulkanPipelineCache`, one driver pipeline binary per pipeline).
- **Apple Silicon (`METAL`, `MLX`), Intel (`LEVEL_ZERO`), Cloud TPU (`TPU`), Hexagon (`HEXAGON`):** Each backend plugs into the same `NativeDynamicShapePlan` segment lifecycle using its native replay primitive — `MTLIndirectCommandBuffer` / MLX graphs, Level Zero mutable command lists, PJRT StableHLO executables, or Hexagon-MLIR TCM/HVX command lists.
- **Standalone & AOT deployment (`nd4j-sdx`, `sdx-aot`, `SdxModelCompiler`):** Plans and precompiled backend artifacts (such as offline Vulkan SPIR-V bundles for Android/edge devices) can be packaged into `.sdz` archives and executed with runtime JIT disabled via `sd.dsp().setArtifactPolicy(false, runtimeArtifactDir, null)` or via the C/Python/Rust/Swift/C# SDX SDK.

### Memory Tiers: Buffer Coloring, Pooling, and Passivation (ADR 0094)

A large transformer plan (e.g., 28 layers, ~1,000 slots) would waste gigabytes of VRAM if every slot kept its own dedicated device buffer. DSP eliminates that overhead with three complementary memory tiers (documented in detail in [DSP Execution Engine — Buffer Coloring](./dsp#buffer-coloring-pooling-and-passivation-adr-0094)):

1. **Tier 1 — Buffer coloring (`DspBufferColorMap`):** Uses the Java compiler's liveness intervals to pack non-overlapping intermediate slots onto shared buffers inside a single frozen plan.
2. **Tier 2 — Cross-plan buffer pool:** Shares colored backing buffers across multiple cached shape-keyed plans (e.g., prefill vs. decode plans that never execute concurrently).
3. **Tier 3 — Passivation:** Releases idle plans' backing memory under memory pressure without discarding their compiled metadata, re-materializing buffers only if that shape signature runs again.

### Triton and the JIT backends

The Triton backend (built with `-Dlibnd4j.triton=ON`; gated by `HAVE_TRITON` in CMake) JIT-compiles segment sections into fused MLIR→PTX kernels:

- **Mappability** comes from the same `OpTraitTable`/`TritonIRBuilder` op table (~200 ops mapped to MLIR dialect ops). Non-mappable slots inside a Triton segment become ordered native ranges executed between kernels.
- **Section fusion** (`nd4j.triton.sectionFusion`, default on) merges consecutive sections into larger kernels, optionally gated by a fusion-benefit score.
- **Caching** is two-level: an in-memory segment cache keyed by `{slot range, shape key, device, internal dtype hash, compileAll, graphCapture, include/exclude-op hashes}`, and an on-disk PTX cache (`~/.kompile/cache/triton`, hash of IR + arch + launch config). Compiled `CUmodule`s are tracked per device under an LRU **residency budget** (default 512 MB) and reloaded from disk if evicted; all modules are batch-preloaded at plan freeze. A missing execution-time entry reports the requested shape/device/dtype/`compileAll`/`graphCapture` identity, the number of live entries for that segment, and a bounded candidate summary (approximately 1 KiB). This makes wrong-device and dtype/shape identity drift much easier to distinguish without producing an unbounded diagnostic.
- **Argument tables.** Kernel argument buffers are refreshed before each replay; options exist to consolidate all sub-kernel arg tables into one pinned H2D copy (`nd4j.triton.consolidatedArgTable`) and to skip updates for kernels whose arguments are all frozen (`nd4j.triton.argDirtyTracking`).
- **Graph composition.** By default (`nd4j.triton.graphCapture=true`) Triton kernel launches and their surrounding gap ops are captured *together* into a CUDA graph, so steady state is a single graph launch even for mixed Triton+cuBLAS segments.

NVRTC (in-process CUDA C JIT) and PTX (template) backends share a common segment cache (`JitSegmentCacheKey`) and serve as the `AUTO` fallbacks when Triton is unavailable.

---

## State Management

DSP's state model is the part most worth understanding. There are **three nested state machines** — plan, segment, slot — plus the identity keys that guard replay.

### Plan phase

```
SLOT_BY_SLOT  ──setShapesFrozen(true)──►  SHAPES_FROZEN  ──automatic──►  REPLAYING
                                                                             │
                                                              (no segment could capture)
                                                                             ▼
                                                                      REPLAY_BLOCKED
```

- **`SLOT_BY_SLOT`** — initial phase. Shapes may change every call; every op is dispatched individually; shape inference runs each time.
- **`SHAPES_FROZEN`** — entered when the application calls `setShapesFrozen(true)` (directly, via `DspHandle`, or implicitly by pipelines such as the LLM `GenerationPipeline` after prefill). Freezing asserts *"all shapes are now constant"*: shape inference is skipped, and freeze-time transforms run — elementwise-chain fusion, **segment merging** (`nd4j.dsp.freezeMergeSegments`), optional recompile (`nd4j.dsp.freezeRecompile`), and buffer coloring.
- **`REPLAYING`** — promoted automatically once every segment is pointer-stable and replay-ready for two consecutive executions. This is the steady state where throughput comes from; on the Java side `PlanPhase.POINTERS_STABLE` survives only as a deprecated alias of `REPLAYING`.
- **`REPLAY_BLOCKED`** — terminal Java-visible state when nothing could be captured; execution continues slot-by-slot.

Phases only move forward in normal operation. The native engine can **demote** a phase deliberately for error recovery (`demotePlanPhase(target, reason)`) — e.g. when a buffer bound into a frozen plan is invalidated — after which the affected segments re-warm.

`nd4j.dsp.noFreeze=true` prevents the frozen transition entirely (an isolation/debugging tool, not a production setting).

### Segment lifecycle

```
NEEDS_WARMUP → NEEDS_COMPILE → CAPTURE_PENDING → REPLAYING
                     │                │
                     ▼                ▼
                  FAILED         OOM_DEFERRED (retry)
```

The typical schedule, indexed by the plan's execution count after freezing:

| Execution | What happens |
|---|---|
| 0 | **Warmup** — segment runs slot-by-slot; shape caches and output buffers materialize |
| 1 | **Compile** — JIT backends compile asynchronously; `detectFrozenConstants()` runs |
| 2 | **Capture** — CUDA graph capture and instantiation |
| 3+ | **Replay** — steady state; the executor may take `executeSteadyState()`, a fast path that skips lifecycle validation, view refresh, and diagnostics (preconditions: plan is `REPLAYING` and executions ≥ 3) |

A segment that fails compilation permanently is marked `FAILED` and runs slot-by-slot forever; a capture OOM is retried on the schedule described earlier.

The Java view of this machine is `ExecutionPhase` (`WARMUP`, `COMPILING`, `COMPILED`, `REPLAYING`, `SLOT_BY_SLOT`), observable per segment through `sd.dsp()`.

### Slot phase

Individual slots move `BUILDING → SEALED`. A sealed slot has a stable frozen execution context. Slots proven independent of all external inputs are sealed as **frozen constants** (`SEALED` + `isConstant`): their outputs are computed once and the slot is skipped on every subsequent execution.

`detectFrozenConstants()` (first frozen execution) computes this by propagating "depends on external input" through the wiring graph from every `PLACEHOLDER`/`VARIABLE` external input; ops with the `SHAPE_ONLY_OUTPUT` trait don't propagate the taint (their output depends only on shapes, which are frozen). The frozen output pointers are snapshotted — if a buffer is later reallocated, the slot falls back to re-execution rather than serving a dangling pointer. Marking an input variable after the fact (`markExternalInputVariable`) clears the detection so it re-runs.

### Capture identity and recapture

A captured CUDA graph is only valid while everything it baked in still holds. Each segment tracks four identity keys computed at capture time:

| Key | Hash of | Drift means |
|---|---|---|
| `cachedShapeKey` | segment output shapes | shapes changed → rebuild |
| `capturedInputAddrKey` | device addresses of external inputs | an input buffer moved → recapture |
| `capturedCreateValueKey` | input *values* of constant-generation ops | a `fill`/`zeros_like`-style op would produce different content |
| `capturedSlotAddrHash` | device addresses of all slot outputs | an intermediate buffer moved → recapture |

plus a **generation counter pair** (`argTableGeneration` vs `capturedArgGeneration`). `markArgsStale()` is the single entry point that bumps the generation and resets stability counters whenever any address changes; `needsArgRefresh()` compares the pair before replay. When a refresh suffices (only argument pointers changed), the graph's baked nodes are updated in place; when an identity key mismatches, the segment goes through `resetForWarmup()` and re-warms/re-captures from scratch.

This is why "mysterious" recapture loops are almost always address churn: something reallocates a buffer every step (a fresh output array, an unpooled allocation, a view over a moving buffer), each replay check fails, and the plan spends its life re-warming. The `GRAPH_REPLAY` diagnostics category (below) is built to expose exactly this.

### External inputs: constants, variables, placeholders

How an external input is treated in the frozen/replaying phases depends on its source type:

- **Constants** (weights) — assumed immutable; buffers are snapshotted at freeze; replaced weights are detected and rejected.
- **Placeholders** (per-call inputs, host-written) — synced host→device into **stable staging buffers** before every execution, so the captured graph reads a fixed address regardless of which Java array the caller passes.
- **Variables** (mutable device-resident state, e.g. KV caches) — staged device→device, or registered as **device-managed** so the plan reads them in place; their raw addresses join `capturedInputAddrKey`, forcing recapture if they move.

Inputs must be *declared* mutable for the variable treatment: `sd.markDynamicShapePlanInputsMutable(names)` or `sd.dsp().markVariable(...)`. A `newBorrower` flag on dispatch marks views over external inputs for re-validation (the slot is unsealed and the view rebound) when a different caller's buffers back the same plan.

Two runtime guards close the loop: a native execution can return `STALE_BUFFER`, which makes the Java executor re-dispatch and retry once; and a global frozen-executor count suppresses `clearTADCache()` while any plan holds baked TAD device pointers (freeing them would leave dangling kernel arguments — CUDA error 700).

#### Staging-transfer failures

A staging synchronization or transfer failure aborts graph execution and is copied into ND4J's native error reference. Current CUDA builds include the failing stage, DSP status, CUDA error code/string, and—when a specific external input was being copied—the external index/name, source and destination pointers, byte count, source device, and target device:

```text
DSP staging failed: stage=fast_path_transfer ext=3 name='input_ids' src=0x... dst=0x... bytes=... srcDevice=1 targetDevice=0 status=... cudaError=... (...)
```

Treat this as the primary failure, not as a warning followed by an unrelated decode error. Reproduce with `EXECUTE,TRANSFER,STREAM_SYNC,MULTI_DEVICE,MEMORY` diagnostics enabled. The stage distinguishes null-buffer validation, direct device transfer, and assignment failures on the fast or slow staging path; the device and pointer fields identify cross-device placement or stale-buffer ownership problems.

For contributor tests, `-Dnd4j.dsp.stagingFault=<fault>` maps to the native `ND4J_DSP_STAGING_FAULT` hook. Supported values are `cuda_get_device`, `allocation`, `cross_stream`, `d2d_copy`, and `stream_sync`. Each injected failure must throw before graph execution can fall back to raw external arrays; this switch is for fail-closed validation, never production configuration.

### Shape changes, unfreezing, and multi-plan switching

A **shape change while frozen** does not unfreeze anything. The dispatch layer simply returns a different plan handle for the new shape signature; the executor accepts it, marks it frozen too, and each plan maintains its own capture state. This is the prefill/decode pattern: two shapes, two plans, both eventually replaying.

The only legal "unfreeze" is teardown: `resetForNextPage()` destroys the native handle (releasing CUDA graphs and replay workspaces) and resets the executor to its initial state. For page/prompt turnover where shapes are identical, `clearOutputCaches()` clears Java-side output caches and trims the memory pool *without* touching captured graphs — much cheaper.

### Thread safety

Plans are compiled once per `SameDiff` but executed through **thread-local executors**; the native cache key includes the thread id, and concurrent compilation, freezing, replay, and cache access are exercised by a dedicated regression suite (`DspConcurrentPlanSharingTest`). Diagnostics recording is lock-protected and safe from any thread.

---

## LLM Decode Integration

DSP is the engine underneath the [LLM & VLM stack](../../deeplearning4j/llm/overview); autoregressive decoding is its most demanding client and drove several dedicated mechanisms:

- **In-graph KV cache scatter.** `configurePlanKvScatter(...)` registers pairs of (per-step `present` KV slot → persistent full-size KV buffer) together with geometry and a device-resident position counter. After every execution the plan scatters the step's K/V into the persistent buffers at the current position (`executeKvScatterPostExec`), entirely on device. The persistent buffers are registered as device-managed external inputs, so they participate in capture identity without host staging. Position is managed with `resetPlanKvCachePosition` / `getPlanKvCachePosition`.
- **Fixed-size output slots.** `setPlanOutputSlotMaxSizes(...)` (surfaced as `nd4j.dsp.maxKvCacheLength` for KV shapes) pre-allocates growing outputs — attention masks, position tensors, KV `present` slots — at their maximum size, keeping addresses stable across decode steps so capture survives step-to-step growth.
- **Native decode loop.** The `autoregressive_decode` op moves the entire token loop into native code: it takes a plan handle, repeatedly calls `executeSteadyState()`, samples tokens, applies KV scatter, and exits on EOS — eliminating Java↔native transitions per token. `linear_attention_decode` covers linear-attention model families.
- **Pipeline layer.** `GenerationPipeline` (module `samediff-llm`) orchestrates the pattern: enable DSP, run prefill, freeze shapes, decode through the fixed-buffer path with retained `InGraphKvState` buffers; `GenerationSession` resumes decoding from retained KV state without re-prefill.

The plan cache handles the prefill↔decode shape flip automatically — the correct integration is always "keep DSP enabled and let the cache switch plans", never disabling DSP for one phase.

---

## Multi-Device Execution

DSP can shard one plan across multiple GPUs.

### Placement

At compile time `DynamicShapePlan.assignDevices()` distributes slots across devices **proportionally to pool-aware free memory** (CUDA free memory plus reclaimable pool reserve). Device 0 and P2P-capable peers get their full budget; non-P2P devices get a fraction (`nd4j.dsp.nonP2pBudgetFraction`) that is **zero unless sharding is enabled** with `-Dnd4j.dsp.multiGpuShard=true`. After the proportional split, `splitParallelGroups()` redistributes sibling ops (Q/K/V projections, gate/up MLP projections) round-robin across devices. `DevicePlacementPlanner` offers explicit strategies on top: `SINGLE_DEVICE`, `MEMORY_FIT` (greedy spill), `PIPELINE_PARALLEL` (liveness-minimizing cuts), and `CUSTOM` (variable→device map). Architecture compatibility is enforced via `DeviceKey` (compute capability), so arch-specific compiled kernels never land on an incompatible GPU. `-Dnd4j.dsp.singleGpu=true` forces everything onto one device.

### Execution across devices

Before each native call the executor determines which device consumes each external input:

- Inputs consumed **only by a secondary device stay there** — their addresses are baked into that device's captured graphs.
- Other off-device inputs are migrated with `dbAsyncCrossDeviceCopy` (a `cudaMemcpyPeerAsync` on the DSP execution stream; the driver stages through host memory for non-P2P pairs). **Views are materialized (`dup()`) before migration** so no view ever aliases a freed source buffer.
- Migrated constants are kept in a **replica cache** so weights are not re-copied every decode step.

The native execution device is chosen once per plan by data locality (the device holding most input bytes) and stays sticky. In shard mode, outputs produced on secondary devices are migrated back to device 0 after execution.

### Memory budgets and failover

Device memory allocation follows one failover chain: pooled `cudaMallocAsync` → proactive soft-limit rerouting (`setMemoryPoolSoftLimitPercent`) → per-process `maxDeviceMemory` cap (`Nd4j.getEnvironment().setMaxDeviceMemory(bytes)`) → pool trim + retry → peer-GPU failover → non-peer-GPU failover (managed memory; non-peer devices are deliberately *never* excluded) → pinned host memory as last resort. All capture-time allocations must go through the pool so allocation/free pairing keeps baked addresses valid. The executor trims pools at slot-cache teardown points to keep freed memory reusable on-stream.

### Testing without hardware: stub topologies

`DeviceMemoryManager.configureStubTopology(List<StubDeviceDescriptor>)` simulates arbitrary multi-GPU topologies on a single machine — fake devices with configurable memory, peer sets, and modeled bandwidths (300 GB/s peer, 12 GB/s non-peer, 16 GB/s host) plus a `StubDeviceContextProvider` that records every device switch. Always pair it with `clearStubTopology()` in test teardown. `DspReplayTransferAnalytics` records per-step, per-segment cross-device transfers (with `TransferReason` codes such as `CONSTANT_REPLICATION`, `KV_CACHE_SCATTER`) and memory-pressure rerouting decisions; `ReplayProfileManager` captures and persists replay profiles enriched with those transfer stats. All of it reports through the `MULTI_DEVICE` and `TRANSFER` diagnostics categories.

---

## DSP_DIAG: The Diagnostics Framework

`DSP_DIAG` is the unified, always-compiled-in tracing system for everything above. It is a lock-protected native singleton with a **65,536-event ring buffer**, per-category aggregate statistics (which survive ring wrap-around), and up to 64 persistent **segment terminal records** capturing why each segment ended in its final state.

Header: `libnd4j/include/graph/DspDiagnostics.h` · Java mirror: `org.nd4j.autodiff.samediff.diagnostics.DspDiagnostics`.

### Categories

Enable any comma-separated subset (or `ALL`). All 20 categories:

| Category | Traces |
|---|---|
| `COMPILE` | backend compilation, shape-change warmups, compile errors, warmup-complete banners |
| `JIT` | kernel generation, PTX/cubin cache hits and misses |
| `EXECUTE` | per-step execution flow, dispatch decisions, pointer-stability checks, address snapshots, buffer fingerprints |
| `TIMING` | detailed timing breakdowns |
| `MEMORY` | allocations, OOM/failover, pool state, slot write/zero events, DataBuffer create/delete |
| `BACKEND` | backend selection and device placement decisions |
| `SHAPE` | shape analysis, static/dynamic detection, shape-key changes |
| `SEGMENT` | segment building and capturability decisions |
| `FUSION` | op fusion, identity elimination, section merging |
| `VERIFY` | golden comparison, output validation, NaN/Inf detection |
| `KV_CACHE` | KV cache configuration, retention, scattering |
| `FALLBACK` | fallback events and error recovery (always shown in the end-of-plan report) |
| `TRANSFER` | H2D / D2H / D2D transfers |
| `EMULATED_REPLAY` | emulated replay lifecycle |
| `STREAM_SYNC` | stream synchronization, event ordering, sync-before-read patterns |
| `MULTI_DEVICE` | device selection, P2P topology, cross-device migration, pressure rerouting |
| `GRAPH_REPLAY` | capture begin/end, instantiation, launch, address validation, capture invalidations |
| `SEGMENT_BUCKETS` | classification of non-capturable segments and gap analysis |
| `LIFECYCLE` | plan/segment/array lifecycle transitions (plus a per-thread 512-event lifecycle ring) |
| `COLORING` | buffer coloring and pool events |

### Levels

| Level | Behavior |
|---|---|
| `summary` (default) | events recorded to the ring only; per-category stats accumulate; report printed at plan teardown |
| `detailed` | per-step events into the ring, still no real-time output — zero fast-path distortion |
| `full` | **every event echoed to stdout in real time** as `[DSP_DIAG] [CATEGORY] seg[N] slot N (op) Nus message` — required to watch events live, but it flushes stdout per event and forces some synchronous paths. **Never benchmark at `full`.** |

When ND4J debug+verbose mode is on (`Nd4j.getEnvironment().setDebug(true)/setVerbose(true)`), everything echoes regardless of category mask or level.

### Enabling it

From Maven test runs (mapped to env vars by `platform-tests/pom.xml`):

```bash
mvn test -Dtest=MyTest \
  -Dnd4j.dsp.diagnostics=GRAPH_REPLAY,SEGMENT,EXECUTE \
  -Dnd4j.dsp.diagnostics.level=detailed \
  -Dnd4j.dsp.diagnostics.file=/tmp/dsp-report.json
```

Directly via environment variables (any process, no rebuild): `ND4J_DSP_DIAGNOSTICS`, `ND4J_DSP_DIAGNOSTICS_LEVEL`, `ND4J_DSP_DIAGNOSTICS_FILE`. Programmatically: `DspDiagnostics.setCategories(mask)` / `setLevel(...)` / `record(...)` from Java, or the C API (`dspDiagSetCategories`, `dspDiagSetLevel`, ...).

Focused helpers: `ND4J_DSP_TRACE_SLOT=<idx>` traces one slot's entire lifecycle; `ND4J_DSP_TRACE` / `ND4J_DSP_EXECUTION_TIMING` / `ND4J_DSP_NATIVE_DUMP_OUTPUTS` are legacy switches for the `EXECUTE` / `TIMING` / `VERIFY` categories; `nd4j.triton.verbose` auto-enables `COMPILE|JIT|BACKEND`; `nd4j.triton.verifyKernels` auto-enables `VERIFY` at `full` and cross-checks every Triton kernel against slot-by-slot output.

### Reports

At plan teardown the framework prints a human-readable plan report (category stats plus any `FALLBACK` events) and, if a file path is set, writes a JSON report containing `planInfo` (slots, segments, steps, total time), `categoryStats`, `segmentTerminals` (immune to ring overflow), and the last ≤65,536 `events`. Both are also available on demand without teardown:

```java
String json = sd.dsp().nativeJsonReport();     // full JSON report
DspDebugger.runFullDiagnostics(...);            // one-call: enable ALL, run, collect plan report +
                                                // replay state + multi-device report + issue list
```

### Related instrumentation

- **`DspExecutionTrace`** — a per-plan, zero-allocation structured event ring (typed events: `SEGMENT_DISPATCH`, `GRAPH_CAPTURED`, `GRAPH_REPLAYED`, `PHASE_TRANSITION`, ...) dumped to stderr on errors; it complements the string-based DSP_DIAG.
- **`OpTimingTracker`** (`nd4j.op.timing`) — independent per-op phase timing (validation/shape-calc/alloc/exec) with histograms, CSV, and Chrome-trace export; see the [DSP Execution Engine](./dsp) page for the full workflow.
- **Capture safety.** Diagnostics helpers that read device memory (`dumpSlotBuffer`, `fingerprintArray`, ...) sync to host and must never run inside CUDA graph capture; they are gated behind `EXECUTE` + debug mode. Pure-metadata events (`SLOT_WRITE`, `SLOT_ZERO`) are safe anywhere.

---

## Configuration Reference

The authoritative sources are `DspConfig::initFromEnvironment()` and `TritonConfig::initFromEnvironment()` on the native side, and `ND4JSystemProperties` / `DspProperties` on the Java side. The most useful knobs:

### Core (Java system properties)

| Property | Default | Effect |
|---|---|---|
| `org.nd4j.inference.dynamicShapePlan` | `true` | master switch for the DSP fast path |
| `nd4j.dsp.nativeExecutor.enabled` | `true` | native C++ plan execution (the only supported executor) |
| `nd4j.dsp.graphExecutionMode` | `AUTO` | backend preference (see mode table) |
| `nd4j.dsp.cudaGraphs.enabled` | `true` | CUDA graph capture/replay within segments |
| `nd4j.dsp.jitMode` | `graph` | `graph`, `jit`, or `graph+jit` |
| `nd4j.dsp.noFreeze` | off | block the `SHAPES_FROZEN` transition (debugging) |
| `nd4j.dsp.freezeMergeSegments` / `nd4j.dsp.freezeRecompile` | native: on / off | freeze-time segment merging / recompilation |
| `nd4j.dsp.maxKvCacheLength` | `0` | pre-allocate KV outputs at max length (fixed-buffer decode) |
| `nd4j.dsp.singleGpu` / `nd4j.dsp.multiGpuShard` / `nd4j.dsp.nonP2pBudgetFraction` | off / off / — | multi-device placement controls |
| `nd4j.dsp.captureWorkspaceMb` / `nd4j.dsp.captureHostWorkspaceMb` | native: 512 / 32 | capture workspace sizes |
| `nd4j.dsp.planCache.diskEnabled` / `.diskDir` / `.overrideDir` / `.forceRecompile` | on / `~/.kompile/cache/dsp/...` / — / off | plan disk cache |
| `nd4j.dsp.diagnostics` / `.level` / `.file` | off / `summary` / — | DSP_DIAG (see above) |
| `nd4j.dsp.batchZero` / `nd4j.dsp.batchedGemm` / `nd4j.dsp.castElimination` / `nd4j.dsp.matmulSegmentation` | native: on / on / on / off | execution optimizations |
| `nd4j.cublas.tf32` / `nd4j.triton.tf32` | off / off | TF32 tensor-core math for cuBLAS gaps / Triton kernels |

### Native environment variables

Everything above has an `ND4J_DSP_*` / `ND4J_TRITON_*` env-var equivalent read directly by the native library — useful for non-JVM consumers of the runtime SDK. Notable env-only knobs: `ND4J_DSP_PLAN_CACHE_MAX_PLANS` (64 GPU / 4 CPU), `ND4J_DSP_PLAN_CACHE_BUDGET_FRACTION` (0.25), `ND4J_DSP_CAPTURE_OOM_MAX_RETRIES` (3) / `ND4J_DSP_CAPTURE_OOM_RETRY_INTERVAL` (4), `ND4J_DSP_PROACTIVE_EVICT` (on), `ND4J_REPLAY_CACHE_DIR` / `ND4J_REPLAY_CACHE_ENABLED` (on-disk replay profiles), `ND4J_TRITON_CACHE_DIR` (PTX cache), `ND4J_TRITON_MODULE_RESIDENCY_BUDGET_BYTES` (512 MB), `ND4J_TRITON_BUILD_THREADS` (8), and the debug isolation switches `ND4J_DSP_DISABLE_VIEW_FASTPATH` / `ND4J_DSP_DISABLE_CAST_HWM` / `ND4J_DSP_DISABLE_WS_SKIP`.

> Remember that Surefire forks a JVM: in tests, always pass configuration as `-D` Maven properties (wired to env vars in `platform-tests/pom.xml`) — exported shell variables do not reach the test JVM.

---

## Observability, Testing, and Benchmarking

### `sd.dsp()` — the DspHandle

`DspHandle` is the runtime introspection facade: plan phase, per-segment execution phase and replay state, capture statistics and telemetry, slot inspection, external-input control (`markVariable`/`markPlaceholder`, `setExtInput`), backend discovery & cache controls (`availableBackends()`, `setBackendPriority(...)`, `segmentCompiledBackend(s)`, `segmentCompilationAudit(s)`, `backendCacheStats()`, `replayCacheHits()`/`replayCacheMisses()`, `invalidateSegmentCache(s)`, `invalidateBackendCaches(name)`, `setArtifactPolicy(...)`), step snapshots, and `nativeJsonReport()`. `PlanIntrospection` formats plans (including Graphviz `toDot()`), and `DspDebugger` runs full guided diagnostics (`analyzeGraphReplay`, `trackReplayProgression`, `validateStreamSync`, `analyzeMultiDevice`).

### Assertions for tests

`DspPlanAssertions` turns lifecycle expectations into hard test assertions with full state dumps on failure: `assertPhaseReached(sd, PlanPhase.REPLAYING, ...)`, `assertFullyReplaying`, `assertPointersStable`, `assertNoCaptureFailures`, `assertNoAddressDrift`, `assertSegmentReplayMode`, `assertZeroPermCaptureFailures`, `assertNoHostOnlyOps`, `assertCompilationSealed`, and dozens more. Any test that depends on DSP reaching steady state should assert it rather than assume it.

### Named benchmark configurations

`BenchmarkConfig` (module `samediff-llm`) bundles coherent property sets; `BenchmarkConfigApplier` applies them. The canonical ones:

| Config | Meaning |
|---|---|
| `OPTIMAL` | the production GPU configuration: Triton with section fusion + compile-all + graph capture, consolidated/dirty-tracked arg tables, batched GEMM, freeze-merge, TF32 on |
| `SLOT_BY_SLOT` | the correctness reference |
| `CUDA_GRAPHS` | capture/replay without JIT kernels |
| `TRITON` variants | Triton with specific features toggled (`TRITON_NO_GC`, `TRITON_VERIFY`, `TRITON_SKIP_KERNELS`, ...) |
| `CPU_SLOT_BY_SLOT`, `CPU_CASCADE`, `CPU_OPENVINO`, ... | CPU-backend configurations |

### Scripts (all in `platform-tests/`)

- **`run-benchmark.sh`** — VLM decode benchmark. DSP-relevant flags map straight onto the properties above: `--debug` (ALL diagnostics), `--diag-replay` (`GRAPH_REPLAY,SEGMENT,EXECUTE` at full), `--diag-stream` (`STREAM_SYNC,EXECUTE,TIMING`), `--diag-device` (`MULTI_DEVICE,TRANSFER,BACKEND,MEMORY`), `--diag-all`, `--diag-json FILE`, `--no-freeze`, `--no-triton`, `--triton-tf32`/`--cublas-tf32`, `--op-timing`, plus an `--audit` mode that runs the DSP test suites.
- **`run-llm-benchmarks.sh`** — multi-model LLM matrix (import/baseline/cuda-graphs/triton/fusion/optimizer/matrix/perplexity/quant tests).
- **`run-validation.sh`** — `TestDspValidation`: token-level accuracy of every mode against `SLOT_BY_SLOT` (`outputAccuracy`, `decodeStep`, `tf32Isolation`, steady-state fast-path isolation), with configurable match rate (default ≥ 90%).
- **`run-dsp-matrix.sh`** — the 8-config sweep against the golden baseline: `SLOT_BY_SLOT_baseline`, `SLOT_BY_SLOT_batchedGemm`, `AUTO_defaults`, `AUTO_frozen`, `TRITON_sectionFusion`, `TRITON_compileAll`, `TRITON_frozen_batchedGemm`, `CUDA_GRAPHS_frozen`.

### Benchmark metrics

Generation results report four throughput numbers; know which one you are reading:

| Metric | Window |
|---|---|
| `overall tok/s` | whole generation including prefill and warmup |
| `decode tok/s` | all decode steps (step ≥ 1) |
| `steady tok/s` | decode steps 3+ — after the capture schedule settles |
| `lateSteady tok/s` | decode steps 20+ — the most stable measurement (reported as 0 for runs under 20 steps) |

The effective score used for comparisons prefers `lateSteady`, then `steady`, then `decode`, then `overall`.

### Regression suites

The core DSP correctness batch lives in `platform-tests`: `DspLifecycleValidationTest` and `DspLifecycleExhaustiveTest` (phase progression per mode), `DspSlotLifecycleAuditTest` (buffer lifetime vs frozen plans), `DspConcurrentPlanSharingTest` (thread safety), `DspFrozenConstantInvariantTest`, `DspExtInputStalenessTest`, `DspCompositeReplayTest`, `DspHandleTest`/`DspHandleDataModelTest`, `TestDspShapePrePass`, plus the model-level `TestDspValidation` and `TestDspConfigEnumeration` (exhaustive mode × optimizer × flag sweep). Changes to DSP internals are expected to pass the whole batch, not just a narrow reproducer.

### Opt-in production fixtures

Large model-derived fixtures stay outside source control and their tests skip unless the relevant property is supplied. Run these commands from `platform-tests/`.

To capture the first non-finite DSP op during a failing generation, set `-Dnd4j.dsp.nonFiniteFixtureDir=/absolute/private/path` (or `ND4J_DSP_NONFINITE_FIXTURE_DIR` outside Surefire). `GenerationPipeline` writes `fixture.properties` plus binary input/output arrays after the failure is already detected. Model-derived prompts and tensors may be sensitive; inspect the directory and never commit it by default.

Replay a captured gated-delta failure through the independent recurrence, scratch native op, direct-state/`actualLen` op, one-slot DSP graph, and mixed Triton/native graph:

```bash
mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
  -Dtest=GatedDeltaRuleProductionFixtureTest \
  -Dgdr.production.fixture.dir=/path/to/gdr-fixture
```

Probe every `gated_delta_rule` input dtype and shape in an SDZ without executing the model graph:

```bash
mvn test -Dbackend.artifactId=nd4j-native \
  -Dtest=GatedDeltaRuleSdzDtypeProbeTest \
  -Dgdr.probe.sdz=/path/to/model.sdz
```

Validate the retained fixed-buffer transition from constrained Java decoding back to the ordinary native loop:

```bash
mvn test -Dbackend.artifactId=nd4j-cuda-12.9 \
  -Dtest=TestFixedBufferDecodeReuse#constrainedThenNativeHandoffUsesValidStagingInputs \
  -Dqwen.sdz.path=/path/to/qwen.sdz
```

For the larger production envelope and chat-schema-to-native transition, use `TestKvMaxAllocationGemmaNames#constrainedSchemaCallsThenNativeGenerateDoNotFailStaging` with `-Dmodel.sdz.path=/path/to/staged-model.sdz`.

For the gated-delta fixture, finiteness alone is insufficient: direct-state and DSP outputs must be bit-identical to the scratch native result for the full active length.

---

## Operational Guidance

Hard-won rules for working with (and on) DSP:

- **Let the lifecycle run.** Never pin `SLOT_BY_SLOT` (or any mode) to sidestep a capture/replay bug — it hides the bug and costs 5–10× throughput. The only production-legitimate mode override is choosing a backend; the phases themselves are not a tuning knob.
- **Keep DSP enabled across phases.** Don't disable DSP for prefill/warmup and re-enable for decode; the shape-keyed cache exists precisely so both phases coexist as separate frozen plans.
- **Clear caches only at boundaries.** `clearDynamicShapePlanCache()` belongs at model/page boundaries, after `resetSession()` — never between steps.
- **Respect buffer stability.** After freezing, anything that reallocates a buffer visible to the plan (closing arrays a plan still references, swapping weights, taking views over moving buffers) either triggers recapture (slow) or is detected and rejected (error). Declare mutable inputs up front with `markDynamicShapePlanInputsMutable`.
- **Diagnose with DSP_DIAG, not printf.** Targeted categories at `detailed` level are free enough to leave on while reproducing; `full` is for watching events live and will distort any timing you collect.
- **Benchmark in steady state.** Quote `lateSteady tok/s` from ≥ 250-token runs; anything shorter measures warmup and capture, not the framework.

---

## Design History (ADRs)

The framework's architecture is documented in the repository's consolidated `ADRs/` directory (with rule-by-rule developer references under `docs/`):

- **Core DSP Engine:** **ADR 0061** (*DynamicShapePlan execution engine*, consolidating 0061, 0066, 0079, 0080, 0081, 0082, 0084, 0089, 0093, 0094, 0103, 0144, 0145, 0152, 0153) and **ADR 0051** (DSP diagnostics).
- **Op IR, Lowering & Delegation:** **ADR 0141** (*KernelSpec IR, lowering, and admission*), **ADR 0159** (*Delegation backends*: oneDNN, cuDNN, MIOpen, ACL, NNAPI, Accelerate), and **ADR 0179** (*Numerics and declared ULP bounds*).
- **Lowering Backends:** **ADR 0071** (Triton + PGO), **ADR 0175** (NVRTC & PTX), **ADR 0110** (Vulkan meta-backend & Tier-0/1/2 disk caches), **ADR 0160** (Level Zero), **ADR 0185** (MLX), **ADR 0085** (CPU MLIR), **ADR 0098** (OpenVINO), **ADR 0072** (TPU / PJRT), **ADR 0088** (Hexagon).
- **Runtime & Serving:** **ADR 0073** (self-contained SDX runtime SDK), **ADR 0065** (memory management), and **ADR 0096** (LLM generation pipeline & decode paths).

---

## See Also

- [DSP Engine Internals (Conceptual & Code)](./dsp-internals.md) — tiered JIT model, `GraphNodePhase` state machine, Java-to-C++ code walkthrough (`PlanDefinition`, `NativeDynamicShapePlan`, `GraphBackend`, `BakedExtentDeclaration`, `DynamicOutputResizer`)
- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md) — `KernelExpr` / `TensorOp` IR, `ExprLaneTable` & `TensorLaneTable`, `RowDispatch`, central admission (`ADMIT` vs. `NOT_ADMITTED`), mixed segments, FP64 legalization, and `KernelArtifactStore`
- [DSP Lowering & Delegation Backends](./dsp-backends.md) — full matrix of all 13 `kEngine*` lanes, 21 `GraphExecutionMode` codes, hardware replay handles, and runtime routing controls
- [Hardware Backends](../backends/hardware-backends) — silicon-to-backend alignment matrix, Vulkan cross-vendor meta-backend, and published OS/arch release lanes
- [DSP Execution Engine](./dsp) — deep reference: graph optimizer passes and controls, buffer coloring tiers, op timing tracker, SDX runtime SDK C API and language bindings, full configuration tables
- [GPU and CPU Setup](../../config/gpu-cpu) — Maven/Gradle backend switching and verification
- [SameDiff Execution and Inference](./execution) — the `sd.output()` API surface
- [SameDiff Overview](./overview) — graph model, variable types, training
- [LLM & VLM Stack](../../deeplearning4j/llm/overview) — the generation pipeline built on DSP
- [CUDA Backend](../backends/cuda) — GPU memory management, multi-GPU setup
- [Memory and Workspaces](../../core-concepts/memory-and-workspaces) — workspace scopes and GPU memory reuse
