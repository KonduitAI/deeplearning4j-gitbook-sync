---
title: DSP Execution Engine
description: Complete guide to the Dynamic Shape Plan execution engine — compiled graph runtime with CUDA graph capture/replay, Triton/NVRTC/PTX JIT, 26-pass optimizer, and multi-backend dispatch
---

# DSP Execution Engine

The Dynamic Shape Plan (DSP) engine is the compiled graph execution runtime introduced in DL4J 1.0.0-rewrite. For the architectural and code-level deep dives, see:

- [DSP Framework Overview](./dsp-framework.md) — end-to-end map of the five DSP layers, state management, and `DSP_DIAG`
- [DSP Engine Internals (Conceptual & Code)](./dsp-internals.md) — tiered JIT lifecycle, Java → JNI → C++ code walkthrough, `PlanDefinition`, `GraphBackend`, and hardware replay
- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md) — `KernelExpr` / `TensorOp` primitives, Meta Emitter lane tables, multi-lowering resolution, and `KernelArtifactStore`
- [DSP Lowering & Delegation Backends](./dsp-backends.md) — complete catalog of all 13 `kEngine*` lowering & delegation lanes and all `GraphExecutionMode` codes

This page is the reference for the 26-pass graph optimizer, Java API, buffer coloring tiers, op timing tracker, configuration tables, and the standalone SDX runtime SDK.

> **Classifier requirement:** DSP's core features — graph compilation, shape freezing, hardware graph/command-buffer capture and replay (`CUDA_GRAPHS`, `VULKAN`, `METAL`, `LEVEL_ZERO`), buffer coloring, and the 26-pass optimizer — work with the **base** backend classifier. On-device JIT kernel fusion (`TRITON`, `NVRTC_JIT`, `PTX_JIT`, Triton CPU, MLIR) requires the **`-compile` classifier** on the respective backend. Without it, JIT modes fall back to hardware graph replay or `SLOT_BY_SLOT`. See [Backend Classifiers & `-compile` Variants](../backends/classifiers.md) for details.

## Overview

Before DSP, executing a SameDiff graph meant traversing the graph node by node on every call, dispatching each operation through the op registry, and paying full kernel launch overhead for every operation. For large transformer models with hundreds of operations per forward pass, this launch tax dominates latency at batch size 1.

DSP changes this model. The first time a SameDiff graph is executed, DSP compiles it into a `DynamicShapePlan`: a flat, ordered sequence of "slots" keyed by input shape signature. After a short warmup phase that learns concrete intermediate tensor shapes, DSP freezes the shapes, lowers segments through `KernelSpec` (compiled lanes or vendor delegation backends), captures hardware replay units (CUDA graphs, Vulkan command buffers, Level Zero mutable command lists, PJRT executables, Hexagon command lists, or MLX graph evaluation on Apple Silicon), and replays them with near-zero host launch overhead.

The same compilation and plan-caching pipeline powers NVIDIA CUDA, AMD ROCm (via ZLUDA), the cross-vendor **Vulkan** GPU meta-backend (NVIDIA, AMD, Intel, Broadcom V3D on Raspberry Pi 4B/5, Android Adreno/Mali/Tensor, Apple MoltenVK), Apple Silicon Metal/MLX, Intel Level Zero, x86_64/ARM64 CPUs (oneDNN, OpenVINO, ArmCompute, NNAPI, Triton CPU), Google Cloud TPUs, and Qualcomm Hexagon NPUs.

### Why Compilation Matters

A compiled plan has several advantages over interpreted execution:

- **Reduced launch overhead.** Each kernel launch from Java costs 5–50 µs. A 200-op transformer graph accumulates 1–10 ms of pure overhead per forward pass. CUDA graph replay collapses all 200 launches to a single call costing under 10 µs.
- **Constant memory pointers.** Once shapes are frozen, buffer addresses do not change between calls. The CUDA graph can be captured with baked-in pointers and replayed without pointer fixup.
- **Graph-level optimization.** The 26-pass optimizer (described below) operates on the full graph and performs cross-op fusions — attention fusion, horizontal QKV projection fusion, algebraic simplifications — that are impossible to apply op-by-op at runtime.
- **JIT specialization.** The Triton, NVRTC, and PTX JIT backends generate kernel code specialized to the exact shapes and data layouts of the compiled plan, enabling further micro-optimizations.

---

## Plan Lifecycle

A `DynamicShapePlan` progresses through four phases. The active phase governs which execution path is taken on each call.

```
WARMUP  →  SHAPES_FROZEN  →  CUDA_GRAPH_CAPTURED  →  REPLAYING
```

### Phase 1: WARMUP

During warmup, DSP executes the graph slot by slot — one operation at a time — using the standard ND4J op dispatch. The purpose of warmup is to observe the concrete output shape of every intermediate tensor for the given input shapes. Each slot records its output shape and stores it in the plan's shape table.

The `DynamicShapePlanExecutor` maintains one execution stream per thread (`tl_dspExecutionStream`) plus a secondary stream for "gap" ops (`tl_dspGapStream`) — operations that fall outside the captured region and must continue running via normal dispatch even after capture.

Warmup ends after the configured number of warmup iterations (default: 1). With dynamic batch sizes, warmup may be repeated for each unique input shape signature.

### Phase 2: SHAPES_FROZEN

After warmup, the plan calls `sdxFreezeShapes()`. At this point, all intermediate buffer allocations are finalized. Buffers are pre-allocated at their frozen sizes and their device pointers are recorded. The plan verifies that subsequent calls supply inputs whose shapes match the frozen shape signature. If an input arrives with a different shape, DSP falls back to slot-by-slot execution for that call.

Variable states also transition: every slot moves from `WARMUP` to `FROZEN` state. The `PlanIntrospection` API can be used to inspect the shape table at this point.

### Phase 3: CUDA_GRAPH_CAPTURED

With shapes frozen and pointers stable, DSP initiates CUDA graph capture using `cudaStreamBeginCapture()`. It then replays the slot sequence in capture mode — each op records its GPU work into the capture stream rather than executing immediately. At the end of capture, `cudaStreamEndCapture()` yields a `cudaGraph_t`, which is then instantiated into a `cudaGraphExec_t` for later replay.

Non-CUDA backends perform an equivalent step: HIP records a `hipGraph_t`, Metal records a `MTLCommandBuffer`, Vulkan records a `VkCommandBuffer`, and Level Zero records a `ze_command_list_t`.

Slots that cannot participate in capture (e.g., operations involving CPU-side conditional logic or ops not yet supported by the backend's capture mechanism) are marked as `GAP` nodes. Gap slots continue to execute via `tl_dspGapStream` during replay.

### Phase 4: REPLAYING

Once a valid captured graph exists, all subsequent calls enter replay mode. The executor calls `cudaGraphLaunch(graphExec, stream)` — a single API call that kicks off the entire forward pass — and waits for completion. The per-thread `argTableStable` fast path skips pointer-stability checks when all input pointers are confirmed stable, shaving a further few microseconds per call.

Slot states in replay: `FROZEN` slots that are inside the captured region transition to `REPLAYING`. Gap slots remain in their own state and continue to be dispatched individually.

### Slot States

| State | Meaning |
|---|---|
| `UNINITIALIZED` | Slot has been defined but warmup has not yet run |
| `WARMUP` | Actively executing during warmup phase |
| `FROZEN` | Shape recorded; buffer allocated; pointer stable |
| `CAPTURING` | Inside a CUDA/HIP/Vulkan graph capture |
| `REPLAYING` | Being replayed via captured graph |
| `EVICTED` | Plan was evicted from cache; slot must be re-warmed |

### Graph Node Phases

Each node in the compiled plan carries a phase tag that the executor uses to decide how to dispatch it:

| Node Phase | Dispatch Method |
|---|---|
| `SLOT_BY_SLOT` | Standard ND4J op dispatch (warmup and gap ops) |
| `CAPTURED` | Included in CUDA/backend graph capture; replayed atomically |
| `GAP` | Op excluded from capture; runs via gap stream each call |
| `TRITON` | Dispatched to Triton JIT kernel; participates in captured graph via pre-compiled PTX |

---

## Graph Optimizer

Before building the execution plan, DSP runs a 26-pass optimizer over the SameDiff graph. Passes are organized into three outer iterations, allowing earlier simplifications to expose new opportunities for later passes.

The optimizer is configurable:
- Skip individual passes: `-Dnd4j.optimizer.skip=PassName` (comma-separated for multiple)
- Log applied rewrites: `-Dnd4j.optimizer.logApplied=true`

### Pass List

**Pass 1 — Dead Code Elimination (`UnusedFunctionOptimizations`)**  
Removes ops whose outputs are not consumed by any requested output or by any op that transitively feeds a requested output. On large models with optional diagnostic branches, this can remove 10–20% of nodes before any other pass runs.

**Pass 2 — Constant Propagation (`ConstantFunctionOptimizations`)**  
Evaluates ops whose all inputs are constants at compile time. The computed result is folded into a new `CONSTANT` node and the original op is removed. Shape computations on static inputs are almost always eliminated here.

**Pass 3 — Broadcast Elimination and Commutative Canonicalization (`BroadcastEliminationOptimizations`)**  
Removes unnecessary explicit broadcast ops when the underlying kernel already handles broadcasting natively. Also canonicalizes commutative ops (e.g., swapping operands so the larger tensor is always the first argument) to maximize cache reuse.

**Pass 4 — Reassociation and Double Transpose Elimination (`ReorderingOptimizations`)**  
Reassociates chains of associative operations to minimize intermediate allocations. Eliminates `transpose(transpose(x))` → `x` and `transpose(x)` immediately followed by an op that accepts a transposed-input flag (e.g., `mmul(transpose(A), B)` → `mmul(A, B, transposeA=true)`).

**Pass 5 — Algebraic Identities (`AlgebraicOptimizations`)**  
Rewrites:
- `add(x, 0)` → `x`
- `mul(x, 1)` → `x`
- `mul(x, 0)` → `zeros_like(x)`
- `sqrt(square(x))` → `abs(x)`
- `pow(x, 0.5)` → `sqrt(x)`
- `log(1)` → `0`

**Pass 6 — Peephole Simplifications (`PeepholeOptimizations`)**  
Handles composite patterns:
- `relu(relu(x))` → `relu(x)` (idempotency)
- `log(exp(x))` → `x`
- `exp(log(x))` → `x`
- `neg(neg(x))` → `x`
- `abs(abs(x))` → `abs(x)`

**Pass 7 — Arithmetic Chain Folding (`ArithmeticChainOptimizations`)**  
Collapses chains of adds or multiplies involving constants into a single op:
- `add(add(x, c1), c2)` → `add(x, c1+c2)`
- `mul(mul(x, c1), c2)` → `mul(x, c1*c2)`
- `add(mul(x, c1), mul(x, c2))` → `mul(x, c1+c2)`

This is particularly effective after constant propagation exposes scalar constants in weight scaling paths.

**Pass 8 — Strength Reduction (`StrengthReductionOptimizations`)**  
Replaces expensive ops with cheaper equivalents:
- `pow(x, 2)` → `square(x)` (avoids the general pow kernel)
- `div(x, c)` → `mul(x, 1.0/c)` (multiplication is faster than division on most hardware)
- `pow(x, 0.5)` → `sqrt(x)`
- `pow(x, -1)` → `reciprocal(x)`

**Pass 9 — Identity Removal (`IdentityFunctionOptimizations`)**  
Removes `identity(x)` nodes that are sometimes inserted by the graph-building API or by import pipelines. Replaces all consumer edges with direct references to the identity's input.

**Pass 10 — Concat/Split Simplification (`ConcatSplitOptimizations`)**  
- `split(concat(a, b), axis=N, numSplits=2)` → `[a, b]` when the split exactly inverts the concat.
- `concat([x])` → `x` when concatenating a single tensor.
- `split(x, axis=N, numSplits=1)` → `[x]`.

**Pass 11 — Constant-Condition Select/Where (`SelectWhereOptimizations`)**  
When the condition tensor of a `select` or `where` op is a compile-time constant, replaces the entire op with the statically-chosen branch.

**Pass 12 — Redundancy Elimination (`RedundancyEliminationOptimizations`)**  
Removes duplicate computations that are not caught by CSE (pass 14) because they have distinct node identities in the graph. Specifically handles patterns from model import where the same subexpression may be emitted multiple times for different output consumers.

**Pass 13 — Shape Constant Folding (`ShapeFunctionOptimizations`)**  
Evaluates shape-query ops (`shape_of`, `rank`, `size_at`) whose inputs have statically known shapes, replacing them with constant integers. This often enables pass 2 (constant propagation) to eliminate further downstream computations on shapes.

**Pass 14 — Common Subexpression Elimination (`CommonSubexpressionElimination`)**  
Detects identical subgraphs (same op type, same inputs in the same order, same attributes) and merges them into a single node, redirecting all consumers to the merged output. Effective for attention masks, positional encodings, and layer norm statistics that are computed once but referenced in multiple branches.

**Pass 15 — Attention Fusion (`AttentionFusionOptimizations`)**  
The key pass for transformer acceleration. Detects the attention computation pattern:

```
scores = matmul(Q, transpose(K)) * scale
weights = softmax(scores)
output = matmul(weights, V)
```

and replaces it with a single `dot_product_attention_v2` op. On CUDA, this maps to FlashAttention or cuDNN fused attention, reducing memory traffic from O(N²) to O(N) in the sequence length. **This pass must run before HorizontalFusion (pass 16)** because horizontal fusion may merge the Q, K, V matmuls before attention fusion has a chance to detect the pattern.

**Pass 16 — Horizontal Fusion (`HorizontalFusionOptimizations`)**  
Detects parallel matmul chains that share a common input — most commonly the fused QKV projection in transformer self-attention:

```
Q = matmul(x, Wq)
K = matmul(x, Wk)
V = matmul(x, Wv)
```

These are fused into a single batched matmul against the stacked weight matrix `[Wq | Wk | Wv]`, followed by a slice to recover Q, K, and V. On Ampere and later GPUs, a single large GEMM achieves much higher FLOP utilization than three separate smaller GEMMs.

**Passes 17–26 — Additional Fusions and Specializations**  
The remaining passes include:
- Normalization fusion (fusing adjacent layer norm components into a single kernel)
- Gated delta network fusion (for architectures using gated linear units)
- Quantization optimization (folding quantization scale/zero-point constants and fusing dequant + op + requant)
- Further platform-specific strength reductions and memory layout canonicalization

---

## GPU JIT Compilation

When the execution mode includes JIT (Triton, NVRTC, or PTX), DSP groups consecutive element-compatible ops into fused kernel segments and compiles them into a single GPU kernel. Fusion eliminates redundant reads and writes of intermediate tensors.

> **Note:** All JIT features in this section require the `-compile` classifier. With the base classifier, DSP still runs the graph optimizer and captures CUDA graphs, but JIT kernel fusion is unavailable. Use `-Djavacpp.platform.extension=-compile` with `-platform` artifacts or add the `-compile` classifier explicitly.

### Kernel Segment Types

The `TritonIRBuilder` classifies each op into one of the following segment categories, used to determine fusion eligibility:

| Category | Examples |
|---|---|
| `ELEMENTWISE` | relu, add, mul, exp, log, sigmoid, tanh, cast |
| `MATMUL` | mmul, gemm, dot |
| `REDUCTION` | sum, mean, max, min, norm2 |
| `NORMALIZATION` | layer_norm, batch_norm, rms_norm |
| `ATTENTION` | dot_product_attention_v2, flash_attention |
| `GATHER` | gather, embedding_lookup |
| `SCATTER` | scatter_add, scatter_nd |
| `SLICE` | slice, strided_slice, gather_nd |
| `TILE` | tile, broadcast_to |
| `CONCAT` | concat |
| `SPLIT` | split |
| `SHAPE_MANIPULATION` | reshape, transpose, squeeze, unsqueeze |
| `CONV` | conv2d, depthwise_conv2d, conv_transpose |
| `IMAGE2COL` | im2col, col2im |

Consecutive ELEMENTWISE ops are always fusible. REDUCTION, NORMALIZATION, and ATTENTION ops form their own segment boundaries.

### Triton JIT Backend

Triton (MLIR-based GPU compiler) is the highest-fidelity JIT backend. It generates correct, highly optimized kernels for the full range of segment types.

`TritonIRBuilder` decomposes the fused segment into a sequence of Triton IR operations, then hands the IR to `TritonTargetDispatch` which selects the appropriate compilation target:

| Hardware | Target |
|---|---|
| NVIDIA GPUs | NVIDIA PTX (via Triton's LLVM NVPTX backend) |
| AMD GPUs | AMD AMDGCN (via Triton's LLVM AMDGPU backend) |
| Intel GPUs | Intel SPIR-V (via Triton's LLVM SPIR-V backend) |

A background precompilation thread compiles Triton kernels during warmup, so compiled kernels are ready before the CUDA graph capture begins. This avoids any JIT stall on the first post-warmup call.

`FusionScoring` heuristics evaluate whether fusing a group of ops will yield a net benefit: they estimate the memory-bandwidth savings from eliminating intermediates against the register pressure cost of the larger fused kernel. Groups that score below a threshold are left unfused.

### NVRTC JIT Backend

NVRTC (NVIDIA Runtime Compilation) compiles CUDA C++ source code at runtime using the NVRTC library bundled with the CUDA toolkit.

The NVRTC backend:
1. Generates a CUDA C++ translation unit from the fused segment's slot list.
2. Calls `nvrtcCompileProgram()` with architecture flags matching the active GPU's compute capability.
3. Extracts PTX from the compilation result via `nvrtcGetPTX()`.
4. Loads the PTX with `cuModuleLoadDataEx()` and retrieves the kernel entry point.

NVRTC produces code equivalent to Triton for ELEMENTWISE segments but is generally less effective for MATMUL and REDUCTION segments, where Triton's tiling and pipeline scheduling logic produces better code. NVRTC serves as the fallback when Triton is unavailable.

### PTX Backend

The PTX backend generates PTX assembly text directly via string templates, bypassing any higher-level compilation step. This gives the fastest compile time (usually under 1 ms for small elementwise kernels) at the cost of lower code quality for complex segments.

PTX assembly is loaded directly via `cuModuleLoadDataEx()`. The PTX backend is mainly used for simple elementwise fusions where template-generated PTX is already near-optimal, and as the final JIT fallback when neither Triton nor NVRTC are available.

### JIT Fallback Order

On CUDA hardware:
```
Triton  →  NVRTC  →  PTX  →  CUDA Graphs (no JIT)  →  slot-by-slot
```

---

## Multi-Backend Dispatch

DSP supports 21 `GraphExecutionMode` codes (including 2 deprecated reserved codes), covering NVIDIA CUDA, cross-vendor Vulkan GPUs, Apple Silicon Metal/MLX, Intel Level Zero, AMD ROCm (via ZLUDA), x86_64/ARM64 CPU graph backends, Google Cloud TPU, Qualcomm Hexagon, and diagnostic/portable replay modes. See [DSP Framework Overview](./dsp-framework) for how these modes connect to `KernelSpec` lowering and delegation backends, and [Hardware Backends](../backends/hardware-backends) for the full silicon-to-backend matrix.

### GraphExecutionMode Enum

| Value | Native Code | Description |
|---|---|---|
| `AUTO` | 0 | Automatic backend selection per segment (default) |
| `SLOT_BY_SLOT` | 1 | Execute each op individually inside the plan; no fusion, no graph capture (correctness baseline) |
| `CUDA_GRAPHS` | 2 | CUDA graph capture + replay (maps to CPU graph replay backends on non-CUDA builds) |
| `NVRTC_JIT` | 3 | NVRTC CUDA C++ JIT compilation + graph replay (maps to `TRITON` on non-CUDA builds) |
| `PTX_JIT` | 4 | PTX template JIT compilation + graph replay (fast compile; maps to `TRITON` on non-CUDA builds) |
| `TRITON` | 5 | Triton MLIR backend (TTIR → TTGIR → LLVM → PTX on CUDA/ZLUDA; also Triton CPU) |
| `MLX` | 6 | Apple Silicon MLX graph backend |
| `ARM_HYBRID` | 7 | ARM multi-backend placement policy (places islands across NNAPI, ArmCompute, and CPU graph backends) |
| `NNAPI` | 8 | Strict Android NNAPI lowering (API 27+; fails closed on unsupported ops) |
| `HIP_GRAPHS` *(deprecated)* | 9 | Reserved legacy code; AMD GPUs run via `nd4j-zluda-12.9-platform` or `nd4j-vulkan-platform` |
| `LEVEL_ZERO` | 10 | Intel Level Zero mutable command list replay (Intel Arc / Xe GPUs) |
| `VULKAN` | 11 | Cross-vendor Vulkan compute command-buffer replay & SPIR-V/MLIR (NVIDIA, AMD, Intel, Broadcom V3D Pi, Adreno/Mali/Tensor, MoltenVK) |
| `METAL` | 12 | Apple Silicon Metal indirect command buffer (ICB) replay |
| `TPU` | 13 | Google Cloud TPU StableHLO compilation and replay via PJRT C API |
| `HEXAGON` | 14 | Qualcomm Hexagon-MLIR NPU compilation + TCM/HVX command-list replay |
| `OPENVINO` | 15 | OpenVINO CPU graph backend (Snippets JIT + BRGEMM) |
| `TVM` *(deprecated)* | 16 | Removed; use `TRITON` (Triton CPU) instead |
| `EMULATED_REPLAY` | 17 | Slot-by-slot execution that walks the full replay lifecycle & diagnostics (CPU and GPU) |
| `SHAPE_INFERENCE_ONLY` | 18 | Propagate and allocate output shapes without launching compute kernels |
| `PORTABLE_REPLAY` | 19 | Recorder-backed hardware/functional replay without selecting Triton/NVRTC/PTX compilers |
| `ONEDNN` | 20 | Strict oneDNN Graph mode (fails closed on unsupported ops) |

### AUTO Fallback Chains

When `AUTO` is selected, DSP probes available hardware and compiled lanes to choose the best mode per segment:

**On CUDA / ZLUDA builds:**
```
TRITON  →  NVRTC_JIT  →  PTX_JIT  →  CUDA_GRAPHS  →  SLOT_BY_SLOT
```

**On CPU / non-CUDA builds:**
```
TRITON (CPU)  →  MLX  →  ONEDNN  →  OPENVINO  →  ArmCompute  →  NNAPI  →  ARM_HYBRID  →  MLIR CPU  →  SLOT_BY_SLOT
```

**On dedicated cross-vendor / accelerator builds:**
- `nd4j-vulkan-platform`: `VULKAN` (SPIR-V / MLIR compute command-buffer replay across NVIDIA, AMD, Intel, Broadcom V3D, Adreno/Mali/Tensor, MoltenVK)
- `nd4j-metal`: `METAL` (Metal ICB) / `MLX`
- `nd4j-levelzero-platform`: `LEVEL_ZERO` (mutable command lists)
- `nd4j-tpu`: `TPU` (PJRT / StableHLO)
- `nd4j-hexagon`: `HEXAGON` (Hexagon-MLIR / QNN)

### Backend Implementations

Each backend provides a `GraphReplayHandle` implementation that wraps the platform's captured-graph replay API:

| Backend Class | Platform API |
|---|---|
| `CudaGraphReplayHandle` | `cudaGraphExec_t` / `cudaGraphLaunch()` |
| `HipGraphReplayHandle` | `hipGraphExec_t` / `hipGraphLaunch()` |
| `MetalReplayHandle` | `MTLCommandBuffer` / `[buffer commit]` |
| `VulkanReplayHandle` | `VkCommandBuffer` / `vkQueueSubmit()` |
| `LevelZeroReplayHandle` | `ze_command_list_t` / `zeCommandQueueExecuteCommandLists()` |
| `TpuReplayHandle` | XLA executable replay |
| `HexagonReplayHandle` | Qualcomm FastRPC handle |

CPU-side graph backends that provide op fusion without captured replay:

| Backend Class | Library |
|---|---|
| `OneDnnGraphBackend` | Intel oneDNN graph API |
| `AclGraphBackend` | ARM Compute Library graph mode |
| `MlxGraphBackend` | Apple MLX compute graph |
| `MlirCpuGraphBackend` | MLIR CPU dialects (Linalg, Vector, SCF) |
| `ArmHybridGraphBackend` | Mixed Cortex + Mali dispatch |
| `NnapiGraphBackend` | Android NNAPI model compilation |
| `OpenVinoGraphBackend` | OpenVINO CompiledModel |

### NativePlanCache

The native layer maintains an LRU plan cache (`NativePlanCache`) keyed on a content-based hash:

```
key = hash(outputSetHash, phShapeContentHash, phCount, graphExecutionMode, threadId)
```

`outputSetHash` encodes which output variables are requested. `phShapeContentHash` encodes the shapes of all placeholder inputs. Together these two hash components mean that different output sets or different input shapes produce different cache entries, each with their own warmup and captured graph.

Eviction uses a dual policy:
- **Count cap**: when the number of cached plans exceeds the configured maximum, the least-recently-used plan is evicted.
- **Memory budget**: when total plan memory exceeds a configurable fraction of available device memory, plans are evicted until the memory usage drops below the budget.

On eviction, all slot states for the evicted plan revert to `EVICTED`, triggering re-warmup on the next call.

---

## Java API Reference

### DynamicShapePlanCompiler

`DynamicShapePlanCompiler` converts a `ForwardExecutionDAG` into a `DynamicShapePlan`. You do not call this directly during normal inference — DSP invokes it automatically the first time you call `sd.output()` with DSP enabled. It is useful to call explicitly when you want to pre-compile the plan at startup.

**Compilation pipeline:**
1. Filter ops: remove dead nodes (applies optimizer first if enabled)
2. Build external input index maps: assign integer indices to placeholder variables
3. Assign slot indices: give each surviving node a sequential slot index
4. Build input wiring: record which slot's output each slot reads
5. Liveness analysis: determine the last step at which each slot's output is needed
6. Build `releaseAtStep` table: encode when each intermediate buffer can be freed
7. Pre-allocate `OpContext` pool: create a pool of reusable op execution contexts

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.dsp.DynamicShapePlanCompiler;
import org.nd4j.autodiff.samediff.dsp.DynamicShapePlan;

SameDiff sd = SameDiff.load(new File("model.fb"), true);

// Explicitly pre-compile the plan for a given input shape
DynamicShapePlanCompiler compiler = new DynamicShapePlanCompiler(sd);
DynamicShapePlan plan = compiler.compile(
    List.of("softmax"),           // requested outputs
    Map.of("input", new long[]{1, 768})  // placeholder shape hints
);
```

### DynamicShapePlanExecutor

`DynamicShapePlanExecutor` drives the full lifecycle. It owns the plan-phase state machine and selects the appropriate dispatch path (warmup, slot-by-slot, capture, or replay) for each call.

```java
import org.nd4j.autodiff.samediff.dsp.DynamicShapePlanExecutor;
import org.nd4j.linalg.api.ndarray.INDArray;

// The executor is normally created and managed by SameDiff internally.
// Access it for direct control:
DynamicShapePlanExecutor executor = sd.getDspExecutor();

// Run a forward pass; internally selects the correct phase dispatch
Map<String, INDArray> result = executor.execute(
    Map.of("input", inputTensor),
    List.of("softmax")
);
```

Key internal fields (useful for diagnostics):
- `tl_dspExecutionStream` — per-thread CUDA stream used for main execution
- `tl_dspGapStream` — per-thread stream for gap ops
- `argTableStable` — boolean fast path: when true, skips pointer-stability verification on replay

### PlanIntrospection

`PlanIntrospection` provides read-only access to the compiled plan's internal structure. Use it to verify compilation results or to diagnose unexpected fallbacks.

```java
import org.nd4j.autodiff.samediff.dsp.PlanIntrospection;

PlanIntrospection intro = sd.getDspExecutor().getIntrospection();

int slotCount = intro.getSlotCount();
System.out.println("Compiled slot count: " + slotCount);

for (int i = 0; i < slotCount; i++) {
    String state     = intro.getSlotState(i);       // e.g., "REPLAYING"
    int[] wiring     = intro.getInputWiring(i);     // slot indices of inputs
    int[] liveness   = intro.getLivenessRange(i);   // [firstStep, lastStep]

    System.out.printf("Slot %3d  state=%-12s  inputs=%s  live=%d..%d%n",
        i, state, Arrays.toString(wiring), liveness[0], liveness[1]);
}
```

### DspDiagnostics

`DspDiagnostics` provides structured performance and correctness diagnostics across 20 categories. It can emit a full JSON report for offline analysis.

```java
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics;
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics.Category;
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics.Level;

DspDiagnostics diag = sd.getDspExecutor().getDiagnostics();

// Enable specific categories at the desired verbosity level
diag.enable(Category.COMPILE,      Level.DETAILED);
diag.enable(Category.EXECUTE,      Level.SUMMARY);
diag.enable(Category.GRAPH_REPLAY, Level.FULL);
diag.enable(Category.MEMORY,       Level.SUMMARY);

// Run some inference
sd.output(Map.of("input", testBatch), "softmax");

// Print a JSON report to stdout or a file
String json = diag.toJson();
System.out.println(json);
Files.writeString(Path.of("dsp_report.json"), json);
```

Available diagnostic categories: `COMPILE`, `EXECUTE`, `MEMORY`, `GRAPH_REPLAY`, `JIT`, `OPTIMIZER`, `CACHE`, `WARMUP`, `CAPTURE`, `LIVENESS`, `WIRING`, `SHAPES`, `GAPS`, `TENSOR_PARALLEL`, `PIPELINE_PARALLEL`, `SLOT_STATE`, `FALLBACK`, `STREAM`, `POINTER`, `LATENCY`.

### DspDebugger

`DspDebugger` enables interactive step-by-step execution for diagnosing numerical issues or unexpected behavior. It inserts breakpoints at specified slot indices and pauses execution so you can inspect intermediate tensor values.

```java
import org.nd4j.autodiff.samediff.dsp.DspDebugger;

DspDebugger dbg = new DspDebugger(sd);

// Set a breakpoint at slot 42
dbg.addBreakpoint(42, slot -> {
    System.out.println("At slot " + slot.getIndex()
        + " (" + slot.getVariableName() + "): "
        + slot.getValue().shapeInfoToString());
    // Inspect value:
    System.out.println(slot.getValue());
});

// Execute with debugger active (forces SLOT_BY_SLOT mode)
Map<String, INDArray> result = dbg.execute(
    Map.of("input", testBatch),
    List.of("softmax")
);
```

---

## Disk Cache and Diagnostics

### DspPlanDiskCache

Compiled plans are serialized to disk so that the warmup and JIT compilation costs are paid only once across JVM restarts. The disk cache uses FNV-1a hashing for cache key construction.

**Cache location:** `~/.kompile/cache/dsp/`  
**Cache version:** `DSP_VERSION=5` (cache entries from older versions are automatically invalidated)  
**Write protocol:** Atomic temp-file + `Files.move(ATOMIC_MOVE)` to prevent corrupt entries on crash.

```java
// Enable/disable disk cache (enabled by default when nd4j-cuda is present)
// -Dnd4j.dsp.planCache.diskEnabled=true|false

// The cache location can be overridden:
// -Dnd4j.dsp.planCache.dir=/path/to/custom/cache

// Check cache hit/miss via diagnostics
DspDiagnostics diag = sd.getDspExecutor().getDiagnostics();
diag.enable(Category.CACHE, Level.SUMMARY);
String report = diag.toJson();
// Look for "cacheHit": true/false in the report
```

Cache entries are keyed on the same content hash used by `NativePlanCache`:
```
hash(outputSetHash + phShapeContentHash + phCount + graphExecutionMode + threadId)
```

When a disk-cached plan is loaded, the executor skips warmup and proceeds directly to the CUDA graph capture phase (if CUDA is available and the shapes match).

### NativePlanCache

The in-process native cache is separate from the disk cache. It is an LRU cache with:
- Maximum entry count (configurable; default varies by available GPU memory)
- Memory budget: combined size of all cached plans must stay below a fraction of device memory

When device memory is tight (e.g., running multiple models concurrently), the memory-budget eviction policy takes precedence and can evict plans even if the count cap has not been reached.

---

## Parallel Execution

DSP includes native support for both tensor parallelism and pipeline parallelism, allowing large models to span multiple GPUs.

### Tensor Parallelism

Tensor parallelism splits individual weight matrices across GPUs. For a linear layer with weight matrix W, `ColumnParallelLinear` shards W along the column dimension across N GPUs, so each GPU holds W[:,k/N:(k+1)/N]. `RowParallelLinear` shards along the row dimension.

Each GPU computes a partial result and an all-reduce collective synchronizes the results.

```java
import org.nd4j.autodiff.samediff.dsp.parallel.TensorParallelConfig;
import org.nd4j.autodiff.samediff.dsp.parallel.TensorParallelRunner;

TensorParallelConfig config = TensorParallelConfig.builder()
    .numDevices(4)          // spread across 4 GPUs
    .useNccl(true)          // use NCCL for all-reduce
    .build();

TensorParallelRunner runner = new TensorParallelRunner(sd, config);
Map<String, INDArray> result = runner.execute(
    Map.of("input", inputBatch),
    List.of("logits")
);
```

The `CollectiveCommunicator` interface abstracts the all-reduce communication:
- `LocalCollectiveCommunicator` — uses shared CPU memory for multi-GPU machines where all GPUs have NVLink or are on the same PCIe root complex
- `NcclCommunicator` — uses NCCL for higher-throughput all-reduce, required for multi-node configurations

### Pipeline Parallelism

Pipeline parallelism partitions model layers across GPUs. Each GPU holds a "stage" of the model. Micro-batches are interleaved through the pipeline to maintain GPU utilization.

```java
import org.nd4j.autodiff.samediff.dsp.parallel.PipelineParallelRunner;

PipelineParallelRunner pipeline = PipelineParallelRunner.builder()
    .model(sd)
    .numStages(4)                       // 4 GPUs, one stage each
    .microBatchSize(8)                  // split each batch into micro-batches of 8
    .interleave(true)                   // 1F1B interleaved schedule
    .build();

Map<String, INDArray> result = pipeline.execute(
    Map.of("input", largeBatch),
    List.of("logits")
);
```

With `interleave=true`, `PipelineParallelRunner` uses a 1F1B (one-forward-one-backward) schedule for training or a fill-and-drain schedule for inference, keeping all stages occupied with different micro-batches simultaneously.

---

## DSP Runtime SDK (SDX C ABI)

> **New to SDX?** Read the full **[SDX Runtime: Architecture, C ABI, Mobile & AOT Guide](./sdx-mobile-aot.md)** for a complete conceptual overview, native `SdxTextSession` LLM generation with L1/L3 KV prefix caching, offline compilation (`SdxModelCompiler`), GraalVM AOT (`sdx-aot`), and Android/iOS packaging.

The SDX Runtime SDK exposes a stable C ABI defined in `libnd4j/include/dsp/runtime/dsp_runtime_c.h` (`SDX_RUNTIME_ABI_VERSION = 1`). Both the JVM-free standalone libraries (`libsdx_cpu`, `libsdx_cuda`, built with `-DSD_BUILD_SDX_STANDALONE=ON`) and the monolithic backend libraries (`libnd4jcpu`, `libnd4jcuda`, `libnd4jvulkan`, etc.) export the exact same `sdx*` symbols.

All options and report structs use a sized-struct pattern for forward ABI compatibility: the first member is `uint32_t struct_size`, which the caller sets to `sizeof(the_struct)`. The runtime checks this field and zero-initializes any trailing fields added in later revisions.

### C API Lifecycle

```c
#include "dsp_runtime_c.h"
#include <stdio.h>

// 1. Create the process-level SDX runtime
sdx_runtime_options_t rt_opts = {
    .struct_size = sizeof(sdx_runtime_options_t)
};
sdx_runtime_t* runtime = NULL;
sdx_status_t status = sdxCreateRuntime(&rt_opts, &runtime);

// 2. Load a portable .sdz / SDX bundle with backend & AOT policy
sdx_model_options_t model_opts = {
    .struct_size = sizeof(sdx_model_options_t),
    .backend = SDX_BACKEND_AUTO,
    .strict_backend = 0,
    .allow_runtime_jit = 0, // 0 enforces strict AOT (no on-device codegen)
    .gpu_target = SDX_GPU_TARGET_AUTO,
    .device_compilation_cache_directory = "/var/cache/myapp/sdx"
};
sdx_model_t* model = NULL;
status = sdxLoadBundle(runtime, "/path/to/model.sdz", &model_opts, &model);

// 3. Create an inference context (one per concurrent thread; bind_model_parameters=1
//    binds bundle weights internally so public inputs are placeholders only)
const char* requested_outputs[] = { "softmax" };
sdx_context_options_t ctx_opts = {
    .struct_size = sizeof(sdx_context_options_t),
    .bind_model_parameters = 1
};
sdx_context_t* ctx = NULL;
status = sdxCreateContextWithOptions(model, requested_outputs, 1, &ctx_opts, &ctx);

// 4. Bind placeholder inputs and execute (runtime-allocated outputs handle dynamic shapes)
int64_t input_shape[] = { 1, 768 };
sdx_tensor_view_t input_tensor = {
    .data = myFloatBuffer,
    .shape = input_shape,
    .rank = 2,
    .dtype = 9, // FLOAT32
    .bytes = 1 * 768 * sizeof(float),
    .device_type = SDX_DEVICE_HOST,
    .device_id = -1
};
sdx_run_options_t run_opts = {
    .struct_size = sizeof(sdx_run_options_t),
    .backend = SDX_BACKEND_AUTO,
    .strict_signature = 1,
    .gpu_target = SDX_GPU_TARGET_AUTO
};
status = sdxRunAllocating(ctx, &input_tensor, 1, &run_opts);

// 5. Borrow output tensor and inspect execution telemetry
sdx_tensor_view_t output_tensor = {0};
sdxGetOutputTensor(ctx, 0, &output_tensor);

sdx_execution_report_t report = { .struct_size = sizeof(sdx_execution_report_t) };
sdxGetExecutionReport(ctx, &report);
printf("Applied backend: %d, Fallback: %d, Phase: %d, Runs: %d, Time: %.2f ms\n",
       report.applied_backend, report.used_fallback,
       report.plan_phase, report.execution_count,
       report.execution_time_ns / 1e6);

// 6. Tear down strictly in reverse order (contexts/sessions -> models -> runtime)
sdxDestroyContext(ctx);
sdxUnloadModel(model);
sdxDestroyRuntime(runtime);
```

### `sdx_execution_report_t` Fields

| Field | Type | Description |
|---|---|---|
| `struct_size` | `uint32_t` | Sized-struct discriminator (`sizeof(sdx_execution_report_t)`) |
| `requested_backend` | `int32_t` | Requested `sdx_backend_t` ordinal |
| `applied_backend` | `int32_t` | Actual `sdx_backend_t` read back from the plan after execution |
| `status_code` | `int32_t` | Status code from the last execution |
| `used_fallback` | `int32_t` | `0` = requested/optimal path in force, `1` = fallback observed, `-1` = unknown (not yet run) |
| `execution_time_ns` | `uint64_t` | Elapsed execution time in nanoseconds |
| `requested_gpu_target` / `applied_gpu_target` | `int32_t` | Requested and applied `sdx_gpu_target_t` ordinals |
| `plan_phase` | `int32_t` | `0` = `SLOT_BY_SLOT` (warmup), `1` = `SHAPES_FROZEN`, `2` = `REPLAYING`, `3` = `REPLAY_BLOCKED` |
| `execution_count` | `int32_t` | Total executions completed on this context |

### Shape Control & Input-Contract Discovery Functions

```c
// Discover public inputs and outputs (weights are excluded when bind_model_parameters=1)
int32_t num_inputs = sdxGetNumInputs(ctx);
const char* input0_name = sdxGetInputName(ctx, 0);

// Mark an external input index as VARIABLE (same shape, changing value -> D2D staging)
// or PLACEHOLDER (changing value and potentially shape -> H2D sync) before first sdxRun()
sdxMarkInputVariable(ctx, 0);
sdxMarkInputPlaceholder(ctx, 1);

// Freeze shapes explicitly after warmup (enables graph capture and argTableStable fast path)
sdxFreezeShapes(ctx);

// Query the current plan phase (0=warmup, 1=shapes_frozen, 2=replaying, 3=replay_blocked)
int32_t phase = sdxGetPlanPhase(ctx);
```

### Language Bindings (`libnd4j/include/dsp/runtime/bindings/`)

All six official wrappers expose the full `SDX_RUNTIME_ABI_VERSION = 1` surface over `dsp_runtime_c.h`:

- **Java (`org.nd4j.dsp.runtime.SdxRuntime` & `SdxTextSession` in `nd4j-sdx`):** Canonical JavaCPP binding; supports both direct `TensorView` execution (no `nd4j-api` dependency) and `ctx.runNd4j(inputs, outputs)` when ND4J `INDArray`s are present.
- **Kotlin (`KotlinSdxRuntime`):** Thin Kotlin `.use { ... }` facade over `nd4j-sdx` for Android and JVM.
- **Python (`ctypes` + `numpy.ndarray`):** Direct NumPy execution plus `python/sdx_sdk_runner.py` for serving `.sdz` bundles over **REST** (binary `NPZ`) and **gRPC** (`bytes+shape+dtype`).
- **Rust (`sdx_runtime`):** Safe RAII FFI crate (`standalone` feature links `libsdx_*` directly with no JVM).
- **Swift (`SdxRuntime`):** C ABI / XCFramework binding for macOS and iOS (Metal/MLX).
- **C#:** `.NET` P/Invoke wrapper with `IDisposable` RAII teardown.

For complete runnable examples in Java, Kotlin, Swift, Rust, Python, C#, and WebAssembly — plus native `SdxTextSession` LLM streaming and L1/L3 KV prefix caching — see:

- **[SDX Runtime: Architecture, C ABI, Mobile & AOT](./sdx-mobile-aot.md)**
- **[Standalone SDX Runtime & GraalVM Native Image Walkthrough](../../examples/sdx-mobile-and-native-image.md)**

---

## Configuration Reference

All DSP behaviors are controlled via JVM system properties, environment variables, or the `DspConfig` builder API.

### Core Execution

| Property | Default | Description |
|---|---|---|
| `-Dnd4j.dsp.enabled` | `true` | Enable DSP compilation. Set `false` to fall back to the legacy InferenceSession executor. |
| `-Dnd4j.dsp.executionMode` | `AUTO` | Override the `GraphExecutionMode`. Accepts mode names (`TRITON`, `CUDA_GRAPHS`, `SLOT_BY_SLOT`, etc.) or integer IDs. |
| `-Dnd4j.dsp.warmupIterations` | `1` | Number of slot-by-slot warmup iterations before shape freeze. Increase if input shapes vary across the first few calls. |
| `-Dnd4j.dsp.argTableStable` | `true` | Enable the pointer-stability fast path on replay. Disable only when input buffer addresses change between calls. |
| `-Dnd4j.dsp.gapStreamEnabled` | `true` | Enable the separate gap stream. Disable to route gap ops to the main execution stream (simpler but may serialize with captured graph). |

### Graph Optimizer

| Property | Default | Description |
|---|---|---|
| `-Dnd4j.optimizer.skip` | _(none)_ | Comma-separated list of optimizer pass class names to skip. Example: `AttentionFusionOptimizations,HorizontalFusionOptimizations` |
| `-Dnd4j.optimizer.logApplied` | `false` | Log each rewrite rule application (op before → after) to the SLF4J logger at DEBUG level. |
| `-Dnd4j.optimizer.maxIterations` | `3` | Number of outer optimization iterations. Increase to allow more fixpoint convergence at the cost of compile time. |
| `-Dnd4j.optimizer.enabled` | `true` | Enable the graph optimizer entirely. Set `false` to disable all 26 passes. |

### JIT Compilation

| Property | Default | Description |
|---|---|---|
| `-Dnd4j.dsp.jit.tritonEnabled` | `true` | Enable the Triton JIT backend. |
| `-Dnd4j.dsp.jit.nvrtcEnabled` | `true` | Enable the NVRTC JIT backend. |
| `-Dnd4j.dsp.jit.ptxEnabled` | `true` | Enable the PTX string-template JIT backend. |
| `-Dnd4j.dsp.jit.backgroundCompile` | `true` | Compile Triton kernels on a background thread during warmup. |
| `-Dnd4j.dsp.jit.fusionScoreThreshold` | `0.5` | Minimum FusionScoring score to apply a fusion. Lower values fuse more aggressively; higher values are more conservative. |

### Disk Cache

| Property | Default | Description |
|---|---|---|
| `-Dnd4j.dsp.planCache.diskEnabled` | `true` | Enable serializing compiled plans to disk. |
| `-Dnd4j.dsp.planCache.dir` | `~/.kompile/cache/dsp/` | Directory for disk-cached plans. |
| `-Dnd4j.dsp.planCache.maxEntries` | `64` | Maximum number of plans to retain on disk. |
| `-Dnd4j.dsp.planCache.version` | `5` | Cache format version. Do not change; used for automatic invalidation. |

### Native Plan Cache

| Property | Default | Description |
|---|---|---|
| `-Dnd4j.dsp.nativeCache.maxCount` | `32` | Maximum number of plans in the in-process LRU cache. |
| `-Dnd4j.dsp.nativeCache.memoryBudgetFraction` | `0.25` | Maximum fraction of device memory that in-process cached plans may consume. |

### Diagnostics

| Property | Default | Description |
|---|---|---|
| `-Dnd4j.dsp.diagnostics.enabled` | `false` | Enable the `DspDiagnostics` subsystem. |
| `-Dnd4j.dsp.diagnostics.categories` | _(all)_ | Comma-separated list of `DspDiagnostics.Category` names to enable. |
| `-Dnd4j.dsp.diagnostics.level` | `SUMMARY` | Default verbosity level (`SUMMARY`, `DETAILED`, or `FULL`). |
| `-Dnd4j.dsp.diagnostics.jsonOutput` | _(none)_ | Path to write the JSON diagnostic report on JVM exit. |

### Parallel Execution

| Property | Default | Description |
|---|---|---|
| `-Dnd4j.dsp.tensorParallel.numDevices` | `1` | Number of GPUs for tensor parallelism. `1` disables tensor parallelism. |
| `-Dnd4j.dsp.tensorParallel.useNccl` | `true` | Use NCCL for all-reduce collectives. Set `false` to use `LocalCollectiveCommunicator` (shared memory). |
| `-Dnd4j.dsp.pipelineParallel.numStages` | `1` | Number of pipeline stages. `1` disables pipeline parallelism. |
| `-Dnd4j.dsp.pipelineParallel.microBatchSize` | `8` | Micro-batch size for pipeline interleaving. |

---

## Graph Optimizer — User Controls (ADR 0100)

The graph optimizer described earlier in this page runs automatically during `DynamicShapePlanCompiler.compile()`. This section covers the user-facing properties for controlling, diagnosing, and tuning it.

### Enabling and Disabling

```sh
# Disable the optimizer entirely (runs zero passes; fastest compilation, slowest inference)
-Dnd4j.optimizer.enabled=false

# Re-enable explicitly (default)
-Dnd4j.optimizer.enabled=true
```

Disabling the optimizer is the fastest way to determine whether an optimizer pass is responsible for a numerical regression or a functional breakage: if the problem disappears with the optimizer disabled, binary-search the pass list to isolate the culprit.

### Skipping Individual Passes

Use `-Dnd4j.optimizer.skip` with a comma-separated list of pass class names:

```sh
# Skip only the attention fusion pass (useful if it misdetects your custom attention variant)
-Dnd4j.optimizer.skip=AttentionFusionOptimizations

# Skip multiple passes
-Dnd4j.optimizer.skip=AttentionFusionOptimizations,HorizontalFusionOptimizations

# Skip all fusion passes while keeping simplification passes active
-Dnd4j.optimizer.skip=AttentionFusionOptimizations,HorizontalFusionOptimizations,MatMulChainOptimizations,ActivationFusionOptimizations,NormalizationFusionOptimizations,GatedDeltaNetFusionOptimizations,LinearFusionOptimizations
```

**Complete list of pass names** (use these exact strings with `-Dnd4j.optimizer.skip`):

| Category | Pass Name |
|---|---|
| Simplification | `UnusedFunctionOptimizations` |
| Simplification | `ConstantFunctionOptimizations` |
| Simplification | `BroadcastEliminationOptimizations` |
| Simplification | `ReorderingOptimizations` |
| Simplification | `AlgebraicOptimizations` |
| Simplification | `PeepholeOptimizations` |
| Simplification | `ArithmeticChainOptimizations` |
| Simplification | `StrengthReductionOptimizations` |
| Simplification | `IdentityFunctionOptimizations` |
| Simplification | `ConcatSplitOptimizations` |
| Simplification | `SelectWhereOptimizations` |
| Simplification | `RedundancyEliminationOptimizations` |
| Simplification | `ShapeFunctionOptimizations` |
| Simplification | `CommonSubexpressionElimination` |
| Fusion | `AttentionFusionOptimizations` |
| Fusion | `HorizontalFusionOptimizations` |
| Fusion | `MatMulChainOptimizations` |
| Fusion | `ActivationFusionOptimizations` |
| Fusion | `NormalizationFusionOptimizations` |
| Fusion | `GatedDeltaNetFusionOptimizations` |
| Fusion | `LinearFusionOptimizations` |
| Backend/Quant | `RematerializationOptimizations` |
| Backend/Quant | `QuantizationOptimizations` |
| Backend/Quant | `CuDNNFunctionOptimizations` |

### FP16 Weight Pre-Casting

```sh
# Pre-cast all FLOAT32 weights to FLOAT16 during optimization
-Dnd4j.optimizer.fp16=true
```

When enabled, the `QuantizationOptimizations` pass casts constant weight tensors to FP16 before the plan is compiled. This reduces GPU memory usage for weight storage and allows FP16 GEMM kernels to run without runtime casts. Only enable this if your model was trained with mixed precision or you have validated that FP16 inference accuracy is acceptable.

### Iteration Count

```sh
# Allow up to 5 fixpoint iterations (default is 3)
-Dnd4j.optimizer.maxIterations=5
```

The optimizer runs up to `maxIterations` rounds. It stops early if no pass made a change in the most recent iteration. Increasing this value allows cross-pass opportunities that emerge in later rounds (e.g., a fusion pass exposing a new constant-folding opportunity in the next round) at the cost of longer compile time.

### Diagnosing Optimizer Regressions

If you observe a numerical discrepancy or a correctness bug after upgrading and suspect the optimizer:

```sh
# Step 1: verify the optimizer is responsible
-Dnd4j.optimizer.enabled=false

# Step 2: re-enable and log every rewrite applied
-Dnd4j.optimizer.enabled=true -Dnd4j.optimizer.logApplied=true

# Step 3: binary-search passes with -Dnd4j.optimizer.skip
# (start with fusion passes, then move to simplification passes)
-Dnd4j.optimizer.skip=AttentionFusionOptimizations,HorizontalFusionOptimizations
```

With `-Dnd4j.optimizer.logApplied=true`, each pass logs its rewrites at DEBUG level via SLF4J, showing the before and after for every op that was transformed. Pipe this output to a file and search for the op that changed unexpectedly.

---

## Buffer Coloring, Pooling, and Passivation (ADR 0094)

DSP's buffer coloring system is a three-tier memory optimization that reduces peak GPU memory usage — sometimes dramatically — by reusing physical buffers across the slots of a compiled plan and across multiple plans. For how DSP plan lifecycle memory (including capture workspaces, graph-baked address pins, and passivation) interacts with `CudaMemoryPool`, `VulkanMemoryPool`, and multi-device OOM failover, see **[Memory Pools, Multi-Device Failover & DSP Plan Lifecycle Memory](../../core-concepts/memory-pools-failover-and-dsp-lifecycle.md)**.

### Why It Matters

A 1000-slot compiled plan (typical for a 28-layer LLM) naively allocates one dedicated GPU buffer per slot. Most of those buffers have non-overlapping lifetimes: slot 50's output is consumed and dead before slot 200 produces anything. Without coloring, you pay for all 1000 allocations simultaneously even though at most a few dozen are live at any point.

Buffer coloring assigns multiple slots to the same physical buffer when their live ranges do not overlap — analogous to register allocation in a compiler. Combined with a cross-plan buffer pool and a passivation mechanism that releases inactive plan memory under pressure, the three tiers together reduce peak memory far below the naive allocation total.

### Tier 1: Buffer Coloring (Within a Plan)

After shape freezing (`SHAPES_FROZEN`), DSP runs a greedy interval-graph coloring algorithm over all eligible slots:

- Slots are grouped by `(shape, dtype, device)` — only same-footprint slots can share a buffer.
- Within each group, slots are sorted by their `producerStep`. Two slots get the same "color" only if their live ranges do not overlap.
- Slots that are view parents, requested outputs, or view children are excluded from coloring to preserve correctness.

The result: instead of N buffers, DSP allocates at most `numColors` buffers for the colored group. For large LLMs this typically reduces intermediate buffer count by 5–10x.

### Tier 2: Buffer Pool (Across Plans)

Released buffers from one plan go into a per-device pool keyed by `(numElements, dtype)`. When another plan needs a buffer of the same shape, it acquires it from the pool at zero allocation cost:

```
Plan A (prefill) releases [1024 × FLOAT] → pool
Plan B (decode)  acquires [1024 × FLOAT] ← pool   (zero cudaMalloc)
```

The pool is thread-safe and device-local. You do not interact with it directly; it operates automatically whenever DSP releases or acquires intermediate buffers.

### Tier 3: Passivation (Under Memory Pressure)

When the native plan cache is under memory pressure (too many plans or total cached memory exceeds the budget fraction), the cache passivates least-recently-used plans before fully evicting them:

1. **Passivation**: GPU intermediate buffers are released back to the pool; the plan's structural metadata (slots, wiring, shapes) stays in CPU heap (~10–50 MB). The plan remains in cache.
2. **Reactivation**: On the next cache hit for a passivated plan, buffers are re-acquired from the pool and warmup re-runs if needed.
3. **Full eviction**: Only occurs if passivation and pool trimming are insufficient.

This means a large set of plans can coexist in the cache without holding their full GPU allocation simultaneously — only the currently-executing plan needs its buffers.

### Inspecting Coloring Results

Use `DspHandle` to inspect the coloring outcome for a compiled plan:

```java
import org.nd4j.autodiff.samediff.execution.DspHandle;

DspHandle handle = sd.getDspExecutor().getDspHandle();

boolean coloringApplied   = handle.bufferColoringApplied();
int     numColors         = handle.bufferColoringNumColors();
long    bytesSaved        = handle.bufferColoringBytesSaved();

System.out.printf("Coloring: applied=%b, colors=%d, saved=%,d bytes%n",
    coloringApplied, numColors, bytesSaved);

// Per-slot color assignment
for (int i = 0; i < slotCount; i++) {
    int color = handle.slotColor(i);   // -1 if slot is not colored
    System.out.printf("Slot %3d → color %d%n", i, color);
}

// Cross-plan pool stats (static, per device)
int deviceId = 0;
long pooledBytes = DspHandle.bufferPoolPooledBytes(deviceId);
int  pooledCount = DspHandle.bufferPoolPooledCount(deviceId);
long totalReused = DspHandle.bufferPoolTotalReused(deviceId);

System.out.printf("Pool: %,d bytes in %d buffers, %,d total reuses%n",
    pooledBytes, pooledCount, totalReused);
```

### Diagnostics via DspDiagnostics

Enable the `COLORING` category in `DspDiagnostics` to log coloring events:

```java
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics;
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics.Category;
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics.Level;

DspDiagnostics diag = sd.getDspExecutor().getDiagnostics();
diag.enable(Category.COLORING, Level.SUMMARY);
diag.enable(Category.MEMORY,   Level.SUMMARY);

// Run inference to trigger coloring
sd.output(Map.of("input", testBatch), "logits");

System.out.println(diag.toJson());
// Output includes: COLORING_COMPUTE_DONE (slots→colors, MB saved),
//                  COLORING_APPLY_DONE, POOL_ACQUIRE/RELEASE, CACHE_PASSIVATE
```

---

## Op Execution Timing Tracker (ADR 0092)

`OpTimingTracker` provides low-overhead, always-available timing of individual ND4J operations. Unlike the existing `GraphProfile` system (which requires a full graph execution context), `OpTimingTracker` works for any op execution — both inside SameDiff graphs and standalone `Nd4j.*` calls.

### Enabling Timing

```java
import org.nd4j.nativeblas.NativeOps;
import org.nd4j.linalg.factory.Nd4j;

NativeOps ops = Nd4j.getNativeOps();

// Simple mode: total time per op only (lowest overhead)
ops.setOpTimingEnabled(1, 0);

// Detailed mode: per-phase timing (validation, shape calc, helper exec, native exec)
ops.setOpTimingEnabled(1, 1);   // second arg = 1 for detailed

// Trace mode: detailed + Chrome Trace JSON timeline events
ops.setOpTimingEnabledWithTrace(1);

// Disable
ops.setOpTimingEnabled(0, 0);
```

### Timing Phases

In detailed mode, each op's time is broken down into:

| Phase | What It Measures |
|-------|-----------------|
| `VALIDATION` | Input validation, argument checking, datatype checks |
| `SHAPE_CALC` | Output shape inference |
| `MEMORY_ALLOC` | Output array allocation |
| `HELPER_CHECK` | Platform helper `isUsable()` probe (oneDNN, cuDNN) |
| `HELPER_EXEC` | Platform helper execution |
| `NATIVE_EXEC` | Native C++ implementation execution |
| `TOTAL` | End-to-end wall-clock time |

### Viewing Results

```java
// Aggregate ring buffer into statistics (call before printing)
ops.flushOpTiming();

// Print top N ops by total time
ops.printOpTimingStats(20);

// Per-phase breakdown for a specific op
ops.printOpTimingBreakdown("mmul");
ops.printOpTimingBreakdown("conv2d");

// Logarithmic histogram (24 buckets) for a specific op
ops.printOpTimingHistogram("conv2d");

// Per-thread statistics (useful for parallel workloads)
ops.printOpTimingThreadStats();

// Reset accumulated data
ops.resetOpTiming();
```

Example hotspot report:

```
=== Op Timing Hotspots (Top 10) ===
Rank  Op Name                   Calls     Total(ms)     Avg(us)  StdDev(us)   Helper%
   1  conv2d                      847       4523.40     5341.20     1234.50    94.3%
   2  matmul                     2134       2891.10     1354.80      456.20     0.0%
   3  batchnorm                   423        892.30     2109.70      789.10   100.0%
```

### Exporting

```java
// Chrome Trace JSON — open in chrome://tracing or Perfetto
ops.flushOpTiming();
ops.exportOpTimingChromeTrace("/tmp/nd4j_trace.json");

// CSV — for spreadsheet or pandas analysis
ops.exportOpTimingCSV("/tmp/timing.csv");
```

The Chrome trace shows each op as a horizontal bar (width = duration), organized by thread lane, with helper vs native execution color-coded. Open `chrome://tracing` in Chrome and load the file.

The CSV includes columns: `OpName`, `Calls`, `TotalMs`, `AvgUs`, `StdDevUs`, `MinUs`, `MaxUs`, `HelperPct`, per-phase timing columns, memory columns, and `P50Us`, `P90Us`, `P99Us` percentiles from the logarithmic histogram.

### Timing Modes Summary

| Mode | Enable Call | Phase Timing | Trace Events | Overhead |
|------|------------|--------------|--------------|----------|
| Disabled | `setOpTimingEnabled(0, 0)` | No | No | None |
| Simple | `setOpTimingEnabled(1, 0)` | No | No | Low |
| Detailed | `setOpTimingEnabled(1, 1)` | Yes | No | Medium |
| Trace | `setOpTimingEnabledWithTrace(1)` | Yes | Yes | Higher |

### Complete Profiling Workflow

```java
// 1. Warm up first (avoids JIT / cache effects skewing results)
for (int i = 0; i < 10; i++) {
    sd.output(Map.of("input", batch), "logits");
}

// 2. Reset and enable detailed timing
ops.resetOpTiming();
ops.setOpTimingEnabled(1, 1);

// 3. Run the workload to profile
for (int i = 0; i < 100; i++) {
    sd.output(Map.of("input", batch), "logits");

    // Flush periodically — ring buffer holds 8192 entries
    if (i % 20 == 0) {
        ops.flushOpTiming();
    }
}

// 4. Final flush and analysis
ops.flushOpTiming();
ops.printOpTimingStats(20);
ops.printOpTimingBreakdown("mmul");

// 5. Export for deeper analysis
ops.exportOpTimingChromeTrace("/tmp/trace.json");
ops.exportOpTimingCSV("/tmp/timing.csv");

// 6. Disable
ops.setOpTimingEnabled(0, 0);
```

### Phase Interpretation

| Phase High | Consider... |
|------------|-------------|
| `VALIDATION` | Simplifying input shapes or reducing input count |
| `MEMORY_ALLOC` | Pre-allocating output arrays or using workspaces |
| `HELPER_EXEC` | Platform helper is active — check if it is actually faster than native with `-Dnd4j.helpers.allowHelpers=false` baseline |
| `NATIVE_EXEC` | The actual kernel — expected to dominate for large ops |

### Ring Buffer Considerations

The tracker uses a fixed-size ring buffer (8192 entries). For long-running workloads, call `ops.flushOpTiming()` periodically — if more than 8192 ops execute between flushes, the oldest entries are overwritten without being aggregated.

---

## See Also

- [DSP Framework Overview](./dsp-framework.md) — end-to-end map of the whole framework: architecture layers, state management, DSP_DIAG diagnostics, multi-device execution, validation tooling
- [DSP Engine Internals (Conceptual & Code)](./dsp-internals.md) — tiered JIT lifecycle and Java-to-C++ code walkthrough
- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md) — Meta Emitter architecture, `KernelExpr`/`TensorOp` IR, and multi-lowering resolution
- [DSP Lowering & Delegation Backends](./dsp-backends.md) — all 13 `kEngine*` lanes, delegation backends, and `GraphExecutionMode` reference
- [SameDiff Execution and Inference](./execution) — standard `sd.output()` / `sd.exec()` API without DSP
- [SameDiff Overview](./overview) — define-and-run graph model, variable types, training
- [CUDA Backend](../backends/cuda) — GPU memory management, multi-GPU setup, cuDNN
- [CPU Backend](../backends/cpu) — AVX tuning, BLAS configuration, threading
- [Memory and Workspaces](../../core-concepts/memory-and-workspaces) — workspace scopes, GPU memory reuse
