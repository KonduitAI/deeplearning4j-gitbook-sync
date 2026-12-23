---
title: DSP Lowering & Delegation Backends
description: Complete catalog of all 13 KernelSpec engine lanes, GraphExecutionMode codes, compiled GPU/CPU/NPU lowering backends, vendor delegation backends, and hardware replay handles in DL4J 1.0.0-rewrite.
---

# DSP Lowering & Delegation Backends

DSP lowers SameDiff graphs across **13 registered KernelSpec engine lanes** (`libnd4j/include/graph/kernelspec/KernelExprEmitter.h`) plus **6 hardware/portable replay implementations** (`libnd4j/include/graph/GraphReplayHandle.h`). Every backend plugs into the same `NativeDynamicShapePlan` + `GraphBackendResolver` architecture described in [DSP Engine Internals](./dsp-internals.md) and [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md).

---

## 1. Complete Engine Matrix (All 13 `kEngine*` Lanes)

| Engine ID (`KernelExprEmitter.h`) | `LaneKind` | Target Hardware | Target IR / Runtime | `GraphExecutionMode` (Code) | Disk Artifact Cache | Hardware Replay |
|---|---|---|---|---|---|---|
| `triton` (`kEngineTriton`) | `LOWERING` | NVIDIA CUDA, AMD ROCm (via ZLUDA), Intel XPU (Level Zero) | TTIR MLIR → CUBIN / HSACO / SPIR-V | `TRITON` (`5`) | Triton kernel cache | CUDA Graphs (gap ops + fused kernels) |
| `nvrtc` (`kEngineNvrtc`) | `LOWERING` | NVIDIA CUDA | CUDA C → CUBIN via NVRTC | `NVRTC_JIT` (`3`) | `JitArtifactDiskCache` (`nvrtc`) | CUDA Graphs |
| `ptx` (`kEnginePtx`) | `LOWERING` | NVIDIA CUDA | PTX assembly → SASS via CUDA driver | `PTX_JIT` (`4`) | Driver compute cache + `nvrtc-ptx-libm` | CUDA Graphs |
| `vulkan` (`kEngineVulkan`) | `LOWERING` | Cross-vendor GPU (NVIDIA, AMD, Intel, Android Adreno/Mali, Raspberry Pi V3D) | MLIR → SPIR-V (`SHADER` flavor) → `VkPipeline` | `VULKAN` (`11`) | `VulkanSpirvDiskCache` (T1) + `VulkanPipelineCache` (T2) | Vulkan command buffer replay |
| `levelzero` (`kEngineLevelZero`) | `LOWERING` | Intel Arc / Xe-LP / Xe-HPG / Xe-HPC GPUs | Shared MLIR → SPIR-V (`KERNEL` flavor) → `zeModule` (+ Intel Triton lane) | `LEVELZERO` (`10`) | `KernelArtifactStore` SPIR-V tier | Level Zero mutable command list |
| `mlx` (`kEngineMlx`) | `LOWERING` | Apple Silicon Metal, CPU, CUDA | MLX lazy graph + exact `mx::fast::{metal,cuda}_kernel` | `MLX` (`6`), `METAL` (`12`) | MLX runtime/metal cache | MLX graph evaluation |
| `cpu_mlir` (`kEngineCpuMlir`) | `LOWERING` | x86_64 / ARM64 CPU | MLIR (`linalg`/`scf`/`arith`) → LLVM 18+ ORC JIT | *(via `AUTO` CPU chain / eager helper)* | In-process `MLIREngine` cache | — |
| `stablehlo` (`kEngineStableHlo`) | `LOWERING` | Google Cloud TPU (+ PJRT CPU Oracle) | StableHLO MLIR → `PJRT_Client_Compile` | `TPU` (`13`) | Shape-keyed `TpuReplayHandle` | PJRT executable replay |
| `hexagon` (`kEngineHexagon`) | `LOWERING` | Qualcomm Hexagon NPU (HVX / HTP) | `hexagon-mlir` → `libhexagon_mlir_runtime.so` | `HEXAGON` (`14`) | — | `HexagonReplayHandle` command list |
| `openvino` (`kEngineOpenVino`) | `DELEGATION` | Intel / ARM CPU | OpenVINO opset13 (~200 ops) → `ov::CompiledModel` | `OPENVINO` (`15`) | `KernelArtifactStore` (`openvino_model`) | Interleaved `ov::InferRequest` islands |
| `onednn_graph` (`kEngineOneDnnGraph`) | `DELEGATION` | x86_64 / ARM64 CPU | oneDNN 3.8.1 Graph API | `ONEDNN` (`20`) | oneDNN primitive cache | Compiled partition execution |
| `acl` (`kEngineAcl`) | `DELEGATION` | ARM64 CPU (NEON / SVE) | ARM Compute Library (validated via vendor `validate()`) | `ARM_HYBRID` (`7`) | — | Hybrid functional replay |
| `nnapi` (`kEngineNnapi`) | `DELEGATION` | Android NPU / GPU / DSP | Android Neural Networks API | `NNAPI` (`8`), `ARM_HYBRID` (`7`) | Pinned NNAPI compilation | Delegated NNAPI execution |

In addition to the 13 KernelSpec graph lanes above, eager and DSP gap-op execution delegates to vendor libraries on their respective platforms (ADR 0159): **oneDNN** (CPU), **cuDNN** (NVIDIA CUDA), **MIOpen** (AMD via ZLUDA), and **Apple Accelerate** (macOS BLAS/vDSP/BNNS).

---

## 2. Compiled Lowering Lanes (`LaneKind::LOWERING`)

### 2.1 Triton (`kEngineTriton` — CUDA, AMD via ZLUDA, Intel Level Zero)
- **Implementation:** `TritonGraphBackend`, `TritonIRBuilder`, `TritonTargetDispatch`, `TritonHipDispatch` (`libnd4j/include/graph/gpu/`, ADR 0071).
- **How it works:** Fuses multi-op DSP segments into single Triton kernels by emitting TTIR with SSA value sharing so intermediate tensors stay in registers/SRAM instead of round-tripping through global memory. Uses shared `AttentionContract` (`kernelspec/AttentionContract.h`) so planner and emitter agree on attention tiling and online softmax normalization.
- **Target resolution order:** HIP (AMD via ZLUDA, in-process code-object linking via `amd_comgr`, architecture-aware wavefront width 32/64) → Level Zero (Intel) → CUDA (NVIDIA).
- **Gap ops & replay:** Non-fusible ops (e.g. cuBLAS GEMM, FlashAttention) stay in the same segment and are captured alongside compiled Triton kernels in a single CUDA Graph. Argument tables refresh on every replay with generation-counter staleness checks.
- **ZLUDA integration:** Compiles CUDA code unchanged and routes driver/runtime calls to AMD HIP or Intel Level Zero (`JZludaBackend`, priority 90, `ENGINE_ZLUDA_AMD` / `ENGINE_ZLUDA_INTEL`), pairing MIOpen/oneDNN in place of cuDNN.

### 2.2 NVRTC (`kEngineNvrtc`) & PTX (`kEnginePtx`)
- **Implementation:** `NvrtcGraphBackend`, `PtxGraphBackend`, `NvrtcKernelExprLane.h`, `JitArtifactDiskCache` (`libnd4j/include/graph/gpu/`, ADR 0175).
- **How it works:**
  - **NVRTC** emits deterministic CUDA C source directly from the Meta Emitter and compiles it to CUBIN at runtime without requiring an MLIR/Triton toolchain.
  - **PTX** emits lightweight PTX templates for fast compilation and relies on the CUDA driver's compute cache for SASS persistence, with `PtxLibmModule` supplying transcendental helpers.
- **Disk caching:** `JitArtifactDiskCache` persists compiled `.cubin` (`nvrtc`) and `.ptx` (`nvrtc-ptx-libm`) artifacts under `<ND4J_REPLAY_CACHE_DIR or ~/.ndarray/replay_cache>/jit/<engine>/`, verifying both exact source match and payload SHA-256 before loading into the driver.

### 2.3 Vulkan (`kEngineVulkan` — Cross-Vendor GPU Chip)
- **Implementation:** `VulkanDeviceManager`, `VulkanDeviceContext`, `VulkanMemoryPool`, `VulkanSegmentRecorder`, `SpirvSimtLane<SpirvFlavor::SHADER>`, `VulkanSpirvDiskCache`, `VulkanPipelineCache` (`libnd4j/include/graph/vulkan/`, ADR 0110).
- **Standalone chip design:** Vulkan is a full standalone backend (`nd4j-vulkan`) with its own device contexts, suballocating `VulkanMemoryPool` (with cross-device failover via `DeviceFailoverPolicy`), and command-buffer capture/replay. It never falls back silently to CPU/CUDA.
- **Lowering pipeline:** Lowers KernelSpec primitives through MLIR to `SHADER`-flavor SPIR-V compute shaders, with specialized tiled GEMM, Conv1D/Conv2D, Deconv, LayerNorm/RMSNorm, and attention kernels across desktop GPUs (NVIDIA, AMD, Intel) and mobile/embedded GPUs (Android Adreno/Mali, Raspberry Pi V3D).
- **FP64 legalization:** Automatically runs `VulkanF64MathExpansionPass` + `VulkanSoftFloat64Pass` (`SoftFloat64.h`) on GPUs without native `shaderFloat64`, giving exact IEEE binary64 arithmetic everywhere.
- **Three-tier disk cache:**
  - **Tier 0:** `DspPlanDiskCache` (Java plan bytes).
  - **Tier 1:** `VulkanSpirvDiskCache` (validated SPIR-V words keyed by emitter-only lowering ABI hash + `DeviceCapsKey` including float-controls masks + carrier MLIR).
  - **Tier 2:** `VulkanPipelineCache` (one persisted driver binary per `VkPipeline`, written only after driver acceptance).

### 2.4 Intel Level Zero (`kEngineLevelZero`)
- **Implementation:** `LevelZeroLaneAdmission`, `LevelZeroSimtLane` (`SpirvSimtLane<SpirvFlavor::KERNEL>`), `LevelZeroReplayHandle` (`libnd4j/include/graph/levelzero/`, ADR 0160).
- **Chip build:** Built as a chip (`-DSD_CPU=ON -DSD_LEVEL_ZERO=ON`), sharing the `SpirvSimtLane<Flavor>` and `SpirvMetadataLane<Flavor>` lowering stack with Vulkan (`SHADER` vs. `KERNEL` flavor) plus an Intel Triton lane.
- **Claim-based device tiers:** Classifies GPUs by driver capability claims (`levelzero:xe-lp`, `xe-hpg`, `xe-hpc`, plus `-ftz` variants) rather than hardcoded PCI IDs, and applies `FP64_SOFT_EXACT` on non-FP64 tiers (`xe-lp`, `xe-hpg`).

### 2.5 MLX (`kEngineMlx` — Apple Silicon Metal, CPU & CUDA)
- **Implementation:** `MlxGraphBackend`, `MlxExprLane`, `MlxKernelRegion` (`libnd4j/include/graph/mlx/`, ADR 0185).
- **Apple GPU mode:** Both `GraphExecutionMode.MLX` (`6`) and `GraphExecutionMode.METAL` (`12`) resolve to `MlxGraphBackend` (replacing the deprecated hand-coded ICB scaffold).
- **Exact ordered regions (`MlxKernelRegion`):** Because generic GPU reductions regroup floating-point additions, MLX routes association-sensitive folds, scans, affine recurrences, and bounded loops through four exact strategies depending on device class and extent:
  - `UNROLL` (extent ≤ 16, any device)
  - `HOST_SCAN` / `HOST_STAGED` (longer folds/scans/loops on CPU streams)
  - `DEVICE_KERNEL` (`mx::fast::metal_kernel` / `mx::fast::cuda_kernel` printed directly from the central `KernelExpr` graph with contraction disabled: `#pragma METAL fp contract(off)` / `__fadd_rn`, `__fmul_rn`, `__fmaf_rn`)
- **Numerics:** Keeps `DOUBLE` in float64 end-to-end on CPU/CUDA, enforces `ND4J_MLX_TF32=false` by default with a startup self-check, and uses bit-ordered float comparisons on Metal to survive subnormal flushing.

### 2.6 CPU MLIR (`kEngineCpuMlir`)
- **Implementation:** `MlirCpuGraphBackend`, `MLIREngine` (`libnd4j/include/mlir/runtime/MLIREngine.h`, ADR 0085).
- **How it works:** Enabled via `-DHELPERS_mlir=ON` (pinned LLVM 18+ toolchain). Lowers KernelSpec rows directly through `dispatchSlot` and `emitDispatchRange` to LLVM IR and executes native machine code via LLVM ORC JIT. The old per-op SD dialect was deleted; eager `PlatformHelper` registration is derived automatically from `kernelspec::eagerRowsAdmittedOnLane(kEngineCpuMlir, ...)`.

### 2.7 TPU — StableHLO over PJRT (`kEngineStableHlo`)
- **Implementation:** `JTpuBackend`, `TpuExecutioner`, `TpuReplayHandle`, StableHLO KernelSpec lane (`nd4j-tpu`, `libnd4j/include/graph/`, ADR 0072).
- **How it works:** Lowers DSP segments directly from `KernelExpr` / `KernelSpec` to StableHLO MLIR, compiles via `PJRT_Client_Compile`, and caches one immutable executable per boundary-shape signature in `TpuReplayHandle` (`GraphExecutionMode.TPU = 13`). Never links or preloads `libtpu.so`, and never silently falls back to CPU numerics.
- **PJRT CPU Oracle:** Setting `-Dnd4j.environment.pjrtCpuPlugin=/path/to/pjrt_c_api_cpu_plugin.so` (or `ND4J_PJRT_CPU_PLUGIN`) runs the exact same StableHLO lowering and `PJRT_Client_Compile` verification locally on CPU without Cloud TPU hardware.

### 2.8 Hexagon NPU (`kEngineHexagon`)
- **Implementation:** `HexagonGraphBackend`, `HexagonIRBuilder`, `HexagonRuntimeManager`, `HexagonReplayHandle` (`GraphExecutionMode.HEXAGON = 14`, ADR 0088).
- **How it works:** Targets Qualcomm HVX/HTP via `hexagon-mlir` (loaded dynamically via `dlopen("libhexagon_mlir_runtime.so")`). Optimizes INT8/INT16 quantized inference, checks Tightly Coupled Memory (TCM, 256 KB–1 MB) working-set bounds in `canFuseSegment()`, and replays recorded command lists through `HexagonReplayHandle`.

---

## 3. Delegation Backends (`LaneKind::DELEGATION`, ADR 0159)

Delegation backends hand ops or subgraphs directly to vendor libraries using derived registration (`DelegationBackend.h`, `DerivedDelegationHelper.h`) and central semantic regions (`NormRegion.h`, `DelegationCompletion.h`):

### 3.1 OpenVINO (`kEngineOpenVino`)
- **Implementation:** `OpenVinoGraphBackend`, `OpenVinoKernelExprLane` (`GraphExecutionMode.OPENVINO = 15`, ADR 0098).
- **Coverage & interleaving:** Maps ~200 opset13 operations on Intel and ARM CPUs. Unmapped ops split a segment into `ov::InferRequest` islands interleaved with `NativeSlotExecutor` callbacks so fusion is preserved around unsupported ops.
- **Performance & caching:** Runs in `LATENCY` mode (avoiding `THROUGHPUT` buffer duplication), shares `ov::CompiledModel` across identically structured transformer layers (`modelCache_`), marks register-pressure cut points on large fusion groups (`CompilationAuditEntry::registerPressureCuts`), supports bit-exact `StorageBitcastOp`, and persists compiled blobs under `<replay cache root>/openvino`.

### 3.2 oneDNN & oneDNN Graph (`kEngineOneDnnGraph`)
- **Implementation:** `OneDnnGraphBackend` (`GraphExecutionMode.ONEDNN = 20`) + derived eager oneDNN helpers over pinned oneDNN 3.8.1.
- **Coverage:** Fused CPU MatMul/Conv/Norm/Elementwise partitions on x86_64 (AVX2/AVX-512/AMX) and ARM64.

### 3.3 cuDNN, MIOpen, ACL, NNAPI, and Apple Accelerate
- **cuDNN (NVIDIA CUDA) & MIOpen (AMD ZLUDA):** Vendor-delegated convolutions, pooling, normalization, and attention primitives on GPU.
- **ARM Compute Library (`kEngineAcl`) & Android NNAPI (`kEngineNnapi`):** ARM CPU and Android NPU/DSP delegation, coordinated by `GraphExecutionMode.ARM_HYBRID` (`7`) or strict `GraphExecutionMode.NNAPI` (`8`).
- **Apple Accelerate:** Native macOS BLAS/vDSP/BNNS delegation.

---

## 4. `GraphExecutionMode` Complete Reference (`NativeDynamicShapePlan.h`)

| Native Code | Enum Name | Behavior |
|---:|---|---|
| `0` | `AUTO` (`GEM_AUTO`) | **Recommended default.** Selects per-artifact highest-priority `GraphBackend` per segment (respecting per-op routing rules) and captures/replays automatically. |
| `1` | `SLOT_BY_SLOT` | Diagnostic/reference interpreter: executes every `NativeSlot` individually with no fusion or graph capture. Never force in production. |
| `2` | `CUDA_GRAPHS` | CUDA Graph capture/replay only (no Triton/NVRTC/PTX fusion). |
| `3` | `NVRTC_JIT` | Force NVRTC CUDA C JIT compilation for fusible segments. |
| `4` | `PTX_JIT` | Force PTX template JIT compilation for fusible segments. |
| `5` | `TRITON` | Force Triton MLIR compilation for fusible segments. |
| `6` | `MLX` | Force MLX graph lowering (Apple Silicon Metal / CPU / CUDA). |
| `7` | `ARM_HYBRID` | Ordered ARM accelerator / ACL placement with functional replay. |
| `8` | `NNAPI` | Strict complete Android NNAPI lowering (diagnostic/qualification mode). |
| `9` | `HIP_GRAPHS` | *Reserved/removed* (AMD runs via ZLUDA); fails closed. |
| `10` | `LEVELZERO` | Intel Level Zero SPIR-V + mutable command list replay. |
| `11` | `VULKAN` | Vulkan compute SPIR-V + command buffer replay. |
| `12` | `METAL` | Apple GPU pin; shares `MLX` placement and routes through `MlxGraphBackend`. |
| `13` | `TPU` | StableHLO lowering + PJRT executable caching (TPU or PJRT CPU oracle). |
| `14` | `HEXAGON` | Hexagon-MLIR NPU compilation + command list replay. |
| `15` | `OPENVINO` | Force OpenVINO CPU graph backend. |
| `16` | `TVM` | *Deprecated/removed*; fails closed. |
| `17` | `EMULATED_REPLAY` | Slot-by-slot execution with full replay lifecycle diagnostics. |
| `18` | `SHAPE_INFERENCE_ONLY` | Runs shape pre-pass without executing kernels. |
| `19` | `PORTABLE_REPLAY` | Best executable hardware replay recorder (`ReplayCapabilityMatrix`); never selects Triton/NVRTC/PTX. |
| `20` | `ONEDNN` | Force exact oneDNN Graph lowering; unsupported ranges fail closed. |

---

## 5. Inspecting & Controlling Multi-Lowering at Runtime

### Per-Op Backend & Lane Routing (ADR 0167)

```bash
# Override backend priority order for specific ops without rebuilding
-Dnd4j.dsp.opBackendPriority="matmul=openvino,onednn_graph;layer_norm=triton,nvrtc"

# Pin specific ops to a KernelSpec lane/route (validated against registeredLaneEngineNames())
-Dnd4j.dsp.opLaneRoute="rms_norm=triton/lower"

# Enable compilation & lowering diagnostics
-Dnd4j.dsp.diagnostics=COMPILE,CAPTURE,REPLAY
-Dnd4j.dsp.diagnostics.level=detailed   # summary | detailed | full (includes IR dumps)
```

### Java Introspection & Verification

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.dsp.DspHandle;

// Inspect compiled plan segments, selected backends, and replay status
DspHandle dsp = sd.dsp();
System.out.println(dsp.summary());
```

---

## See Also

- [DSP Engine Internals](./dsp-internals.md)
- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md)
- [DSP Framework Overview](./dsp-framework.md)
- [DSP Execution Engine API Reference](./dsp.md)
- [Hardware Backends (1.0.0-rewrite)](../backends/hardware-backends.md)
