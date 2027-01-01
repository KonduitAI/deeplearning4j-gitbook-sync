---
title: KernelSpec IR, Meta Emitter & Multi-Lowering
description: Deep dive into DL4J's KernelSpec intermediate representation, the single Meta Emitter architecture (KernelExpr, TensorOp, ExprLaneTable, TensorLaneTable, RowDispatch), and multi-lowering segment resolution across 13 backend engines.
---

# KernelSpec IR, Meta Emitter & Multi-Lowering

A traditional multi-backend deep learning engine re-implements every operation (activation, reduction, normalization, matmul, scan, gather, attention) separately for CUDA, CPU, Vulkan, Metal, OpenVINO, TPU, and NPU — producing `O(ops × backends)` diverging codebases.

Deeplearning4j 1.0.0-rewrite eliminates that multiplication through **KernelSpec** (`libnd4j/include/graph/kernelspec/`, ADR 0141): **every operation is specified once in a central catalog as a composition of small, exact mathematical and tensor primitives, and every backend plugs in through a single Meta Emitter and a strict admission/lowering contract.**

> **Looking for the full op list and per-lane numbers?** See **[Operation Coverage: Native Ops vs. DSP & KernelSpec Lanes](./op-coverage.md)** for a complete breakdown of the ~1,115 native ops in `libnd4j` vs. the ~789 KernelSpec rows across all lowering and delegation lanes.

---

## 1. The Core Idea: One Op Definition, Two Backend Roles

KernelSpec draws a hard architectural line between two kinds of backends (`LaneKind` in `libnd4j/include/graph/kernelspec/LaneKind.h`):

| `LaneKind` | Role | What the Backend Supplies | What the Backend NEVER Owns |
|---|---|---|---|
| **`LaneKind::LOWERING`** | **Compiled lowering lane** (Triton, NVRTC, PTX, Vulkan SPIR-V, Level Zero SPIR-V, CPU MLIR, MLX, StableHLO/TPU, Hexagon MLIR) | Primitive lowering statements in `ExprLaneTable<Lane>` and `TensorLaneTable<Lane>`, plus `LaneTableTraits` and target compiler/loader wiring | Per-op math definitions, per-op dtype promotion logic, custom fallback guards |
| **`LaneKind::DELEGATION`** | **Vendor library delegation** (OpenVINO, oneDNN / oneDNN Graph, cuDNN, MIOpen, ACL, NNAPI, Apple Accelerate) | The vendor's own op inventory + direct translation from central semantic regions (`DelegationBackend.h`, `DerivedDelegationHelper.h`, `NormRegion.h`) | Software emulation of missing vendor ops, primitive composition, post-hoc native repair of vendor outputs |

> **Core rule (ADR 0141 / ADR 0184):** Every lowering lane emits from the **same** central `KernelSpec` program. A delegation lane translates only what its vendor library executes natively. If a lane does not admit a cell, resolution moves cleanly to the next candidate backend or native execution — never silent fallback after a runtime failure.

---

## 2. How the Meta Emitter Works

### 2.1 Conceptual Pipeline

Instead of N separate emitter frameworks (one per backend), KernelSpec has **one Meta Emitter** parameterized by a backend's registered primitive tables:

```text
SameDiff / NativeSlot (opHash, dtypes, shapes, tArgs/iArgs/bArgs)
   │
   ▼  1. Op Catalog Lookup (KernelSpec / RowDispatch)
Central KernelSpec Row
   │  Declares: input/output roles, compute/storage dtype rules,
   │  a structured KernelProgram over TensorOp tokens, and
   │  scalar KernelExpr ASTs over ExprOp tokens.
   ▼  2. Central Legalization & Rewriting (backend-independent)
   │  • Integral promotion & narrowing barriers (composeIntegralPromotionGraph)
   │  • Float-to-storage rounding barriers (STORAGE_ROUND)
   │  • Width-defined bit ops (ROTL, ROTR, MUL_HI) expanded at storage width
   │  • FTZ/subnormal-safe bit-pattern comparisons when DeviceProfile demands it
   │  • Structural tensor expansion (READ, OFFSET, BELOW, TREE_FOLD, GATHER_ROW, CLASS_POSITION)
   ▼  3. Meta Emitter Walk (emitExpr / dispatchSlot / emitDispatchRange)
   │  Walks the central AST/program ONCE, looking up each primitive in the target
   │  backend's sealed ExprLaneTable<Lane> and TensorLaneTable<Lane>.
   ▼  4. Target IR Emission (Lane-specific backend output)
   ├── Triton:    TTIR MLIR → PTX/CUBIN (CUDA), HSACO (AMD/ZLUDA), SPIR-V (Intel)
   ├── NVRTC/PTX: CUDA C / PTX → CUBIN / SASS
   ├── Vulkan:    MLIR (linalg/arith/gpu) → SPIR-V (SHADER flavor) → VkPipeline
   ├── LevelZero: MLIR (shared SpirvSimtLane) → SPIR-V (KERNEL flavor) → zeModule
   ├── CPU MLIR:  MLIR (linalg/scf/arith) → LLVM IR → LLVM ORC native machine code
   ├── MLX:       mx::array graph + exact ordered mx::fast::{metal,cuda}_kernel
   ├── TPU:       StableHLO MLIR → PJRT_Client_Compile executable
   └── Hexagon:   Hexagon MLIR → HVX/HTP command executable
```

### 2.2 The Two Primitive Vocabularies (Code Overview)

#### Tier A — Scalar Expression IR (`libnd4j/include/graph/kernelspec/KernelExpr.h`)
A dependency-free scalar expression AST authored once per op's elementwise body (or a reduction's `init` / `combine` / `finalize` triple). Core `ExprOp` tokens include:
- **Leaves:** `INPUT`, `SCALAR_PARAM` (runtime scalar argument), `CONST_F`.
- **Arithmetic & math:** `NEG`, `ABS`, `ADD`, `SUB`, `MUL`, `DIV`, `POW`, `MIN`, `MAX`, `FMOD`, `EXP`, `EXPM1`, `LOG`, `LOG1P`, `SQRT`, `TANH`, `SIN`, `COS`, `TAN`, `ASIN`, `ACOS`, `ATAN`, `ATAN2`, `SINH`, `COSH`, `ASINH`, `ACOSH`, `ATANH`, `ERF`, `ERFC`, `FLOOR`, `CEIL`, `ROUND`, `RINT`, `TRUNC`.
- **Comparisons & logic:** `CMP_LT`, `CMP_LE`, `CMP_GT`, `CMP_GE`, `CMP_EQ`, `CMP_NE`, `AND`, `OR`, `NOT`, `SELECT`.
- **Precision & bit-level contracts:**
  - `STORAGE_ROUND`: semantic barrier that narrows to the op's declared storage dtype (e.g. `HALF` / `BFLOAT16`) and widens back to the compute dtype, guaranteeing parity with native storage rounding.
  - `BITCAST`: bit-pattern reinterpretation with zero arithmetic (e.g. `__float_as_int` on NVRTC, `StorageBitcastOp` on OpenVINO).
  - `BIT_AND`, `BIT_OR`, `BIT_XOR`, `BIT_NOT`, `SHL`, `SHR`: integral two's-complement primitives.
  - `BOUNDED_LOOP`: structured per-element bounded recurrence/series loop (used for special functions like `igamma` / `igammac` without unrolling unboundedly into the graph).

**Exact Integral Promotion Contract (`KernelExpr.h`):** Under `KernelComputeType::INTEGRAL`, narrow integer types (`INT8`, `UINT8`, `INT16`, `UINT16`, `BOOL`) promote to `INT32` just like C++ operators, while `INT32`/`UINT32`/`INT64`/`UINT64` stay at their own width. Function-boundary ops (`ABS`, `MIN`, `MAX`, `DIV`, `FMOD`, `REMAINDER`) automatically narrow operands to storage width and narrow results back (preserving C++ wraparound semantics such as `INT8_MIN / -1`), rewritten centrally by `composeIntegralPromotionGraph` before any backend lane sees the AST.

#### Tier B — Tensor Primitive IR (`libnd4j/include/graph/kernelspec/KernelLaneTables.h`)
All 27 `TensorOp` tokens compose reductions, matmuls, scans, views, gathers, and normalizations from one vocabulary:

| Category | `TensorOp` Tokens |
|---|---|
| **Type & value movement** | `WIDEN`, `NARROW`, `FILL`, `BROADCAST`, `RESHAPE`, `PERMUTE`, `PAD` |
| **Indexing & selection** | `POSITIONS`, `IOTA`, `READ`, `OFFSET`, `TAKE`, `BELOW`, `PRECEDES`, `SELECT`, `WHEN` |
| **Folds, scans & contractions** | `REDUCE`, `CHUNK`, `HALVES`, `HALVING_LOOP`, `LOOP`, `PREFIX`, `CONTRACT` |
| **Whole-space normalization** | `WINDOW`, `TREE_FOLD`, `GATHER_ROW`, `CLASS_POSITION` |

Tokens where `tensorOpExpandsStructurally(op)` is true (`READ`, `OFFSET`, `BELOW`, `TREE_FOLD`, `GATHER_ROW`, `CLASS_POSITION`) can be automatically expanded by central templates (`KernelTemplates.h`) onto simpler primitives if a lane does not supply a dedicated statement for them.

### 2.3 How a Backend Registers with the Meta Emitter

Each lowering backend implements a lightweight `Lane` struct and seals two tables:

1. **`ExprLaneTable<Lane>` (`KernelExprEmitter.h`):**
   - Registers a `Statement` (`Value (*)(Lane&, const ExprStatementArgs<Value>&)`) and an `Admission` predicate (`RouteVerdict (*)(const Lane&, const ExprNode&)`) for each `ExprOp`.
   - Optionally registers a `nodePolicy(NodeStatement, NodeAdmission)` to rescope precision or disable FMA contraction (`node.noContraction`) on annotated sub-nodes.
   - Inside `emitNode()`, the Meta Emitter centrally handles:
     - Integral `STORAGE_ROUND` elision,
     - Bit-pattern float predicates on flush-to-zero (FTZ) devices (`emitPredicateOnBits`),
     - Direct dispatch of `BOUNDED_LOOP` (bypassing scalar operand rescoping),
     - Per-node precision scoping via `nodeStatement_`.
2. **`TensorLaneTable<Lane>` (`KernelLaneTables.h`):**
   - Declares how the lane handles each `TensorOp` (`emit`, `expand`, `reject`, `supply`) and which operand/accumulator dtypes `CONTRACT` covers (`covers()`).
   - Declares **`LaneTableTraits`**:
     - `declared(LaneKind::LOWERING)` or `declared(LaneKind::DELEGATION)`
     - `wholeSpace` (whole-tensor vs. per-position SIMT presentation)
     - `foldOrder` (`DEVICE_BLOCK`, `SERIAL_FMA`, library order, etc.)
     - `contractTile`, `minContractTile`, `minContractTileBytes`, `contractEmitsOutsideMatrixUnit` (matrix unit / Tensor Core / cooperative-matrix K-tile geometry)
     - `cooperativeContractLanes` (warp/subgroup cooperative GEMV tiling for low-row contractions)
     - `nativeRegions` (whether the backend can embed a native slot callback inside a compiled segment)
3. **Type-erased Registry (`RegisteredLaneTables` in `RowDispatch.h`):**
   - `registerLaneTables<Lane>(kEngineXxx, ...)` registers a `RegisteredLaneTables` record into the single process-wide `LaneTableRegistry` (`RowDispatch.cpp`), storing erased function pointers for `admit`, `admitRange`, `exprPrimitive`, `tensorPrimitive`, `traits`, `resolveMapping`, `exprDtypeDomain`, `tensorDtypeDomain`, and `vendorOpList`.
   - Every primitive reports one of four `PrimitiveTranslation` outcomes (`RowDispatch.h:2786`):
     - `TRANSLATED` — emitted directly by the lane's own statement.
     - `COMPOSED` — lowered via a central composition of simpler primitives the lane emits.
     - `SUPPLIED` — delegated to an embedded native region (only on lanes with `nativeRegions != nullptr`).
     - `NOT_TRANSLATED` — cleanly declined at admission.

---

## 3. Multi-Lowering: How DSP Selects & Lowers Segments Across Backends

DSP supports **multi-lowering**: within a single SameDiff graph (and even within a single plan), different segments can be lowered by different backends, or an op can be routed to a specific engine without recompiling the binary.

### 3.1 Per-Artifact Candidate Chain & `GraphBackendResolver`

In `GraphExecutionMode::GEM_AUTO` (the default), `NativeDynamicShapePlan` does **not** hardcode a single global backend chain. Instead, `GraphBackendResolver` (`libnd4j/include/graph/GraphBackendResolver.h`):

1. Collects all compiled-in `GraphBackend` implementations whose `isAvailable()` and `isResolvable(request)` return `true`.
2. Sorts candidates by `GraphBackend::resolutionPriority(request)` (per-artifact priority order — e.g. CPU favors OpenVINO → oneDNN Graph → ACL/NNAPI → CPU MLIR / MLX; CUDA favors Triton → NVRTC → PTX → CUDA Graphs; Vulkan uses its SPIR-V recorder; Apple Silicon uses MLX).
3. Applies any **ADR-0167 per-op routing policy** (`-Dnd4j.dsp.opBackendPriority` / `-Dnd4j.dsp.opLaneRoute`) or explicit per-segment pin (`NativeDynamicShapePlan::setSegmentBackendOverride()`, which sets `request.explicitSegmentOverride = true` and `request.capabilityOnly = true`).
4. Evaluates **central admission** for each candidate backend on each slot and contiguous range.

### 3.2 Central Admission: `ADMIT` vs. `NOT_ADMITTED`

Every lowering lane uses the exact same central entry points declared in `libnd4j/include/graph/GraphBackend.h`:

```cpp
// Per-slot admission: empty string = ADMIT, non-empty = typed NOT_ADMITTED reason
std::string kernelLaneSlotRejection(
    const char* engine,
    const kernelspec::DeviceProfile& device,
    const GraphBackendRequest& request,
    NativeSlot* slots,
    int slotIndex);

// Contiguous fused-range admission [start, end] as ONE compiled kernel
std::string kernelLaneSegmentRejection(
    const char* engine,
    const kernelspec::DeviceProfile& device,
    const GraphBackendRequest& request,
    NativeSlot* slots,
    int start, int end, int totalSlots);
```

How admission enforces **admission == build**:
1. Checks native `DECLARE_TYPES` dtype acceptance.
2. Walks the slot's central `RowDispatch` / `KernelProgram` against the engine's `RegisteredLaneTables` under the live `DeviceProfile`.
3. For a multi-slot range `[start, end]`, calls `planDispatchRange()` to classify internal fused edges vs. published outputs (outputs read by slots `> end` or in `request.requestedOutputSlotIndices`) and verifies chainability and storage non-aliasing (`rangeStorageHazard`).
4. **Never reads a live `NDArray*`:** reads only `request.externalInputShapeInfos`, `externalInputOffsets`, `externalInputValues`, and `slots[s].shapeCache.cachedOutputShapes`.
5. **Typed `RouteVerdict`:** Every `NOT_ADMITTED` verdict carries a structured reason (never parsed from ad-hoc log strings). When a candidate returns `NOT_ADMITTED` in `AUTO` mode, `GraphBackendResolver` moves to the next candidate in priority order or falls through to native execution. When a segment is explicitly pinned (`explicitSegmentOverride = true`), rejection is terminal.
6. **Once admitted, build failures fail closed:** A crash or compile failure after `ADMIT` is treated as a lowering bug and throws — never silently swallowed.

### 3.3 Mixed Segments: Islands, Gap Ops & Compilation Audits

Real models mix fusible elementwise/reduction/norm chains with vendor-optimized or non-fusible ops (FlashAttention, quantized matmul, cuBLAS GEMM, dynamic scatter). DSP handles mixed segments without abandoning fusion:

- **Island interleaving:** Backends such as `OpenVinoGraphBackend` and `TritonGraphBackend` partition a segment into compiled **islands** separated by **native gap ranges** executed via `GraphBackend::NativeSlotExecutor`. On CUDA, both the compiled islands and the native gap ops are captured into the **same CUDA Graph**, eliminating inter-op launch latency.
- **Compilation audit (`CompilationAuditEntry` in `GraphBackend.h`):** Every slot in a compiled segment records `{slotIndex, opName, wasCompiled, isNativeHandled, reason, registerPressureCuts}`. If an op is silently neither compiled nor natively handled, the audit fails closed before replay so stale outputs can never occur.

### 3.4 Device-Driven Numerics & FP64 Legalization

Different hardware targets expose different numeric capabilities (e.g. mobile Vulkan GPUs, Apple Metal, and Intel Xe-LP/Xe-HPG lack hardware FP64; some mobile GPUs flush subnormals to zero). KernelSpec legalizes these centrally using `DeviceProfile` rather than declining ops or silently narrowing precision:

- **Exact FP64 software emulation (`FP64_SOFT_EXACT`):** On Vulkan and Level Zero devices without hardware `float64`, the compiler automatically runs `createVulkanF64MathExpansionPass` + `createVulkanSoftFloat64Pass` (backed by `kernelspec/SoftFloat64.h`), lowering IEEE `f64` operations to exact bit-level `i64` arithmetic. Hardware FP64 devices skip both passes.
- **Flush-to-zero (FTZ) safety:** When `DeviceProfile` indicates a flushing float environment, `ExprLaneTable::emitNode` routes float comparisons through exact bit-pattern predicates (`emitPredicateOnBits`).
- **Ordered reductions & NaN propagation:** Reductions preserve exact native chunk/lane association (`LaneFoldOrder`, MLX `MlxKernelRegion` ordered folds/scans) and first-NaN-wins semantics across all lanes.
- **TF32 is opt-in only:** Both CUDA (`cublasTf32Enabled`) and MLX (`ND4J_MLX_TF32`) keep TF32 **off by default** to guarantee exact FP32 mantissa parity unless explicitly enabled.

### 3.5 Unified Artifact Persistence (`KernelArtifactStore`)

Compiled segments and JIT kernels share one persistence layer (`libnd4j/include/graph/KernelArtifactStore.h`, ADR 0191) rather than ad-hoc per-backend caches:

| Store Tier / Engine | Implementation | Keyed On | Stored Artifacts |
|---|---|---|---|
| **Tier 0 — Plan Cache** | `DspPlanDiskCache` (Java) | Graph structure + wiring | Serialized `DynamicShapePlan` bytes |
| **NVRTC / PTX Libm** | `JitArtifactDiskCache` (`nvrtc`, `nvrtc-ptx-libm`) | SHA-256 of format + compiler version + `sm_XY` + flags + deterministic source | `.cubin` / `.ptx` with SHA-256 verification on load |
| **Vulkan SPIR-V (Tier 1)** | `VulkanSpirvDiskCache` | Lowering ABI hash (emitter closure only, ADR 0192) + `DeviceCapsKey` (incl. float-controls masks) + carrier MLIR | Validated SPIR-V words (written only after driver acceptance) |
| **Vulkan Pipelines (Tier 2)** | `VulkanPipelineCache` | Device/driver UUID + pipeline key | One binary file per `VkPipeline` |
| **OpenVINO** | `openvino_model` store | Model graph + compile config (threads, precision, scheduling hints) + patched compiler identity | Serialized `ov::CompiledModel` blobs |

### 3.6 Coverage & Parity Verification (`KernelLaneCoverage`)

`KernelLaneCoverage.cpp` iterates `registeredLaneEngineNames()` (`LaneEngineNames.h`) and queries every registered lane's `RegisteredLaneTables` to build the authoritative per-op, per-dtype, per-backend coverage ledger (`KernelSpecCatalogConsistencyTest`, `KernelPrimitiveValueTest`, `KernelSpecLaneRowParityTest`). Reported coverage separates three orthogonal facts: whether a lane **admits** a cell, whether it **executed** it, and whether parity tests **verified** it against native.

---

## See Also

- [SDX WebGPU & WebAssembly Runtime](./sdx-webgpu-wasm.md) — lowering KernelSpec MLIR to WebGPU-legal SPIR-V 1.3 (`SDWP v1`) for browser WASM + WebGPU execution
- [KernelSpec Side-Loader, Tuning Packs, Subgraph Rewrites & Auto-Tuning](./kernelspec-sideloader-and-tuning-packs.md)
- [DSP Engine Internals](./dsp-internals.md)
- [DSP Lowering & Delegation Backends](./dsp-backends.md)
- [DSP Framework Overview](./dsp-framework.md)
- [DSP Execution Engine API Reference](./dsp.md)
