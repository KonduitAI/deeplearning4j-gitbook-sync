---
title: KernelSpec Side-Loader, Tuning Packs, Subgraph Rewrites & Auto-Tuning
description: Extend and optimize DL4J 1.0.0-rewrite at runtime without recompiling libnd4j — JSON v2 custom kernels, Python and TypeScript math DSLs, per-backend hardware tuning packs, zero-code SPI auto-discovery, verify-first auto-tuning, declarative SameDiff subgraph rewrites, and runtime policy overrides.
---

# KernelSpec Side-Loader, Tuning Packs, Subgraph Rewrites & Auto-Tuning

Deeplearning4j 1.0.0-rewrite decouples **operation definitions, hardware schedules, subgraph fusion rules, and runtime safety policies** from C++ binary releases through the **KernelSpec Side-Loader (JSON v2)** (`org.nd4j.linalg.api.ops.contract.*`).

With a single portable JSON bundle — or a drop-in Maven JAR implementing `KernelSpecPackProvider` — you can:

- **Ship new custom math ops** (elementwise, reductions, scans, norms, matmul/conv epilogues, composite row graphs) compiled through the same Meta Emitter onto **CPU, CUDA (Triton/NVRTC/PTX), Vulkan (SPIR-V), and Level Zero** with zero C++ changes.
- **Tune compiled kernels per hardware target** (GPU vendor/device ID, CUDA compute capability `sm_80+`/`sm_89`, Vulkan subgroup width, tensor shape bounds, dtype, and quant format) without forking `libnd4j`.
- **Auto-tune schedules safely on your device** using `KernelSpecAutoTuner`, which verifies numerical parity before benchmarking and exports a ready-to-deploy JSON v2 pack with a SHA-256 digest.
- **Fuse unfused SameDiff subgraphs declaratively** at inference time via `rewrites[]` rules (e.g., fusing `x * sigmoid(x)` into a single fused op) while preserving external fan-out and requested output safety.
- **Apply runtime execution policies** via `policies[]` (CUDA graph-capture deny-lists, FP32 compute precision floors, and workspace/weight-pack memory budgets).

> **Looking for how KernelSpec lowers operations internally?** See **[KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md)**.

---

## 1. JSON v2 Bundle Anatomy

A KernelSpec Side-Loader bundle is a single self-contained JSON document (`schemaVersion: 2`). Every section except `schemaVersion` and `bundleId` is optional — a bundle can carry only custom `ops`, only `tunings`, only `policies`, only `rewrites`, or all of them together alongside golden `tests`:

```json
{
  "schemaVersion": 2,
  "bundleId": "my-org-device-pack-v1",
  "compatibility": {
    "backends": ["vulkan", "cuda", "cpu"],
    "minDl4jVersion": "1.0.0"
  },
  "ops": [ ... ],
  "tunings": [ ... ],
  "policies": [ ... ],
  "rewrites": [ ... ],
  "tests": [ ... ]
}
```

| Top-Level Key | Purpose |
|---|---|
| `schemaVersion` | Schema version (`1` for ops-only legacy bundles; `2` for ops, `tunings`, `policies`, `rewrites`, and `compatibility`). |
| `bundleId` | Unique identifier used for atomic replacement (`loadFromJson` with the same `bundleId` replaces prior entries) and clean removal (`unloadBundle(bundleId)`). |
| `compatibility` | Optional backend/version gate (`backends`, `minDl4jVersion`, `maxDl4jVersion`). Incompatible packs are skipped cleanly during `autoDiscover()` or checked explicitly via `checkCompatibility(...)`. |
| `ops` | Declarative `KernelSpec` operation definitions lowered by every registered lowering lane. |
| `tunings` | Hardware- and shape-matched lowering/schedule/lane-routing rules (`KernelTuningRegistry`). |
| `policies` | Runtime safety overrides (`allowGraphCapture`, `forceComputePrecision`, `workspaceBudgetMB` / `workspaceBudgetBytes`). |
| `rewrites` | Declarative SameDiff DAG pattern-rewrite and fusion rules (`KernelSpecGraphRewriter`). |
| `tests` | Embedded golden test vectors verified automatically by `KernelSpecTester` and `KernelSpecSideLoader.loadVerified(...)`. |

**Fail-closed transactional loading:** Every section is validated before commit. If any op, tuning rule, policy, or rewrite fails validation (for example, an invalid compute precision floor or malformed AST), the entire bundle is rejected atomically and existing catalog/registry state is untouched.

---

## 2. Authoring Bundles in Python or TypeScript

Writing JSON ASTs by hand works for quick prototypes, while the bundled **Python/NumPy** and **TypeScript/JavaScript** math DSLs compile idiomatic code straight into JSON v2 bundles and generate golden `tests[]` automatically.

### 2.1 Python / NumPy Math DSL (`tools/kernelspec_dsl/`)

```python
import numpy as np
from tools.kernelspec_dsl import (
    Bundle,
    elementwise_kernel,
    generate_bundle_tests,
    policy_rule,
    rewrite_rule,
    sigmoid,
    tuning_rule,
    verify_bundle_python,
)

@elementwise_kernel("custom_scaled_swish", dtypes=["F32", "F64", "F16", "BF16"])
def custom_scaled_swish(x, scale: float = 1.0, beta: float = 1.0):
    return scale * x * sigmoid(beta * x)

bundle = Bundle("scaled-swish-pack", schema_version=2)
bundle.add_op(custom_scaled_swish)

# Hardware tuning rule for Raspberry Pi 4B / Broadcom V3D Vulkan
bundle.add_tuning(tuning_rule(
    "v3d-conv-tier",
    match={"backend": "vulkan", "vendorId": "0x14e4", "maxSubgroupSize": 16, "op": "conv1d"},
    vulkan={"preferredWorkgroupSize": 64, "vecWidth": 4, "convTileTier": 2, "convWPack": True},
))

# Declarative SameDiff fusion rule: fuse x * sigmoid(x) -> custom_scaled_swish
bundle.add_rewrite(rewrite_rule(
    "fuse-x-mul-sigmoid-x",
    nodes=[
        {"var": "s", "op": "sigmoid", "inputs": ["$x"]},
        {"var": "m", "ops": ["multiply", "mul"], "inputs": ["$x", "s"]},
    ],
    root="m",
    replace_op="custom_scaled_swish",
    replace_inputs=["$x"],
    t_args=[1.0, 1.0],
))

# Runtime policy override
bundle.add_policy(policy_rule(
    "cap-conv1d-wpack-memory",
    match={"backend": "vulkan", "op": "conv1d"},
    workspace_budget_mb=4,
))

# Pre-flight NumPy parity check and golden test generation
bundle_dict = bundle.to_dict()
bundle_dict["tests"] = generate_bundle_tests(bundle)
verify_bundle_python(bundle)
bundle.save("scaled-swish-pack.json")
```

The Python DSL also supports `from_numpy` (AST conversion from plain NumPy functions), `@reduction_kernel`, `@scan_kernel`, `@norm_kernel`, `@loss_kernel`, `@matmul_epilogue_kernel`, `@conv_epilogue_kernel`, `@composite_kernel` (symbolic `RowGraphBuilder` tracing `@`, `+`, `-`, `*`, `/`, `.rms_norm()`, `.softmax()`, etc.), `@rotation_kernel`, and `@shape_mapped_kernel`.

### 2.2 TypeScript / JavaScript Math DSL (`tools/kernelspec_dsl_ts/`)

The TypeScript DSL (`tools/kernelspec_dsl_ts/`) provides full parity with the Python DSL, strict TypeScript types (`KernelBundleJson`, `KernelTuningRuleJson`, `KernelRewriteRuleJson`), `fromJs`, and JS golden test generation (`generateBundleTests`, `verifyBundleJs`):

```ts
import {
  Bundle,
  elementwiseKernel,
  policyRule,
  rewriteRule,
  sigmoid,
  tuningRule,
  verifyBundleJs,
} from "./tools/kernelspec_dsl_ts/src/index.ts";

const scaledSwish = elementwiseKernel({
  name: "custom_scaled_swish",
  numInputs: 1,
  dtypes: ["F32", "F64", "F16", "BF16"],
  scalars: [
    { name: "scale", tArgIndex: 0, defaultValue: 1.0 },
    { name: "beta", tArgIndex: 1, defaultValue: 1.0 },
  ],
  body: (x, scale, beta) => scale.mul(x).mul(sigmoid(beta.mul(x))),
});

const bundle = new Bundle("scaled-swish-pack-ts", { schemaVersion: 2 })
  .addOp(scaledSwish)
  .addTuning(
    tuningRule("rtx-4090-matmul", {
      match: { backend: "cuda", computeCap: "sm_89", op: "matmul" },
      cuda: { tileM: 128, tileN: 128, tileK: 32, numWarps: 4, numStages: 3 },
    })
  )
  .addRewrite(
    rewriteRule("fuse-swish", {
      nodes: [
        { var: "s", op: "sigmoid", inputs: ["$x"] },
        { var: "m", ops: ["multiply", "mul"], inputs: ["$x", "s"] },
      ],
      root: "m",
      replaceOp: "custom_scaled_swish",
      replaceInputs: ["$x"],
      tArgs: [1.0, 1.0],
    })
  )
  .addPolicy(
    policyRule("deny-capture-for-op", {
      match: { backend: "cuda", op: "tanh" },
      allowGraphCapture: false,
      forceComputePrecision: "F32",
    })
  );

verifyBundleJs(bundle);
const json = bundle.toJson({ includeTests: true });
```

---

## 3. Loading, Verifying & Benchmarking in Java

### 3.1 Loading & Lifecycle (`KernelSpecSideLoader`)

```java
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader;
import org.nd4j.linalg.api.ops.contract.KernelSpecVerificationReport;

import java.nio.file.Path;

// Load from JSON string, file, or classpath resource
KernelSpecSideLoader.loadFromFile(Path.of("scaled-swish-pack.json"));
KernelSpecSideLoader.loadFromResource("packs/scaled-swish-pack.json");

// Load with SHA-256 integrity verification (throws SecurityException on mismatch)
String sha256 = KernelSpecSideLoader.computeSha256Hex(bundleJson);
KernelSpecSideLoader.loadFromJsonWithSha256(bundleJson, sha256, "pinned-pack");

// Transactionally load AND verify against embedded golden tests[] (rolls back on failure)
KernelSpecVerificationReport report = KernelSpecSideLoader.loadVerified(bundleJson);
report.throwIfFailed();

// Inspect loaded state (ops, tunings, rewrites)
System.out.println(KernelSpecSideLoader.describe());

// Cleanly unload one bundle or reset all side-loaded state
KernelSpecSideLoader.unloadBundle("scaled-swish-pack");
```

### 3.2 Multi-Mode Verification & Benchmarking (`KernelSpecTester`)

`KernelSpecTester` checks every golden test case in a bundle across multiple execution modes and reports per-lane admission outcomes:

| `CheckMode` | What It Verifies |
|---|---|
| `EAGER` | Direct `DynamicCustomOp` execution via `Nd4j.exec(...)` |
| `SAMEDIFF_DSP` | Full SameDiff graph compilation and DSP execution |
| `LOWERING_LANE` | Live lowering-lane admission summary on the active backend |
| `LAYOUT_F_ORDER` | Fortran-order (column-major) non-C-contiguous input parity |
| `LAYOUT_STRIDED_VIEW` | Non-contiguous strided slice view input parity |
| `OVERRIDE_RESTORE` | Verifies overridden built-in ops restore cleanly on `unloadBundle(...)` |

To verify **and** measure tuned vs. baseline median latency in one call:

```java
import org.nd4j.linalg.api.ops.contract.KernelSpecBenchmarkReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecTester;

KernelSpecBenchmarkReport bench = KernelSpecTester.benchmarkAndVerify(bundleJson, 3, 10);
System.out.println(bench.format());
if (!bench.isPassed()) {
    throw new IllegalStateException("Tuning pack failed numerical verification");
}
```

`KernelSpecTester` also ships a standalone CLI (`KernelSpecTester.main`) supporting `--bundle <path>`, `--tests <path>`, `--benchmark`, `--warmup <n>`, and `--iters <n>`.

---

## 4. Per-Backend Hardware Tuning Packs

Tuning rules live in `tunings[]` and resolve in ascending **specificity + priority** order (most specific rule wins per field; unspecified fields fall back to native defaults).

### 4.1 Match Predicates (`match`)

| Field | Examples | Semantics |
|---|---|---|
| `backend` | `"*"`, `"cpu"`, `"cuda"`, `"vulkan"`, `"triton"`, `"nvrtc"`, `"ptx"`, `"openvino"`, `"onednn"`, `"levelzero"` | Active backend / lowering lane |
| `device` | `"*RTX 4090*"`, `"*V3D*"` | Case-insensitive glob matched against device name / `deviceId` |
| `vendorId` | `"0x10de"` (NVIDIA), `"0x14e4"` (Broadcom), `"0x1002"` (AMD), `"0x8086"` (Intel) | Matched against structured `deviceId` |
| `deviceId` | `"vulkan:0x14e4:*"`, `"0x2684"` | Exact or glob match against structured `deviceId` |
| `computeCap` | `"sm_89"`, `"sm_80+"`, `"sm_80-sm_89"` | CUDA SM exact, minimum (`+`), or range match |
| `minSubgroupSize` / `maxSubgroupSize` | `16`, `32`, `64` | Device subgroup/warp width bounds |
| `op` / `category` | `"matmul"`, `"conv1d"`, `"ggml_qmatmul"`, `"ELEMENTWISE"` | Exact op name or `KernelCategory` |
| `dtype` / `quantFormat` | `["F32", "BF16"]`, `"Q4_K"`, `"Q8_0"` | Storage dtype list and GGML quant format |
| `shape` | `{"numel": [1024, null], "rows": [1, 32], "cols": [512, 8192]}` | Closed `[min, max]` bounds (`null` = unbounded) |

### 4.2 Per-Backend Tuning Knobs

| Block | Fields | Wired Hot Paths |
|---|---|---|
| `lanes` / `lane` | Ordered lane list (e.g. `["triton", "nvrtc"]`) | `LaneRouter` candidate ordering |
| `schedule` | `preferredWorkgroupSize`, `maxWorkgroupSize`, `positionsPerProgram`, `minTileAxis`, `reduceThreads`, `reduceMaxBlocks`, `scanThreads`, `scanSharedBytesBudget` | Shared `StageSchedule.h` / `ReduceBlock` / `ScanBlock` planners |
| `cuda` / `triton` | `blockSize`, `positionsPerProgram`, `tileM`, `tileN`, `tileK`, `numWarps`, `numStages`, `splitK`, `launchDims: {key, x, y, z}` | Triton lowering, CUDA `LaunchDims.cu::getLaunchDims(key)`, `StageSchedule` |
| `vulkan` | `preferredWorkgroupSize`, `maxWorkgroupSize`, `maxFusedOps`, `maxFusedExprWeight`, `vecWidth` (`1`/`2`/`4`), `subgroupPerRow`, `tiledGemmMinTiles`, `tileM`/`tileN`/`tileK`, `convTileTier` (`0..3`), `convWPack` | `VulkanOpLowerings.cpp` (`buildVulkanTiledGemmPlan`, `planVulkanDirectGgmlQmatmulCollapsedImpl`, `planVulkanDynamicConv1dWPack`, `planVulkanDynamicConv1dTiled`) |
| `cpu` | `reduceThreads`, `reduceMaxBlocks`, `scanThreads` | CPU reduction & prefix-scan block planners |
| `deviceProfileOverride` | Restriction snippet (e.g. `"vulkan=-SUBGROUP"`) | `DeviceProfile` capability overrides |

**Cache safety:** `KernelTuningRegistry` maintains a monotonic generation counter (`kernelTuningsGeneration()`) and a deterministic digest (`kernelTuningsDigest()`) folded into compiled plan and kernel cache keys. Loading, updating, or unloading a tuning pack automatically invalidates stale artifacts without manual cache clearing.

---

## 5. Zero-Code Auto-Discovery & SPI Packaging

Applications do not need any custom startup code to consume vendor or hardware tuning packs. At `Nd4j` initialization (or via `KernelSpecSideLoader.autoDiscover()`), packs are discovered in deterministic precedence order (later sources override earlier matching fields):

1. **Classpath SPI (`KernelSpecPackProvider`):** Any JAR on the classpath registering `META-INF/services/org.nd4j.linalg.api.ops.contract.KernelSpecPackProvider`, sorted by ascending `priority()`.
2. **Classpath Manifests:** `META-INF/nd4j/kernelspecs/manifest.json` listing `{ "packs": [{ "resource": "...", "sha256": "..." }] }`.
3. **Explicit Path Override:** `-Dnd4j.kernelspec.path=/path/a.json:/path/dir` (or environment variable `ND4J_KERNELSPEC_PATH`).
4. **User Home Directory:** `~/.nd4j/kernelspecs/*.json` (overrideable with `-Dnd4j.kernelspec.homeDir=...`).

Disable automatic discovery if needed with `-Dnd4j.kernelspec.autodiscover=false`.

### Shipping a Zero-Code Tuning Pack JAR

```java
package com.example.nd4j.pack;

import org.nd4j.linalg.api.ops.contract.KernelSpecPackProvider;

import java.util.Collections;
import java.util.List;

public final class MyDeviceTuningPackProvider implements KernelSpecPackProvider {
    @Override
    public String packId() {
        return "my-device-vulkan-pack";
    }

    @Override
    public int priority() {
        return 100;
    }

    @Override
    public boolean isCompatibleWithBackend(String canonicalBackend) {
        return "vulkan".equals(canonicalBackend);
    }

    @Override
    public List<String> jsonBundles() {
        return Collections.singletonList(loadBundledJsonResource());
    }
}
```

Register the class name in `src/main/resources/META-INF/services/org.nd4j.linalg.api.ops.contract.KernelSpecPackProvider` and drop the JAR onto the application classpath.

---

## 6. Verify-First Auto-Tuning (`KernelSpecAutoTuner`)

`KernelSpecAutoTuner` automates tuning pack creation on target hardware in three steps:

1. **Capture a starter pack** with golden outputs recorded from the active backend (`exportStarterPack(...)`).
2. **Generate candidate schedules** tailored to CPU, CUDA, or Vulkan (`defaultSearchSpace(backend, opName, exhaustive)`), or pass custom `CandidateConfig` entries.
3. **Run verify-first auto-tuning** (`autoTune(starterPackJson, candidates, warmupIters, measureIters)`): every candidate must pass full numerical parity before its latency is eligible to win. The winning pack is emitted as a clean JSON v2 bundle plus its SHA-256 digest.

```java
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner.AutoTuneReport;
import org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner.CandidateConfig;
import org.nd4j.linalg.api.ops.contract.KernelSpecSideLoader;
import org.nd4j.linalg.factory.Nd4j;

import java.util.List;

String backend = KernelSpecSideLoader.detectCanonicalBackend();
INDArray x = Nd4j.linspace(DataType.FLOAT, -3.0, 3.0, 256).reshape(16, 16);

String starterPack = KernelSpecAutoTuner.exportStarterPack(
        "silu-tune", "silu", "silu_16x16",
        new INDArray[] {x}, new double[0], new long[0], new boolean[0], 1e-4, 1e-4);

List<CandidateConfig> candidates = KernelSpecAutoTuner.defaultSearchSpace(backend, "silu", false);
AutoTuneReport report = KernelSpecAutoTuner.autoTune(starterPack, candidates, 3, 10);

System.out.println(report.format());
if (report.hasVerifiedWinner()) {
    // Save report.getBestPackJson() to ~/.nd4j/kernelspecs/silu-tuned.json
    String sha256 = report.getBestPackSha256();
    KernelSpecSideLoader.loadFromJsonWithSha256(report.getBestPackJson(), sha256, "autotuned");
}
```

### CLI Entry Point

```bash
java -cp <your-classpath> org.nd4j.linalg.api.ops.contract.KernelSpecAutoTuner \
  --starter starter-pack.json \
  --out best-pack.json \
  --backend vulkan \
  --warmup 3 \
  --iters 10
```

Add `--exhaustive` to sweep the expanded search space.

---

## 7. Data-Driven Subgraph Rewrite & Fusion Rules (`rewrites[]`)

When a model imports an unfused sequence of ops (such as `x * sigmoid(x)` or a custom normalization chain), `rewrites[]` lets you fuse the subgraph declaratively in JSON v2 without touching model import code.

```json
{
  "schemaVersion": 2,
  "bundleId": "swish-fusion-pack",
  "rewrites": [
    {
      "id": "fuse-x-mul-sigmoid-x",
      "priority": 10,
      "match": {
        "backend": "*",
        "dtypes": ["F32", "F64"],
        "nodes": [
          {"var": "s", "op": "sigmoid", "inputs": ["$x"]},
          {"var": "m", "ops": ["multiply", "mul"], "inputs": ["$x", "s"]}
        ],
        "root": "m"
      },
      "replace": {
        "op": "silu",
        "inputs": ["$x"]
      }
    }
  ]
}
```

### How It Executes & Safety Invariants

- **Zero overhead when unused:** `SameDiff.batchOutputHelper` checks `KernelSpecGraphRewriter.hasActiveRewrites()` (an O(1) lock-free check) before `directExecHelper` during `Operation.INFERENCE`. When no rewrite packs are loaded, inference overhead is zero.
- **Repeated placeholder identity:** Using `$x` in both `sigmoid($x)` and `mul($x, s)` guarantees both positions bind to the exact same `SDVariable`.
- **Argument capture (`fromNode`):** `replace.tArgs`, `replace.iArgs`, and `replace.bArgs` accept literals or `{"fromNode": "nodeVar", "tArg": 0, "default": 1e-5}` objects to forward scalar/integer/boolean arguments from matched nodes.
- **External fan-out & protected-output safety:** An internal matched node (any node other than `root`) is **never** elided if another op outside the matched subgraph consumes it, or if it is listed in the caller's requested `protectedOutputs`.
- **Root variable preservation:** The replacement `DynamicCustomOp` preserves the exact variable name of `root`, keeping downstream edges and output maps valid without rewiring consumers.

You can also invoke the rewriter explicitly via `KernelSpecGraphRewriter.apply(sd, protectedOutputs)` to inspect the `RewriteReport` before execution.

---

## 8. Runtime Policy Overrides (`policies[]`)

`policies[]` lets operators adjust runtime execution safety and memory limits for specific ops, dtypes, or hardware targets without code changes:

```json
{
  "schemaVersion": 2,
  "bundleId": "production-safety-policies",
  "policies": [
    {
      "id": "demote-non-capturable-op",
      "match": {"backend": "cuda", "op": "tanh"},
      "policy": {
        "allowGraphCapture": false,
        "forceComputePrecision": "F32"
      }
    },
    {
      "id": "cap-edge-vulkan-weight-pack",
      "match": {"backend": "vulkan", "vendorId": "0x14e4", "op": "conv1d"},
      "policy": {
        "workspaceBudgetMB": 2
      }
    }
  ]
}
```

| Policy Field | Values | Runtime Behavior |
|---|---|---|
| `allowGraphCapture` | `true` / `false` | When `false`, CUDA gap capture (`isGapRangeCaptureSafe`) demotes only matching ops out of CUDA graph capture while keeping surrounding ops captured. |
| `forceComputePrecision` | `"AUTO"`, `"F32"` / `"FP32"` | Promotes compute precision floor (never narrows; unsupported/narrowing values such as `"INT4"` fail closed at load time). |
| `workspaceBudgetMB` / `workspaceBudgetBytes` | Positive integer | Caps workspace / weight-pack scratch memory (for example, `planVulkanDynamicConv1dWPack` caps its `kMaxWPackFloats` budget by `workspaceBudgetBytes / 4`). |

---

## 9. Runnable Examples

All features above have standalone, self-contained runnable examples in [`samediff-examples`](https://github.com/eclipse/deeplearning4j-examples/tree/1.0.0-rewrite/samediff-examples) that run identically on CPU, CUDA, and Vulkan:

| Class | Focus |
|---|---|
| [`KernelSpecSideLoaderExample`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/KernelSpecSideLoaderExample.java) | Custom JSON v2 op registration, `loadVerified`, eager + SameDiff DSP execution, SHA-256 pinning, and clean unload |
| [`KernelSpecTuningAndAutoTunerExample`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/KernelSpecTuningAndAutoTunerExample.java) | Starter-pack export, verify-first `KernelSpecAutoTuner` sweep, compatibility check, and `benchmarkAndVerify` |
| [`KernelSpecRewritesAndPoliciesExample`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/KernelSpecRewritesAndPoliciesExample.java) | End-to-end SameDiff subgraph fusion (`rewrites[]`), external fan-out/protected-output safety, and `policies[]` overrides |

---

## See Also

- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md)
- [DSP Framework Overview](./dsp-framework.md)
- [DSP Lowering & Delegation Backends](./dsp-backends.md)
- [SameDiff & DSP Execution Walkthrough](../../examples/samediff-and-dsp.md)
