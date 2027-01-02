---
title: "SDX Runtime: Architecture, C ABI, Mobile & AOT"
description: "What SDX is in Deeplearning4j 1.0.0-rewrite — architecture, the portable C runtime ABI (dsp_runtime_c.h), native LLM text sessions with L1/L3 KV prefix caching, offline AOT compilation (SdxModelCompiler), GraalVM AOT LLM SDK (sdx-aot), 6-language bindings, and Android/iOS packaging"
---

# SDX Runtime: Architecture, C ABI, Mobile & AOT

In Deeplearning4j `1.0.0-rewrite`, **SDX** (**SameDiff Execution** runtime) is the portable, deployment-oriented execution layer that lets you take models authored, trained, or imported in **SameDiff + DSP** on the JVM and run them anywhere — **Android**, **iOS**, **desktop/server JVM**, **Python**, **Rust**, **Swift**, **C#**, **C/C++**, or **zero-JVM GraalVM native libraries** — through one stable C ABI and one bundle format.

> **The short mental model:** Use **SameDiff + DSP** on the JVM to *build, import, train, and compile* a model into a portable `.sdz` / SDX bundle. Use **SDX** to *ship and run* that bundle in production — with strict ahead-of-time (AOT) guarantees on mobile, zero duplicated inference/sampling code across platforms, and no JVM required at deployment time.
>
> **Alpha Performance & Platform Testing Disclaimer (`1.0.0-rewrite-alpha2`):** SDX is an early alpha feature and performance optimization is ongoing — alpha throughput, latency, and startup figures are not final. Validation so far has focused primarily on **Android** (ARM64 CPU / Vulkan / Tensor G3), **NVIDIA CUDA**, **Vulkan**, **Intel x86_64 CPUs**, and **ARM64 CPUs**. **iOS / Apple Metal** (`ios-arm64-metal-xcframework`) and **Qualcomm Hexagon** SDX targets are **untested on real hardware** in this alpha.

---

## 1. Why SDX Exists & How the Pieces Fit Together

Historically, deploying a Deeplearning4j model meant bundling a full JVM and the full ND4J/SameDiff stack on every target machine. That works well for Java servers, but creates friction when you want to:

- Run models **on-device on Android and iOS** (Vulkan GPUs, Apple Metal/MLX, Google Tensor NNAPI, Qualcomm Hexagon NPUs) where runtime LLVM/MLIR JIT compilation is slow, large, or disallowed.
- Embed the exact same DSP execution engine inside **non-JVM applications** (Swift iOS apps, Rust services, Python REST/gRPC runners, C#/.NET apps, C/C++ daemons).
- Guarantee **fail-closed AOT execution** — never silently falling back to slow CPU code or triggering unexpected shader compilation on a user's phone.
- Share **one native autoregressive LLM engine** (prefill, decode, KV + recurrent state management, sampling, and prefix caching) across Android/JavaCPP and iOS/Swift instead of re-implementing generation loops per platform.

### Architecture Overview

```text
  ┌─────────────────────────────────────────────────────────────────────────┐
  │  AUTHORING / IMPORT / HOST COMPILATION  (Desktop / CI Server / JVM)     │
  │                                                                         │
  │  SameDiff / GGUF / ONNX / SafeTensors  ──▶  Canonical .sdz Bundle       │
  │                                                   │                     │
  │                    SdxModelCompiler / SdxCompilerCli (nd4j-sdx-model)   │
  │                    Precompiles Vulkan SPIR-V / Hexagon / NNAPI assets   │
  │                    into content-addressed cache & embeds into bundle    │
  └───────────────────────────────────────────────────┼─────────────────────┘
                                                      ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │  PORTABLE SDX BUNDLE (.sdz + optional precompiled target artifacts)     │
  │  • Graph & weights/constants                                            │
  │  • Optional compiledArtifacts.vulkanSpirv / hexagonKernels / NNAPI      │
  │  • Optional tokenizer & text-generation metadata (v1 KV / v2 state)     │
  └──────────────────────────┬────────────────────────┬─────────────────────┘
                             ▼                        ▼
  ┌────────────────────────────────────┐  ┌─────────────────────────────────┐
  │  CORE SDX RUNTIME  (ABI v1)        │  │  GRAALVM AOT LLM SDK (ABI v2)   │
  │  dsp_runtime_c.h  /  nd4j-sdx      │  │  sdx_llm_c.h  /  sdx-aot        │
  │                                    │  │                                 │
  │  Pure C++ inside libnd4j* or       │  │  GraalVM Native Image C lib     │
  │  standalone libsdx_cpu / libsdx_cuda  │  (libsdx_llm.so / XCFramework)  │
  │                                    │  │                                 │
  │  • Tensor inference (SdxContext)   │  │  • Zero-JVM GGUF → .sdz prep    │
  │  • Native LLM loop (SdxTextSession)│  │  • HF/MiniJinja tokenizers      │
  │  • L1 live + L3 disk KV cache      │  │  • Chat templates               │
  │  • Bindings: Java, Kotlin, Python, │  │  • Text-in / text-out C API     │
  │    Rust, Swift, C#                 │  │                                 │
  └────────────────────────────────────┘  └─────────────────────────────────┘
```

### Choosing the Right Layer

| Layer / Module | ABI / Entry Point | Needs a JVM? | Best For |
|---|---|---|---|
| **SameDiff + DSP** (`nd4j-api` + `nd4j-*`) | `SameDiff`, `sd.dsp()` | Yes | Training, custom graphs, model import, interactive JVM inference with full JIT |
| **Core SDX Runtime** (`nd4j-sdx`, `dsp_runtime_c.h`) | `SDX_RUNTIME_ABI_VERSION = 1`<br>`SdxRuntime`, `SdxContext`, `SdxTextSession` | **No** (Java/Kotlin use thin JavaCPP bindings; C/Python/Rust/Swift/C# call C ABI directly) | Production tensor inference and token-ID LLM sessions on mobile (Android/iOS), desktop, and non-JVM services |
| **Offline SDX Compiler** (`nd4j-sdx-model`) | `SdxModelCompiler`, `SdxCompilerCli`<br>(`sdx-model-compiler-v6`) | Yes (host build/CI step) | Precompiling `.sdz` models into target-specific AOT bundles (Vulkan SPIR-V, Hexagon HTP, Tensor G3 NNAPI) with content-addressed caching |
| **GraalVM AOT LLM SDK** (`sdx-aot`, `sdx_llm_c.h`) | `SDX_LLM_ABI_VERSION = 2`<br>`sdxLlmCreateRuntime`, `sdxLlmPrepareGguf` | **No** (compiled via GraalVM Native Image into `libsdx_llm.so` / iOS XCFramework) | End-to-end text-in/text-out LLM integration in C/Swift/Android without a JVM, including GGUF preparation, tokenizers, and chat templates |
| **LiteRT-LM Provider** (`nd4j-sdx-litertlm`) | `SdxLiteRtLmChatSession` | Optional (Android/JVM) | Delegating on-device chat sessions to LiteRT-LM through the same SDX session abstraction |

---

## 2. Inside an SDX Bundle & The Strict AOT Contract

An SDX deployment starts from a canonical **`.sdz`** model file (SameDiff's zip-based bundle containing graph structure and weights) and optionally augments it with precompiled hardware artifacts and LLM metadata.

### What an SDX Bundle Can Carry

- **Computation graph & weights:** SameDiff graph definition plus model constants/variables.
- **Precompiled hardware artifacts (optional, required for strict AOT):**
  - `compiledArtifacts.vulkanSpirv` — precompiled SPIR-V shader modules (content-addressed under `vulkan-spirv-disk-cache-v12`) so Android/edge GPUs never invoke MLIR/LLVM on device.
  - `compiledArtifacts.hexagonKernels` — shape-keyed Qualcomm Hexagon HVX/HTP kernels compiled on a Linux x86_64 host.
  - Android NNAPI / Tensor G3 accelerator artifacts produced by `SdxTensorG3NnapiCompiler`.
- **Text-generation metadata (optional, for `SdxTextSession`):** Explicit I/O tensor names, BSHD KV-cache layout, EOS/BOS token IDs, default sampling policy, tokenizer path, and fixed shape envelopes. SDX supports two explicit mobile generation profiles:
  - `causal-lm-in-graph-kv-v1` — batch-1 fixed prefill/decode envelopes with plan-owned in-graph KV writes.
  - `causal-lm-in-graph-state-v2` — extends v1 with metadata-declared recurrent state feedback (for hybrid attention/SSM architectures).

> **No runtime discovery heuristics:** `SdxTextSession` reads every I/O name, KV layout, and shape bound directly from bundle metadata. Unsupported or incomplete profiles fail explicitly at session creation rather than guessing tensor names.

### Offline Compilation with `SdxModelCompiler` & `SdxCompilerCli`

On a desktop or CI host (where LLVM, MLIR, Vulkan shader compilers, or Qualcomm Hexagon toolchains are installed), `nd4j-sdx-model` provides `SdxModelCompiler` and the dependency-free `SdxCompilerCli`:

- **Content-addressed compile-through-cache:** `SdxModelCompiler` hashes the canonical `.sdz` (`SdxSourceIdentity`), target profile (`SdxTargetProfile`), compiler fingerprint, and optional quantization contract (`SdxQuantizationContract`). On a cache hit, compilation is skipped completely; on a miss, the compiler output is stored atomically in `SdxModelCache` and can be packaged directly into the output `.sdz`.
- **Host CLI subcommands** (`org.nd4j.dsp.model.SdxCompilerCli`):
  - `compile` / `package` / `resolve` — compile a canonical `.sdz` for one or more targets, embed compiled artifacts into a deployable bundle, or resolve cached artifacts.
  - `validate-quantization` — validate a quantization contract against source identity, target profile, and target SoC before compilation.
  - `hexagon-plan` / `hexagon-finalize` / `hexagon-verify` — plan, finalize, and verify Qualcomm Hexagon/HTP offline kernel bundles.
  - `vulkan-sampler-generate` / `vulkan-sampler-qualify` — generate and cold-qualify precompiled Vulkan token-sampling shaders (`compilerCalls=0`).

### The Three Strict AOT Flags

When loading a bundle on mobile or in a latency-critical service, SDX exposes three explicit safety switches:

| Option | Struct / Builder | Recommended Mobile Value | What It Enforces |
|---|---|---|---|
| `allow_runtime_jit` | `ModelOptions.allowRuntimeJit(false)` | `false` (`0`, default) | Forbids all on-device code generation. Hardware backends **must** find validated precompiled artifacts in the bundle; any artifact miss is a hard error. |
| `strict_backend` | `ModelOptions.strictBackend(true)` | `true` (`1`) | Forbids silent fallback to another backend (e.g., CPU) if the requested accelerator is unavailable or cannot admit the plan. |
| `bind_model_parameters` | `ContextOptions.inference()` / `model.createInferenceContext(...)` | `true` (`1`) | Binds bundle-owned constants and weights internally so `numInputs()` exposes **only** runtime placeholders (e.g., `input_ids` or `image`), never hundreds of weight tensors. |

`SdxRuntime.ModelOptions` provides ready-made presets for common targets:

- `ModelOptions.mobileVulkan()` — `SDX_BACKEND_VULKAN`, `strictBackend(true)`, `allowRuntimeJit(false)`, `gpuTarget(SDX_GPU_TARGET_VULKAN)`
- `ModelOptions.mobileMetal()` — `SDX_BACKEND_METAL`, `strictBackend(true)`, `allowRuntimeJit(false)`, `gpuTarget(SDX_GPU_TARGET_METAL)`
- `ModelOptions.mobileHexagon()` — `SDX_BACKEND_HEXAGON`, `strictBackend(true)`, `allowRuntimeJit(false)`
- `ModelOptions.mobileNnapiAccelerator()` — `SDX_BACKEND_NNAPI`, `strictBackend(true)`, `allowRuntimeJit(false)`
- `ModelOptions.desktopOpenVino()` — `SDX_BACKEND_OPENVINO`, `strictBackend(true)`, `allowRuntimeJit(true)`

---

## 3. Core SDX Runtime API (`dsp_runtime_c.h` & `SdxRuntime`)

Every language binding wraps the same 4-level handle hierarchy defined in `dsp_runtime_c.h` (`SDX_RUNTIME_ABI_VERSION = 1`):

```text
SdxRuntime  (sdx_runtime_t)          ── process-level runtime & error/diagnostics state
  └── SdxModel  (sdx_model_t)        ── loaded .sdz bundle + backend/AOT policy + cache dir
        ├── SdxContext  (sdx_context_t)              ── general tensor execution (one per concurrent caller)
        └── SdxTextSession (sdx_generation_session_t)── native LLM prefill/decode + KV/prefix cache
```

> **Strict teardown order:** Always close `SdxContext` and `SdxTextSession` handles **before** closing their parent `SdxModel`, and close all `SdxModel` handles **before** closing `SdxRuntime`. In Java, nested `try`-with-resources enforces this automatically; closing out of order throws an `IllegalStateException` to prevent native use-after-free bugs.

### A. General Tensor Inference in Java (`SdxRuntime` + `SdxContext`)

`SdxRuntime` is a thin JavaCPP facade (`org.nd4j.dsp.runtime.SdxRuntime`). It has **no hard dependency on `nd4j-api`** when you pass `TensorView` buffers directly, and also includes `ctx.runNd4j(inputs, outputs)` when ND4J `INDArray`s are on the classpath.

```java
import org.bytedeco.javacpp.FloatPointer;
import org.nd4j.dsp.runtime.SdxRuntime;
import org.nd4j.dsp.runtime.SdxRuntime.ExecutionReport;
import org.nd4j.dsp.runtime.SdxRuntime.ModelOptions;
import org.nd4j.dsp.runtime.SdxRuntime.RunOptions;
import org.nd4j.dsp.runtime.SdxRuntime.SdxContext;
import org.nd4j.dsp.runtime.SdxRuntime.SdxModel;
import org.nd4j.dsp.runtime.SdxRuntime.TensorView;

import java.util.Arrays;

public class SdxTensorInferenceExample {
    // SDX dtype code for FLOAT32 matches libnd4j DataType::FLOAT32 (9)
    private static final int DTYPE_FLOAT32 = 9;

    public static void main(String[] args) {
        String bundlePath = args[0];
        String cacheDir = args[1];

        ModelOptions modelOpts = ModelOptions.mobileVulkan()
                .deviceCompilationCacheDirectory(cacheDir);

        try (SdxRuntime runtime = SdxRuntime.create();
             SdxModel model = runtime.loadModel(bundlePath, modelOpts);
             SdxContext ctx = model.createInferenceContext(new String[]{"logits"})) {

            // Discover placeholder inputs (weights are already bound internally)
            String[] inputNames = ctx.inputNames();
            System.out.println("Public inputs: " + Arrays.toString(inputNames));

            try (FloatPointer inputBuf = new FloatPointer(1 * 768)) {
                TensorView input = TensorView.hostTensor(
                        inputBuf,
                        new long[]{1, 768},
                        DTYPE_FLOAT32,
                        768L * Float.BYTES);

                // Runtime-allocated outputs work seamlessly for dynamic output shapes.
                // Returned views stay valid until the next run or context close.
                TensorView[] outputs = ctx.runAllocating(
                        new TensorView[]{input},
                        RunOptions.mobileVulkan());

                ExecutionReport report = ctx.executionReport();
                System.out.printf(
                        "Backend=%d fallback=%d phase=%d runs=%d time=%.2f ms outShape=%s%n",
                        report.applied_backend,
                        report.used_fallback,
                        report.plan_phase,
                        report.execution_count,
                        report.execution_time_ns / 1e6,
                        Arrays.toString(outputs[0].shapeValues()));
            }
        }
    }
}
```

#### Plan Phases Reported by `plan_phase` / `sdxGetPlanPhase`

| Value | Meaning |
|---|---|
| `0` | `SLOT_BY_SLOT` (warmup / un-frozen) |
| `1` | `SHAPES_FROZEN` (buffer sizes and pointers finalized) |
| `2` | `REPLAYING` (steady-state captured graph / command-buffer replay) |
| `3` | `REPLAY_BLOCKED` (fallback observed; inspect diagnostics) |

### B. Native Autoregressive Text Generation & L1/L3 KV Prefix Caching (`SdxTextSession`)

For LLMs, `SdxTextSession` moves the **entire autoregressive engine** — rolling prompt prefill, decode loop, BSHD KV-cache & recurrent-state feedback, full token sampling (`temperature`, `topK`, `topP`, `minP`, `repetitionPenalty`, `frequencyPenalty`, `presencePenalty`, `typicalP`, `xtc`, `seed`), streaming callbacks, cooperative cancellation, and **L1/L3 KV+recurrent prefix caching** — into native C++.

That means an Android app (Kotlin/Java via JavaCPP) and an iOS app (Swift via C ABI) run bit-for-bit identical generation logic.

```java
import org.nd4j.dsp.runtime.SdxRuntime;
import org.nd4j.dsp.runtime.SdxRuntime.ModelOptions;
import org.nd4j.dsp.runtime.SdxRuntime.SdxModel;
import org.nd4j.dsp.runtime.SdxTextSession;
import org.nd4j.dsp.runtime.SdxTextSession.GenerationOptions;
import org.nd4j.dsp.runtime.SdxTextSession.GenerationReport;
import org.nd4j.dsp.runtime.SdxTextSession.GenerationResult;
import org.nd4j.dsp.runtime.SdxTextSession.SessionOptions;

public class SdxTextGenerationExample {
    public static void main(String[] args) {
        String bundlePath = args[0];
        String appCacheDir = args[1];
        long[] promptTokenIds = new long[]{1, 15496, 995}; // tokenized externally (e.g., tokenizers-native)

        ModelOptions modelOpts = ModelOptions.mobileVulkan()
                .deviceCompilationCacheDirectory(appCacheDir);

        // Configure fixed physical context capacity and L3 content-addressed disk KV prefix cache
        SessionOptions sessionOpts = new SessionOptions()
                .fixedContextCapacity(2048)
                .kvPrefixCacheEnabled(true)
                .kvPrefixCacheDirectory(appCacheDir + "/kv-prefix-cache")
                .kvPrefixCacheMaxBytes(512L * 1024 * 1024) // 512 MiB default cap
                .kvPrefixCacheMinTokens(64)
                .kvPrefixCacheModelFingerprint("qwen2.5-1.5b-q4-v1");

        // Optional: pass null to use the bundle's embedded sampling defaults
        GenerationOptions genOpts = new GenerationOptions(256)
                .temperature(0.7)
                .topP(0.9)
                .topK(40)
                .minP(0.05)
                .repetitionPenalty(1.1)
                .seed(42L);

        try (SdxRuntime runtime = SdxRuntime.create();
             SdxModel model = runtime.loadModel(bundlePath, modelOpts);
             SdxTextSession session = model.createTextSession(sessionOpts)) {

            // Stream token IDs on the calling thread; session.cancel() is safe from another thread
            GenerationResult result = session.generate(
                    promptTokenIds,
                    genOpts,
                    tokenId -> System.out.print("[" + tokenId + "] "),
                    null);

            GenerationReport report = result.report();
            System.out.printf(
                    "%nFinish=%s generated=%d decode=%.1f tok/s prefixHit=%d (tier=%d, load=%.2f ms)%n",
                    report.finishReason(),
                    report.generatedTokenCount(),
                    report.decodeTokensPerSecond(),
                    report.prefixCacheHitTokens(),
                    report.prefixCacheHitTier(), // 0=miss, 1=L1 live session reuse, 2=L3 disk restore
                    report.prefixCacheLoadTimeNanos() / 1e6);

            // Continue generation from the last coherent token/KV boundary without re-prefilling
            GenerationResult continued = session.continueGeneration(
                    genOpts,
                    tokenId -> System.out.print("[" + tokenId + "] "),
                    null);
        }
    }
}
```

#### How L1 + L3 KV Prefix Caching Works

- **L1 (live session reuse, `prefixCacheHitTier() == 1`):** If a follow-up prompt shares a token prefix with the session's live KV/recurrent buffers (such as multi-turn chat or a shared system prompt), SDX reuses the matching prefix directly in device memory and prefills only the new suffix.
- **L3 (content-addressed disk snapshot, `prefixCacheHitTier() == 2`):** When enabled (automatically on when `device_compilation_cache_directory` is set, defaulting to `{cache_dir}/kv-prefix-cache` with a 512 MiB cap and 64-token minimum), SDX saves and restores content-addressed KV+recurrent snapshots across app restarts — dramatically cutting time-to-first-token for long system prompts or tool definitions on mobile.

### C. Direct C ABI Example (`dsp_runtime_c.h`)

All structs in `dsp_runtime_c.h` begin with `uint32_t struct_size` for forward ABI compatibility: callers set `.struct_size = sizeof(...)` and the runtime zero-initializes any newer trailing fields.

```c
#include "dsp_runtime_c.h"
#include <stdio.h>

int main(void) {
    sdx_runtime_options_t rt_opts = { .struct_size = sizeof(sdx_runtime_options_t) };
    sdx_runtime_t* runtime = NULL;
    if (sdxCreateRuntime(&rt_opts, &runtime) != SDX_STATUS_OK) return 1;

    sdx_model_options_t model_opts = {
        .struct_size = sizeof(sdx_model_options_t),
        .backend = SDX_BACKEND_VULKAN,
        .strict_backend = 1,
        .allow_runtime_jit = 0,
        .gpu_target = SDX_GPU_TARGET_VULKAN,
        .device_compilation_cache_directory = "/var/cache/myapp/sdx"
    };
    sdx_model_t* model = NULL;
    if (sdxLoadBundle(runtime, "/opt/models/model.sdz", &model_opts, &model) != SDX_STATUS_OK) {
        fprintf(stderr, "load failed: %s\n", sdxGetLastError(runtime));
        sdxDestroyRuntime(runtime);
        return 1;
    }

    const char* outputs[] = { "logits" };
    sdx_context_options_t ctx_opts = {
        .struct_size = sizeof(sdx_context_options_t),
        .bind_model_parameters = 1
    };
    sdx_context_t* ctx = NULL;
    sdxCreateContextWithOptions(model, outputs, 1, &ctx_opts, &ctx);

    float input_data[768] = {0};
    int64_t input_shape[2] = {1, 768};
    sdx_tensor_view_t input_view = {
        .data = input_data,
        .shape = input_shape,
        .rank = 2,
        .dtype = 9, /* FLOAT32 */
        .bytes = sizeof(input_data),
        .device_type = SDX_DEVICE_HOST,
        .device_id = -1
    };

    sdx_run_options_t run_opts = {
        .struct_size = sizeof(sdx_run_options_t),
        .backend = SDX_BACKEND_VULKAN,
        .strict_signature = 1,
        .gpu_target = SDX_GPU_TARGET_VULKAN
    };
    if (sdxRunAllocating(ctx, &input_view, 1, &run_opts) == SDX_STATUS_OK) {
        sdx_tensor_view_t out_view = {0};
        sdxGetOutputTensor(ctx, 0, &out_view);

        sdx_execution_report_t report = { .struct_size = sizeof(sdx_execution_report_t) };
        sdxGetExecutionReport(ctx, &report);
        printf("backend=%d fallback=%d phase=%d runs=%d time=%.2f ms\n",
               report.applied_backend, report.used_fallback,
               report.plan_phase, report.execution_count,
               report.execution_time_ns / 1e6);
    }

    sdxDestroyContext(ctx);
    sdxUnloadModel(model);
    sdxDestroyRuntime(runtime);
    return 0;
}
```

#### Backend Ordinals (`sdx_backend_t`)

`sdx_backend_t` mirrors DSP's `GraphExecutionMode`: `0=AUTO`, `1=SLOT_BY_SLOT`, `2=CUDA_GRAPHS`, `3=NVRTC`, `4=PTX`, `5=TRITON`, `6=MLX`, `7=ARM_HYBRID`, `8=NNAPI`, `10=LEVEL_ZERO`, `11=VULKAN`, `12=METAL`, `13=TPU`, `14=HEXAGON`, `15=OPENVINO`. (Ordinal `9` is reserved; AMD GPUs run via the ZLUDA CUDA build.)

---

## 4. Multi-Language Bindings & Standalone vs. Monolithic Libraries

All six language bindings under `libnd4j/include/dsp/runtime/bindings/` target `SDX_RUNTIME_ABI_VERSION = 1`:

| Language | Binding Mechanism | Notes |
|---|---|---|
| **Java** | JavaCPP (`nd4j-sdx` / `SdxRuntime`, `SdxTextSession`) | Canonical JVM binding; optional `runNd4j(...)` adapter when `nd4j-api` is on the classpath |
| **Kotlin** | Thin Kotlin facade over `nd4j-sdx` (`KotlinSdxRuntime`) | Idiomatic `.use { ... }` lifecycle for Android & JVM |
| **Python** | `ctypes` + `numpy.ndarray` | Includes `python/sdx_sdk_runner.py` exposing SDX over **REST** (binary `NPZ`) and **gRPC** (`bytes+shape+dtype`) |
| **Rust** | Safe RAII FFI wrapper (`sdx_runtime`) | `standalone` Cargo feature links `libsdx_*` directly without a JVM |
| **Swift** | C ABI / XCFramework module (`SdxRuntime`) | Supports macOS and iOS (Metal / MLX) |
| **C#** | `.NET` P/Invoke wrapper | `IDisposable` RAII wrappers over `dsp_runtime_c.h` |

### Standalone (`libsdx_*`) vs. Monolithic (`libnd4j*`) Shared Libraries

Both library flavors export the **exact same `sdx*` C ABI symbols**:

- **Standalone JVM-free libraries (`libsdx_cpu`, `libsdx_cuda`):** Built with CMake flag `-DSD_BUILD_SDX_STANDALONE=ON`. Link directly into Rust, Python, Swift, C#, or C/C++ binaries without pulling in JNI or a JVM. All non-JVM loaders probe for `libsdx_*` first.
- **Monolithic backend libraries (`libnd4jcpu`, `libnd4jcuda`, `libnd4jvulkan`, etc.):** Automatically export the same `sdx*` ABI symbols as a fallback or when running alongside ND4J/SameDiff on the JVM.

---

## 5. GraalVM AOT LLM SDK (`sdx-aot` / `sdx_llm_c.h`)

Core `dsp_runtime_c.h` operates on **token IDs** and **already-packaged `.sdz` bundles**. If you are building a native iOS/Android/C++ LLM app and also want **zero-JVM GGUF import, HuggingFace/MiniJinja tokenization, chat templates, and text-in/text-out generation**, use **`sdx-aot`** (`sdx_llm_c.h`, `SDX_LLM_ABI_VERSION = 2`).

`sdx-aot` compiles DL4J's Java GGUF importer and LLM pipeline ahead of time with **GraalVM Native Image** into a single native C shared library (`libsdx_llm.so` on Android/Linux, or an iOS `XCFramework`):

- `sdxLlmCreateRuntime(...)` — boots a lightweight, thread-bound GraalVM Native Image isolate (no JVM installed on device).
- `sdxLlmPrepareGguf(...)` — verifies a `.gguf` model, imports it once into a canonical `.sdz` inside the app cache, and writes a reusable `sdx-prepared-text-model-v6` JSON descriptor ready for `SdxRuntime` / `SdxTextSession`.
- Text-in / text-out chat & generation entry points with embedded tokenizer and chat-template rendering.

---

## 6. Published Artifacts, Classifiers & Mobile Packaging

All coordinates live under `<groupId>org.eclipse.deeplearning4j</groupId>`:

### Desktop / Server `nd4j-sdx` Classifiers

Because `nd4j-sdx` is a single backend-neutral Maven artifact, non-CPU native classifiers include the backend token so they never collide across backends. See [Backend Classifiers & `-compile` Variants](../backends/classifiers.md#4-backend-classifiers-vs-nd4j-sdx-classifiers) for the full table (for example `linux-x86_64`, `linux-x86_64-cuda-12.9`, `linux-x86_64-vulkan`, `windows-x86_64-cuda-12.9`).

### Android ARM64 (`build-mobile-android-sdx.yml`)

Built with Android NDK `28.1` and GraalVM `21` (API 24+ for Vulkan):

| Coordinate | Type / Classifier | Purpose |
|---|---|---|
| `org.eclipse.deeplearning4j:nd4j-sdx:<ver>:aar:android-arm64-vulkan` | `aar` | Device-only Android ARM64 SDX runtime with cross-vendor **Vulkan** GPU backend (Adreno, Mali, Xclipse, Tensor) |
| `org.eclipse.deeplearning4j:nd4j-sdx:<ver>:aar:android-arm64-tensor-g3` | `aar` | Device-only Android ARM64 SDX runtime tuned for **Google Tensor G3 / NNAPI** |
| `org.eclipse.deeplearning4j:sdx-aot:<ver>:zip:android-arm64` | `zip` | Standalone Android ARM64 AOT LLM SDK (`libsdx_llm.so` + CPU GGUF importer closure) |
| `org.eclipse.deeplearning4j:tokenizers-native:<ver>:jar:android-arm64` | `jar` | Native HuggingFace / MiniJinja tokenizer library for Android ARM64 |

### iOS ARM64 (`build-mobile-ios-sdx.yml`)

Built on Apple Silicon (`macos-15`, minimum deployment target **iOS 16.0**, stock Oracle GraalVM 21 — no Gluon required) with Apple MLX / Metal enabled on `iphoneos`:

| Coordinate | Type / Classifier | Purpose |
|---|---|---|
| `org.eclipse.deeplearning4j:sdx-aot:<ver>:zip:ios-arm64-metal-xcframework` | `zip` | iOS `arm64` (`iphoneos` + `iphonesimulator`) Metal/MLX XCFramework bundle |
| `org.eclipse.deeplearning4j:nd4j-native:<ver>:jar:ios-arm64` | `jar` | Native CPU slice for iOS ARM64 |
| `org.eclipse.deeplearning4j:tokenizers-native:<ver>:jar:ios-arm64` | `jar` | Native tokenizer slice for iOS ARM64 |

### Supporting SDX Modules

| Artifact ID | Purpose |
|---|---|
| `nd4j-sdx` | JavaCPP session API (`SdxRuntime`, `SdxTextSession`) + backend-disambiguated native shims |
| `nd4j-sdx-preset` | JavaCPP native bindings for `dsp_runtime_c.h` (`SdxNative`) |
| `nd4j-sdx-model` | Host offline compiler & cache (`SdxModelCompiler`, `SdxCompilerCli`, `SdxModelCache`) |
| `nd4j-sdx-litertlm` | On-device LiteRT-LM chat session provider (`SdxLiteRtLmChatSession`) |

### Gradle Setup (Android Example)

In your Android app's `build.gradle`:

```groovy
repositories {
    google()
    mavenCentral()
    // Optional: nightly snapshots ahead of the next release:
    maven { url "https://central.sonatype.com/repository/maven-snapshots/" }
}

dependencies {
    def dl4jVersion = "1.0.0-rewrite-alpha2" // or "1.0.0-SNAPSHOT"

    // Pick the accelerator AAR matching your target device fleet:
    implementation "org.eclipse.deeplearning4j:nd4j-sdx:${dl4jVersion}:android-arm64-vulkan@aar"
    // Or for Google Tensor G3 / NNAPI:
    // implementation "org.eclipse.deeplearning4j:nd4j-sdx:${dl4jVersion}:android-arm64-tensor-g3@aar"

    // Native Android tokenizers
    implementation "org.eclipse.deeplearning4j:tokenizers-native:${dl4jVersion}:android-arm64"
}
```

### Read-Only AOT Policy from JVM SameDiff & Disk Cache Management

If you stay inside JVM `SameDiff` (for example on an edge Linux box) rather than calling `SdxRuntime` directly, you can enforce the same zero-JIT policy via `sd.dsp().setArtifactPolicy(...)`:

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Collections;
import java.util.Map;

// 1. Load your SameDiff / .sdz model
SameDiff sd = SameDiff.load(modelFile, false);

// 2. Attach the native plan and lock execution to prebuilt artifacts
sd.compileNativeDynamicShapePlan(Collections.singletonList("logits"));
sd.dsp().setArtifactPolicy(false /* allowRuntimeJit */, runtimeArtifactDir, null);

// 3. Execute with zero runtime JIT compilation
Map<String, INDArray> out = sd.output(Collections.singletonMap("input", inputTensor), "logits");
```

On desktop/host machines, inspect and prune stale cache entries across Tier-0 (`dsp_plan`), Tier-1 (`VulkanSpirvDiskCache`), Tier-2 (`VulkanPipelineCache`), `triton_kernel`, and `openvino_model` via `DiskCaches`:

```bash
java -cp ... org.nd4j.linalg.factory.DiskCaches report 10
java -cp ... org.nd4j.linalg.factory.DiskCaches purge all stale
```

---

## See Also

- [SDX WebGPU & WebAssembly Runtime](./sdx-webgpu-wasm.md) — exporting SDWP v1 + WebGPU-legal SPIR-V 1.3 bundles for browser WASM + WebGPU execution (`SdxWebRunner`, `sdx-web-runtime`)
- [Standalone SDX Runtime & GraalVM Native Image Walkthrough](../../examples/sdx-mobile-and-native-image.md) — runnable Java, Kotlin, Swift, Rust, Python, C#, and WebAssembly quickstarts (`sdx-runtime-examples`)
- [Backend Classifiers & `-compile` Variants](../backends/classifiers.md) — exact `nd4j-sdx` vs. backend classifier coordinates
- [DSP Framework Overview](./dsp-framework.md) — plan compilation, KernelSpec lowering, and multi-tier disk caches
- [DSP Execution Engine](./dsp.md) — optimizer passes, buffer coloring, and DSP configuration reference
- [Hardware Backends](../backends/hardware-backends.md) — full silicon-to-backend matrix including Android Vulkan, Hexagon, and Apple Metal
- [GraalVM Native Image Configuration](../../config/graalvm.md) — building JVM apps into standalone native binaries
