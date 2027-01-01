---
title: "SDX WebGPU & WebAssembly Runtime"
description: "Ahead-of-time DSP compilation of SameDiff and GGUF models to WebGPU-legal SPIR-V 1.3 (SDWP v1) and browser execution via sdx-web-runtime (WASM + Naga + WebGPU)"
---

# SDX WebGPU & WebAssembly Runtime

Deeplearning4j `1.0.0-rewrite` extends the **Dynamic Shape Plan (DSP)** and **Vulkan KernelSpec MLIR** lowering stack to target **browsers and headless WebGPU** directly. Models authored in **SameDiff** or imported from **GGUF / ONNX / SafeTensors** are compiled ahead of time into a binary **SDWP v1** plan (`plan.bin`) plus deduplicated **WebGPU-legal SPIR-V 1.3** compute shaders (`artifacts/webgpu/*.spv`), packaged alongside uncompressed `.sdnb` weight shards into a single `.sdz` archive, and executed client-side inside **WebAssembly + WebGPU** via `sdx-web-runtime`.

> **Key architectural principle:** All op lowering, range fusion, quantized direct-dequant GEMV, mixed-precision `FP32 × FP16` GEMV, and scratch-buffer coloring live in **Layer 2 (`libnd4j` DSP / KernelSpec / Vulkan MLIR)** — never as hand-coded model shaders inside the browser WASM runtime.

---

## 1. Three-Layer Compilation & Execution Architecture

```text
Layer 1: Model & Graph (JVM SameDiff / GGUF / ONNX / .sdz)
  SameDiff graph + STORED .sdnb weight shards
        │
        │  Shape & freeze NativeDynamicShapePlan on nd4j-vulkan
        ▼
Layer 2: DSP / KernelSpec / WebGPU SPIR-V Lowering (libnd4j C++ / MLIR)
  • VulkanOpLowerings.cpp + WebPlanExporter.cpp:
      - Direct-dequant ggml_qmatmul (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K)
      - Mixed FLOAT32 × HALF coalesced GEMV (VulkanCoalescedMatmul)
      - Multi-op range fusion (laneDispatchRuns), causal_conv1d, scratch coloring
  • WebGpuSpirvLowering.cpp (webGpuLowerMlirToSpirv):
      - Reuses shared KernelSpec SPIR-V legalization (soft f64, i64->2×i32,
        packed narrow ints, software bf16/f16, subnormal legalization)
      - Converts Vulkan push constants to Uniform bindings
      - Inserts signless-to-signed bitcasts for spirv.ConvertSToF / ConvertFToS
      - Expands WebGPU extended multiplications & enforces binding limits
  • Emits: plan.bin (SDWP v1) + deduplicated artifacts/webgpu/*.spv
        │
        │  Package as STORED ZIP64 .sdz (zero weight duplication)
        ▼
Layer 3: Zero-Bespoke-Shader Browser Runtime (sdx-web-runtime WASM + WebGPU)
  • Streams .sdnb weight slices straight into WebGPU weight slabs (OPFS-cached)
  • Translates SPIR-V 1.3 → validated WGSL in-browser via Naga 24
  • Hoists static init steps once at load time & dispatches compiled plan steps
  • Zero hand-coded fusion or model-specific WGSL kernels in WASM
```

### Why Lowering Stays in Layer 2

Keeping every fusion and quantized matmul inside `libnd4j`'s KernelSpec / Vulkan MLIR compiler provides three structural benefits:

1. **Single source of numerical truth:** Desktop Vulkan, Android Vulkan, and browser WebGPU share the exact same KernelSpec op semantics, reduction ordering, NaN propagation, and quantized dequantization math.
2. **Quantized weights stay compact end-to-end:** `ggml_qmatmul` kernels read raw `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` blocks straight from WebGPU storage buffers with no FP16/FP32 weight materialization or VRAM blowup.
3. **Zero-duplication `.sdz` packaging:** `WebPlanExporter` records `WebWeightStorage::SDZ_ENTRY_RANGE` offsets pointing directly into the source `.sdz` archive's `STORED` `.sdnb` shards, so weights are never copied twice and can be range-streamed directly into GPU buffers.

---

## 2. Java & C ABI Export and Serving API

`nd4j-sdx` ships both the native export bridge (`SdxRuntime.SdxContext#exportWebPlan`) and a self-contained browser runner (`SdxWebRunner`) that bundles `sdx_web_runtime_bg.wasm`, `sdx_web_runtime.js`, `sdx-web-host.js`, and `index.html` as classpath resources under `org/nd4j/dsp/runtime/web/` with zero external Node/npm dependencies.

### Exporting, Packaging, and Serving from Java

Run at least one warmup `ctx.run(...)` on `nd4j-vulkan` (so DSP freezes live tensor shapes and compiles segments), export the SDWP v1 plan, package it with the source `.sdz` weight shards, and serve it locally:

```java
import org.nd4j.dsp.runtime.SdxRuntime;
import org.nd4j.dsp.runtime.SdxWebRunner;

import java.nio.file.Path;
import java.nio.file.Paths;

public class ExportWebGpuModel {
    public static void main(String[] args) throws Exception {
        Path sourceSdz = Paths.get("model.sdz");
        Path exportDir = Paths.get("build/web-export");
        Path webSdz = Paths.get("build/model-web.sdz");

        try (SdxRuntime runtime = SdxRuntime.create();
             SdxRuntime.SdxModel model = runtime.loadModel(sourceSdz.toString(), null);
             SdxRuntime.SdxContext ctx = model.createContext(null)) {

            // 1. Run once with representative inputs so DSP freezes shapes & compiles segments
            // ctx.run(...);

            // 2. Export SDWP v1 plan.bin + WebGPU-legal SPIR-V 1.3 shaders
            boolean allowF16 = true;        // enables WebGPU shader-f16 where supported
            boolean allowSubgroups = false; // enable only when targeting subgroup-capable browsers
            ctx.exportWebPlan(exportDir.toString(), allowF16, allowSubgroups);
        }

        // 3. Package plan.bin + artifacts/webgpu/*.spv + STORED .sdnb shards into one .sdz
        SdxWebRunner.packageWebSdz(exportDir, sourceSdz, webSdz);

        // 4. Serve locally using the bundled WASM + Naga WebGPU runner (JDK HttpServer)
        try (SdxWebRunner runner = SdxWebRunner.serve(webSdz, 8088)) {
            System.out.println("WebGPU runner listening at " + runner.url());
            runner.openInBrowser();
            Thread.currentThread().join();
        }
    }
}
```

For quick iteration directly from a live shaped context, `SdxWebRunner.serveContext(ctx, sourceSdz, 8088, allowF16, allowSubgroups)` combines export, packaging, and HTTP serving in a single call.

### C ABI (`dsp_runtime_c.h`)

The same export entry point is exposed on `libnd4jvulkan` / `libsdx_vulkan` for C, C++, Rust, Python, Swift, and C# callers:

```c
int sdxExportWebPlan(
    sdx_context_t context,
    const char* output_dir,
    int allow_f16,
    int allow_subgroups);
```

### Headless CLI Validation (`sdx-web`)

The Rust crate under `libnd4j/include/dsp/runtime/web/` builds both the browser `wasm32` library (`sdx_web_runtime_bg.wasm`) and a native headless `wgpu` CLI binary (`sdx-web`) used by `WebGpuEndToEndExportTest` (`platform-tests`) to validate SPIR-V → WGSL translation and verify float parity on real GPUs against native `nd4j-vulkan` execution.

---

## 3. Target Capabilities (`WebGpuDeviceCaps`) & Browser Requirements

`WebGpuSpirvLowering` compiles against an explicit capability profile (`libnd4j/include/graph/webgpu/WebGpuSpirvLowering.h`):

| Capability | Default | Effect |
|---|---|---|
| **Core WebGPU** | Always on | 32-bit float/int storage, logical addressing, Uniform + StorageBuffer bindings only (no push constants), `maxStorageBuffersPerShaderStage >= 8`, `maxStorageBufferBindingSize >= 128 MiB`, `maxComputeWorkgroupSizeX = 256` |
| **`allowF16` (`shader-f16`)** | `false` (`true` recommended on modern GPUs) | Enables native FP16 storage/arithmetic inside WebGPU shaders; otherwise lowers FP16 operations in software using 32-bit storage/math |
| **`allowSubgroups` (`subgroups`)** | `false` | Enables WebGPU subgroup shuffle collectives (`subgroupSize = 32`); keep `false` for maximum cross-browser compatibility |

### Browser & Platform Notes

- **SecureContext requirement:** Browsers expose `navigator.gpu` only on `http://localhost` / `http://127.0.0.1` or over **`https://`**. Serving a WebGPU runner over plain `http://` on a LAN IP disables WebGPU in Chrome/Edge.
- **Linux GPUs (AMD RADV / Intel ANV):** On Linux Chromium/Chrome, WebGPU requires Vulkan support (`--enable-unsafe-webgpu` / `--enable-features=Vulkan` on older builds; modern Chrome 131+ with RADV/ANV exposes WebGPU + `shader-f16` automatically).
- **Offline model caching:** Browser hosts can cache downloaded `.sdnb` shards in the browser's Origin Private File System (OPFS) keyed by ETag so subsequent reloads skip network transfer.

---

## 4. Verified Decode Performance Profile

Measured end-to-end in Chrome WebGPU on **LFM2.5-1.2B-Instruct** (zero hand-coded fusion kernels in WASM; 100% compiled by Layer 2 `VulkanOpLowerings` + `WebPlanExporter` + `WebGpuSpirvLowering`):

| Configuration | Shaders | Plan Steps | GPU VRAM | RTX 4090 (Chrome 131) | AMD Radeon 780M (RDNA 3 RADV) |
|---|---:|---:|---:|---:|---:|
| Unfused FP16 baseline | — | — | ~2,500 MiB | ~26 tok/s | — |
| **Layer 2 Fused FP16** (`VulkanCoalescedMatmul` `FP32×FP16` + range fusion) | 58 | 845 | 2,495 MiB | **98.5 – 108.0 tok/s** | **26.4 – 28.0 tok/s** (~73.4 GB/s) |
| **Layer 2 Direct-Dequant Q4_K_M** (`ggml_qmatmul` `Q4_K`/`Q6_K` + range fusion) | 44 | 535 | 1,219 MiB | **165.1 – 166.4 tok/s** | — |

---

## 5. Source Locations

| Component | Path in `deeplearning4j` |
|---|---|
| WebGPU SPIR-V 1.3 lowering & legalization | `libnd4j/include/graph/webgpu/WebGpuSpirvLowering.{h,cpp}` |
| SDWP v1 binary plan format & exporter | `libnd4j/include/graph/webgpu/WebPlanFormat.{h,cpp}`, `WebPlanExporter.{h,cpp}` |
| Vulkan / WebGPU fused GEMV & quantized op lowerings | `libnd4j/include/graph/vulkan/VulkanOpLowerings.cpp` |
| Rust WASM + Naga + headless `wgpu` runtime (`sdx-web`) | `libnd4j/include/dsp/runtime/web/` (`Cargo.toml`, `src/`) |
| Java export & self-contained browser server | `nd4j/nd4j-backends/nd4j-backend-impls/nd4j-sdx/.../SdxRuntime.java`, `SdxWebRunner.java` |
| End-to-end export + GPU parity test | `platform-tests/.../autodiff/sdx/WebGpuEndToEndExportTest.java` |

---

## See Also

- [SDX Runtime: Architecture, C ABI, Mobile & AOT](./sdx-mobile-aot.md) — native C ABI, mobile Android/iOS packaging, and offline AOT compilation
- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md) — shared KernelSpec IR and SPIR-V legalization passes
- [DSP Lowering & Delegation Backends](./dsp-backends.md) — full catalog of all 13 KernelSpec engine lanes including Vulkan
- [Vulkan Backend (`nd4j-vulkan`)](../backends/vulkan.md) — host Vulkan compiler lane, classifiers, and SPIR-V disk caches
- [Standalone SDX Runtime & GraalVM Native Image Walkthrough](../../examples/sdx-mobile-and-native-image.md) — runnable multi-language SDX examples
- [Kompile Browser WebGPU Runner](https://docs.getkompile.com/local-models/webgpu-browser-runner) — turnkey CLI (`kompile local-models web-compile` / `web-serve`), HTTPS Web Harness UI, OPFS weight caching, and client/server diagnostics telemetry built on DL4J's SDX WebGPU stack
