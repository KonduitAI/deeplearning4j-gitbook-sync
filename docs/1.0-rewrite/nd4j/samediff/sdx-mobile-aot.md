---
title: "Mobile & Standalone SDX Runtime (Android, iOS & AOT)"
description: "Deploying SameDiff + DSP models to Android (Vulkan / Tensor G3 AARs), iOS (Apple Metal XCFramework), and non-JVM AOT runtimes via nd4j-sdx, sdx-aot, and nd4j-sdx-litertlm"
---

# Mobile & Standalone SDX Runtime (Android, iOS & AOT)

In Deeplearning4j 1.0.0-rewrite, **SDX** packages SameDiff + DSP compiled plans and native runtimes for **Android**, **iOS**, and **standalone non-JVM / GraalVM AOT** deployments. You can ship offline-compiled `.sdz` plans and SPIR-V / Metal artifacts without bundling a full JVM training stack on device.

---

## Published Mobile & SDX Artifacts

All coordinates live under `<groupId>org.eclipse.deeplearning4j</groupId>`:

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

### JVM & Cross-Platform SDX Modules

| Artifact ID | Purpose |
|---|---|
| `nd4j-sdx-model` | Portable `.sdz` model & offline artifact-bundle compiler (`SdxModelCompiler`) |
| `nd4j-sdx-preset` | JavaCPP native bindings for the C SDX runtime (`sdx_*` API) |
| `nd4j-sdx-litertlm` | On-device LiteRT-LM chat session provider (`SdxLiteRtLmChatSession`) |

---

## Gradle Setup (Android Example)

In your Android app's `build.gradle`:

```groovy
repositories {
    google()
    mavenCentral()
    // While staging 1.0.0-rewrite snapshots:
    maven { url "https://central.sonatype.com/repository/maven-snapshots/" }
}

dependencies {
    def dl4jVersion = "1.0.0-rewrite" // or "1.0.0-SNAPSHOT"

    // Pick the accelerator AAR matching your target device fleet:
    implementation "org.eclipse.deeplearning4j:nd4j-sdx:${dl4jVersion}:android-arm64-vulkan@aar"
    // Or for Google Tensor G3 / NNAPI:
    // implementation "org.eclipse.deeplearning4j:nd4j-sdx:${dl4jVersion}:android-arm64-tensor-g3@aar"

    // Native Android tokenizers
    implementation "org.eclipse.deeplearning4j:tokenizers-native:${dl4jVersion}:android-arm64"
}
```

---

## Offline Precompilation & Read-Only AOT Bundles

On mobile and edge devices, runtime JIT shader compilation increases cold-start latency. Use DSP's **read-only artifact policy** to load precompiled plans and Vulkan SPIR-V / driver cache bundles directly from an app asset directory with runtime JIT disabled:

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.util.Collections;
import java.util.Map;

// 1. Load your SameDiff / .sdz model
SameDiff sd = SameDiff.load(modelFile, false);

// 2. Pre-compile or attach the native plan and lock execution to prebuilt artifacts
sd.compileNativeDynamicShapePlan(Collections.singletonList("logits"));
sd.dsp().setArtifactPolicy(false /* allowRuntimeJit */, runtimeArtifactDir, null);

// 3. Execute with zero runtime JIT compilation
Map<String, INDArray> out = sd.output(Collections.singletonMap("input", inputTensor), "logits");
```

On desktop/host machines, inspect and prune stale cache entries across Tier-0 (`dsp_plan`), Tier-1 (`VulkanSpirvDiskCache`), Tier-2 (`VulkanPipelineCache`), `triton_kernel`, and `openvino_model` via `org.nd4j.linalg.factory.DiskCaches`:

```bash
java -cp ... org.nd4j.linalg.factory.DiskCaches report 10
java -cp ... org.nd4j.linalg.factory.DiskCaches purge all stale
```

---

## Non-JVM Language Bindings & Examples

- **C API & Language Bindings (Java JNA, Kotlin, Python, Rust, Swift, C#):** See [DSP Execution Engine — DSP Runtime SDK](./dsp.md#dsp-runtime-sdk).
- **Full conformance & end-to-end SDX examples:** Located in the main `deeplearning4j` repository under `nd4j/sdx-runtime-examples` (activate with Maven profile `-Psdx`), with lightweight language quickstarts and WebAssembly demos in `deeplearning4j-examples/sdx-runtime-examples`.
- **GraalVM Native Image:** See [GraalVM Native Image](../../config/graalvm.md) and `deeplearning4j-examples/graalvm-native-image-example`.

---

## See Also

- [DSP Framework Overview](./dsp-framework.md) — plan compilation, KernelSpec lowering, and multi-tier disk caches
- [Hardware Backends](../backends/hardware-backends.md) — full silicon-to-backend matrix including Android Vulkan and Apple Metal
- [DSP Execution Engine](./dsp.md) — `sdx_*` C API reference and language wrappers
