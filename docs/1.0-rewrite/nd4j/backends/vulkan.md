---
title: "Vulkan Backend (nd4j-vulkan)"
description: "Cross-vendor Vulkan GPU meta-backend — Maven coordinates, published desktop and Android classifiers, -compile vs base, SPIR-V disk cache, and SDX mobile packaging"
---

# Vulkan Backend (`nd4j-vulkan`)

`nd4j-vulkan` is ND4J's **cross-vendor GPU meta-backend** (`libnd4jvulkan`). Instead of binding to a single GPU vendor SDK, it targets the host Vulkan 1.1+ loader and dispatches portable SPIR-V compute shaders across **NVIDIA** (no CUDA toolkit required), **AMD** (RADV / AMDVLK / Windows Vulkan), **Intel** (ANV / Arc / Xe), **Broadcom VideoCore V3D 4.2+** (Raspberry Pi 4B/5), **Android mobile GPUs** (Qualcomm Adreno, ARM Mali, Samsung Xclipse, Google Tensor), and **Apple MoltenVK**.

See [Backend Classifiers & `-compile` Variants](./classifiers.md) for how classifier resolution works across all backends, and [DSP Lowering & Delegation Backends](../samediff/dsp-backends.md) for the Vulkan SPIR-V lowering pipeline.

---

## Maven Dependencies

### Recommended: `nd4j-vulkan-platform`

Unlike `nd4j-native-platform` (which pulls every OS/arch classifier), `nd4j-vulkan-platform` resolves **only** the classifier matching `${javacpp.platform}${javacpp.platform.extension}` so desktop builds never pull Android binaries and vice versa:

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-vulkan-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```

### Explicit Classifier (Desktop, Android, or `-compile`)

To pin an exact target OS/architecture or select `-compile`:

```xml
<dependencies>
  <!-- Platform-neutral Java bindings & VulkanBackend SPI -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-vulkan</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Target-specific native JAR -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-vulkan</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64</classifier>
  </dependency>
</dependencies>
```

---

## Published Classifiers

| `nd4j-vulkan` Classifier | Matching `nd4j-sdx` Classifier | Target Platform | Runtime / Compiler Profile |
|---|---|---|---|
| `linux-x86_64` | `linux-x86_64-vulkan` | Linux x86_64 | Vulkan 1.1+ runtime with Triton/MLIR SPIR-V lowering enabled (`-Dlibnd4j.triton=ON`, `mlir=true`) |
| `linux-x86_64-compile` | `linux-x86_64-vulkan-compile` | Linux x86_64 | Dedicated MLIR-to-SPIR-V compiler lane (`build-deploy-linux-vulkan-mlir.yml`) |
| `linux-arm64` | `linux-arm64-vulkan` | Linux ARM64 (Raspberry Pi 4B/5, Graviton, ARM SBCs) | Vulkan 1.1+ runtime with Triton/MLIR SPIR-V lowering enabled (`-Dlibnd4j.triton=ON`, `mlir=true`) |
| `linux-arm64-compile` | `linux-arm64-vulkan-compile` | Linux ARM64 | Dedicated MLIR-to-SPIR-V compiler lane (`build-deploy-linux-vulkan-mlir.yml`) |
| `windows-x86_64` | `windows-x86_64-vulkan` | Windows x86_64 | Base Vulkan runtime (no managed LLVM/MLIR JIT) |
| `android-arm64` | `android-arm64-vulkan` | Android ARM64 (API 24+, NDK r27d) | Lean mobile Vulkan runtime (no on-device LLVM/MLIR; runs precompiled/AOT SPIR-V bundles) |

> **SDX disambiguation:** Notice that `nd4j-vulkan` uses `linux-x86_64` / `linux-x86_64-compile` (no `-vulkan` in the classifier because the artifact ID already says `nd4j-vulkan`), whereas the backend-neutral `nd4j-sdx` artifact uses `linux-x86_64-vulkan` / `linux-x86_64-vulkan-compile` / `android-arm64-vulkan` so Vulkan and CPU/CUDA SDX JARs never collide.

---

## `-compile` vs. Base (None) on Vulkan

Vulkan has a distinct split between **desktop JIT compilation** and **lean runtime / AOT deployment**:

| Aspect | Base (No `-compile`) | `-compile` (`linux-x86_64-compile`, `linux-arm64-compile`) |
|---|---|---|
| **Platforms published** | `linux-x86_64`, `linux-arm64`, `windows-x86_64`, `android-arm64` | `linux-x86_64-compile`, `linux-arm64-compile` |
| **Windows & Android behavior** | Ships **runtime-only** Vulkan SPIR-V execution without bundling LLVM/MLIR. On Android, models consume precompiled SPIR-V bundles (`compiledArtifacts.vulkanSpirv`) produced ahead of time on desktop Linux. | Not published for Windows or Android (mobile devices do not ship an on-device LLVM/MLIR toolchain). |
| **Linux behavior** | The `linux-x86_64` and `linux-arm64` base lanes (`build-deploy-linux-vulkan.yml`) already include Triton/MLIR SPIR-V lowering for interactive desktop/server Vulkan GPU workloads. | The `-compile` lane (`build-deploy-linux-vulkan-mlir.yml`) isolates the dedicated MLIR SPIR-V compiler build (without Triton-only flags) for strict MLIR lowering and offline SPIR-V bundle generation. |
| **JVM selection flag** | None required (default base path) | `-Djavacpp.platform.extension=-compile` |

### Using `-compile` on Linux

```xml
<dependency>
  <groupId>org.eclipse.deeplearning4j</groupId>
  <artifactId>nd4j-vulkan</artifactId>
  <version>${dl4j.version}</version>
</dependency>
<dependency>
  <groupId>org.eclipse.deeplearning4j</groupId>
  <artifactId>nd4j-vulkan</artifactId>
  <version>${dl4j.version}</version>
  <classifier>linux-x86_64-compile</classifier>
</dependency>
```

Launch the JVM with the matching extension:

```bash
java -Djavacpp.platform.extension=-compile -jar myapp.jar
```

---

## Prerequisites & Runtime Configuration

### Host Vulkan Driver

- **Linux:** Install the Vulkan ICD loader (`libvulkan1`) and your GPU vendor's Mesa/proprietary ICD (`mesa-vulkan-drivers` for AMD RADV, Intel ANV, Broadcom V3D; NVIDIA driver includes its Vulkan ICD). Verify with `vulkaninfo --summary`.
- **Windows:** Standard GPU drivers from NVIDIA, AMD, or Intel include `vulkan-1.dll`.
- **Android:** API 24+ ships `libvulkan.so` as part of the Android NDK/platform; no external loader is required.

### Selecting a Specific Vulkan Device

On multi-GPU hosts (for example, an integrated Intel iGPU plus a discrete AMD or NVIDIA GPU), select the physical device index or inspect device discovery via Vulkan environment properties:

```bash
# Verify which backend and device loaded
java -jar myapp.jar
# Look for VulkanBackend initialization and selected VkPhysicalDevice in logs
```

### SPIR-V Pipeline & Disk Caching

Compiled SPIR-V modules are keyed by device capability profile (API version, subgroup/float-control features, workgroup limits) and persisted in the SPIR-V disk cache so repeat startups avoid recompiling shaders. For offline mobile packaging (SDX `.sdx` bundles with precompiled SPIR-V and `allow_runtime_jit = 0`), see [Mobile & Standalone SDX Runtime](../samediff/sdx-mobile-aot.md). To export WebGPU-legal SPIR-V 1.3 (`SDWP v1`) bundles for client-side browser execution via WebAssembly + WebGPU, see [SDX WebGPU & WebAssembly Runtime](../samediff/sdx-webgpu-wasm.md).

---

## When to Choose Vulkan vs. a Vendor GPU Backend

- **Choose `nd4j-vulkan`** when you want **one cross-vendor GPU binary** across NVIDIA (without a CUDA toolkit), AMD, Intel, Raspberry Pi V3D, or Android GPUs, or when targeting devices without a native vendor backend.
- **Choose [`nd4j-cuda`](./cuda.md)** on NVIDIA GPUs when you need cuBLASLt, cuDNN 9.x, FlashAttention/Tensor Core kernels, and CUDA Graphs.
- **Choose [`nd4j-zluda`](./zluda.md)** on AMD ROCm desktop/server GPUs when you want CUDA-ABI workloads backed by `rocBLAS` / `hipBLASLt` / `MIOpen`.
