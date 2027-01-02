---
title: "Backend Classifiers & -compile Variants"
description: "How ND4J Maven/JavaCPP native classifiers work in 1.0.0-rewrite — artifact IDs, platform bases, ISA/helper/ROCm extensions, SDX classifiers, and -compile vs base across every backend"
---

# Backend Classifiers & `-compile` Variants

In Deeplearning4j `1.0.0-rewrite`, Java API JARs are platform-neutral while native compute engines (`libnd4jcpu`, `libnd4jcuda`, `libnd4jvulkan`, `libnd4jlevelzero`, `libnd4jtpu`, `libnd4jhexagon`) are distributed as **classified JARs** resolved by Maven/Gradle and loaded at runtime by JavaCPP.

This page explains how classifier coordinates are constructed, how `-platform` aggregators differ from explicit `<classifier>` dependencies, how `nd4j-sdx` avoids classifier collisions across backends, and exactly what **`-compile` vs. base (no `-compile`)** means on every backend.

> **Alpha Testing & Performance Disclaimer (`1.0.0-rewrite-alpha2`):** A published classifier means CI built and packaged that target, **not** that every backend is hardware-validated or fully tuned. In this alpha, testing has focused primarily on **NVIDIA CUDA**, **Vulkan**, **Android**, **Intel x86_64 CPUs**, and **ARM64 CPUs**. Backends such as **Apple Metal / MPS / MLX**, **ZLUDA / AMD ROCm**, **Intel Level Zero**, **Google Cloud TPU**, and **Qualcomm Hexagon** are **untested or experimental**, and performance optimization is still in progress across all backends.

## 1. Anatomy of a Backend Dependency

A native backend coordinate has three orthogonal parts:

```
<groupId>:<artifactId>:<version>[:<classifier>]
           └──────────┘            └───────────┘
           Backend + ABI           <os>-<arch>[<extension>]
```

1. **Artifact ID** selects the **backend** — and, for CUDA-ABI backends, the **CUDA toolkit version**:
   - `nd4j-native` (CPU across Linux, Windows, macOS, Android)
   - `nd4j-cuda-12.6`, `nd4j-cuda-12.9`, `nd4j-cuda-13.1` (NVIDIA CUDA)
   - `nd4j-vulkan` (cross-vendor Vulkan GPU meta-backend)
   - `nd4j-zluda-12.9` (AMD ROCm via ZLUDA on CUDA 12.9 ABI)
   - `nd4j-metal` (Apple Silicon Metal / MLX)
   - `nd4j-levelzero` (Intel oneAPI Level Zero)
   - `nd4j-tpu` (Google Cloud TPU via StableHLO / PJRT)
   - `nd4j-hexagon` (Qualcomm Hexagon NPU via `hexagon-mlir`)
2. **Platform base (`javacpp.platform`)** selects the **OS and CPU architecture**:
   - `linux-x86_64`, `linux-arm64`, `windows-x86_64`, `macosx-arm64`, `android-arm64`, `android-x86_64`
3. **Platform extension (`javacpp.platform.extension`)** selects optional **SIMD ISA**, **vendor helper library**, **ROCm runtime**, and/or **JIT compiler stack (`-compile`)**:
   - Empty `""` — base runtime (no extension)
   - SIMD / ABI extensions — `-avx2`, `-avx512`, `-compat` (AlmaLinux 8 / older glibc)
   - Helper library extensions — `-onednn`, `-cudnn`, `-armcompute`, `-nnapi`, `-mps`
   - ROCm runtime extensions — `-zluda-rocm-7.2.4` (default), `-zluda-rocm-6.2.4`, `-zluda-rocm-10.0.0`
   - Compiler extensions — `-compile`, plus valid combinations (`-compile-avx2`, `-compile-avx512`, `-mps-compile`, `-compile-nnapi`, `-zluda-rocm-7.2.4-compile`, etc.)

> **Common mistake:** Do **not** include `-cuda-12.9` inside the `<classifier>` of `nd4j-cuda-12.9`. The CUDA version already lives in the artifact ID, so the classifier on `nd4j-cuda-12.9` is `linux-x86_64`, `linux-x86_64-cudnn`, or `linux-x86_64-compile` — **not** `linux-x86_64-cuda-12.9-compile`. (The `-cuda-12.9` token appears only in the backend-neutral `nd4j-sdx` artifact; see [Section 4](#4-backend-classifiers-vs-nd4j-sdx-classifiers).)

---

## 2. `-platform` Aggregators vs. Explicit `<classifier>` Dependencies

Most backends offer two ways to declare dependencies:

### Option A: `-platform` aggregator artifact

| Aggregator Artifact | What it pulls in |
|---|---|
| `nd4j-native-platform` | Unclassified `nd4j-native` + base classifiers for `linux-x86_64`, `linux-arm64`, `windows-x86_64`, `macosx-arm64`, `android-arm64`, `android-x86_64` + OpenBLAS & MKL presets |
| `nd4j-cuda-12.9-platform` *(also `12.6`, `13.1`)* | Unclassified `nd4j-cuda-<ver>` + base classifiers for `linux-x86_64` and `windows-x86_64` + `org.bytedeco:cuda-platform` |
| `nd4j-vulkan-platform` | Unclassified `nd4j-vulkan` + **only** `${javacpp.platform}${javacpp.platform.extension}` for the building host/target |
| `nd4j-zluda-12.9-platform` | Unclassified `nd4j-zluda-12.9` + the active OS profile's `${javacpp.platform}${javacpp.platform.extension}` (defaults to `-zluda-rocm-7.2.4`) |
| `nd4j-levelzero-platform` *(source build)* | Unclassified `nd4j-levelzero` + `${javacpp.platform}${javacpp.platform.extension}` |

Backends that target a single host/toolchain platform (`nd4j-tpu`, `nd4j-hexagon`, `nd4j-metal`) do not have a separate `-platform` aggregator; depend directly on the backend artifact and its classifier.

### Option B: Explicit unclassified JAR + single native `<classifier>` (recommended for lean deployments & `-compile`)

When you know the target OS/architecture — or whenever you want a non-base variant like `-compile`, `-cudnn`, `-onednn`, `-avx2`, or `-zluda-rocm-10.0.0` — depend on **both** the unclassified Java JAR and the exact classified native JAR (or its modular helper artifact ID on Maven Central, see below):

```xml
<dependencies>
  <!-- 1. Platform-neutral Java bindings & backend SPI -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- 2. Exact native binary classifier (base on nd4j-cuda-12.9, or modular helper artifact for -cudnn / -compile) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-compile</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-compile</classifier>
  </dependency>
</dependencies>
```

### Maven Central Modular Helper Artifact IDs (`1.0.0-rewrite-alpha2`)

Because Sonatype Central Portal enforces a ~2 GiB per-deployment bundle cap, oversized non-base backend extensions and per-OS/ROCm runtimes are published under dedicated modular helper artifact IDs (each with transitive POM dependencies back to the base backend artifact and any `-deps2` shard, so JavaCPP loads them identically from the classpath):

| Backend | Base Artifact ID | Published Helper Artifact IDs (`1.0.0-rewrite-alpha2`) |
|---|---|---|
| **CPU** | `nd4j-native` | `nd4j-native-avx2`, `nd4j-native-avx512`, `nd4j-native-onednn`, `nd4j-native-armcompute`, `nd4j-native-mps`, `nd4j-native-compile`, `nd4j-native-compile-avx2`, `nd4j-native-onednn-compile` |
| **CUDA 12.9** | `nd4j-cuda-12.9` | `nd4j-cuda-12.9-cudnn`, `nd4j-cuda-12.9-compile` |
| **CUDA 13.1** | `nd4j-cuda-13.1` | `nd4j-cuda-13.1-cudnn`, `nd4j-cuda-13.1-compile` |
| **CUDA 13.5** | `nd4j-cuda-13.5` | `windows-arm64` / `windows-arm64-compile` directly on `nd4j-cuda-13.5` |
| **CUDA 12.6** | `nd4j-cuda-12.6` | `nd4j-cuda-12.6-linux-x86_64`, `nd4j-cuda-12.6-windows-x86_64`, `nd4j-cuda-12.6-cudnn-{linux,windows}-x86_64`, `nd4j-cuda-12.6-compile-{linux,windows}-x86_64` |
| **ZLUDA (AMD ROCm)** | `nd4j-zluda-12.9` | `nd4j-zluda-12.9-rocm-{6.2.4,7.2.4,10.0.0}[-compile]-linux-x86_64`, `nd4j-zluda-12.9-rocm-7.2.4-windows-x86_64` (pulls any `-deps2` shard transitively) |

---

## 3. Runtime Extension Selection (`javacpp.platform.extension`)

When you load a **non-base** classifier (anything with an extension suffix such as `-compile`, `-cudnn`, `-avx2`, `-onednn`, `-mps-compile`, or `-zluda-rocm-7.2.4-compile`), JavaCPP resolves native libraries inside the JAR at:

```
org/nd4j/linalg/.../bindings/<javacpp.platform><javacpp.platform.extension>/
```

Tell the JVM which extension to load via `-Djavacpp.platform.extension`:

```bash
# Example: Linux x86_64 with -compile
java -Djavacpp.platform.extension=-compile -jar myapp.jar

# Example: Linux x86_64 CPU with oneDNN + AVX2
java -Djavacpp.platform.extension=-onednn-avx2 -jar myapp.jar

# Example: Linux x86_64 ZLUDA ROCm 7.2.4 with Triton/MLIR JIT
java -Djavacpp.platform.extension=-zluda-rocm-7.2.4-compile -jar myapp.jar
```

Verify the active platform and extension at runtime:

```java
System.out.println("platform=" + System.getProperty("javacpp.platform"));
System.out.println("extension=" + System.getProperty("javacpp.platform.extension"));
System.out.println("backend=" + Nd4j.getBackend().getClass().getName());
```

If `-Djavacpp.platform.extension` is omitted, JavaCPP searches the unextended base directory (`<os>-<arch>`). If only a `-compile` (or `-avx2`, `-cudnn`, etc.) native JAR is on the classpath without setting `-Djavacpp.platform.extension`, JavaCPP will fail to find the library under the base path unless the extension property matches the JAR's classifier suffix.

---

## 4. Backend Classifiers vs. `nd4j-sdx` Classifiers

The **SDX Runtime** (`org.eclipse.deeplearning4j:nd4j-sdx`) is DL4J's portable, AOT-capable deployment runtime and C ABI (`dsp_runtime_c.h`) for running `.sdz` bundles across desktop, mobile (Android/iOS), and non-JVM languages — see **[SDX Runtime: Architecture, C ABI, Mobile & AOT](../samediff/sdx-mobile-aot.md)** for a full introduction. Because `nd4j-sdx` is a single backend-neutral artifact shared across CPU, CUDA, Vulkan, and ZLUDA, it disambiguates non-CPU classifiers by inserting the backend token so native JARs from different backends never collide on the same Maven coordinates:

| Backend | Backend JAR (`artifactId` + `classifier`) | Matching `nd4j-sdx` `classifier` |
|---|---|---|
| CPU (`nd4j-native`) | `nd4j-native` : `linux-x86_64-compile` | `linux-x86_64-compile` |
| CUDA 12.9 (`nd4j-cuda-12.9`) | `nd4j-cuda-12.9` : `linux-x86_64-compile` | `linux-x86_64-cuda-12.9-compile` |
| CUDA 12.9 cuDNN | `nd4j-cuda-12.9` : `linux-x86_64-cudnn` | `linux-x86_64-cuda-12.9-cudnn` |
| Vulkan (`nd4j-vulkan`) | `nd4j-vulkan` : `linux-x86_64-compile` | `linux-x86_64-vulkan-compile` |
| Vulkan base | `nd4j-vulkan` : `android-arm64` | `android-arm64-vulkan` |
| ZLUDA (`nd4j-zluda-12.9`) | `nd4j-zluda-12.9` : `linux-x86_64-zluda-rocm-7.2.4-compile` | `linux-x86_64-zluda-rocm-7.2.4-compile` |

---

## 5. `-compile` vs. Base (None) Across Every Backend

At a high level, **base (no `-compile`)** ships the runtime compute engine, precompiled op kernels, BLAS/vendor math libraries, and DSP graph planning/replay — without bundling an embedded LLVM/MLIR/Triton JIT compiler toolchain (except where a backend's runtime inherently requires one, noted below). **`-compile`** adds the **DSP JIT compilation stack** for runtime kernel fusion and target-specific code generation at the cost of larger native artifacts.

| Backend | Base (No `-compile`) | `-compile` Variant(s) | Key Trade-Off |
|---|---|---|---|
| **[CPU (`nd4j-native`)](./cpu.md)** | Precompiled C++ SIMD kernels (SSE4.1 / `-avx2` / `-avx512` / NEON), OpenBLAS/MKL, optional `-onednn` / `-armcompute` / `-nnapi` / `-mps` helpers, DSP shape freezing & eager/delegated replay | Linux (`x86_64`, `arm64`), macOS (`arm64`), Android (`arm64`, `x86_64`): bundles **MLIR + Triton CPU** managed LLVM JIT (+ `oneDNN` on Linux x86_64, `Accelerate/MPS` on `-mps-compile`, `NNAPI` on `-compile-nnapi`). Windows `windows-x86_64-compile`: native MSVC compile variant (`windowsNativeCompile`, without Linux managed LLVM/MLIR) | Smallest footprint & fastest startup on base vs. fused CPU JIT kernels for transformer/elementwise chains on `-compile` |
| **[CUDA (`nd4j-cuda-*`)](./cuda.md)** | Precompiled CUDA kernels, cuBLAS/cuBLASLt, optional `-cudnn` (cuDNN 9.x), and **DSP CUDA Graph capture & replay** (`CUDA_GRAPHS`) | Linux (`x86_64` 12.6/12.9/13.1, `arm64` 13.1): bundles **Triton GPU MLIR JIT** (`-Dlibnd4j.triton=ON`) + NVRTC/PTX runtime kernel fusion on top of CUDA Graphs. Windows (`x86_64` 12.6/12.9/13.1): `windows-x86_64-compile` native MSVC compile variant | Base already eliminates kernel-launch overhead via CUDA Graphs; `-compile` fuses elementwise/attention/norm subgraphs to cut global VRAM bandwidth |
| **[Vulkan (`nd4j-vulkan`)](./vulkan.md)** | Desktop Linux (`linux-x86_64`, `linux-arm64`) base lanes ship with Vulkan SPIR-V + Triton/MLIR runtime lowering enabled; **Windows (`windows-x86_64`)** and **Android (`android-arm64`)** base lanes ship runtime-only SPIR-V execution (no on-device LLVM/MLIR compiler) for precompiled/AOT SPIR-V bundles | `linux-x86_64-compile` and `linux-arm64-compile` are dedicated **MLIR-to-SPIR-V compiler** lanes (`build-deploy-linux-vulkan-mlir.yml`) for full MLIR/KernelSpec SPIR-V compilation and AOT bundle generation | Base on Windows/Android stays lean for mobile/desktop deployment; Linux `-compile` provides the dedicated MLIR SPIR-V compilation pipeline |
| **[ZLUDA / AMD ROCm (`nd4j-zluda-12.9`)](./zluda.md)** | `<os>-x86_64-zluda-rocm-<ver>` (`7.2.4`, `6.2.4`, `10.0.0`): bundled ZLUDA + ROCm user-space runtime (`rocBLAS`, `hipBLASLt`, `rocSPARSE`, `MIOpen`), precompiled CUDA-ABI kernels translated to AMD GPUs, graph replay | **Linux only:** `linux-x86_64-zluda-rocm-<ver>-compile` adds **managed Triton + MLIR JIT** on top of ZLUDA. Windows ZLUDA publishes base ROCm lanes only (MSVC managed Triton/MLIR is not supported) | Base works on both Linux and Windows AMD GPUs; Linux `-compile` adds Triton/MLIR kernel fusion |
| **[Apple Metal & MPS/MLX (`nd4j-metal` / `nd4j-native`)](./metal.md)** | `nd4j-native` `macosx-arm64` (CPU base) and `macosx-arm64-mps` (Apple Accelerate + MPS/MLX GPU delegation); standalone `nd4j-metal` (`macosx-arm64`, source build) | `nd4j-native` `macosx-arm64-compile` (CPU + MLIR/Triton) and `macosx-arm64-mps-compile` (MPS/MLX + Accelerate + MLIR/Triton) | Choose `-mps` for lightweight Apple Silicon GPU acceleration or `-mps-compile` when you also want MLIR/Triton CPU/fusion compilation |
| **[Intel Level Zero (`nd4j-levelzero`)](./levelzero.md)** | *Source-build / experimental* (`linux-x86_64`, `windows-x86_64`): Level Zero runtime + CPU-derived host/device dispatch without managed MLIR/LLVM JIT | Built from source with `-Dlibnd4j.mlir=ON` / `-Dlibnd4j.triton=ON` to enable MLIR-to-SPIR-V kernel compilation on Intel Arc/Xe GPUs (no prebuilt CI `-compile` lane yet; use `nd4j-vulkan-platform` for prebuilt Intel GPU JARs) | Prebuilt Intel GPU users should pick `nd4j-vulkan-platform`; Level Zero is for direct oneAPI/Intel GPU source builds |
| **[Google Cloud TPU (`nd4j-tpu`)](./tpu.md)** | `linux-x86_64`: emits **StableHLO IR** and compiles on-device through the **PJRT / XLA** plugin (`libtpu.so`), with OpenBLAS CPU host fallback | **No separate `-compile` classifier** — XLA/PJRT graph compilation is intrinsic to the base `nd4j-tpu` backend | Every TPU execution compiles through PJRT/XLA by design; no second classifier is needed |
| **[Qualcomm Hexagon NPU (`nd4j-hexagon`)](./hexagon.md)** | `linux-x86_64`: host **`hexagon-mlir`** compiler & QNN toolchain lane that compiles graphs to Hexagon HVX/HTP binaries; on-device Android loads precompiled artifacts via SDX | **No separate `-compile` classifier** — `linux-x86_64` already carries the AOT `hexagon-mlir` compilation pipeline, while mobile devices never run on-device LLVM | Compile/pack on `linux-x86_64`, deploy lean AOT bundles to Android Snapdragon devices |

### What happens at runtime when `-compile` is absent?

Without `-compile`, **DSP still runs** — `DynamicShapePlan` still optimizes the graph, freezes shapes, and captures/replays native execution plans:

- `GraphExecutionMode.AUTO` automatically picks the best available execution mode for the installed classifier (for example, `CUDA_GRAPHS` on base CUDA, `oneDNN` / `OpenVINO` / functional replay on base CPU, or precompiled SPIR-V pipelines on base Vulkan).
- Requesting a JIT-only mode (`TRITON`, `NVRTC_JIT`, `PTX_JIT`) without the compiler stack falls back cleanly to `AUTO` / `CUDA_GRAPHS` when fallback is enabled (`dspFallbackToAutoIfTritonUnavailable`), or reports that the compiler backend is not compiled into the loaded library.

---

## 6. Per-Backend Guides

Use the dedicated guide for your target hardware to copy exact Maven/Gradle coordinates, environment variables, and `-compile` vs. base details:

- [CPU Backend (`nd4j-native`)](./cpu.md)
- [CUDA Backend (`nd4j-cuda`)](./cuda.md)
- [Vulkan Backend (`nd4j-vulkan`)](./vulkan.md)
- [ZLUDA / AMD ROCm Backend (`nd4j-zluda`)](./zluda.md)
- [Apple Metal & MPS/MLX Backend (`nd4j-metal`)](./metal.md)
- [Intel Level Zero Backend (`nd4j-levelzero`)](./levelzero.md)
- [Google Cloud TPU Backend (`nd4j-tpu`)](./tpu.md)
- [Qualcomm Hexagon NPU Backend (`nd4j-hexagon`)](./hexagon.md)
- [Hardware Backends Silicon Alignment Matrix](./hardware-backends.md)
