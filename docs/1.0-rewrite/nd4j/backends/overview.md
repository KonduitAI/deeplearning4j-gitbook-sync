---
title: "Backends Overview"
description: "How ND4J's backend system works — SPI mechanism, backend selection, and the relationship between nd4j-native and nd4j-cuda"
---

# ND4J Backends Overview

ND4J is a backend-agnostic numerical computing library. The `nd4j-api` module defines all public interfaces — `INDArray`, `Nd4j`, `DataBuffer`, ops — but contains no native execution code. Actual computation is provided by a separate backend JAR that is resolved at startup. This separation means you can switch between a CPU and a GPU implementation purely by swapping a Maven dependency, with no changes to your application code.

This page explains the architecture that makes this possible, how ND4J discovers and loads the backend, and the practical rules for choosing and placing backends on the classpath.


## Backend Architecture

The central abstraction is `org.nd4j.linalg.factory.Nd4jBackend`. Every backend provides a concrete subclass that:

1. Reports whether the backend is available in the current environment (e.g., checks that CUDA drivers are present for the GPU backend).
2. Returns a `DataBufferFactory` and an `NDArrayFactory` specific to that backend.
3. Specifies the memory model (on-heap vs. off-heap) and any configuration properties.

The hardware backends in `1.0.0-rewrite` (all under `<groupId>org.eclipse.deeplearning4j</groupId>`) include:

| Backend | Artifact | Hardware |
|---|---|---|
| `nd4j-native` | `org.eclipse.deeplearning4j:nd4j-native-platform` | CPU (`x86_64`, `arm64`: Linux, Windows, macOS Apple Silicon, Android) |
| `nd4j-cuda` | `org.eclipse.deeplearning4j:nd4j-cuda-12.9-platform` *(also `12.6`, `13.1`)* | NVIDIA GPUs (`x86_64`, plus `linux-arm64` on CUDA 13.1) |
| `nd4j-vulkan` *(meta-backend)* | `org.eclipse.deeplearning4j:nd4j-vulkan-platform` | Cross-vendor Vulkan GPUs (NVIDIA, AMD, Intel, Broadcom V3D Pi, Android Adreno/Mali/Tensor, Apple MoltenVK) |
| `nd4j-zluda` | `org.eclipse.deeplearning4j:nd4j-zluda-12.9-platform` | AMD ROCm GPUs via ZLUDA (`rocm-7.2.4` default, `6.2.4`, `10.0.0`) |
| `nd4j-metal` | `org.eclipse.deeplearning4j:nd4j-metal` | Apple Silicon Metal / MLX GPUs |
| `nd4j-tpu` / `nd4j-hexagon` | `org.eclipse.deeplearning4j:nd4j-tpu` / `nd4j-hexagon` | Google Cloud TPU (PJRT) / Qualcomm Hexagon NPU |

See [Hardware Backends (1.0.0-rewrite)](./hardware-backends.md) for the full silicon-to-backend alignment matrix and published platform lanes.

Every backend delegates to **libnd4j**, a C++ compute engine with `KernelSpec` lowering and DSP compiled execution. The Java layer is a thin JNI wrapper; nearly all arithmetic runs inside native code.


## SPI (Service Provider Interface) Mechanism

ND4J uses the standard Java SPI mechanism defined in `java.util.ServiceLoader`. When `Nd4j` is first referenced in your application, it calls `ServiceLoader.load(Nd4jBackend.class)` and iterates over all registered providers.

Each backend JAR ships a service registration file at:

```
META-INF/services/org.nd4j.linalg.factory.Nd4jBackend
```

The file contains one line: the fully-qualified class name of the backend implementation. For example, inside `nd4j-native`:

```
org.nd4j.linalg.cpu.nativecpu.CpuBackend
```

And inside `nd4j-cuda-12.9`:

```
org.nd4j.linalg.jcublas.JCublasBackend
```

When the JVM's class loader scans the classpath at startup, it picks up every `META-INF/services/org.nd4j.linalg.factory.Nd4jBackend` entry it finds and makes those implementations available to `ServiceLoader`.


## Backend Selection and Initialization

ND4J's initialization sequence, condensed:

1. `ServiceLoader.load(Nd4jBackend.class)` collects all available backend implementations found on the classpath.
2. Each discovered backend is polled with `backend.isAvailable()`. For `nd4j-native` this always returns `true`; for `nd4j-cuda` it returns `true` only when a compatible CUDA runtime and at least one CUDA-capable GPU are detected.
3. The first available backend is selected. Priority among multiple available backends is determined by the `getPriority()` method on each `Nd4jBackend`; higher numbers win. The CUDA backend has higher priority than the CPU backend so that, on a machine where both JARs are present and CUDA is available, the GPU backend is chosen automatically.
4. The chosen backend initializes its native libraries, allocates internal memory pools, and registers its factories with the `Nd4j` class.

You can inspect which backend was loaded at runtime:

```java
System.out.println(Nd4j.getBackend().getClass().getName());
// org.nd4j.linalg.cpu.nativecpu.CpuBackend  (CPU)
// org.nd4j.linalg.jcublas.JCublasBackend     (GPU)
```

To force a specific backend regardless of priority, set the system property before any ND4J class is loaded:

```
-Dbackend.type=CPU
```

Or configure it programmatically before the first `Nd4j` call:

```java
System.setProperty("backend.type", "CPU");
```


## Practical Rule: One Backend on the Classpath

You should place **exactly one backend** on the classpath. Having both `nd4j-native` and `nd4j-cuda` on the classpath at the same time is unsupported — while the priority mechanism will pick one, the presence of both JARs can cause classpath conflicts, unexpected native library loading, and hard-to-debug initialization errors.

The clean approach is to use Maven profiles to switch backends between environments:

```xml
<profiles>
  <!-- CPU profile (default) -->
  <profile>
    <id>cpu</id>
    <activation><activeByDefault>true</activeByDefault></activation>
    <dependencies>
      <dependency>
        <groupId>org.eclipse.deeplearning4j</groupId>
        <artifactId>nd4j-native-platform</artifactId>
        <version>${dl4j.version}</version>
      </dependency>
    </dependencies>
  </profile>

  <!-- GPU profile -->
  <profile>
    <id>cuda</id>
    <dependencies>
      <dependency>
        <groupId>org.eclipse.deeplearning4j</groupId>
        <artifactId>nd4j-cuda-12.9-platform</artifactId>
        <version>${dl4j.version}</version>
      </dependency>
    </dependencies>
  </profile>
</profiles>
```

Build for CPU: `mvn package` (default profile).
Build for GPU: `mvn package -P cuda`.


## Platform JARs and Native Classifier Resolution

Native libraries (`.so`, `.dll`, `.dylib`) are bundled inside the backend JARs using [JavaCPP Presets](https://github.com/bytedeco/javacpp-presets). There are two packaging options:

### `-platform` artifact (recommended)

`nd4j-native-platform` and `nd4j-cuda-12.9-platform` are aggregator POMs that pull in native JARs for **all supported operating systems and CPU architectures**: Linux x86_64, Linux ARM64, macOS x86_64, Windows x86_64, and more.

Use `-platform` for:
- Projects distributed as fat JARs or Docker images that may run on multiple operating systems.
- CI/CD pipelines that build on one OS and deploy to another.
- Situations where you want to avoid thinking about classifier management.

```xml
<dependency>
  <groupId>org.eclipse.deeplearning4j</groupId>
  <artifactId>nd4j-native-platform</artifactId>
  <version>1.0.0-rewrite</version>
</dependency>
```

### Non-platform artifact with classifier

When you know the exact target platform and want a smaller JAR, add only the native JAR for that platform using the `javacpp.platform` classifier:

```xml
<dependency>
  <groupId>org.eclipse.deeplearning4j</groupId>
  <artifactId>nd4j-native</artifactId>
  <version>1.0.0-rewrite</version>
</dependency>

<!-- Natives for current host platform only -->
<dependency>
  <groupId>org.eclipse.deeplearning4j</groupId>
  <artifactId>nd4j-native</artifactId>
  <version>1.0.0-rewrite</version>
  <classifier>linux-x86_64</classifier>
</dependency>
```

Available classifiers for `nd4j-native`:

| Classifier | Platform |
|---|---|
| `linux-x86_64` | Linux 64-bit x86 |
| `linux-x86_64-avx2` | Linux 64-bit x86 with AVX2 |
| `linux-x86_64-avx512` | Linux 64-bit x86 with AVX-512 |
| `linux-arm64` | Linux ARM64 (AArch64) |
| `linux-ppc64le` | Linux PowerPC 64-bit little-endian |
| `windows-x86_64` | Windows 64-bit x86 |
| `macosx-x86_64` | macOS 64-bit x86 |
| `macosx-arm64` | macOS Apple Silicon (M1/M2) |

The `-platform` artifact simply depends on all of the classifiers above simultaneously.

### `-compile` extension classifier (1.0.0-rewrite)

In the 1.0.0-rewrite release, each platform classifier also has a `-compile` variant (e.g., `linux-x86_64-compile`) that bundles the DSP JIT compilation stack: Triton (MLIR-based GPU JIT), NVRTC (CUDA runtime compiler), PTX (string-template GPU kernels), and MLIR CPU JIT. The base classifier runs standard ops and CUDA graph capture/replay but does not include JIT kernel fusion.

The trade-off is binary size and deployment complexity vs. performance: the base classifier is smaller and has fewer native dependencies, while `-compile` enables the full DSP optimization pipeline for maximum throughput — particularly impactful for transformer and LLM inference.

```xml
<!-- Base: standard ops, no JIT fusion -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>1.0.0-rewrite</version>
    <classifier>linux-x86_64</classifier>
</dependency>

<!-- Compile: full DSP JIT stack (Triton + MLIR) -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>1.0.0-rewrite</version>
    <classifier>linux-x86_64-compile</classifier>
</dependency>
```

When using the `-platform` artifact, select the `-compile` variant via:

```
-Djavacpp.platform.extension=-compile
```

See [Hardware Backends](./hardware-backends#2-classifier-variants-base-vs-compile) for the full trade-off analysis and decision guide.


## Classpath Resolution at Startup

When your application starts, the JVM loads classes on demand. The backend is initialized the first time any code touches the `Nd4j` class. The sequence:

1. `Nd4j` static initializer fires.
2. `ServiceLoader` scans the classpath for `META-INF/services/org.nd4j.linalg.factory.Nd4jBackend`.
3. Each registered backend class is instantiated and `isAvailable()` is tested.
4. The winning backend calls its `load()` method, which:
   - Extracts native libraries from the JAR to a temp directory if needed (JavaCPP handles this).
   - Calls `System.load()` on the native shared library.
   - Allocates workspace memory and initializes thread pools.
5. `Nd4j.factory()`, `Nd4j.getBlasWrapper()`, and other singletons are pointed at the backend's implementations.

From this point on every `Nd4j.create(...)`, `INDArray.mmul(...)`, etc. dispatches through the native backend.

If no backend is found on the classpath, ND4J throws `ND4JIllegalStateException: No nd4jbackend found` at step 2. The fix is always to add a backend dependency, not to modify ND4J source code.


## Performance: Both Backends Are Native

A common misconception is that the CPU backend is a "pure Java fallback." It is not. Both backends call into libnd4j C++ code via JNI:

- `nd4j-native` uses **BLAS** (OpenBLAS or MKL) for matrix operations and uses SIMD intrinsics (SSE4, AVX2, AVX-512) compiled into libnd4j for element-wise ops.
- `nd4j-cuda` uses **cuBLAS** for matrix operations and custom CUDA kernels for element-wise ops.

The only Java-side difference between them is which native shared library is loaded and which factory classes are registered. All INDArray method signatures, broadcasting rules, indexing semantics, and op semantics are identical across both backends.


## See Also

- [CPU Backend (nd4j-native)](./cpu) — Maven setup, AVX tuning, BLAS configuration, threading
- [CUDA Backend (nd4j-cuda)](./cuda) — CUDA version matrix, cuDNN, multi-GPU, memory management
- [Memory and Workspaces](../../core-concepts/memory-and-workspaces) — off-heap memory, workspace scopes, leak detection
