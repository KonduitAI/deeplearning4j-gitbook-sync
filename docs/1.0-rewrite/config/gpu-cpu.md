---
title: "GPU and CPU Setup"
description: "Configuring GPU and CPU backends — CUDA setup, multi-GPU, CPU optimizations, and backend switching"
---

## Overview

DL4J delegates all numerical computation to ND4J (N-Dimensional Arrays for Java). ND4J supports a CPU backend (`nd4j-native-platform`) that uses OpenBLAS and AVX-optimized C++ code, and CUDA GPU backends such as `nd4j-cuda-12.9-platform` that target NVIDIA GPUs. You select the backend purely through your project dependencies — no code changes are needed to switch between CPU and GPU.

This page covers CPU backend setup, GPU backend setup, CUDA requirements, switching between backends, multi-GPU configuration, and how to verify which backend is active.

## CPU Backend Setup

### Maven

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native-platform</artifactId>
    <version>1.0.0-rewrite-alpha2</version>
</dependency>
```

The `-platform` artifact bundles native binaries for Linux x86_64 (+ AlmaLinux 8 `-compat`), Linux ARM64, macOS ARM64 (Apple Silicon), Windows x86_64, and Android (`android-arm64` API 21+, `android-x86_64` API 23+). For a single-platform deployment, use `nd4j-native` with an explicit classifier (e.g., `linux-x86_64`, `linux-arm64`, `linux-x86_64-onednn`, or `linux-x86_64-compile`) to reduce JAR size.

### Gradle

```groovy
implementation "org.eclipse.deeplearning4j:nd4j-native-platform:1.0.0-rewrite-alpha2"
```

### What the CPU backend uses

The CPU backend links against OpenBLAS for BLAS operations (matrix multiply, etc.) and uses platform-optimized code paths for AVX2 and AVX-512 where the CPU supports them. Intel MKL is used when available and detected automatically. The startup log will report which BLAS vendor was selected:

```
o.n.l.a.o.e.DefaultOpExecutioner - Blas vendor: [MKL]
```
or
```
o.n.l.a.o.e.DefaultOpExecutioner - Blas vendor: [OPENBLAS]
```

## GPU Backend Setup

### Prerequisites

Before using the CUDA backend, ensure the following are installed on your system:

1. **NVIDIA GPU** supported by the selected CUDA release. The current CUDA 12.9 release lane is built for compute capabilities 8.6 and 9.0; check the release matrix before deploying older hardware.
2. **CUDA Toolkit** matching the version in the ND4J artifact name. For `nd4j-cuda-12.9`, install CUDA 12.9 or a compatible 12.x release.
3. **NVIDIA Driver** compatible with the installed CUDA version. Consult the [NVIDIA CUDA release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/) for driver version requirements.

To verify CUDA is installed:

```shell
nvcc --version
nvidia-smi
```

`nvidia-smi` shows the driver version and all detected GPUs.

### Maven — CUDA Backend

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>1.0.0-rewrite-alpha2</version>
</dependency>
```

### Gradle — CUDA Backend

```groovy
implementation "org.eclipse.deeplearning4j:nd4j-cuda-12.9-platform:1.0.0-rewrite-alpha2"
```

**Important:** Do not include both `nd4j-native-platform` and `nd4j-cuda-*-platform` in the same project. ND4J will pick one backend at startup (typically the first one found on the classpath), which may not be the one you intend.

## Switching Between Hardware Backends (CPU, CUDA, Vulkan, Metal, Level Zero, ZLUDA, TPU, Hexagon)

The cleanest approach is to use a Maven property (or Gradle variable) to select the backend. See [Backend Classifiers & `-compile` Variants](../nd4j/backends/classifiers.md) for the full classifier matrix and `-compile` vs. base breakdown, and [Hardware Backends](../nd4j/backends/hardware-backends.md) for silicon-to-backend alignment.

| Artifact ID (`-Dnd4j.backend=...`) | Hardware Target | Published OS / Arch Lanes | Guide |
|---|---|---|---|
| `nd4j-native` / `nd4j-native-platform` | CPU (x86_64 / ARM64 — OpenBLAS, oneDNN, ArmCompute, OpenVINO, Triton CPU, Accelerate/MPS/MLX) | `linux-x86_64` (+ AlmaLinux 8 `-compat`), `linux-arm64`, `windows-x86_64`, `macosx-arm64`, `android-arm64` (API 21+), `android-x86_64` (API 23+) | [CPU](../nd4j/backends/cpu.md) |
| `nd4j-cuda-12.9-platform` (also `12.6`, `13.1`) | NVIDIA CUDA GPUs (cuBLAS, cuDNN 9.10, CUDA Graphs, Triton/NVRTC/PTX) | `linux-x86_64`, `windows-x86_64` (`12.6`/`12.9`/`13.1`); `linux-arm64` (`13.1` SBSA) — each with base, `-cudnn`, `-compile` | [CUDA](../nd4j/backends/cuda.md) |
| `nd4j-vulkan-platform` *(cross-vendor meta-backend)* | **Any Vulkan 1.1+ GPU**: NVIDIA (no CUDA toolkit), AMD (RADV/AMDVLK), Intel (ANV), **Broadcom VideoCore V3D 4.2+** (Raspberry Pi 4B/5), Qualcomm Adreno / ARM Mali / Samsung Xclipse / Google Tensor, Apple MoltenVK | `linux-x86_64`, `linux-arm64`, `windows-x86_64`, `android-arm64` (API 24+); plus `linux-x86_64-compile` & `linux-arm64-compile` | [Vulkan](../nd4j/backends/vulkan.md) |
| `nd4j-zluda-12.9-platform` | AMD ROCm GPUs via ZLUDA (`rocm-7.2.4` default, `rocm-6.2.4`, `rocm-10.0.0`; MIOpen/Triton) | `linux-x86_64` (base & `-compile`), `windows-x86_64` (base) | [ZLUDA / ROCm](../nd4j/backends/zluda.md) |
| `nd4j-native` (`macosx-arm64-mps*`) / `nd4j-metal` | Apple Silicon Metal / MPS / MLX GPUs | `macosx-arm64-mps`, `macosx-arm64-mps-compile` (published); `nd4j-metal` (source build) | [Apple Metal & MPS/MLX](../nd4j/backends/metal.md) |
| `nd4j-levelzero-platform` *(source-build / experimental)* | Intel Arc / Xe GPUs via oneAPI Level Zero (use `nd4j-vulkan-platform` for prebuilt Intel GPU JARs) | Source build (`linux-x86_64`, `windows-x86_64`) | [Intel Level Zero](../nd4j/backends/levelzero.md) |
| `nd4j-tpu` | Google Cloud TPU (StableHLO / PJRT) | `linux-x86_64` | [Google Cloud TPU](../nd4j/backends/tpu.md) |
| `nd4j-hexagon` | Qualcomm Hexagon NPU (`hexagon-mlir` / QNN) | `linux-x86_64` toolchain / `android-arm64` SDX runtime | [Qualcomm Hexagon](../nd4j/backends/hexagon.md) |

> **Vulkan as a Cross-Vendor Meta-Backend:** Unlike vendor-specific GPU backends (`nd4j-cuda-*`, `nd4j-zluda-12.9-platform`, `nd4j-metal`, `nd4j-levelzero-platform`), `nd4j-vulkan-platform` targets the host Vulkan loader and runs portable SPIR-V compute shaders on NVIDIA, AMD, Intel, Broadcom VideoCore V3D (Raspberry Pi 4B/5), Android GPUs (Adreno/Mali/Tensor), and Apple MoltenVK from a single backend artifact. See [Vulkan as a Cross-Vendor GPU Meta-Backend](../nd4j/backends/hardware-backends.md#vulkan-as-a-cross-vendor-gpu-meta-backend) for vendor-backend vs. Vulkan guidance.

### Maven

```xml
<properties>
    <!-- Switch to nd4j-cuda-12.9-platform, nd4j-vulkan-platform, nd4j-metal, etc. -->
    <nd4j.backend>nd4j-native-platform</nd4j.backend>
    <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
    <dependency>
        <groupId>org.eclipse.deeplearning4j</groupId>
        <artifactId>${nd4j.backend}</artifactId>
        <version>${dl4j.version}</version>
    </dependency>
</dependencies>
```

You can then override on the command line without editing the file:

```shell
mvn package -Dnd4j.backend=nd4j-cuda-12.9-platform
```

### Gradle

```groovy
ext {
    nd4jBackend = project.findProperty('nd4jBackend') ?: 'nd4j-native-platform'
    dl4jVersion = '1.0.0-rewrite-alpha2'
}

dependencies {
    implementation "org.eclipse.deeplearning4j:${nd4jBackend}:${dl4jVersion}"
}
```

Override at build time:

```shell
gradle build -Pnd4jBackend=nd4j-cuda-12.9-platform
```

## Verifying Which Backend Is Active

ND4J logs which backend it loads at startup. Look for these lines:

**CPU:**
```
o.n.l.f.Nd4jBackend       - Loaded [CpuBackend] backend
o.n.l.a.o.e.DefaultOpExecutioner - Backend used: [CPU]; OS: [Linux]
o.n.l.a.o.e.DefaultOpExecutioner - Cores: [8]; Memory: [31.3GB];
o.n.l.a.o.e.DefaultOpExecutioner - Blas vendor: [OPENBLAS]
```

**GPU:**
```
o.n.l.f.Nd4jBackend       - Loaded [JCublasBackend] backend
o.n.l.a.o.e.DefaultOpExecutioner - Backend used: [CUDA]; OS: [Linux]
o.n.l.a.o.e.DefaultOpExecutioner - Cores: [16]; Memory: [31.3GB];
o.n.l.a.o.e.DefaultOpExecutioner - Blas vendor: [CUBLAS]
o.n.l.a.o.e.DefaultOpExecutioner - Device Name: [NVIDIA GeForce RTX 3090]; CC: [8.6]; Total/free memory: [25769803776]
```

You can also check programmatically:

```java
System.out.println("Backend: " + Nd4j.getBackend().getClass().getName());
// CPU:  org.nd4j.linalg.cpu.nativecpu.CpuBackend
// GPU:  org.nd4j.linalg.jcublas.JCublasBackend
```

## Multi-GPU Configuration

If the host has multiple GPUs and CUDA is configured to expose only one, you can enable multi-GPU usage at the start of your `main()` method:

```java
CudaEnvironment.getInstance().getConfiguration().allowMultiGPU(true);
```

### ParallelWrapper for Data-Parallel Training

For training a single model across multiple GPUs using data parallelism, use `ParallelWrapper`:

```java
MultiLayerNetwork model = ...; // build or load your model

ParallelWrapper wrapper = new ParallelWrapper.Builder(model)
    // Number of prefetch DataSets per worker
    .prefetchBuffer(8)
    // One worker per GPU
    .workers(4)
    // Average gradients every N iterations (higher = faster, potentially less stable)
    .averagingFrequency(3)
    // Log score after each averaging step
    .reportScoreAfterAveraging(true)
    // ENABLED uses workspace-based memory management (default)
    .workspaceMode(WorkspaceMode.ENABLED)
    .build();

wrapper.fit(trainIterator);
```

Each worker thread gets its own GPU context. `workers` should be set equal to the number of physical GPUs available.

### Controlling Which GPU Is Used

To pin the process to a specific GPU device:

```java
// Use device 1 (second GPU) instead of device 0
CudaEnvironment.getInstance().getConfiguration().setDeviceLocalThread(1);
```

To query available devices:

```java
int numGpus = CudaEnvironment.getInstance().getConfiguration().getAvailableDevices().size();
System.out.println("Available GPUs: " + numGpus);
```

### Memory Management with Multiple GPUs

When using multiple GPUs, each device has its own memory pool. Total off-heap memory allocation is shared across all devices. To ensure each GPU has sufficient memory:

```shell
-Dorg.bytedeco.javacpp.maxbytes=16G   # total off-heap, shared across all GPUs
-Dorg.bytedeco.javacpp.maxphysicalbytes=20G
```

See the [Memory Configuration](./memory) page for detailed guidance.

## CPU Optimizations

### AVX Extensions

ND4J's CPU backend automatically uses the best available AVX instruction set (SSE4.2, AVX2, AVX-512) supported by the CPU. No manual configuration is needed. However, when comparing performance across machines, be aware that newer CPUs with AVX-512 support will significantly outperform older hardware.

To check which AVX level is active, look for log lines at startup or run:

```java
System.out.println(System.getProperty("os.arch"));
// Check CPU features on Linux:
// cat /proc/cpuinfo | grep flags | head -1
```

### OpenMP Threads

The CPU backend uses OpenMP for thread-level parallelism within each operation. By default it uses the number of physical CPU cores. If you are running multiple DL4J models or processes on the same machine, reduce the thread count to avoid resource contention:

```shell
# Set before launching the JVM
export OMP_NUM_THREADS=4
```

Or in Java (must be set before ND4J initializes):

```java
System.setProperty("OMP_NUM_THREADS", "4");
```

Setting `OMP_NUM_THREADS` lower than the core count is beneficial when running many concurrent inference threads (e.g., in a web server), where the total parallelism from multiple Java threads already saturates the CPU.

### Disabling Periodic GC During Training

With CPU backend and workspaces enabled, periodic GC calls add latency. Reduce or disable them:

```java
// Reduce GC frequency to every 10 seconds
Nd4j.getMemoryManager().setAutoGcWindow(10000);

// Or disable entirely (only safe when workspaces are enabled)
Nd4j.getMemoryManager().togglePeriodicGc(false);
```

## GPU Memory Management

GPU memory is managed via the off-heap JavaCPP allocator. The `-Dorg.bytedeco.javacpp.maxbytes` flag controls how much GPU memory ND4J may allocate.

Set off-heap to match or slightly exceed the GPU's VRAM capacity:

```shell
# For a GPU with 24 GB VRAM:
-Xms2G -Xmx4G -Dorg.bytedeco.javacpp.maxbytes=22G -Dorg.bytedeco.javacpp.maxphysicalbytes=28G
```

If the GPU OOMs during training, the first things to try are:
1. Reduce batch size.
2. Lower the `-Dorg.bytedeco.javacpp.maxbytes` value to leave room for other allocations.
3. Check that workspaces are enabled (`WorkspaceMode.ENABLED`) so memory is reused between iterations.

## Performance Comparison: CPU vs GPU

As a general guide:

| Workload | CPU | GPU |
|---|---|---|
| Small networks (<1M params) | Competitive | Overhead may dominate |
| CNNs on images | Slower | Significantly faster |
| Large RNNs/Transformers | Much slower | Strongly preferred |
| Inference, single sample | Competitive | Overhead per call |
| Batch inference | Slower | Faster with large batches |

GPUs shine with large batch sizes and computationally intensive layers (convolutions, attention). For low-latency single-sample inference, CPU is often faster due to the absence of GPU launch overhead.

## Related Pages

- [Maven Setup](./maven) — dependency declarations
- [cuDNN](./cudnn) — further GPU acceleration with cuDNN
- [Memory Configuration](./memory) — JVM and off-heap memory flags
- [Performance Debugging](./performance-debugging) — diagnosing backend and performance issues
