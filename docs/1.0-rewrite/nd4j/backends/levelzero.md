---
title: "Intel Level Zero Backend (nd4j-levelzero)"
description: "Intel Arc, Xe, and Data Center Max GPU backend via oneAPI Level Zero — classifier conventions, source build instructions, and -compile vs base"
---

# Intel Level Zero Backend (`nd4j-levelzero`)

`nd4j-levelzero` targets **Intel Arc, Intel Iris Xe, and Intel Data Center GPU Max** hardware directly through the **oneAPI Level Zero** C API (`libnd4jlevelzero`). It builds on ND4J's CPU-derived runtime (`nd4j-cpu-backend-common`, `DataBuffer`, OpenBLAS, oneDNN) and adds the `graph/levelzero` execution and SPIR-V kernel launcher stack.

> **Alpha Status — Untested / Source-Build Experimental (`1.0.0-rewrite-alpha2`):** `nd4j-levelzero` is currently a **source-build, untested experimental** backend, is not yet part of the prebuilt CI release matrix, and has not undergone alpha performance tuning. Alpha testing has focused primarily on NVIDIA CUDA, Vulkan, Android, Intel x86_64 CPUs, and ARM64 CPUs. If you want **prebuilt Maven Central JARs for Intel GPUs today**, use the cross-vendor [`nd4j-vulkan-platform`](./vulkan.md) backend (which runs on Intel ANV/Vulkan drivers out of the box).

See [Backend Classifiers & `-compile` Variants](./classifiers.md) for general classifier mechanics.

---

## Maven Coordinates & Classifier Convention

Like `nd4j-vulkan`, `nd4j-levelzero` artifacts are keyed solely by host OS/ABI — the installed Level Zero loader (`libze_loader.so` on Linux, `ze_loader.dll` on Windows) selects the Intel GPU driver at runtime:

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <!-- Resolves nd4j-levelzero + ${javacpp.platform}${javacpp.platform.extension} -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-levelzero-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```

Or with an explicit classifier:

```xml
<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-levelzero</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-levelzero</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64</classifier>
  </dependency>
</dependencies>
```

| Classifier | Platform | Build Status |
|---|---|---|
| `linux-x86_64` | Linux x86_64 (Intel Arc / Xe / Data Center Max) | Source build (`-Pnative,levelzero`) |
| `linux-x86_64-compile` | Linux x86_64 with MLIR/Triton SPIR-V compiler stack | Source build (`-Dlibnd4j.mlir=ON -Dlibnd4j.triton=ON -Djavacpp.platform.extension=-compile`) |
| `windows-x86_64` | Windows x86_64 | Source build (`-Pnative,levelzero`) |

---

## `-compile` vs. Base (None) on Level Zero

| Aspect | Base (No `-compile`) | `-compile` (`-Dlibnd4j.mlir=ON -Dlibnd4j.triton=ON`) |
|---|---|---|
| **Native library** | `libnd4jlevelzero` built on the CPU-derived runtime (`SD_CPU` + `SD_LEVEL_ZERO`, OpenBLAS, oneDNN) with Level Zero device/command-list dispatch | Adds **MLIR-to-SPIR-V** kernel compilation (`LevelZeroKernelProducer` + Triton/MLIR passes, including FP64 soft-emulation passes for Intel GPUs without hardware `fp64`) |
| **DSP execution** | Runs DSP graph planning, shape freezing, and Level Zero / CPU-derived op execution without bundling LLVM/MLIR | Dynamically compiles fused `KernelSpec` segments to SPIR-V (`zeModuleCreate`) and caches compiled modules per Intel GPU device |
| **Runtime selection** | Default (`javacpp.platform.extension` empty) | `-Djavacpp.platform.extension=-compile` |

---

## Building from Source

### Prerequisites

- Intel GPU driver (`intel-opencl-icd` / `intel-level-zero-gpu`) and Level Zero loader + headers (`level-zero`, `level-zero-devel` / `libze-dev`).
- Verify device visibility with `sycl-ls` or `ze_peak` / `clinfo`.

### Maven Build Command (Linux x86_64)

```bash
# Base Level Zero build
mvn -Pnative,levelzero \
  -Dlibnd4j.chip=levelzero \
  -pl libnd4j,:nd4j-levelzero-preset,:nd4j-cpu-backend-common,:nd4j-levelzero \
  install -DskipTests

# With MLIR/Triton SPIR-V compiler (-compile classifier)
mvn -Pnative,levelzero \
  -Dlibnd4j.chip=levelzero \
  -Dlibnd4j.mlir=ON \
  -Dlibnd4j.triton=ON \
  -Djavacpp.platform.extension=-compile \
  -pl libnd4j,:nd4j-levelzero-preset,:nd4j-cpu-backend-common,:nd4j-levelzero \
  install -DskipTests
```

---

## When to Use Level Zero vs. Vulkan on Intel GPUs

- **Use [`nd4j-vulkan-platform`](./vulkan.md)** for **prebuilt Maven Central artifacts** and broad Intel GPU compatibility (Iris Xe, Arc, integrated GPUs) with zero source compilation.
- **Use `nd4j-levelzero`** when you need direct oneAPI Level Zero command-list integration, Intel Data Center GPU Max features, or are developing/benchmarking against the Intel oneAPI stack from source.
