---
title: "ZLUDA / AMD ROCm Backend (nd4j-zluda)"
description: "Running ND4J on AMD GPUs via ZLUDA and bundled ROCm runtimes — ROCm-qualified classifiers (7.2.4, 6.2.4, 10.0.0), Linux vs Windows, and -compile vs base"
---

# ZLUDA / AMD ROCm Backend (`nd4j-zluda-12.9`)

> **Alpha Status — Untested / Experimental & Performance Disclaimer (`1.0.0-rewrite-alpha2`):** `nd4j-zluda-12.9` is **untested on real AMD ROCm hardware** in this alpha and should be treated as experimental. Alpha testing has focused primarily on NVIDIA CUDA, Vulkan, Android, Intel x86_64 CPUs, and ARM64 CPUs, and performance tuning is still in progress across all backends. On AMD GPUs, [`nd4j-vulkan-platform`](./vulkan.md) is the more actively tested GPU path in this alpha.

`nd4j-zluda-12.9` brings ND4J's CUDA 12.9 execution stack to **AMD Radeon and Instinct GPUs** through **ZLUDA** (`v7-preview.8`). Each published native JAR is **self-contained**: it bundles `libnd4jcuda`, the ZLUDA CUDA-to-HIP/ROCm translation layer, and the matching user-space ROCm libraries (`libamdhip64`, `rocBLAS`, `hipBLASLt`, `rocSPARSE`, `MIOpen`, and `shared-runtime-manifest.txt`) so you do **not** add `nd4j-cuda-12.9` alongside it.

See [Backend Classifiers & `-compile` Variants](./classifiers.md) for general classifier mechanics.

---

## Maven Dependencies

### Default: `nd4j-zluda-12.9-platform`

`nd4j-zluda-12.9-platform` activates an OS profile for Linux x86_64 or Windows x86_64 and resolves `${javacpp.platform}${javacpp.platform.extension}`. Because ZLUDA classifiers are **ROCm-version-qualified**, pass the desired ROCm extension (for example `-zluda-rocm-7.2.4`, the default ROCm lane) or pin an explicit `<classifier>`:

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <!-- Platform-neutral ZLUDA Java bindings & JZludaBackend SPI -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-zluda-12.9</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Explicit ROCm-qualified native classifier (Linux, ROCm 7.2.4 base) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-zluda-12.9</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-zluda-rocm-7.2.4</classifier>
  </dependency>
</dependencies>
```

Always launch the JVM with `-Djavacpp.platform.extension` matching the classifier suffix:

```bash
java -Djavacpp.platform.extension=-zluda-rocm-7.2.4 -jar myapp.jar
```

> **Do not mix `nd4j-cuda-12.9` and `nd4j-zluda-12.9`:** `nd4j-zluda-12.9` owns the entire runtime payload and native library graph (including `libcuda.so` -> `libnvcuda.so` aliasing on Linux and `nvcuda.dll` / `zluda_redirect.dll` on Windows). Adding `nd4j-cuda-12.9` to the same classpath causes duplicate backend and native library conflicts.

---

## Published Classifiers (All ROCm Lanes)

ZLUDA publishes three ROCm user-space lanes (`7.2.4` default, `6.2.4` legacy compatibility, and `10.0.0` next-gen ROCm with `.kpack` kernels):

| OS / Arch | ROCm Lane | Base Classifier (No `-compile`) | `-compile` Classifier | Runtime `-Djavacpp.platform.extension` |
|---|---|---|---|---|
| Linux x86_64 | **ROCm 7.2.4** *(default)* | `linux-x86_64-zluda-rocm-7.2.4` | `linux-x86_64-zluda-rocm-7.2.4-compile` | `-zluda-rocm-7.2.4` or `-zluda-rocm-7.2.4-compile` |
| Linux x86_64 | **ROCm 6.2.4** | `linux-x86_64-zluda-rocm-6.2.4` | `linux-x86_64-zluda-rocm-6.2.4-compile` | `-zluda-rocm-6.2.4` or `-zluda-rocm-6.2.4-compile` |
| Linux x86_64 | **ROCm 10.0.0** | `linux-x86_64-zluda-rocm-10.0.0` | `linux-x86_64-zluda-rocm-10.0.0-compile` | `-zluda-rocm-10.0.0` or `-zluda-rocm-10.0.0-compile` |
| Windows x86_64 | **ROCm 7.2.4** *(default)* | `windows-x86_64-zluda-rocm-7.2.4` | *(not published)* | `-zluda-rocm-7.2.4` |
| Windows x86_64 | **ROCm 6.2.4** | `windows-x86_64-zluda-rocm-6.2.4` | *(not published)* | `-zluda-rocm-6.2.4` |
| Windows x86_64 | **ROCm 10.0.0** | `windows-x86_64-zluda-rocm-10.0.0` | *(not published)* | `-zluda-rocm-10.0.0` |

`nd4j-sdx` uses the **exact same** `-zluda-rocm-<ver>` / `-zluda-rocm-<ver>-compile` classifier strings as `nd4j-zluda-12.9`.

---

## `-compile` vs. Base (None) on ZLUDA

| Aspect | Base (`-zluda-rocm-<ver>`) | `-compile` (`-zluda-rocm-<ver>-compile`) |
|---|---|---|
| **Platforms** | Linux x86_64 & Windows x86_64 | **Linux x86_64 only** (MSVC managed Triton/MLIR is unsupported on Windows ZLUDA) |
| **Bundled runtime** | `libnd4jcuda`, ZLUDA translation (`libcuda.so`/`nvcuda.dll`), HIP (`libamdhip64`), `rocBLAS`, `hipBLASLt`, `rocSPARSE`, `MIOpen` | Everything in base **plus** managed **Triton + MLIR** GPU JIT (`-Dlibnd4j.mlir=ON`, `-Dlibnd4j.triton=ON`) |
| **DSP execution modes** | Precompiled libnd4j GPU kernels translated via ZLUDA + `rocBLAS`/`hipBLASLt`/`MIOpen` delegation + DSP shape freezing and replay | Adds runtime Triton/MLIR kernel fusion for elementwise, normalization, and attention subgraphs on AMD GPUs |
| **Binary size & startup** | Smaller JAR; zero JIT compiler startup cost | Larger JAR (includes managed LLVM/MLIR/Triton stack); first-run JIT compilation warmup with disk caching |

### Example: Linux ZLUDA with Triton/MLIR JIT (`-compile`)

```xml
<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-zluda-12.9</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-zluda-12.9</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-zluda-rocm-7.2.4-compile</classifier>
  </dependency>
</dependencies>
```

```bash
java -Djavacpp.platform.extension=-zluda-rocm-7.2.4-compile -jar myapp.jar
```

---

## Host Prerequisites & Verification

- **Linux:** Kernel `amdgpu` driver (ROCm-compatible kernel KFD `/dev/kfd` with user in `render`/`video` groups). Because ROCm user-space libraries are bundled inside the JAR, a full system `/opt/rocm` installation is not required, though your kernel driver must support the selected ROCm lane (`7.2.4`, `6.2.4`, or `10.0.0`).
- **Windows:** AMD Adrenalin / HIP-capable Windows GPU driver matching your Radeon GPU architecture.
- **Verification in Java:**

```java
import org.nd4j.linalg.jzluda.ZludaEnvironment;

ZludaEnvironment env = ZludaEnvironment.getInstance();
System.out.println("ZLUDA target: " + env.getTarget());
System.out.println("MIOpen available: " + env.isMIOpenAvailable());
```

### Trade-offs vs. Vulkan on AMD GPUs

- Use **`nd4j-zluda-12.9`** on AMD desktop/datacenter GPUs when you want `rocBLAS`/`hipBLASLt`/`MIOpen` library performance and CUDA-ABI parity (including Linux Triton/MLIR JIT via `-compile`).
- Use **[`nd4j-vulkan`](./vulkan.md)** if your AMD GPU/driver lacks ROCm/KFD support (for example, older integrated GPUs or portable multi-vendor deployments) or if you want a much smaller binary footprint.
