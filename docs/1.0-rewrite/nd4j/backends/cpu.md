---
title: "CPU Backend (nd4j-native)"
description: "Setting up the nd4j-native CPU backend — Maven dependencies, AVX2/AVX512 optimizations, OpenBLAS, MKL, and multi-threading"
---

# CPU Backend (nd4j-native)

`nd4j-native` is the CPU backend for ND4J. It executes all array operations through **libnd4j**, a C++ compute engine that calls into BLAS routines and uses SIMD vector instructions where available. This page covers Maven setup, AVX optimization classifiers, BLAS configuration, threading controls, and memory tuning.


## Maven Dependencies

### Recommended: `-platform` artifact

The simplest setup uses the `-platform` artifact, which bundles natives for all supported operating systems and CPU architectures in one dependency block:

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```

This is appropriate for most projects. Maven resolves the base native JARs for `linux-x86_64`, `linux-arm64`, `windows-x86_64`, `macosx-arm64`, `android-arm64`, and `android-x86_64` (plus OpenBLAS/MKL presets) simultaneously. At runtime JavaCPP extracts only the library matching the current OS and CPU.

### Minimal: current-platform only

To reduce JAR size for a known deployment target, omit `-platform` and add an explicit classifier:

```xml
<dependencies>
  <!-- API + Java code -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Natives for one platform only -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64</classifier>
  </dependency>
</dependencies>
```

### Pinning Versions Across Multiple Modules

The `1.0.0-rewrite` release does not ship a separate BOM artifact. Define a single `<dl4j.version>` property in your POM and reuse it across `nd4j-api`, your backend, DataVec, or other modules:

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-api</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```


## Published Platform Classifiers (`1.0.0-rewrite`)

Every `nd4j-native` native classifier follows `<os>-<arch>[<extension>]`. See [Backend Classifiers & `-compile` Variants](./classifiers.md) for the cross-backend classifier overview.

### Base, SIMD ISA, and Helper Classifiers (No `-compile`)

| Platform | Classifiers | Runtime `-Djavacpp.platform.extension` | Notes |
|---|---|---|---|
| **Linux x86_64** | `linux-x86_64`, `linux-x86_64-avx2`, `linux-x86_64-avx512` | *(none)*, `-avx2`, `-avx512` | Ubuntu 22.04 glibc baseline; SSE4.1 / AVX2 / AVX-512 |
| **Linux x86_64 + oneDNN** | `linux-x86_64-onednn`, `linux-x86_64-onednn-avx2`, `linux-x86_64-onednn-avx512` | `-onednn`, `-onednn-avx2`, `-onednn-avx512` | Adds Intel oneDNN primitive & graph delegation |
| **Linux x86_64 Compat** | `linux-x86_64-compat` | `-compat` | Built on AlmaLinux 8 for older Enterprise Linux glibc environments |
| **Linux ARM64** | `linux-arm64`, `linux-arm64-armcompute`, `linux-arm64-onednn` | *(none)*, `-armcompute`, `-onednn` | AWS Graviton, Raspberry Pi 64-bit, ARM servers |
| **Windows x86_64** | `windows-x86_64`, `windows-x86_64-avx2`, `windows-x86_64-avx512` | *(none)*, `-avx2`, `-avx512` | Baseline SSE4.1 / AVX2 / AVX-512 |
| **Windows x86_64 + oneDNN** | `windows-x86_64-onednn`, `windows-x86_64-onednn-avx2`, `windows-x86_64-onednn-avx512` | `-onednn`, `-onednn-avx2`, `-onednn-avx512` | Adds Intel oneDNN on Windows |
| **macOS ARM64** | `macosx-arm64`, `macosx-arm64-mps` | *(none)*, `-mps` | Apple Silicon (`-mps` adds Accelerate + MPS/MLX GPU; see [Apple Metal & MPS/MLX](./metal.md)) |
| **Android ARM64 (API 21+)** | `android-arm64`, `android-arm64-armcompute`, `android-arm64-nnapi` | *(none)*, `-armcompute`, `-nnapi` | NDK r27d; ArmCompute / NNAPI acceleration |
| **Android x86_64 (API 23+)** | `android-x86_64`, `android-x86_64-onednn` | *(none)*, `-onednn` | Android x86_64 emulators / ChromeOS / x86 tablets |

### `-compile` vs. Base (None) on CPU

| Classifier | Platform | Runtime `-Djavacpp.platform.extension` | What `-compile` Adds Over Base |
|---|---|---|---|
| `linux-x86_64-compile`, `linux-x86_64-compile-avx2`, `linux-x86_64-compile-avx512` | Linux x86_64 | `-compile`, `-compile-avx2`, `-compile-avx512` | Bundles managed **LLVM/MLIR + Triton CPU** JIT compiler (auto-enables `oneDNN` + `mlir` helpers) for fused CPU kernel generation |
| `linux-arm64-compile` | Linux ARM64 | `-compile` | Bundles managed **LLVM/MLIR + Triton CPU** JIT compiler for AArch64 |
| `windows-x86_64-compile` | Windows x86_64 | `-compile` | Native MSVC compile variant (`windowsNativeCompile`; does not bundle Linux managed LLVM/MLIR) |
| `macosx-arm64-compile`, `macosx-arm64-mps-compile` | macOS ARM64 | `-compile`, `-mps-compile` | Bundles **MLIR + Triton** JIT (`-mps-compile` also includes Apple Accelerate + MPS/MLX GPU delegation) |
| `android-arm64-compile`, `android-arm64-compile-nnapi` | Android ARM64 (API 21+) | `-compile`, `-compile-nnapi` | Bundles **MLIR** (`-compile-nnapi` pairs MLIR with NNAPI, Triton disabled) |
| `android-x86_64-compile` | Android x86_64 (API 23+) | `-compile` | Bundles **MLIR + Triton CPU** JIT |

**Base vs. `-compile` trade-off on CPU:**
- **Without `-compile` (base, `-avx2`/`-avx512`, `-onednn*`, `-armcompute`, `-nnapi`, `-mps`, `-compat`):** Smaller JARs and faster startup. DSP still builds a `DynamicShapePlan`, freezes shapes, and dispatches through OpenBLAS/MKL, hand-vectorized SIMD kernels (AVX2/AVX-512/NEON), and whichever helper library (`oneDNN`, `ArmCompute`, `NNAPI`, `MPS/Accelerate`) is selected.
- **With `-compile`:** Larger binary (bundles LLVM/MLIR/Triton on Linux/macOS/Android), but enables DSP to JIT-compile and fuse chains of elementwise, normalization, activation, and attention ops into native vectorized machine code at runtime.

```xml
<!-- CPU with full MLIR + Triton CPU JIT on Linux x86_64 (AVX2) -->
<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-compile-avx2</classifier>
  </dependency>
</dependencies>
```

Launch with the matching extension property:

```bash
java -Djavacpp.platform.extension=-compile-avx2 -jar myapp.jar
```


## AVX2 and AVX-512 Optimizations

libnd4j is compiled in multiple variants corresponding to SIMD instruction sets. The `-avx2` and `-avx512` classifier variants contain a libnd4j compiled with those instruction sets enabled, delivering significant throughput improvements for element-wise and reduction operations compared to the baseline SSE4.1 build.

### Selecting AVX via Maven classifier

Replace the plain classifier with the AVX-enabled one:

```xml
<!-- AVX2 — works on Intel Haswell (2013+), AMD Ryzen (2017+) -->
<dependency>
  <groupId>org.eclipse.deeplearning4j</groupId>
  <artifactId>nd4j-native</artifactId>
  <version>${dl4j.version}</version>
  <classifier>linux-x86_64-avx2</classifier>
</dependency>

<!-- AVX-512 — works on Intel Skylake-X, Ice Lake, Cascade Lake and newer -->
<dependency>
  <groupId>org.eclipse.deeplearning4j</groupId>
  <artifactId>nd4j-native</artifactId>
  <version>${dl4j.version}</version>
  <classifier>linux-x86_64-avx512</classifier>
</dependency>
```

### Selecting AVX via system property (with `-platform`)

When using the `-platform` artifact all classifier variants are on the classpath. JavaCPP picks the correct native at startup, but you can steer it toward the AVX variant with:

```
-Djavacpp.platform.extension=-avx2
```

or

```
-Djavacpp.platform.extension=-avx512
```

Set this property on the JVM command line before the application starts. The value is appended to the detected platform string (e.g., `linux-x86_64`) to form `linux-x86_64-avx2`, and JavaCPP loads that native library instead of the baseline one.

**Verification:** check that the AVX library was loaded:

```java
System.out.println(System.getProperty("javacpp.platform"));
// linux-x86_64
System.out.println(System.getProperty("javacpp.platform.extension"));
// -avx2
```

If the property is set but the classifier is not on the classpath, JavaCPP falls back to the baseline library and logs a warning.

### Which AVX level to use

| Instruction set | Minimum CPU | Expected speedup over baseline |
|---|---|---|
| Baseline (SSE4.1) | Any x86-64 since ~2007 | — |
| AVX2 | Intel Haswell (2013), AMD Ryzen (2017) | 1.5–2× for float ops |
| AVX-512 | Intel Skylake-X (2017), Ice Lake (2019) | 2–4× for float ops |

Run `lscpu | grep -o 'avx[^ ]*'` on Linux to check which instruction sets your CPU supports. Do not specify `-avx512` on a machine that lacks AVX-512 — the process will crash with `SIGILL`.


## BLAS Libraries

BLAS (Basic Linear Algebra Subprograms) is used for matrix multiplication (`mmul`), dot products, and similar level-3 operations. ND4J ships with **OpenBLAS** bundled inside libnd4j and uses it by default.

### OpenBLAS (bundled, default)

No additional configuration is required. OpenBLAS is statically linked into libnd4j. It auto-detects the number of physical CPU cores and sets its internal thread count accordingly.

### Intel MKL (optional, higher performance)

On Intel hardware, Intel MKL typically delivers 10–40% higher throughput for matrix operations compared to OpenBLAS. MKL is not bundled with ND4J but can be provided on the `LD_LIBRARY_PATH` and activated automatically.

Steps to use MKL:

1. Install Intel oneAPI Math Kernel Library (MKL). The free `intel-mkl` package is available via the Intel apt/yum repository or the `mkl` conda package.

2. Add the MKL library path to `LD_LIBRARY_PATH` before launching the JVM:

```bash
export LD_LIBRARY_PATH=/opt/intel/mkl/lib/intel64:$LD_LIBRARY_PATH
java -jar myapp.jar
```

3. Tell ND4J to prefer MKL by setting the BLAS library name:

```
-Dorg.bytedeco.openblas.load=mkl_rt
```

4. Verify MKL is in use at runtime:

```java
String blasLib = NativeOpsHolder.getInstance().getDeviceNativeOps().getBlasLibraryName();
System.out.println(blasLib);  // should contain "mkl"
```

If MKL is not found on `LD_LIBRARY_PATH`, libnd4j silently falls back to the bundled OpenBLAS.

### Disabling multi-threaded BLAS

Some workloads perform many small matrix multiplications in parallel (e.g., batched inference on a thread pool). In this case it is more efficient to use single-threaded BLAS and let your own thread pool provide parallelism:

```bash
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
```

or equivalently:

```
-Dorg.bytedeco.openblas.num.threads=1
```


## Thread Configuration

### OMP_NUM_THREADS

libnd4j uses OpenMP for parallelizing element-wise operations and reductions. By default it uses all available logical CPUs. Set `OMP_NUM_THREADS` to restrict it:

```bash
export OMP_NUM_THREADS=4
java -jar myapp.jar
```

Keeping `OMP_NUM_THREADS` at or below the number of **physical** CPU cores (not hyperthreads) usually yields better sustained throughput.

### Nd4j.setNumThreads()

Thread count can also be set programmatically at any point before or during computation:

```java
// Set to 4 threads for all subsequent ops
Nd4j.setNumThreads(4);

// Read the current setting
int n = Nd4j.getNumThreads();
System.out.println("Using " + n + " threads");
```

The programmatic setting overrides the `OMP_NUM_THREADS` environment variable.

### Thread recommendations by workload

| Workload | Recommendation |
|---|---|
| Single large matmul or FFT | Use all physical cores (`OMP_NUM_THREADS` = core count) |
| Many small ops in a Java thread pool | Set `OMP_NUM_THREADS=1`, parallelize at the Java level |
| Training a neural network (DL4J) | Default (all cores); DL4J manages its own parallelism |
| Inference server under load | Tune empirically; often `OMP_NUM_THREADS=2` or `4` |


## Memory Configuration

ND4J uses off-heap memory (native C heap) for array data, managed by JavaCPP. The following JVM system properties control the memory limits.

### Maximum off-heap allocation

```
-Dorg.bytedeco.javacpp.maxbytes=4g
```

This caps the total off-heap memory JavaCPP will allocate before triggering garbage collection to reclaim unused native arrays. Values accept `k`, `m`, `g` suffixes. Default is unlimited (or a JVM-version-specific default).

### Maximum physical bytes

```
-Dorg.bytedeco.javacpp.maxphysicalbytes=8g
```

Sets a hard ceiling on the combined Java heap + off-heap usage. If the process exceeds this limit, JavaCPP raises `OutOfMemoryError`. Set this slightly below the machine's available RAM to prevent swapping.

### Typical production invocation

```bash
java \
  -Xmx4g \
  -Dorg.bytedeco.javacpp.maxbytes=8g \
  -Dorg.bytedeco.javacpp.maxphysicalbytes=12g \
  -Djavacpp.platform.extension=-avx2 \
  -Dorg.bytedeco.openblas.num.threads=8 \
  -jar myapp.jar
```

Here the Java heap is capped at 4 GB and the ND4J off-heap pool is allowed up to 8 GB, for a combined maximum of 12 GB of physical memory.

### Workspace-based memory management

For training loops and repeated inference, enable ND4J workspaces to reuse off-heap buffers without waiting for garbage collection. See [Memory and Workspaces](../../core-concepts/memory-and-workspaces) for the full guide.


## Verifying the CPU Backend Is Active

```java
import org.nd4j.linalg.factory.Nd4j;

// Print the backend class name
System.out.println(Nd4j.getBackend().getClass().getName());
// Expected: org.nd4j.linalg.cpu.nativecpu.CpuBackend

// Print the native library that was loaded
System.out.println(Nd4j.getEnvironment().isCPU());
// true

// Create a small array as a smoke test
INDArray x = Nd4j.linspace(0, 9, 10);
System.out.println(x);
// [0.0000, 1.0000, 2.0000, 3.0000, 4.0000, 5.0000, 6.0000, 7.0000, 8.0000, 9.0000]
```

If initialization fails, the most common causes are:

- No `nd4j-native` or `nd4j-native-platform` on the classpath. Add the dependency.
- The AVX classifier was specified but the CPU does not support it. Use the baseline classifier or check `lscpu`.
- A conflicting native library (`libopenblas.so`) on `LD_LIBRARY_PATH` that mismatches the bundled version. Remove or reorder `LD_LIBRARY_PATH`.


## Quick Reference

| Goal | Setting |
|---|---|
| Add CPU backend (all platforms) | `org.eclipse.deeplearning4j:nd4j-native-platform:1.0.0-rewrite-alpha2` |
| Add CPU backend (Linux x86_64 only) | `org.eclipse.deeplearning4j:nd4j-native:1.0.0-rewrite-alpha2:linux-x86_64` |
| Enable AVX2 via system property | `-Djavacpp.platform.extension=-avx2` |
| Enable AVX-512 via system property | `-Djavacpp.platform.extension=-avx512` |
| Set OpenMP thread count | `export OMP_NUM_THREADS=N` or `Nd4j.setNumThreads(N)` |
| Limit off-heap memory | `-Dorg.bytedeco.javacpp.maxbytes=Ng` |
| Limit total physical memory | `-Dorg.bytedeco.javacpp.maxphysicalbytes=Ng` |
| Use Intel MKL instead of OpenBLAS | `-Dorg.bytedeco.openblas.load=mkl_rt` |
| Check active backend | `Nd4j.getBackend().getClass().getName()` |


## See Also

- [Backends Overview](./overview) — SPI mechanism, backend discovery, classpath rules
- [CUDA Backend (nd4j-cuda)](./cuda) — GPU setup, multi-GPU, VRAM management
- [Memory and Workspaces](../../core-concepts/memory-and-workspaces) — off-heap memory, workspace scopes
