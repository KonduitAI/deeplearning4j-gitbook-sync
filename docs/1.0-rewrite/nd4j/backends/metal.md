---
title: "Apple Metal & MPS/MLX Backend (nd4j-metal & nd4j-native -mps)"
description: "Apple Silicon GPU and Accelerate execution on macOS ARM64 — published nd4j-native -mps / -mps-compile classifiers, standalone nd4j-metal, and -compile vs base"
---

# Apple Metal & MPS/MLX Backend (`nd4j-metal` & `nd4j-native`)

> **Alpha Status — Untested on Hardware & Performance Disclaimer (`1.0.0-rewrite-alpha2`):** Apple Metal, MPS, and MLX backends (both macOS ARM64 `-mps` / `nd4j-metal` and the iOS Metal XCFramework) are **untested on real Apple Silicon hardware** in this alpha. Alpha testing has focused primarily on NVIDIA CUDA, Vulkan, Android, Intel x86_64 CPUs, and ARM64 CPUs, and performance tuning is still ongoing across all backends. Treat Apple Metal/MPS/MLX artifacts in `1.0.0-rewrite-alpha2` as experimental previews and please report hardware findings on GitHub.

On **Apple Silicon (`macosx-arm64`)**, Deeplearning4j `1.0.0-rewrite` provides GPU and unified-memory acceleration through two complementary paths:

1. **Published `nd4j-native` macOS ARM64 classifiers (`-mps`, `-mps-compile`, `-compile`, and base):** Built on macOS ARM64 with the `cpu`, `metal`, and `sdx` profiles. These ship ready-to-use Maven Central classifiers combining Apple **Accelerate**, **MPS / MLX** Apple Silicon GPU graph delegation, and (on `-compile` / `-mps-compile`) **MLIR + Triton** compilation.
2. **Standalone `nd4j-metal` module (`org.eclipse.deeplearning4j:nd4j-metal`):** Dedicated Metal/MLX backend module (`nd4j-metal` + `nd4j-metal-preset`) using the CPU-derived NativeOps ABI for native macOS ARM64 source builds with Xcode / Metal SDK.

See [Backend Classifiers & `-compile` Variants](./classifiers.md) for general classifier mechanics.

---

## Maven Dependencies

### Recommended: Published `nd4j-native` macOS ARM64 Classifiers

For standard macOS Apple Silicon applications, pick the exact `macosx-arm64` classifier you need:

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <!-- Platform-neutral Java bindings -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Apple Silicon GPU (MPS/MLX + Accelerate) without MLIR/Triton JIT -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>macosx-arm64-mps</classifier>
  </dependency>
</dependencies>
```

Launch the JVM with `-Djavacpp.platform.extension` matching the classifier suffix:

```bash
java -Djavacpp.platform.extension=-mps -jar myapp.jar
```

---

## Published macOS ARM64 Classifiers

All four macOS ARM64 lanes are published under `org.eclipse.deeplearning4j:nd4j-native` (and identically under `nd4j-sdx`):

| Classifier | Runtime `-Djavacpp.platform.extension` | Helpers / Compilers Enabled | Use Case |
|---|---|---|---|
| `macosx-arm64` | *(none)* | Baseline ARM64 NEON + OpenBLAS | Minimal CPU-only macOS Apple Silicon deployment |
| `macosx-arm64-compile` | `-compile` | ARM64 NEON + OpenBLAS + **MLIR + Triton** (`-Dlibnd4j.mlir=ON`, `-Dlibnd4j.triton=ON`) | CPU-only Apple Silicon with fused MLIR/Triton JIT kernels |
| `macosx-arm64-mps` | `-mps` | **Apple Accelerate + MPS / MLX** GPU delegation (`-Dlibnd4j.helper=mps`, `-Dlibnd4j.helpers=accelerate`, `-Dlibnd4j.triton=ON`) | Apple Silicon GPU acceleration with unified memory, without the full MLIR compiler helper |
| `macosx-arm64-mps-compile` | `-mps-compile` | **Apple Accelerate + MPS / MLX + MLIR + Triton** (`-Dlibnd4j.helper=mps`, `-Dlibnd4j.helpers=mlir,accelerate`, `-Dlibnd4j.mlir=ON`, `-Dlibnd4j.triton=ON`) | Maximum Apple Silicon throughput: Metal/MLX GPU execution plus full MLIR/Triton DSP compilation |

> **Intel Macs (`macosx-x86_64`) are no longer published in `1.0.0-rewrite`.** The macOS release matrix targets Apple Silicon (`macosx-arm64` on macOS 14+ / Xcode Metal SDK).

---

## `-compile` vs. Base (None) on Apple Silicon

| Aspect | Base / No `-compile` (`macosx-arm64`, `macosx-arm64-mps`) | `-compile` (`macosx-arm64-compile`, `macosx-arm64-mps-compile`) |
|---|---|---|
| **GPU execution** | `macosx-arm64`: CPU only. `macosx-arm64-mps`: delegates supported ops/subgraphs to Apple Silicon GPUs via **MPS / MLX** and Apple **Accelerate** (`vDSP`/AMX) over unified memory (zero host-device copy). | `macosx-arm64-compile`: CPU + MLIR/Triton JIT. `macosx-arm64-mps-compile`: MPS/MLX GPU + Accelerate **plus** full MLIR/Triton JIT compilation for subgraphs not delegated to MLX. |
| **Binary size & dependencies** | Smaller JAR; avoids shipping the full MLIR host compiler helper. | Larger JAR bundling the managed LLVM/MLIR compiler stack. |
| **DSP lifecycle** | Full `DynamicShapePlan` optimization, shape freezing, and MLX/Accelerate/native replay. | Full DSP lifecycle **plus** runtime MLIR/Triton kernel fusion for custom elementwise/reduction/attention chains. |

### Example: Full Apple Silicon GPU + MLIR/Triton (`-mps-compile`)

```xml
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
    <classifier>macosx-arm64-mps-compile</classifier>
  </dependency>
</dependencies>
```

```bash
java -Djavacpp.platform.extension=-mps-compile -jar myapp.jar
```

---

## Standalone `nd4j-metal` Module (Source Build)

If you want the dedicated `nd4j-metal` SPI backend (`org.nd4j.linalg.metal.MetalEnvironment`) rather than the `nd4j-native` `-mps` classifier, build on macOS ARM64 with Xcode / Metal SDK installed:

```bash
mvn -Pnative,metal \
  -Dlibnd4j.helper=mps \
  -Dlibnd4j.triton=ON \
  -pl libnd4j,:nd4j-metal-preset,:nd4j-metal \
  install -DskipTests
```

Off-platform (Linux/Windows), the Java stub in `nd4j-metal` compiles cleanly and `canRun()` returns `false`.

### Runtime Verification

```java
import org.nd4j.linalg.metal.MetalEnvironment;

System.out.println("macOS ARM64: " + MetalEnvironment.isMacOSArm64());
System.out.println("MLX available: " + MetalEnvironment.isMlxAvailable());
System.out.println("Metal devices: " + MetalEnvironment.getMetalDeviceCount());
```

For cross-vendor GPU execution on macOS via MoltenVK, see [`nd4j-vulkan`](./vulkan.md).
