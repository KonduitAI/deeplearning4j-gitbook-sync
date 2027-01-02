---
title: "Maven Setup"
description: "Maven dependencies for Deeplearning4j — backend selection, platform classifiers, and version management"
---

## Overview

Maven is the recommended build tool for Deeplearning4j projects. This branch documents the `1.0.0-rewrite` release and its platform-specific classifiers for supported operating systems.

This page covers the full Maven setup: version selection, core dependencies, backend selection, GPU dependencies, a complete example `pom.xml`, the classifier system, and how to resolve version conflicts.

## Version selection

The rewrite release does not contain a `deeplearning4j-bom`. Declare the version explicitly, or define a property so it is written once in your application POM:

```xml
<properties>
    <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>
```

`1.0.0-rewrite-alpha2` is published directly on **Maven Central** (no extra repository configuration required). For bleeding-edge nightly builds ahead of the next release, snapshot consumers can use `1.0.0-SNAPSHOT` and add the Central Portal snapshots repository:

```xml
<repository>
    <id>central-portal-snapshots</id>
    <url>https://central.sonatype.com/repository/maven-snapshots/</url>
    <releases><enabled>false</enabled></releases>
    <snapshots><enabled>true</enabled></snapshots>
</repository>
```

## Core Dependencies

### SameDiff & ND4J (`nd4j-api`) — Primary API

For **SameDiff** (the primary modeling, model-import, and DSP execution API in 1.0.0-rewrite) and **ND4J** (`INDArray`), you only need `nd4j-api` plus one hardware backend:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-api</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

### `deeplearning4j-core` (Classic DL4J Layer API)

Add `deeplearning4j-core` only if you are using the classic `MultiLayerNetwork` / `ComputationGraph` layer-builder API (or converting classic DL4J models to SameDiff via `toSameDiff()`):

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>deeplearning4j-core</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

### ND4J Backend (CPU)

Every application must add **exactly one** ND4J hardware backend on the classpath. For CPU:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native-platform</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

The `-platform` suffix bundles native binaries for Linux x86_64 (+ AlmaLinux 8 `-compat`), Linux ARM64, macOS ARM64 (Apple Silicon), Windows x86_64, and Android (`android-arm64`, `android-x86_64`). See [Platform Classifiers](#platform-classifiers) and [Hardware Backends](../nd4j/backends/hardware-backends.md) for single-platform and `-compile` classifier variants.

## GPU & Accelerator Dependencies

Replace `nd4j-native-platform` with the backend matching your hardware:

- **NVIDIA CUDA:** `nd4j-cuda-12.9-platform` (also `12.6`, `13.1`; `linux-arm64` on `13.1`)
- **Cross-vendor Vulkan GPU meta-backend** (NVIDIA without CUDA toolkit, AMD RADV/AMDVLK, Intel ANV, Broadcom VideoCore V3D on Raspberry Pi 4B/5, Android Adreno/Mali/Tensor, Apple MoltenVK): `nd4j-vulkan-platform`
- **Apple Silicon Metal:** `nd4j-metal`
- **Intel Arc / Xe (Level Zero):** `nd4j-levelzero-platform`
- **AMD ROCm via ZLUDA:** `nd4j-zluda-12.9-platform`
- **Google Cloud TPU / Qualcomm Hexagon:** `nd4j-tpu`, `nd4j-hexagon`

### ND4J CUDA Backend

To run on NVIDIA GPUs, replace `nd4j-native-platform` with the CUDA backend:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

CUDA toolkit 12.9 (or a compatible version) must be installed on the host. See [GPU/CPU Setup](./gpu-cpu) and [Hardware Backends](../nd4j/backends/hardware-backends.md) for full prerequisites and published platform lanes.

### cuDNN Acceleration

To enable cuDNN for CNN and LSTM layers, use the CUDA platform dependency. For source builds, activate the helper profile with `-Dlibnd4j.helper=cudnn`; for a published platform variant, select the `-cudnn` extension with `-Djavacpp.platform.extension=-cudnn` when that classifier is available:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

See the [cuDNN](./cudnn) page for details.

## Complete pom.xml Example

The following `pom.xml` is a minimal but complete starting point for a DL4J project using CPU:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0
             http://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>

    <groupId>com.example</groupId>
    <artifactId>my-dl4j-project</artifactId>
    <version>1.0-SNAPSHOT</version>
    <packaging>jar</packaging>

    <properties>
        <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
        <maven.compiler.source>11</maven.compiler.source>
        <maven.compiler.target>11</maven.compiler.target>
    </properties>

    <dependencies>
        <!-- Core DL4J library -->
        <dependency>
            <groupId>org.eclipse.deeplearning4j</groupId>
            <artifactId>deeplearning4j-core</artifactId>
            <version>${dl4j.version}</version>
        </dependency>

        <!-- CPU backend (swap for nd4j-cuda-12.9-platform to use GPU) -->
        <dependency>
            <groupId>org.eclipse.deeplearning4j</groupId>
            <artifactId>nd4j-native-platform</artifactId>
            <version>${dl4j.version}</version>
        </dependency>

        <!-- Logging -->
        <dependency>
            <groupId>ch.qos.logback</groupId>
            <artifactId>logback-classic</artifactId>
            <version>1.5.16</version>
        </dependency>
    </dependencies>

    <build>
        <plugins>
            <!-- Build a fat JAR for deployment -->
            <plugin>
                <groupId>org.apache.maven.plugins</groupId>
                <artifactId>maven-shade-plugin</artifactId>
                <version>3.2.4</version>
                <executions>
                    <execution>
                        <phase>package</phase>
                        <goals><goal>shade</goal></goals>
                        <configuration>
                            <filters>
                                <filter>
                                    <artifact>*:*</artifact>
                                    <excludes>
                                        <exclude>META-INF/*.SF</exclude>
                                        <exclude>META-INF/*.DSA</exclude>
                                        <exclude>META-INF/*.RSA</exclude>
                                    </excludes>
                                </filter>
                            </filters>
                        </configuration>
                    </execution>
                </executions>
            </plugin>
        </plugins>
    </build>
</project>
```

### Switching to GPU

To switch from CPU to GPU, replace the `nd4j-native-platform` dependency with:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

Using a property makes this easy to switch at build time:

```xml
<properties>
    <nd4j.backend>nd4j-native-platform</nd4j.backend>
    <!-- Change to nd4j-cuda-12.9-platform for GPU -->
</properties>

<dependencies>
    <dependency>
        <groupId>org.eclipse.deeplearning4j</groupId>
        <artifactId>${nd4j.backend}</artifactId>
        <version>${dl4j.version}</version>
    </dependency>
</dependencies>
```

## Platform Classifiers

DL4J's native libraries are distributed using [JavaCPP](https://github.com/bytedeco/javacpp) platform JARs. The `-platform` artifact is a multi-platform convenience wrapper that pulls in native binaries for all supported platforms.

If you are building and deploying on a single OS (or choosing a non-base variant like `-compile`, `-cudnn`, `-onednn`, or `-avx2`), include both the unclassified Java JAR and the explicit native `<classifier>` to reduce JAR size:

```xml
<!-- Java bindings + Linux x86_64 natives only -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
</dependency>
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64</classifier>
</dependency>
```

Base platform classifiers (`1.0.0-rewrite`):

| Classifier | Platform |
|---|---|
| `linux-x86_64` | Linux 64-bit x86 (also `-compat` for AlmaLinux 8, `-avx2`, `-avx512`, `-onednn*`, `-compile*`) |
| `linux-arm64` | Linux ARM 64-bit (e.g., AWS Graviton, Raspberry Pi 64-bit; also `-armcompute`, `-onednn`, `-compile`) |
| `macosx-arm64` | macOS Apple Silicon (M1/M2/M3/M4; also `-mps`, `-compile`, `-mps-compile`) |
| `windows-x86_64` | Windows 64-bit x86 (also `-avx2`, `-avx512`, `-onednn*`, `-compile`) |
| `android-arm64` | Android ARM64 API 21+ (also `-armcompute`, `-nnapi`, `-compile`, `-compile-nnapi`) |
| `android-x86_64` | Android x86_64 API 23+ (also `-onednn`, `-compile`) |

For CUDA backends, the CUDA version is in the artifact ID (`nd4j-cuda-12.6`, `nd4j-cuda-12.9`, `nd4j-cuda-13.1`), while the classifier is `<os>-<arch>`, `<os>-<arch>-cudnn`, or `<os>-<arch>-compile`:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
</dependency>
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-compile</classifier>
</dependency>
```

Whenever you use a non-base extension (such as `-compile`, `-cudnn`, `-onednn`, `-avx2`, or `-zluda-rocm-7.2.4`), pass the matching `-Djavacpp.platform.extension=<suffix>` flag to the JVM. For the complete classifier matrix and `-compile` vs. base comparison across every backend, see [Backend Classifiers & `-compile` Variants](../nd4j/backends/classifiers.md).

**Note:** Snapshot builds can have transient issues with `-platform` artifacts when cross-platform builds are not yet synchronized. In that case, using single-platform classifiers is more reliable. See the [Snapshots](./snapshots) page for more details.

## `-lite` Classifier (ADR 0030)

The `-lite` classifier produces a smaller native binary by limiting the set of data types compiled into the C++ template instantiations. The full (base) artifact supports all ND4J types — `bool`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, `float16`, `bfloat16`, `float32`, `double`. The `-lite` artifact compiles only the types your deployment actually needs, reducing binary size and build time.

### When to Use `-lite`

Use the `-lite` artifact when:

- Deploying to **edge or mobile** environments where storage or bandwidth is constrained (e.g., Android, IoT devices, Docker images with strict size budgets).
- Your model exclusively uses a **narrow type set** — for example, FP32 inference with INT8 quantized weights, or BF16 training with no need for double or legacy integer types.
- You want **faster build pipelines** — fewer template instantiations means faster native compilation for local development on resource-limited CI machines.

Avoid `-lite` when:

- Your application mixes a wide variety of data types at runtime (mixed-precision training across float16, bfloat16, and float32 simultaneously).
- You rely on type promotion across integer and floating-point types (the full type-rank system is only guaranteed complete in the base artifact).
- You are unsure which types your model uses — start with the base artifact and switch to `-lite` once you have confirmed your type requirements.

### Comparison: Base vs. `-lite` vs. `-compile`

| Artifact | Type Coverage | JIT Compilation | Binary Size | Best For |
|---|---|---|---|---|
| Base (no suffix) | All ND4J types | No (CUDA graphs / slot-by-slot) | Medium | General-purpose, dev/testing |
| `-lite` | Reduced type set | No | Small | Edge/mobile, single-type workloads |
| `-compile` | All ND4J types | Yes (Triton, NVRTC, MLIR) | Large | LLM inference, maximum throughput |

### Maven Setup

```xml
<!-- CPU lite — minimal type support for edge deployment -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-lite</classifier>
</dependency>

<!-- ARM64 lite — e.g., Raspberry Pi, Jetson Nano, Android -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-arm64-lite</classifier>
</dependency>

<!-- Android ARM64 lite -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>android-arm64-lite</classifier>
</dependency>
```

With the `-platform` artifact, steer JavaCPP to the lite variant at runtime:

```
-Djavacpp.platform.extension=-lite
```

If a type that was excluded from the `-lite` build is requested at runtime, ND4J throws an `UnsupportedTypeException` with a message indicating which type is absent and which artifact to use instead.


## DSP JIT Classifier (`-compile`)

The 1.0.0-rewrite release includes a `-compile` classifier variant for supported platforms. This variant bundles the DSP (Dynamic Shape Plan) JIT compilation stack — Triton, NVRTC, PTX, and MLIR — into the native binary. The base classifier (without `-compile`) includes standard ops and CUDA graph capture/replay but does not include JIT kernel fusion.

**When to use `-compile`:** Use it when running transformer models or LLMs where kernel fusion and JIT compilation deliver significant latency improvements. The trade-off is a larger binary with more native dependencies.

**When to use the base classifier:** Use it for simpler workloads, resource-constrained deployments, or when binary size matters more than maximum JIT performance.

### Maven Setup for `-compile`

Explicit classifier:

```xml
<!-- CPU with DSP JIT (Triton + MLIR) -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-compile</classifier>
</dependency>

<!-- CUDA with DSP JIT (Triton + NVRTC + PTX) -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-compile</classifier>
</dependency>
```

With `-platform` artifact (select at runtime):

```
-Djavacpp.platform.extension=-compile
```

See [Hardware Backends — Classifier Variants](../nd4j/backends/hardware-backends#2-classifier-variants-base-vs-compile) for available classifiers and a decision guide.

## Additional Modules

Beyond the core, DL4J has several optional modules:

```xml
<!-- DL4J UI (training visualization) -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>deeplearning4j-ui</artifactId>
    <version>${dl4j.version}</version>
</dependency>

<!-- Keras model import -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>deeplearning4j-modelimport</artifactId>
    <version>${dl4j.version}</version>
</dependency>

<!-- DataVec (data loading and ETL) -->
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>datavec-api</artifactId>
    <version>${dl4j.version}</version>
</dependency>

```

## Resolving Version Conflicts

DL4J pulls in several transitive dependencies — notably JavaCPP, OpenBLAS, and various BLAS implementations. If other libraries in your project use incompatible versions of these, Maven's dependency mediation rules (nearest-wins) may choose the wrong version.

### Symptoms of version conflicts

- `UnsatisfiedLinkError` when loading native libraries
- `NoSuchMethodError` from ND4J or JavaCPP classes
- Silent use of wrong backend (e.g., CPU when GPU expected)

### Diagnosing conflicts

Run Maven's dependency tree to inspect resolved versions:

```shell
mvn dependency:tree -Dincludes=org.eclipse.deeplearning4j:*,org.bytedeco:*
```

### Forcing consistent dependency versions

The 1.0.0-rewrite release does not publish a BOM. If you must exclude a transitive dependency, inspect the current POMs and pin the compatible version explicitly:

```xml
<dependency>
    <groupId>org.bytedeco</groupId>
    <artifactId>javacpp</artifactId>
    <version>1.5.13</version> <!-- verify against the current source POMs -->
</dependency>
```

### Excluding conflicting transitive dependencies

If a third-party library brings in an old version of a shared dependency, exclude it explicitly:

```xml
<dependency>
    <groupId>com.example</groupId>
    <artifactId>some-library</artifactId>
    <version>1.0</version>
    <exclusions>
        <exclusion>
            <groupId>org.bytedeco</groupId>
            <artifactId>javacpp</artifactId>
        </exclusion>
    </exclusions>
</dependency>
```

## Java Version Requirements

Deeplearning4j 1.0.0-rewrite requires Java 11 or later. Java 17 is supported. Set the compiler plugin accordingly:

```xml
<properties>
    <maven.compiler.source>11</maven.compiler.source>
    <maven.compiler.target>11</maven.compiler.target>
</properties>
```

## Related Pages

- [GPU and CPU Setup](./gpu-cpu) — backend selection and CUDA configuration
- [cuDNN](./cudnn) — cuDNN installation and configuration
- [Build Tools](./build-tools) — Gradle, SBT, and Leiningen setup
- [Snapshots](./snapshots) — using nightly builds
