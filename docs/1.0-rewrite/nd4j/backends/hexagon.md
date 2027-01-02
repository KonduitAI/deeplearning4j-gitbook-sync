---
title: "Qualcomm Hexagon NPU Backend (nd4j-hexagon)"
description: "Qualcomm Hexagon HVX/HTP NPU backend via hexagon-mlir and QNN — Maven coordinates, linux-x86_64 classifier, why there is no separate -compile classifier, and Android deployment"
---

# Qualcomm Hexagon NPU Backend (`nd4j-hexagon`)

> **Alpha Status — Untested / Experimental & Performance Disclaimer (`1.0.0-rewrite-alpha2`):** `nd4j-hexagon` is **untested on real Snapdragon Hexagon NPU hardware** in this alpha and should be treated as experimental. Alpha testing has focused primarily on NVIDIA CUDA, Vulkan, Android (ARM64 CPU & Vulkan), Intel x86_64 CPUs, and ARM64 CPUs, and performance tuning is still ongoing across all backends. For Snapdragon Android devices in this alpha, start with `nd4j-sdx` `android-arm64-vulkan`.

`nd4j-hexagon` targets **Qualcomm Snapdragon Hexagon NPUs (HVX / HTP)** via **`hexagon-mlir`** and the Qualcomm Hexagon / QNN toolchain (`libnd4jhexagon`). It lowers `KernelSpec` / DSP subgraphs to Hexagon IR and generates native Hexagon accelerator artifacts (`compiledArtifacts.hexagonKernels`) for AOT deployment to Snapdragon Android devices or execution on Linux Hexagon toolchains/simulators.

See [Backend Classifiers & `-compile` Variants](./classifiers.md) for general classifier mechanics and [Mobile & Standalone SDX Runtime](../samediff/sdx-mobile-aot.md) for mobile bundle packaging.

---

## Maven Dependencies

`nd4j-hexagon` publishes a `linux-x86_64` classifier (no multi-OS `-platform` aggregator):

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <!-- Platform-neutral Hexagon bindings & HexagonBackend SPI -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-hexagon</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Native Linux x86_64 Hexagon backend (libnd4jhexagon + hexagon-mlir) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-hexagon</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64</classifier>
  </dependency>
</dependencies>
```

---

## Published Classifiers

| `nd4j-hexagon` Classifier | Platform | Role |
|---|---|---|
| `linux-x86_64` | Linux x86_64 | Base & only published classifier (`build-deploy-linux-hexagon.yml`): Hexagon IR lowering, `hexagon-mlir` compilation, and QNN/simulator integration |

---

## `-compile` vs. Base (None) on Hexagon

**`nd4j-hexagon` does not publish a separate `-compile` classifier.** The separation between compilation and runtime happens at the **host vs. mobile device** boundary instead:

| Aspect | Base (`nd4j-hexagon` `linux-x86_64`) | On-Device Android Deployment (`nd4j-sdx` / Android AAR) |
|---|---|---|
| **Published `-compile` variant?** | **No** — the base `linux-x86_64` artifact already is the Hexagon AOT compilation and host-toolchain lane (`-Dlibnd4j.hexagon`). | **No** — mobile handsets never bundle an on-device Hexagon LLVM/MLIR compiler. |
| **What runs where** | On Linux x86_64, `HexagonGraphBackend` + `HexagonIRBuilder` compiles graph segments into Hexagon kernel binaries and packages them into `.sdx` bundles (`compiledArtifacts.hexagonKernels`). | On Snapdragon Android devices, the lean SDX mobile runtime (`allow_runtime_jit = 0`) loads the precompiled Hexagon artifacts directly onto the NPU via FastRPC / QNN. |
| **Runtime JVM flag** | None required (`javacpp.platform.extension` stays empty). | Handled by the Android SDX runtime / AAR flavor. |

---

## Host Prerequisites & Verification

- **Hexagon SDK / QNN SDK** on Linux x86_64 when compiling or running against the Hexagon simulator (`HEXAGON_SDK_ROOT` / `QNN_SDK_ROOT`).
- **TCM capacity & runtime inspection:**

```java
import org.nd4j.linalg.hexagon.HexagonEnvironment;

HexagonEnvironment env = HexagonEnvironment.getInstance();
System.out.println("Hexagon TCM capacity (bytes): " + env.getTcmCapacity());
```

For end-to-end mobile bundle creation and on-device Android execution with `allow_runtime_jit = 0`, see [Mobile & Standalone SDX Runtime](../samediff/sdx-mobile-aot.md).
