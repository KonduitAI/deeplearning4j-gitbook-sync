---
title: "Google Cloud TPU Backend (nd4j-tpu)"
description: "Google Cloud TPU backend via StableHLO and PJRT — Maven coordinates, linux-x86_64 classifier, why there is no separate -compile classifier, and PJRT configuration"
---

# Google Cloud TPU Backend (`nd4j-tpu`)

> **Alpha Status — Untested / Experimental & Performance Disclaimer (`1.0.0-rewrite-alpha2`):** `nd4j-tpu` is **untested on live Cloud TPU hardware** in this alpha and should be treated as experimental. Alpha testing has focused primarily on NVIDIA CUDA, Vulkan, Android, Intel x86_64 CPUs, and ARM64 CPUs, and performance tuning is still ongoing across all backends.

`nd4j-tpu` executes ND4J and SameDiff/DSP workloads on **Google Cloud TPUs** (v4, v5e, v5p, v6e/Trillium) through **StableHLO** and the **PJRT C API** (`libnd4jtpu`). DSP lowers admitted graph segments to StableHLO MLIR text and hands them to the host's PJRT TPU plugin (`libtpu.so`), which compiles them via XLA and executes them on the TPU device while `nd4j-cpu-backend-common` + OpenBLAS handles host-side fallback and control ops.

See [Backend Classifiers & `-compile` Variants](./classifiers.md) for general classifier mechanics and [DSP Lowering & Delegation Backends](../samediff/dsp-backends.md) for StableHLO lowering details.

---

## Maven Dependencies

`nd4j-tpu` targets Cloud TPU VM hosts (`linux-x86_64`) and does not use a multi-OS `-platform` aggregator. Depend on `nd4j-tpu` and its `linux-x86_64` native classifier:

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <!-- Platform-neutral TPU bindings & JTpuBackend SPI -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-tpu</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Native Linux x86_64 TPU backend (libnd4jtpu + StableHLO/PJRT bridge) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-tpu</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64</classifier>
  </dependency>
</dependencies>
```

---

## Published Classifiers

| `nd4j-tpu` Classifier | Matching `nd4j-sdx` Classifier | Platform | Notes |
|---|---|---|---|
| `linux-x86_64` | `linux-x86_64` *(when built with `-Ptpu,sdx`)* | Linux x86_64 (Google Cloud TPU VM) | Base & only published classifier; no `-Djavacpp.platform.extension` needed |

---

## `-compile` vs. Base (None) on TPU

**`nd4j-tpu` does not publish a separate `-compile` classifier.** Here is why:

| Aspect | Base (`linux-x86_64`) | `-compile` |
|---|---|---|
| **Published?** | **Yes** (`build-deploy-linux-tpu.yml`) | **No** (not applicable) |
| **How compilation works** | **XLA / PJRT compilation is intrinsic to the base backend.** `TpuGraphBackend` emits StableHLO IR directly from `KernelSpec` and invokes `PJRT_Client_Compile` inside the host's `libtpu.so` plugin. | There is no separate LLVM/Triton `-compile` variant because the TPU compiler (XLA) lives inside the Cloud TPU runtime plugin (`libtpu.so`), not inside `libnd4jtpu`. |
| **Host fallback** | Uses `nd4j-cpu-backend-common` + OpenBLAS for host-only ops and shape setup. | — |
| **Runtime JVM flag** | None required (`javacpp.platform.extension` stays empty). | — |

In other words, with `nd4j-tpu`, **the base `linux-x86_64` classifier already gives you the full compiled TPU execution path**.

---

## Host Prerequisites & Configuration

1. **Google Cloud TPU VM** (Linux x86_64) with `libtpu.so` installed (standard on Cloud TPU VM images or via the `libtpu` wheel).
2. **PJRT plugin discovery:** Point ND4J to your PJRT plugin if it is not in a standard library path:

```bash
export PJRT_PLUGIN_PATH=/path/to/libtpu.so
java -jar myapp.jar
```

3. **Programmatic check:**

```java
import org.nd4j.linalg.jtpu.TpuEnvironment;

System.out.println("Backend: " + Nd4j.getBackend().getClass().getName());
System.out.println("TPU available: " + TpuEnvironment.getInstance().isAvailable());
```
