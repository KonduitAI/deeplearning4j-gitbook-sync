---
title: "CUDA Backend (nd4j-cuda)"
description: "Setting up the nd4j-cuda GPU backend — CUDA versions, cuDNN integration, multi-GPU, and GPU memory management"
---

# CUDA Backend (nd4j-cuda)

`nd4j-cuda` is the GPU backend for ND4J. It executes array operations through **libnd4j** CUDA kernels and **cuBLAS** for matrix operations, delivering significant throughput improvements over the CPU backend for large batch sizes and wide matrix operations. This page covers Maven setup, CUDA version compatibility, cuDNN integration, multi-GPU configuration, and GPU memory management.


## Maven Dependencies

### CUDA version in the artifact name

Unlike most Maven artifacts, the CUDA toolkit version is encoded directly in the artifact ID. 1.0.0-rewrite ships with CUDA 12.9 support:

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```

The `-platform` suffix bundles native JARs for all supported OS + CUDA combinations (Linux x86_64, Windows x86_64). Use it unless you have strong JAR-size constraints.

### Minimal: explicit classifier

```xml
<dependencies>
  <!-- API + Java code -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Natives for Linux x86_64 only -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64</classifier>
  </dependency>
</dependencies>
```

Available classifiers per CUDA artifact (`nd4j-cuda-12.6`, `nd4j-cuda-12.9`, `nd4j-cuda-13.1`):

| Artifact ID | Platform | Base Classifier | cuDNN Classifier | `-compile` Classifier |
|---|---|---|---|---|
| `nd4j-cuda-12.6` | Linux x86_64 | `linux-x86_64` | `linux-x86_64-cudnn` | `linux-x86_64-compile` |
| `nd4j-cuda-12.6` | Windows x86_64 | `windows-x86_64` | `windows-x86_64-cudnn` | `windows-x86_64-compile` |
| `nd4j-cuda-12.9` *(default)* | Linux x86_64 | `linux-x86_64` | `linux-x86_64-cudnn` | `linux-x86_64-compile` |
| `nd4j-cuda-12.9` *(default)* | Windows x86_64 | `windows-x86_64` | `windows-x86_64-cudnn` | `windows-x86_64-compile` |
| `nd4j-cuda-13.1` | Linux x86_64 | `linux-x86_64` | `linux-x86_64-cudnn` | `linux-x86_64-compile` |
| `nd4j-cuda-13.1` | Linux ARM64 (SBSA / `compute=12.1`) | `linux-arm64` | `linux-arm64-cudnn` | `linux-arm64-compile` |
| `nd4j-cuda-13.1` | Windows x86_64 | `windows-x86_64` | `windows-x86_64-cudnn` | `windows-x86_64-compile` |

macOS is not supported by the CUDA backend (NVIDIA does not ship CUDA for macOS).

> **Classifier naming note:** On `nd4j-cuda-<ver>`, the CUDA version is already in the **artifact ID**, so the `<classifier>` is `linux-x86_64`, `linux-x86_64-cudnn`, or `linux-x86_64-compile` — **never** `linux-x86_64-cuda-12.9-compile`. Only the backend-neutral [`nd4j-sdx`](./classifiers.md#4-backend-classifiers-vs-nd4j-sdx-classifiers) artifact inserts `-cuda-<ver>` into its classifier (`linux-x86_64-cuda-12.9-compile`) to avoid colliding with CPU/Vulkan SDX JARs.

### `-compile` vs. Base / `-cudnn` (No `-compile`) on CUDA

| Aspect | Base (`linux-x86_64`, `windows-x86_64`, `linux-arm64`) | `-cudnn` (`<os>-<arch>-cudnn`) | `-compile` (`<os>-<arch>-compile`) |
|---|---|---|---|
| **Precompiled CUDA kernels & cuBLAS/cuBLASLt** | Included | Included | Included |
| **cuDNN 9.x helper (`-Dlibnd4j.helper=cudnn`)** | Not enabled by default | **Enabled** (conv, pooling, norm, attention, RNN) | Not enabled by default |
| **DSP CUDA Graph capture & replay (`CUDA_GRAPHS`)** | **Included** | **Included** | **Included** |
| **Triton GPU MLIR JIT + NVRTC / PTX kernel fusion** | Not bundled | Not bundled | **Linux (`x86_64`, `arm64`):** bundles Triton GPU MLIR JIT (`-Dlibnd4j.triton=ON`) + NVRTC/PTX runtime fusion. **Windows (`x86_64`):** native MSVC compile variant (`windowsNativeCompile`). |
| **JVM `-Djavacpp.platform.extension`** | *(none)* | `-cudnn` | `-compile` |

**Trade-off:** The base and `-cudnn` CUDA classifiers already support full DSP graph optimization and **CUDA Graph capture/replay** (eliminating per-kernel host launch overhead). The `-compile` classifier adds runtime GPU kernel fusion on top of CUDA Graphs — fusing chains of elementwise, normalization, activation, and attention ops into single kernels to cut global VRAM bandwidth, which is especially impactful for low-batch LLM/VLM decode. The cost is a larger native artifact bundling the Triton/LLVM compiler stack.

```xml
<!-- CUDA 12.9 with Triton/NVRTC/PTX JIT on Linux x86_64 -->
<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-compile</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-compile</classifier>
  </dependency>
</dependencies>
```

Launch the JVM with the matching extension property:

```bash
java -Djavacpp.platform.extension=-compile -jar myapp.jar
```

See [Backend Classifiers & `-compile` Variants](./classifiers.md) for the complete cross-backend reference.

### Pinning Versions Across Modules

The `1.0.0-rewrite` release does not ship a separate BOM artifact. Declare a single `<dl4j.version>` property in your POM and reuse it across `nd4j-api` and your CUDA backend:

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
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```


## CUDA Version Compatibility

The CUDA version in the artifact ID refers to the **CUDA toolkit** that `libnd4j` was compiled against. Published lanes cover **CUDA 12.6, 12.9, and 13.1** (`linux-x86_64`, `windows-x86_64`, plus `linux-arm64` for CUDA 13.1).

| ND4J Artifact | Target CUDA Toolkit | cuDNN |
|---|---|---|
| `nd4j-cuda-12.6-platform` | CUDA 12.6 | cuDNN 9.x |
| `nd4j-cuda-12.9-platform` | CUDA 12.9 (default lane) | cuDNN 9.10 |
| `nd4j-cuda-13.1-platform` | CUDA 13.1 (`x86_64` & `linux-arm64`) | cuDNN 9.x |

**Driver compatibility:** Ensure your host NVIDIA driver supports the selected CUDA major/minor toolkit version (consult the [NVIDIA CUDA Compatibility matrix](https://docs.nvidia.com/deploy/cuda-compatibility/)).

**Checking installed CUDA version:**

```bash
nvidia-smi          # shows driver version and CUDA version in the top right
nvcc --version      # shows toolkit version installed with nvcc
```

**Checking minimum GPU compute capability:**

The current CUDA 12.9 release lane targets modern NVIDIA architectures (compute capability 8.6 / 9.0; Tensor Cores on Volta 7.0+ enable fast FP16/BF16/TF32 matrix operations). Check your device with:

```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
# 8.6  (e.g., RTX 3090)
```


## cuDNN Integration

cuDNN (CUDA Deep Neural Network library, 9.10 for the CUDA 12.9 lane) provides highly optimized implementations of convolutions, pooling, batch normalization, attention, and RNN cells.

In `1.0.0-rewrite`, cuDNN delegation is built directly into the **`nd4j-cuda-12.9-platform`** native backend (the separate legacy `deeplearning4j-cuda-*` module was removed). Just depend on `nd4j-cuda-12.9-platform`:

```xml
<dependencies>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```

When cuDNN 9.x is available on the host (or via the published `-cudnn` classifier / `-Dlibnd4j.helper=cudnn` source build), ND4J and DSP automatically delegate supported ops to cuDNN with no model code changes. See [cuDNN Setup](../../config/cudnn.md) for details.

**Checking cuDNN availability at runtime:**

```java
import org.deeplearning4j.nn.conf.layers.ConvolutionLayer;
// cuDNN is used automatically; check logs for "Using cuDNN" messages
// Or check via CudaEnvironment:
System.out.println(CudaEnvironment.getInstance().getConfiguration().toString());
```


## GPU Memory Management

GPU memory (VRAM) is a finite resource. ND4J allocates GPU memory for array data using a pooling allocator that reduces the overhead of frequent `cudaMalloc`/`cudaFree` calls.

### maxbytes: capping VRAM usage

```
-Dorg.bytedeco.javacpp.maxbytes=6g
```

This property caps the total GPU memory ND4J will allocate. Set it to a value below the GPU's total VRAM to leave room for the CUDA runtime, cuDNN workspace buffers, and the operating system.

A 16 GB GPU used for training should leave 1–2 GB headroom:

```bash
java \
  -Xmx4g \
  -Dorg.bytedeco.javacpp.maxbytes=14g \
  -jar myapp.jar
```

### Memory mode: IMMEDIATE vs. DELAYED

ND4J on CUDA supports two memory allocation modes controlled at startup:

```java
import org.nd4j.jita.conf.CudaEnvironment;
import org.nd4j.jita.conf.Configuration;

CudaEnvironment.getInstance().getConfiguration()
    .setMemoryModel(Configuration.AllocationModel.IMMEDIATE);
    // or: AllocationModel.DELAYED
```

- `IMMEDIATE` (default): allocate GPU memory as soon as an array is created.
- `DELAYED`: defer GPU allocation until the array is actually used in a computation. Useful when constructing large model parameter arrays where only a subset will be used in any given forward pass.

### GPU memory fragmentation

Long-running training jobs can fragment the GPU memory pool, leading to `cudaMalloc` failures even when `nvidia-smi` shows available VRAM. If you encounter this, enable the memory defragmentation by periodically calling:

```java
Nd4j.getWorkspaceManager().destroyAllWorkspacesForCurrentThread();
System.gc();
```

For training loops, wrapping mini-batch computation in ND4J workspaces is the most effective strategy — see [Memory and Workspaces](../../core-concepts/memory-and-workspaces).


## Multi-GPU Configuration

ND4J supports using multiple GPUs within a single JVM process. By default only device 0 is used. Enable multi-GPU support before any ND4J operations:

```java
import org.nd4j.jita.conf.CudaEnvironment;

CudaEnvironment.getInstance().getConfiguration()
    .allowMultiGPU(true);
```

### Device affinity per thread

ND4J maintains a thread-to-device mapping. All arrays created by a given thread are allocated on that thread's assigned device. Use the affinity manager to read or change the assignment:

```java
import org.nd4j.linalg.api.concurrency.AffinityManager;
import org.nd4j.linalg.factory.Nd4j;

AffinityManager mgr = Nd4j.getAffinityManager();

// Get the device index for the current thread
int device = mgr.getDeviceForCurrentThread();
System.out.println("Current thread on GPU: " + device);

// Pin the current thread to GPU 1
mgr.unsafeSetDevice(1);

// Move an array to a specific device
INDArray x = Nd4j.rand(1024, 1024);
mgr.ensureLocation(x, AffinityManager.Location.DEVICE);
```

### Multi-GPU with DL4J ParallelWrapper

For data-parallel training across multiple GPUs, use `ParallelWrapper`:

```java
import org.deeplearning4j.parallelism.ParallelWrapper;

MultiLayerNetwork model = buildModel();

ParallelWrapper wrapper = new ParallelWrapper.Builder(model)
    .prefetchBuffer(4)
    .workers(4)              // number of GPU workers (usually = number of GPUs)
    .averagingFrequency(3)   // average gradients every N mini-batches
    .reportScoreAfterAveraging(true)
    .build();

wrapper.fit(trainDataset);
```

Each worker thread is pinned to a different GPU. Gradients are averaged across workers every `averagingFrequency` mini-batches, and the averaged weights are copied back to all workers.

### Listing available GPUs

```java
import org.nd4j.jita.conf.CudaEnvironment;

int numGpus = CudaEnvironment.getInstance().getConfiguration().getAvailableDevices().size();
System.out.println("Available GPUs: " + numGpus);

for (Integer deviceId : CudaEnvironment.getInstance().getConfiguration().getAvailableDevices()) {
    System.out.println("Device " + deviceId);
}
```

Or from the command line:

```bash
nvidia-smi --list-gpus
# GPU 0: NVIDIA A100-SXM4-40GB (UUID: ...)
# GPU 1: NVIDIA A100-SXM4-40GB (UUID: ...)
```


## Device Selection

When a machine has multiple GPUs but you want to restrict ND4J to a specific subset, use the CUDA environment variable:

```bash
export CUDA_VISIBLE_DEVICES=0,2   # expose only GPU 0 and GPU 2 to the process
java -jar myapp.jar
```

`CUDA_VISIBLE_DEVICES` renumbers devices from the process's perspective: GPU 0 inside the process is the physical GPU 0, and GPU 1 inside the process is physical GPU 2. ND4J respects this environment variable and will only see the enumerated devices.

To select a device programmatically within the process:

```java
// Before any Nd4j operation, set the default device for the main thread
CudaEnvironment.getInstance().getConfiguration().setDefaultDevice(1);
```


## Checking GPU Backend Availability

```java
import org.nd4j.linalg.factory.Nd4j;

// Print the backend class name
System.out.println(Nd4j.getBackend().getClass().getName());
// Expected: org.nd4j.linalg.jcublas.JCublasBackend

// Check whether the active backend is GPU-based
boolean isGpu = Nd4j.getBackend().getClass().getName().contains("Cublas");
System.out.println("GPU backend active: " + isGpu);

// Print the number of available CUDA devices
System.out.println("CUDA devices: " +
    CudaEnvironment.getInstance().getConfiguration().getAvailableDevices().size());

// Smoke test
INDArray x = Nd4j.rand(DataType.FLOAT, 1000, 1000);
INDArray y = Nd4j.rand(DataType.FLOAT, 1000, 1000);
INDArray z = x.mmul(y);
System.out.println("mmul shape: " + Arrays.toString(z.shape()));
// mmul shape: [1000, 1000]
```

### Common initialization errors

| Error | Cause | Fix |
|---|---|---|
| `No nd4jbackend found` | `nd4j-cuda-12.9` not on classpath | Add the Maven dependency |
| `CUDA driver version is insufficient` | Driver too old for CUDA 12.9 | Upgrade NVIDIA driver to 525.60+ |
| `no CUDA-capable device is detected` | No GPU, or CUDA_VISIBLE_DEVICES="" | Check `nvidia-smi` output |
| `cudaMalloc failed: out of memory` | VRAM exhausted | Reduce batch size, lower `maxbytes`, use workspaces |
| `cuDNN not found` | cuDNN not installed or not on LD_LIBRARY_PATH | Install cuDNN matching CUDA 12.9 |


## Performance Tips

### Use FLOAT, not DOUBLE, on GPU

Consumer GPUs (GeForce/RTX series) run `FLOAT32` operations at full throughput and `FLOAT64` at 1/32 or 1/64 of that. Volta and Ampere data-center GPUs have better FP64 throughput, but FP32 is still faster. Always prefer `DataType.FLOAT` for training unless double precision is a hard requirement.

```java
INDArray x = Nd4j.rand(DataType.FLOAT, batchSize, features);
```

### Minimize host-device transfers

Every call to `getDouble(i, j)`, `toDoubleVector()`, or `toDoubleMatrix()` copies data from the GPU back to the Java heap. In a training loop this is expensive. Avoid reading individual elements inside mini-batch loops; read scalars (loss, accuracy) only after an epoch or at checkpoint intervals.

### Batch size and occupancy

CUDA kernels achieve full GPU occupancy only when there are enough parallel work items to fill all streaming multiprocessors. For matrix operations this typically means a batch size of at least 32, and ideally 128 or higher. Very small batch sizes (1–8) will under-utilize the GPU.


## Quick Reference

| Goal | Setting |
|---|---|
| Add CUDA 12.9 backend (all platforms, includes cuDNN 9.10 support) | `org.eclipse.deeplearning4j:nd4j-cuda-12.9-platform:1.0.0-rewrite-alpha2` |
| Add CUDA 12.6 or 13.1 backend (`13.1` includes `linux-arm64`) | `org.eclipse.deeplearning4j:nd4j-cuda-12.6-platform` / `nd4j-cuda-13.1-platform` |
| Limit VRAM usage | `-Dorg.bytedeco.javacpp.maxbytes=Ng` |
| Enable multi-GPU | `CudaEnvironment.getInstance().getConfiguration().allowMultiGPU(true)` |
| Get current thread's device | `Nd4j.getAffinityManager().getDeviceForCurrentThread()` |
| Restrict to specific GPUs | `export CUDA_VISIBLE_DEVICES=0,1` |
| Check backend class name | `Nd4j.getBackend().getClass().getName()` |
| Set default device | `CudaEnvironment.getInstance().getConfiguration().setDefaultDevice(N)` |


## See Also

- [Backends Overview](./overview) — SPI mechanism, backend discovery, classpath rules
- [CPU Backend (nd4j-native)](./cpu) — AVX tuning, BLAS configuration, threading
- [Memory and Workspaces](../../core-concepts/memory-and-workspaces) — workspace scopes, GPU memory reuse
