---
title: "cuDNN"
description: "cuDNN integration — installation, configuration, and performance benefits"
---

## What Is cuDNN?

cuDNN (CUDA Deep Neural Network library) is NVIDIA's GPU-accelerated library for deep learning primitives. It provides highly optimized implementations of convolutions, pooling, batch normalization, dropout, and RNN operations that are faster than the generic CUDA implementations used by default.

DL4J integrates cuDNN through the CUDA backend helper profile. When cuDNN is enabled and its native library is available on the host, DL4J uses it automatically for supported layer types without any change to the model definition.

## Supported Layers

The following DL4J layer types benefit from cuDNN acceleration:

- `ConvolutionLayer` (2D convolution)
- `SubsamplingLayer` (pooling)
- `BatchNormalization`
- `Dropout`
- `LocalResponseNormalization`
- `LSTM`

Layers without cuDNN support fall back to the standard CUDA implementation automatically.

## Maven Dependency

Add the CUDA ND4J platform dependency and activate the cuDNN helper profile:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>1.0.0-rewrite-alpha2</version>
</dependency>
```

For source builds, run Maven with `-Dlibnd4j.helper=cudnn`; published platform builds expose the same variant through the `-cudnn` classifier/extension. The native cuDNN library still needs to be available through the selected platform artifact or the host installation.

## Installing cuDNN

Download cuDNN from the NVIDIA Developer Portal:

[https://developer.nvidia.com/cudnn](https://developer.nvidia.com/cudnn)

An NVIDIA Developer account is required. Select the cuDNN version compatible with your installed CUDA version:

| CUDA Version | cuDNN version in the current build |
|---|---|
| 12.9 | 9.10 |

### Linux Installation

```shell
# Extract the cuDNN archive and copy to the CUDA installation directory
tar -xzvf cudnn-linux-x86_64-*.tar.xz
sudo cp cudnn-linux-x86_64-*/include/cudnn*.h  /usr/local/cuda/include/
sudo cp cudnn-linux-x86_64-*/lib/libcudnn*     /usr/local/cuda/lib64/
sudo chmod a+r /usr/local/cuda/include/cudnn*.h /usr/local/cuda/lib64/libcudnn*
```

### Windows Installation

Copy the cuDNN DLLs to the CUDA `bin` directory:

```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\
```

Copy headers to:
```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\include\
```

### Using the JavaCPP Presets (Alternative)

The current build uses the CUDA 12.9 and cuDNN 9.10 JavaCPP presets selected by the `nd4j-cuda-12.9-platform` dependency. Do not copy the older CUDA 11.x JavaCPP preset coordinates from historical DL4J releases.

## Verifying cuDNN Is Loaded

After adding the dependency and installing cuDNN, run inference or training through a supported layer. If cuDNN is unavailable, DL4J logs a helper-loading warning and falls back to the standard CUDA implementation. The helper class names and log text are implementation details and should not be used as application API.

If cuDNN is loaded successfully, the warning is absent. For diagnostics, enable DEBUG logging for the affected layer and confirm that the operation completes on the CUDA backend.

## AlgoMode Configuration

cuDNN supports multiple convolution algorithms with different speed/memory tradeoffs. DL4J exposes this via `ConvolutionLayer.AlgoMode`:

### PREFER_FASTEST (default)

Uses the fastest cuDNN algorithm, determined by a benchmark run. This typically gives the best throughput but can use a lot of workspace memory.

```java
new NeuralNetConfiguration.Builder()
    .cudnnAlgoMode(ConvolutionLayer.AlgoMode.PREFER_FASTEST)
    // ...
```

### NO_WORKSPACE

Uses algorithms that do not require cuDNN workspace memory. Slower than `PREFER_FASTEST`, but avoids the large memory allocations that can cause out-of-memory errors on GPUs with limited VRAM.

```java
// Apply to the whole network
new NeuralNetConfiguration.Builder()
    .cudnnAlgoMode(ConvolutionLayer.AlgoMode.NO_WORKSPACE)
    // ...

// Or apply to a specific layer only
new ConvolutionLayer.Builder(kernelH, kernelW)
    .cudnnAlgoMode(ConvolutionLayer.AlgoMode.NO_WORKSPACE)
    // ...
```

Use `NO_WORKSPACE` when you see errors like:

```
CUDA error: CUDA_ERROR_OUT_OF_MEMORY
cuDNN error: CUDNN_STATUS_ALLOC_FAILED
```

### USER_SPECIFIED

Allows you to specify a particular cuDNN algorithm by index. This is an advanced option for users who have benchmarked specific algorithms on their hardware:

```java
new ConvolutionLayer.Builder(kernelH, kernelW)
    .cudnnAlgoMode(ConvolutionLayer.AlgoMode.USER_SPECIFIED)
    .cudnnFwdAlgoMode(fwdAlgoId)
    .cudnnBwdFilterAlgoMode(bwdFilterAlgoId)
    .cudnnBwdDataAlgoMode(bwdDataAlgoId)
    // ...
```

## Performance Impact

The performance improvement from cuDNN depends on the model architecture, batch size, and GPU. As a rough guide:

| Layer Type | Expected Speedup (vs. plain CUDA) |
|---|---|
| ConvolutionLayer (large kernels) | 2x–5x |
| ConvolutionLayer (3x3, many channels) | 1.5x–3x |
| LSTM | 2x–4x |
| BatchNormalization | 1.5x–2x |
| SubsamplingLayer (pooling) | 1.3x–2x |

These are estimates; actual speedup varies with GPU model, batch size, and input dimensions.

## Troubleshooting

**`java.lang.UnsatisfiedLinkError` at startup**

The cuDNN shared library is not on the library search path. On Linux, add the CUDA lib directory to `LD_LIBRARY_PATH`:

```shell
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

On Windows, ensure the CUDA `bin` directory is on `PATH`.

**`CUDNN_STATUS_NOT_INITIALIZED`**

The cuDNN version installed does not match what the `nd4j-cuda-12.9` backend was compiled against. Verify that the cuDNN major version matches the CUDA backend variant you are using.

**Out-of-memory errors with `PREFER_FASTEST`**

Switch to `NO_WORKSPACE` mode or reduce batch size. Alternatively, increase the off-heap memory limit:

```shell
-Dorg.bytedeco.javacpp.maxbytes=20G
```

**cuDNN not used even after adding dependency**

Make sure the `nd4j-cuda-12.9-platform` version exactly matches the `deeplearning4j-core` and other DL4J artifacts. A version mismatch can prevent the helper from loading.

## Related Pages

- [GPU and CPU Setup](./gpu-cpu) — CUDA backend configuration
- [Memory Configuration](./memory) — managing GPU memory
- [Performance Debugging](./performance-debugging) — identifying cuDNN and performance issues
