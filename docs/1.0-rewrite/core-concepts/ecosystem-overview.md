---
title: "Ecosystem Overview"
description: "Overview of the Eclipse Deeplearning4j ecosystem — ND4J, DL4J, DataVec, SameDiff, Python4J, and OmniHub"
---

# Ecosystem Overview

Eclipse Deeplearning4j (1.0.0-rewrite) is a suite of JVM-based libraries for building, importing, training, and deploying deep learning models. In 1.0.0-rewrite, **SameDiff** — compiled and executed by the **Dynamic Shape Plan (DSP)** engine on top of **ND4J** — is the primary way to build and run models. The classic DL4J layer API (`MultiLayerNetwork` and `ComputationGraph`) remains supported for existing projects and simple sequential models, with a one-line conversion path into SameDiff (`toSameDiff()`) as your architectures grow.

DL4J runs on Java 11 and later across **x86_64 and ARM64 CPUs** (Linux, AlmaLinux 8 compat, Windows, macOS Apple Silicon, Android), **NVIDIA GPUs** (CUDA 12.6 / 12.9 / 13.1, including `linux-arm64`), **cross-vendor Vulkan GPUs** (NVIDIA, AMD, Intel, Broadcom VideoCore V3D on Raspberry Pi 4B/5, Android Adreno/Mali/Tensor, Apple MoltenVK), **Apple Metal / MLX**, **Intel Level Zero**, **AMD ROCm (via ZLUDA)**, **Google Cloud TPUs (PJRT)**, and **Qualcomm Hexagon NPUs**. See [Hardware Backends](../nd4j/backends/hardware-backends.md) for the full alignment matrix.

---

## The Library Stack

The libraries are layered from native kernels up to high-level pipelines. Understanding the boundaries between layers makes it clear which dependencies your project actually needs.

### libnd4j (C++) & DSP Engine

`libnd4j` is the native C++ foundation. It contains ND4J's tensor kernels, the **KernelSpec** op catalog and lowering backends (Triton, NVRTC, PTX, Vulkan SPIR-V/MLIR, Metal, Level Zero, OpenVINO, MLX, StableHLO/TPU, Hexagon), vendor delegation libraries (OpenBLAS, oneDNN, ArmCompute, NNAPI, Apple Accelerate, cuBLAS/cuDNN, MIOpen), and the native **Dynamic Shape Plan (DSP)** execution engine.

Users never depend on `libnd4j` directly — it is packaged inside your chosen ND4J backend artifact (`nd4j-native-platform`, `nd4j-cuda-12.9-platform`, `nd4j-vulkan-platform`, `nd4j-metal`, etc.).

### ND4J (Java)

ND4J is the tensor library for the JVM, analogous in purpose to NumPy. Every numerical operation in the ecosystem flows through ND4J.

The central abstraction is `INDArray` — an off-heap n-dimensional array living in CPU RAM or device memory depending on the active backend. The `Nd4j` factory class creates arrays:

```java
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

// Create a 3x4 matrix of zeros
INDArray zeros = Nd4j.zeros(3, 4);

// Create from Java array
INDArray a = Nd4j.create(new float[]{1, 2, 3, 4, 5, 6}, new int[]{2, 3});

// Element-wise multiply
INDArray b = Nd4j.ones(2, 3);
INDArray c = a.mul(b);

// Matrix multiply
INDArray result = a.mmul(b.transpose()); // shape [2, 2]
```

ND4J also ships activations, loss functions, updaters (Adam, SGD, RMSProp), and evaluation classes (`Evaluation`, `RegressionEvaluation`). The hardware backend is pluggable purely at the dependency level — swap `nd4j-native-platform` for `nd4j-cuda-12.9-platform`, `nd4j-vulkan-platform`, or `nd4j-metal` with no source code changes.

### SameDiff (Primary Modeling & Execution API, inside `nd4j-api`)

**SameDiff** is the primary API for building, training, importing, and serving neural networks in 1.0.0-rewrite. It lives directly inside `nd4j-api` (no `deeplearning4j-core` dependency required). You define computation graphs symbolically using `SDVariable` nodes, train with automatic differentiation (`sd.fit(...)`), and execute inference automatically through the **DSP** compiled engine (`sd.output(...)`):

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.factory.Nd4j;

SameDiff sd = SameDiff.create();

SDVariable x = sd.placeHolder("x", DataType.FLOAT, -1, 3);
SDVariable w = sd.var("w", Nd4j.randn(3, 1));
SDVariable b = sd.var("b", Nd4j.zeros(1));

SDVariable pred = sd.nn.linear(x, w, b);  // x * w + b
SDVariable loss = sd.loss.meanSquaredError("loss", pred, sd.placeHolder("label", DataType.FLOAT, -1, 1));

sd.fit(...);  // trains via automatic differentiation
```

SameDiff is also the target runtime for **Model Import** (GGUF, SafeTensors, TorchScript, ONNX, TensorFlow, Keras) and the foundation of the **LLM, VLM, Audio (Whisper / Kokoro / Piper), and Diffusion** modules (`samediff-llm`, `samediff-vlm`, `samediff-audio`, `samediff-diffusion`). Start with the [SameDiff Quickstart](../nd4j/samediff/quickstart.md) and [DSP Framework Overview](../nd4j/samediff/dsp-framework.md).

### DataVec

DataVec is the data ETL (extract, transform, load) library. Raw data in CSV, image directories, JSON, sequence files, JDBC, or dozens of other formats flows in through a `RecordReader` and comes out as `DataSet` objects ready for training.

The two core components are:

- **RecordReader** — reads raw bytes and emits `List<Writable>` records. Implementations include `CSVRecordReader`, `ImageRecordReader`, `JDBCRecordReader`, and many others.
- **TransformProcess** — a chainable pipeline that maps, filters, normalizes, and reorders records according to a declared `Schema`.

```java
Schema inputSchema = new Schema.Builder()
    .addColumnString("label")
    .addColumnsFloat("feature1", "feature2", "feature3")
    .build();

TransformProcess tp = new TransformProcess.Builder(inputSchema)
    .stringToOneHot("label", Arrays.asList("cat", "dog", "bird"))
    .normalize("feature1", NormalizerType.STANDARDIZE)
    .build();

RecordReader rr = new CSVRecordReader(1, ',');  // skip header
rr.initialize(new FileSplit(new File("data.csv")));

RecordReader transformed = new TransformProcessRecordReader(rr, tp);
DataSetIterator iter = new RecordReaderDataSetIterator(transformed, 32, 0, 3);
```

DataVec pipelines run locally or scale out on Apache Spark with no code changes to the transform logic.

### Classic Deeplearning4j Layer API (DL4J)

The classic DL4J layer API sits on top of ND4J and DataVec and provides two declarative model classes:

- **`MultiLayerNetwork`** — a sequential stack of layers, useful as a concise starting point for standard feedforward, convolutional, and recurrent networks.
- **`ComputationGraph`** — a layer-builder DAG for multi-input/multi-output architectures and skip connections.

> **Graduation path to SameDiff:** In 1.0.0-rewrite, **[SameDiff](../nd4j/samediff/quickstart.md)** is the primary API. Classic DL4J remains supported for existing applications and simple networks, and any initialized `MultiLayerNetwork` or `ComputationGraph` can be converted directly into a SameDiff graph (`MultiLayerNetworkSameDiffConverter.toSameDiff(model)` / `graph.toSameDiff()`) once you want custom ops, complex topologies, or DSP-compiled execution.

```java
MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
    .seed(42)
    .updater(new Adam(1e-3))
    .list()
    .layer(new DenseLayer.Builder().nIn(784).nOut(256).activation(Activation.RELU).build())
    .layer(new DenseLayer.Builder().nIn(256).nOut(128).activation(Activation.RELU).build())
    .layer(new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
        .nIn(128).nOut(10).activation(Activation.SOFTMAX).build())
    .build();

MultiLayerNetwork model = new MultiLayerNetwork(conf);
model.init();
model.fit(trainIter, 10);  // 10 epochs

Evaluation eval = model.evaluate(testIter);
System.out.println(eval.stats());
```

DL4J also includes:

- **NLP utilities** — Word2Vec, Doc2Vec, GloVe, and tokenizers.
- **Model Zoo** — pretrained weights for classic CNNs via the `deeplearning4j-zoo` module.
- **Training UI** — a local web server (port 9000 by default) that streams loss curves and weight histograms to a browser during training.
- **Multi-GPU training** — `ParallelWrapper` for data-parallel training across local GPUs (note: legacy Apache Spark and Arbiter modules were removed in 1.0.0-rewrite).

### Python4J

Python4J embeds CPython 3.10 into the JVM via JavaCPP-packaged binaries. This allows Java code to call Python functions, execute scripts, and pass data between the two runtimes without serialization overhead.

The `python4j-numpy` extension provides zero-copy interop between `INDArray` and `numpy.ndarray` by sharing the underlying memory buffer:

```java
PythonCondaEnvironment env = PythonCondaEnvironment.ofDirectory("/opt/conda/envs/myenv");
Python.setContext(env);

INDArray data = Nd4j.linspace(0, 9, 10).reshape(2, 5);

PythonVariables inputs = new PythonVariables();
inputs.addNDArray("x", data);

PythonVariables outputs = new PythonVariables();
outputs.addNDArray("result");

Python.exec("import numpy as np; result = np.square(x)", inputs, outputs);

INDArray result = outputs.getNDArrayValue("result");
```

Python4J is useful for calling scipy routines, custom preprocessing logic, or model inference libraries that do not yet have a JVM equivalent.

### OmniHub

OmniHub is a model hub for the DL4J ecosystem. It provides a registry of pretrained models in DL4J (`MultiLayerNetwork`/`ComputationGraph`) and SameDiff formats, downloadable with a single API call:

```java
ZooModel zooModel = OmniHubModel.builder()
    .modelName("VGG16")
    .pretrained(PretrainedType.IMAGENET)
    .build();

ComputationGraph model = (ComputationGraph) zooModel.initPretrained();
```

OmniHub handles checksum verification, caching to `~/.deeplearning4j/models/`, and version resolution.

---

## Dependency Diagram

```
libnd4j  (C++ kernels, KernelSpec IR/lowering, DSP engine)
    ^
    | JavaCPP bindings
    |
ND4J + SameDiff  (nd4j-api + ONE backend: nd4j-native / nd4j-cuda-12.9 / nd4j-vulkan / nd4j-metal / ...)
    ^
    |
Model Import & LLM/VLM/Audio/Diffusion   DataVec (ETL)   Classic DL4J (optional)   OmniHub   Python4J
```

All higher-level modules depend on `nd4j-api` (which already includes **SameDiff** and **DSP**). Your application must supply **exactly one** hardware backend on the classpath at runtime (`nd4j-native-platform`, `nd4j-cuda-12.9-platform`, `nd4j-vulkan-platform`, `nd4j-metal`, `nd4j-levelzero-platform`, `nd4j-zluda-12.9-platform`, `nd4j-tpu`, or `nd4j-hexagon`).

---

## Typical Workflow

A typical 1.0.0-rewrite project follows this path:

1. **Raw data** (CSV files, image folders, audio, text) is loaded via a `RecordReader` / DataVec `TransformProcess` (or tokenizer) and wrapped in a **`DataSetIterator`**.
2. **SameDiff** defines the model graph (or imports a pretrained GGUF / SafeTensors / TorchScript / ONNX / TensorFlow model) and trains via `sd.fit(...)`. *(If you started with classic DL4J's `MultiLayerNetwork` or `ComputationGraph`, convert it anytime via `toSameDiff()`.)*
3. **`Evaluation`** scores the model on a held-out test iterator (`sd.evaluate(...)`).
4. **`sd.save(...)`** persists the model to disk (or packages it for standalone SDX `.sdz` / AOT deployment).
5. At inference time, **`SameDiff.load(...)`** reloads the model and **`sd.output(...)`** executes it automatically through the **DSP** compiled engine on your chosen hardware backend.

---

## Maven Setup (`1.0.0-rewrite-alpha2`)

Add the version property and the two core dependencies to your `pom.xml`:

```xml
<properties>
    <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
    <!-- DL4J high-level API. Transitively pulls in deeplearning4j-nn and nd4j-api. -->
    <dependency>
        <groupId>org.eclipse.deeplearning4j</groupId>
        <artifactId>deeplearning4j-core</artifactId>
        <version>${dl4j.version}</version>
    </dependency>

    <!-- CPU backend with natives bundled for all supported OS/arch combos. -->
    <dependency>
        <groupId>org.eclipse.deeplearning4j</groupId>
        <artifactId>nd4j-native-platform</artifactId>
        <version>${dl4j.version}</version>
    </dependency>
</dependencies>
```

`deeplearning4j-core` is a convenience aggregate that pulls in `deeplearning4j-nn` (the layer and model classes) and `nd4j-api` (the `INDArray` interface and SameDiff). It does not pull in a backend — that is always your choice.

For DataVec, add:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>datavec-api</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

Add format-specific modules as needed — for example `datavec-data-image` for `ImageRecordReader`, or `datavec-data-codec` for video.

---

## Backend Selection

### Platform artifacts vs. classifier-specific artifacts

The `-platform` suffix (`nd4j-native-platform`, `nd4j-cuda-platform`) causes Maven to download native JARs for all supported OS and architecture combinations. This is the recommended approach during development because it produces a portable artifact — the same JAR runs on any developer machine regardless of OS or CPU brand.

In production, where the target hardware is known, use classifier-specific artifacts to avoid shipping unnecessary natives. For example, to target Linux on x86\_64 with AVX2:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-avx2</classifier>
</dependency>
```

### Switching to GPU

Replace `nd4j-native-platform` with `nd4j-cuda-platform`. No Java source code changes are required:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9-platform</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

The CUDA version suffix (`11.6`) must match the CUDA toolkit installed on the machine. At runtime ND4J detects available GPUs through JavaCPP's CUDA bindings and allocates device memory automatically. You can control device selection with `Nd4j.getAffinityManager()`.

Only one backend may be active per JVM process. If both `nd4j-native` and `nd4j-cuda` appear on the classpath, `nd4j-cuda` wins by default; set the system property `-Dorg.nd4j.linalg.factoryclass=org.nd4j.linalg.cpu.nativecpu.CpuNDArrayFactory` to force CPU.

---

## Where to Go Next

With the ecosystem map in mind, the remaining core-concepts pages cover each layer in depth:

- **INDArray and ND4J Operations** — shapes, strides, views, broadcasting rules, and the full operation API.
- **SameDiff and Automatic Differentiation** — defining graphs, custom ops, and importing TensorFlow/ONNX models.
- **DataVec ETL Pipelines** — schemas, all built-in `RecordReader` implementations, `TransformProcess` in detail, and Spark execution.
- **MultiLayerNetwork and ComputationGraph** — layer catalog, configuration options, training callbacks, and the training UI.
- **Backend Configuration** — memory management, workspace configuration, cuDNN integration, and profiling native performance.
