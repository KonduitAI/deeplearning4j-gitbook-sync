---
title: "Migrating from Classic DL4J to SameDiff"
description: "Step-by-step migration guide from MultiLayerNetwork and ComputationGraph to SameDiff and DSP — concept mapping, automatic toSameDiff() weight conversion, side-by-side MLP/CNN/DAG/RNN rewrites, and dropping deeplearning4j-core"
---

# Migrating from Classic DL4J to SameDiff

In Deeplearning4j `1.0.0-rewrite`, **SameDiff** is the primary modeling, training, import, and execution API. Classic `MultiLayerNetwork` and `ComputationGraph` (`deeplearning4j-core` / `deeplearning4j-nn`) remain available for backward compatibility, but new capabilities — the **DSP execution engine** (26-pass graph optimizer, shape freezing, CUDA Graphs, Triton/MLIR JIT, Vulkan SPIR-V, Apple MLX, TPU/PJRT, Hexagon), modern model importers (GGUF, SafeTensors, TorchScript, ONNX), LLM/VLM/Audio/Diffusion stacks, and standalone **SDX** mobile/GraalVM deployment — are all built directly on SameDiff.

This guide covers both migration paths:
- **Path A (Immediate / Zero-Rewrite):** Convert existing trained `MultiLayerNetwork` and `ComputationGraph` models to SameDiff while preserving weights.
- **Path B (Native SameDiff Rewrite):** Replace `MultiLayerConfiguration` / `ComputationGraphConfiguration` builders with idiomatic SameDiff graphs, training loops, evaluation, and serialization so you can drop `deeplearning4j-core` entirely.

> **Namespace Note:** If you are also upgrading from `1.0.0-M2.1` (`org.deeplearning4j` / `org.nd4j` / `org.datavec` Maven `groupId`s), read the [Namespace Migration Guide](./namespace-migration.md) first.

---

## 1. Concept-by-Concept Mapping

| Classic DL4J (`deeplearning4j-core`) | SameDiff (`nd4j-api`) | Notes |
|---|---|---|
| `MultiLayerConfiguration` + `NeuralNetConfiguration.Builder` | `SameDiff.create()` + `sd.placeHolder(...)` + `sd.var(...)` + `sd.nn.*` / `sd.cnn.*` / `sd.rnn.*` | Explicit tensor graph; no hidden layer-indexing conventions |
| `ComputationGraphConfiguration` (`GraphBuilder`, `addLayer`, `addVertex`) | Plain Java `SDVariable` expressions (`a.add(b)`, `sd.concat(...)`, branching & loops) | Arbitrary DAGs and dynamic control flow without custom `GraphVertex` boilerplate |
| `MultiLayerNetwork.init()` / `ComputationGraph.init()` | Variables initialize immediately from a `WeightInitScheme` (`XavierInitScheme`, `HeInitScheme`, etc.) or `INDArray` | No separate post-build `init()` step required |
| `WeightInit.XAVIER` / `WeightInit.RELU` | `new XavierInitScheme('c', fanIn, fanOut)` / `new HeInitScheme('c', fanIn)` | Explicit fan-in/fan-out and ordering |
| `MultiLayerNetwork.fit(iterator)` | `sd.setTrainingConfig(TrainingConfig)` + `sd.fit(iterator, numEpochs)` | Reuses the exact same `DataSetIterator`, `MultiDataSetIterator`, and `IUpdater` classes! |
| `MultiLayerNetwork.output(INDArray)` | `sd.outputSingle(Map.of("input", x), "output")` or `sd.output(inputs, "out1", "out2")` | Named placeholder map for single or multi-input models |
| `MultiLayerNetwork.evaluate(iterator)` | `sd.evaluate(iterator, "output", new Evaluation())` | Reuses `org.nd4j.evaluation.classification.Evaluation` and `RegressionEvaluation` |
| `ScoreIterationListener(100)` | `new ScoreListener(100)` or custom `BaseListener` | Built into `org.nd4j.autodiff.listeners.impl` |
| `ModelSerializer.writeModel(...)` / `restoreMultiLayerNetwork(...)` | `sd.save(file, saveUpdaterState)` / `SameDiff.load(file, loadUpdaterState)` | Portable `.sd` FlatBuffers (or `.sdx` standalone bundles for mobile/AOT) |
| `deeplearning4j-core` + `nd4j-native-platform` | **`nd4j-api` + one backend** (`nd4j-native-platform`, `nd4j-cuda-12.9-platform`, `nd4j-vulkan-platform`, etc.) | Smaller dependency footprint once classic layers are removed |

---

## 2. Path A: Automatic Weight-Preserving Conversion (`toSameDiff`)

If you already have trained `MultiLayerNetwork` or `ComputationGraph` checkpoints and want to move inference (or continued fine-tuning) onto SameDiff and DSP right away, use the built-in converters:

### Converting a `MultiLayerNetwork`

```java
import java.io.File;
import java.util.Map;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.multilayer.MultiLayerNetworkSameDiffConverter;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;

// 1. Load an initialized/trained MultiLayerNetwork
MultiLayerNetwork mln = ModelSerializer.restoreMultiLayerNetwork(new File("legacy-model.zip"));

// 2. Convert structure and trained weights into a SameDiff graph
SameDiff sd = MultiLayerNetworkSameDiffConverter.toSameDiff(mln);

// 3. Run inference in SameDiff (input placeholder is named "input")
String outputName = sd.outputs().get(0);
INDArray predictions = sd.outputSingle(Map.of("input", inputBatch), outputName);

// 4. Persist as a native SameDiff FlatBuffer (.sd) so future runs no longer need deeplearning4j-core
sd.save(new File("migrated-model.sd"), false);
```

### Converting a `ComputationGraph`

`ComputationGraph` provides both a direct instance method `graph.toSameDiff()` and `ComputationGraphSameDiffConverter.toSameDiff(graph)`:

```java
import java.io.File;
import java.util.Map;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.ndarray.INDArray;

ComputationGraph cg = ModelSerializer.restoreComputationGraph(new File("legacy-graph.zip"));

// Preserves original network input placeholder names and output variable names
SameDiff sd = cg.toSameDiff();

Map<String, INDArray> outputs = sd.output(
    Map.of("img_input", imageBatch, "meta_input", metaBatch),
    sd.outputs().toArray(new String[0])
);

sd.save(new File("migrated-graph.sd"), false);
```

### Supported Layers & Graph Vertices

Both converters support 24 classic DL4J layers plus `ComputationGraph` topology vertices:

| Category | Supported Classic DL4J Types |
|---|---|
| **Dense & Output** | `DenseLayer`, `OutputLayer`, `LossLayer`, `ActivationLayer`, `DropoutLayer` *(converted to inference identity)* |
| **Convolutional** | `ConvolutionLayer` (2D), `Convolution1DLayer`, `DepthwiseConvolution2D`, `SeparableConvolution2D`, `Deconvolution2D` |
| **Pooling & Spatial** | `SubsamplingLayer` (2D), `Subsampling1DLayer`, `GlobalPoolingLayer`, `ZeroPaddingLayer`, `ZeroPadding1DLayer`, `Cropping2D`, `Upsampling2D`, `RepeatVector` |
| **Normalization** | `BatchNormalization`, `LocalResponseNormalization` |
| **Embeddings & Recurrent** | `EmbeddingLayer`, `EmbeddingSequenceLayer`, `LSTM`, `SimpleRnn` |
| **Graph Vertices (`ComputationGraph`)** | `LayerVertex`, `MergeVertex` (`sd.concat(..., 1, ...)`), `ElementWiseVertex` (`Add`, `Subtract`, `Product`, `Average`, `Max`) |

### Important Conversion Caveats

1. **Call `init()` first:** Both converters require initialized parameters (`network.params() != null`).
2. **One-way conversion:** Conversion is supported in the **Classic DL4J → SameDiff** direction only (`fromSameDiff` is unsupported).
3. **Training after conversion:** The converters emit the **inference graph** (for example, `DropoutLayer` becomes `sd.identity(...)` and `OutputLayer` emits its post-activation output rather than attaching a training loss). To continue training a converted graph in SameDiff, add a label placeholder, compute a scalar loss `SDVariable` (such as `sd.loss.softmaxCrossEntropy("loss", labels, logits, null)`), attach a `TrainingConfig`, and call `sd.fit(...)`.
4. **Embedding input dtype:** When the first layer of a `MultiLayerNetwork` is `EmbeddingLayer` or `EmbeddingSequenceLayer`, the `"input"` placeholder is automatically created with `DataType.INT`.

---

## 3. Path B: Rewriting Models Natively in SameDiff

For new development — or once you are ready to remove `deeplearning4j-core` from your build — write the model directly in SameDiff. Below are side-by-side migrations for the four most common DL4J architectures.

### Example 1: Feedforward MLP Classifier

**Before (`MultiLayerNetwork`):**

```java
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.layers.DenseLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;

MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
    .seed(12345)
    .weightInit(WeightInit.XAVIER)
    .updater(new Adam(1e-3))
    .list()
    .layer(new DenseLayer.Builder().nIn(784).nOut(256).activation(Activation.RELU).build())
    .layer(new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
        .nIn(256).nOut(10).activation(Activation.SOFTMAX).build())
    .build();

MultiLayerNetwork model = new MultiLayerNetwork(conf);
model.init();
model.setListeners(new ScoreIterationListener(100));
model.fit(trainIter, 10);
Evaluation eval = model.evaluate(testIter);
```

**After (`SameDiff` — no `deeplearning4j-core` dependency required):**

```java
import java.io.File;
import java.util.Map;
import org.nd4j.autodiff.listeners.impl.ScoreListener;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.weightinit.impl.XavierInitScheme;
import org.nd4j.weightinit.impl.ZeroInitScheme;

SameDiff sd = SameDiff.create();

// 1. Placeholders (use -1 for dynamic batch size)
SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, 784);
SDVariable labels = sd.placeHolder("labels", DataType.FLOAT, -1, 10);

// 2. Layer 1: Linear + ReLU
SDVariable w1 = sd.var("w1", new XavierInitScheme('c', 784, 256), DataType.FLOAT, 784, 256);
SDVariable b1 = sd.var("b1", new ZeroInitScheme('c'), DataType.FLOAT, 256);
SDVariable h1 = sd.nn.relu("h1", sd.nn.linear(input, w1, b1), 0.0);

// 3. Output layer: logits + softmax probabilities + cross-entropy loss
SDVariable w2 = sd.var("w2", new XavierInitScheme('c', 256, 10), DataType.FLOAT, 256, 10);
SDVariable b2 = sd.var("b2", new ZeroInitScheme('c'), DataType.FLOAT, 10);
SDVariable logits = sd.nn.linear("logits", h1, w2, b2);
SDVariable probs = sd.nn.softmax("probs", logits);
SDVariable loss = sd.loss.softmaxCrossEntropy("loss", labels, logits, null);

// 4. Training configuration (reuses the same Adam updater and DataSetIterator!)
TrainingConfig config = TrainingConfig.builder()
    .updater(new Adam(1e-3))
    .dataSetFeatureMapping("input")
    .dataSetLabelMapping("labels")
    .lossVariables("loss")
    .addEvaluations(false, "probs", 0, new Evaluation())
    .build();

sd.setTrainingConfig(config);
sd.setListeners(new ScoreListener(100));
sd.fit(trainIter, 10);

// 5. Evaluate and run inference
Evaluation eval = new Evaluation();
sd.evaluate(testIter, "probs", eval);
INDArray batchProbs = sd.outputSingle(Map.of("input", sampleBatch), "probs");

// 6. Save (include updater state = true to resume training, false for deployment)
sd.save(new File("mlp.sd"), true);
```

---

### Example 2: Convolutional Network (2D CNN + Pooling + BatchNorm)

When migrating CNNs from classic DL4J to SameDiff, pay attention to **tensor layout (`NCHW` vs. `NHWC`)** and **kernel weight shape**:

- Classic `ConvolutionLayer` stores weights in `[outChannels, inChannels, kH, kW]` (NCHW) by default.
- SameDiff `sd.cnn.conv2d(...)` expects weights in **`[kH, kW, inChannels, outChannels]`** and takes a `Conv2DConfig` specifying `dataFormat("NCHW")` or `dataFormat("NHWC")`.

```java
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Conv2DConfig;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.PaddingMode;
import org.nd4j.linalg.api.ops.impl.layers.convolution.config.Pooling2DConfig;
import org.nd4j.weightinit.impl.ConstantInitScheme;
import org.nd4j.weightinit.impl.HeInitScheme;
import org.nd4j.weightinit.impl.ZeroInitScheme;

SameDiff sd = SameDiff.create();
// NCHW input: [batch, 3, 32, 32]
SDVariable x = sd.placeHolder("input", DataType.FLOAT, -1, 3, 32, 32);

// Conv2D: 3 -> 32 channels, 3x3 kernel, SAME padding
SDVariable convW = sd.var("conv1_w", new HeInitScheme('c', 3 * 3 * 3), DataType.FLOAT, 3, 3, 3, 32);
SDVariable convB = sd.var("conv1_b", new ZeroInitScheme('c'), DataType.FLOAT, 32);
Conv2DConfig convCfg = Conv2DConfig.builder()
    .kH(3).kW(3).sH(1).sW(1)
    .paddingMode(PaddingMode.SAME)
    .dataFormat("NCHW")
    .build();
SDVariable convOut = sd.cnn.conv2d("conv1", x, convW, convB, convCfg);

// BatchNorm over channel axis 1 (NCHW)
SDVariable mean = sd.var("bn_mean", new ZeroInitScheme('c'), DataType.FLOAT, 32);
SDVariable variance = sd.var("bn_var", new ConstantInitScheme('c', 1.0), DataType.FLOAT, 32);
SDVariable gamma = sd.var("bn_gamma", new ConstantInitScheme('c', 1.0), DataType.FLOAT, 32);
SDVariable beta = sd.var("bn_beta", new ZeroInitScheme('c'), DataType.FLOAT, 32);
SDVariable bnOut = sd.nn.batchNorm("bn1", convOut, mean, variance, gamma, beta, 1e-5, 1);

// ReLU + 2x2 MaxPool
SDVariable act = sd.nn.relu("relu1", bnOut, 0.0);
Pooling2DConfig poolCfg = Pooling2DConfig.builder()
    .kH(2).kW(2).sH(2).sW(2)
    .isNHWC(false)
    .build();
SDVariable pooled = sd.cnn.maxPooling2d("pool1", act, poolCfg);

// Flatten [batch, 32, 16, 16] -> [batch, 8192] using dynamic batch size (-1)
SDVariable flat = sd.reshape("flat", pooled, -1, 32 * 16 * 16);
```

---

### Example 3: Residual & Branching `ComputationGraph` → SameDiff DAG

In classic `ComputationGraph`, skip connections and multi-branch merges required naming string inputs and adding `ElementWiseVertex` or `MergeVertex`. In SameDiff, branches are ordinary Java variables:

```java
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.weightinit.impl.XavierInitScheme;
import org.nd4j.weightinit.impl.ZeroInitScheme;

SameDiff sd = SameDiff.create();
SDVariable x = sd.placeHolder("input", DataType.FLOAT, -1, 128);

// Residual block (replaces ElementWiseVertex(Add))
SDVariable wA = sd.var("wA", new XavierInitScheme('c', 128, 128), DataType.FLOAT, 128, 128);
SDVariable bA = sd.var("bA", new ZeroInitScheme('c'), DataType.FLOAT, 128);
SDVariable branchA = sd.nn.relu(sd.nn.linear(x, wA, bA), 0.0);
SDVariable residual = x.add("residual_add", branchA);

// Parallel projection + concatenation (replaces MergeVertex)
SDVariable wB = sd.var("wB", new XavierInitScheme('c', 128, 64), DataType.FLOAT, 128, 64);
SDVariable branchB = sd.nn.relu(sd.mmul(x, wB), 0.0);
SDVariable merged = sd.concat("merge", 1, residual, branchB); // [batch, 192]
```

---

### Example 4: Embeddings & Recurrent Layers (`EmbeddingLayer` + `LSTM`)

```java
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDataFormat;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMDirectionMode;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.config.LSTMLayerConfig;
import org.nd4j.linalg.api.ops.impl.layers.recurrent.weights.LSTMLayerWeights;
import org.nd4j.weightinit.impl.XavierInitScheme;
import org.nd4j.weightinit.impl.ZeroInitScheme;

SameDiff sd = SameDiff.create();
// Token IDs: [batch, seqLen]
SDVariable tokens = sd.placeHolder("tokens", DataType.INT32, -1, -1);

// Embedding lookup: [vocabSize=10000, embedDim=128] -> [batch, seqLen, 128]
SDVariable embedTable = sd.var("embed", new XavierInitScheme('c', 10000, 128), DataType.FLOAT, 10000, 128);
SDVariable embedded = sd.nn.embeddingLookup("embedded", embedTable, tokens);

// LSTM layer: input [batch, seqLen, 128] -> hidden [batch, seqLen, 256]
int inSize = 128;
int hiddenSize = 256;
LSTMLayerWeights weights = LSTMLayerWeights.builder()
    .weights(sd.var("lstm_Wx", new XavierInitScheme('c', inSize, 4 * hiddenSize), DataType.FLOAT, inSize, 4 * hiddenSize))
    .rWeights(sd.var("lstm_Wr", new XavierInitScheme('c', hiddenSize, 4 * hiddenSize), DataType.FLOAT, hiddenSize, 4 * hiddenSize))
    .bias(sd.var("lstm_b", new ZeroInitScheme('c'), DataType.FLOAT, 4 * hiddenSize))
    .build();

LSTMLayerConfig cfg = LSTMLayerConfig.builder()
    .lstmdataformat(LSTMDataFormat.NBS)
    .directionMode(LSTMDirectionMode.FWD)
    .retFullSequence(true)
    .build();

SDVariable[] lstmOut = sd.rnn.lstmLayer("lstm", embedded, weights, cfg);
SDVariable sequenceOutput = lstmOut[0];
```

---

## 4. Unlocking DSP Compiled Execution After Migration

Once your model is a `SameDiff` graph (via Path A or Path B), it automatically runs on the **DSP execution engine** (`DynamicShapePlan`). DSP observes your tensor shapes on warmup, runs the 26-pass graph optimizer, freezes shapes, and captures/replays native execution plans (CUDA Graphs on CUDA, simultaneous-use command buffers on Vulkan, MLX/Accelerate on macOS, oneDNN/OpenVINO/Triton on CPU, PJRT on TPU):

- Keep DSP enabled (`GraphExecutionMode.AUTO` is the default — do not force `SLOT_BY_SLOT` or clear plan caches between identical-shape steps).
- To add runtime JIT kernel fusion on top of hardware graph replay, pick the **`-compile`** classifier for your backend (see [Backend Classifiers & `-compile` Variants](../nd4j/backends/classifiers.md)).
- For mobile or GraalVM Native Image deployment without a JVM training runtime, package your migrated SameDiff graph into a standalone **`.sdx` bundle** (see [Mobile & Standalone SDX Runtime](../nd4j/samediff/sdx-mobile-aot.md)).

---

## 5. Checklist for Dropping `deeplearning4j-core`

Once every model in your project uses SameDiff:

1. **Remove `deeplearning4j-core` / `deeplearning4j-nn`** from `pom.xml` or `build.gradle`; keep only `org.eclipse.deeplearning4j:nd4j-api` plus your chosen backend (`nd4j-native-platform`, `nd4j-cuda-12.9-platform`, `nd4j-vulkan-platform`, etc.) and `datavec-api` if you use DataVec ETL.
2. **Replace legacy Keras `.h5` imports** with ONNX (`nd4j-onnxruntime` / SameDiff ONNX import), SafeTensors (`samediff-pipeline-safetensors`), TorchScript (`nd4j-torchscript`), or GGUF (`nd4j-ggml` / `samediff-pipeline-ggml`).
3. **Replace `ModelSerializer` `.zip` files** with `sd.save(file, saveUpdaterState)` / `SameDiff.load(file, loadUpdaterState)` `.sd` FlatBuffers (or `.sdx` bundles for inference deployment).
4. **Keep your existing data pipelines & metrics:** `DataSetIterator`, `MultiDataSetIterator`, `DataVec`, `Evaluation`, `RegressionEvaluation`, `IUpdater`, and `ISchedule` all work natively with SameDiff.

### Related Guides

- [Namespace Migration (`org.nd4j` / `org.datavec` → `org.eclipse.deeplearning4j`)](./namespace-migration.md)
- [SameDiff Overview](../nd4j/samediff/overview.md)
- [SameDiff Training](../nd4j/samediff/training.md)
- [DSP Framework Overview](../nd4j/samediff/dsp-framework.md)
- [Backend Classifiers & `-compile` Variants](../nd4j/backends/classifiers.md)
