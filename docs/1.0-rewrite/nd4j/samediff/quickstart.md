---
title: "SameDiff Quickstart"
description: "Primary quickstart for Eclipse Deeplearning4j 1.0.0-rewrite — build, train, evaluate, save, and run DSP-compiled inference with SameDiff"
---

# SameDiff Quickstart

**SameDiff** is the primary modeling and execution API in Eclipse Deeplearning4j 1.0.0-rewrite. Every modern workflow in the ecosystem — custom neural networks, Dynamic Shape Plan (DSP) compiled inference, ONNX / TensorFlow / SafeTensors / TorchScript / GGUF model import, and the LLM / VLM / Audio / Diffusion stack — runs on SameDiff.

> **Coming from classic DL4J (`MultiLayerNetwork` / `ComputationGraph`)?** The classic layer-builder API is still supported as a familiar starting point for simple sequential networks. When you are ready for custom architectures, DSP compilation, or modern model import, you can write directly in SameDiff or convert an existing model with `MultiLayerNetworkSameDiffConverter.toSameDiff(net)` / `graph.toSameDiff()`. See [Migrating from Classic DL4J](#coming-from-classic-dl4j) below.

This guide takes you from a fresh Maven project to a trained, saved, and DSP-executed classifier in Java.

---

## Prerequisites

- **Java 11 or later (64-bit):** verify with `java -version`
- **Apache Maven 3.6+:** verify with `mvn --version`

---

## Step 1 — Create a Maven Project

SameDiff lives directly inside **`nd4j-api`**, so you only need `nd4j-api` plus **one hardware backend** (and optionally `deeplearning4j-datasets` if you want built-in dataset loaders like MNIST).

```xml
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0
             http://maven.apache.org/xsd/maven-4.0.0.xsd">
    <modelVersion>4.0.0</modelVersion>

    <groupId>com.example</groupId>
    <artifactId>samediff-quickstart</artifactId>
    <version>1.0-SNAPSHOT</version>

    <properties>
        <java.version>11</java.version>
        <maven.compiler.source>${java.version}</maven.compiler.source>
        <maven.compiler.target>${java.version}</maven.compiler.target>
        <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
        <!-- Swap backend here or via -Dnd4j.backend=...
             Options: nd4j-native-platform (CPU), nd4j-cuda-12.9-platform (NVIDIA),
             nd4j-vulkan-platform (AMD/Intel/NVIDIA/Broadcom V3D/Mobile/MoltenVK),
             nd4j-metal (Apple Silicon), nd4j-levelzero-platform (Intel),
             nd4j-zluda-12.9-platform (AMD ROCm) -->
        <nd4j.backend>nd4j-native-platform</nd4j.backend>
    </properties>

    <dependencies>
        <!-- Core ND4J + SameDiff API -->
        <dependency>
            <groupId>org.eclipse.deeplearning4j</groupId>
            <artifactId>nd4j-api</artifactId>
            <version>${dl4j.version}</version>
        </dependency>

        <!-- Hardware backend (CPU by default) -->
        <dependency>
            <groupId>org.eclipse.deeplearning4j</groupId>
            <artifactId>${nd4j.backend}</artifactId>
            <version>${dl4j.version}</version>
        </dependency>

        <!-- Optional: built-in MNIST dataset iterator -->
        <dependency>
            <groupId>org.eclipse.deeplearning4j</groupId>
            <artifactId>deeplearning4j-datasets</artifactId>
            <version>${dl4j.version}</version>
        </dependency>

        <!-- Logging -->
        <dependency>
            <groupId>ch.qos.logback</groupId>
            <artifactId>logback-classic</artifactId>
            <version>1.5.18</version>
        </dependency>
    </dependencies>
</project>
```

> **Snapshot builds:** `1.0.0-rewrite-alpha2` resolves directly from Maven Central. For optional nightly snapshots, set `<dl4j.version>1.0.0-SNAPSHOT</dl4j.version>` and add the Central Portal snapshots repository (`https://central.sonatype.com/repository/maven-snapshots/`). See [Maven Setup](../../config/maven.md).

---

## Step 2 — Define, Train, Save, and Run a SameDiff Model

Create `src/main/java/com/example/SameDiffQuickstart.java`:

```java
package com.example;

import org.deeplearning4j.datasets.iterator.impl.MnistDataSetIterator;
import org.nd4j.autodiff.samediff.SDVariable;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.weightinit.impl.XavierInitScheme;

import java.io.File;
import java.util.Collections;
import java.util.Map;

public class SameDiffQuickstart {

    public static void main(String[] args) throws Exception {
        int nIn = 28 * 28;
        int hiddenSize = 256;
        int nOut = 10;

        // 1. Define the computation graph
        SameDiff sd = SameDiff.create();
        SDVariable input = sd.placeHolder("input", DataType.FLOAT, -1, nIn);
        SDVariable label = sd.placeHolder("label", DataType.FLOAT, -1, nOut);

        SDVariable w1 = sd.var("w1", new XavierInitScheme('c', nIn, hiddenSize), DataType.FLOAT, nIn, hiddenSize);
        SDVariable b1 = sd.zero("b1", DataType.FLOAT, 1, hiddenSize);
        SDVariable h1 = sd.nn.relu("h1", input.mmul(w1).add(b1), 0.0);

        SDVariable w2 = sd.var("w2", new XavierInitScheme('c', hiddenSize, nOut), DataType.FLOAT, hiddenSize, nOut);
        SDVariable b2 = sd.zero("b2", DataType.FLOAT, 1, nOut);
        SDVariable logits = h1.mmul(w2).add("logits", b2);
        SDVariable probs = sd.nn.softmax("probs", logits);

        // Loss function (cross-entropy over logits)
        SDVariable loss = sd.loss.softmaxCrossEntropy("loss", label, logits, null);
        sd.setLossVariables(loss);

        // 2. Configure training
        TrainingConfig config = new TrainingConfig.Builder()
            .l2(1e-4)
            .updater(new Adam(1e-3))
            .dataSetFeatureMapping("input")
            .dataSetLabelMapping("label")
            .build();
        sd.setTrainingConfig(config);

        // 3. Train and evaluate
        DataSetIterator trainIter = new MnistDataSetIterator(64, true, 42);
        DataSetIterator testIter = new MnistDataSetIterator(64, false, 42);

        sd.fit(trainIter, 3);

        Evaluation eval = new Evaluation(nOut);
        sd.evaluate(testIter, "probs", eval);
        System.out.println(eval.stats());

        // 4. Save and reload (FlatBuffers .sdz / SameDiff archive)
        File modelFile = new File("mnist-samediff.sd");
        sd.save(modelFile, false);
        SameDiff loaded = SameDiff.load(modelFile, false);

        // 5. Run DSP-compiled inference (DSP is enabled automatically on sd.output)
        INDArray sample = new MnistDataSetIterator(1, false, 42).next().getFeatures();
        Map<String, INDArray> out = loaded.output(Collections.singletonMap("input", sample), "probs");
        INDArray predictedProbs = out.get("probs");
        System.out.println("Predicted digit: " + predictedProbs.argMax(1).getInt(0));
    }
}
```

### Run It

```bash
# Run on CPU (default)
mvn compile exec:java -Dexec.mainClass="com.example.SameDiffQuickstart"

# Run the exact same code on NVIDIA CUDA or cross-vendor Vulkan GPU
mvn compile exec:java -Dnd4j.backend=nd4j-cuda-12.9-platform -Dexec.mainClass="com.example.SameDiffQuickstart"
mvn compile exec:java -Dnd4j.backend=nd4j-vulkan-platform -Dexec.mainClass="com.example.SameDiffQuickstart"
```

---

## What Happens Under the Hood (DSP)

When you call `loaded.output(...)`, **Dynamic Shape Plan (DSP)** is active by default:

1. SameDiff compiles your graph into a flat, integer-indexed native plan (`DynamicShapePlan`).
2. Plans are cached by input-shape signature (in memory via `NativePlanCache` and on disk via `DspPlanDiskCache`).
3. Segments are lowered through `KernelSpec` to your active hardware backend (CUDA Graphs / Triton / NVRTC / PTX, cross-vendor Vulkan SPIR-V, Apple Metal/MLX, Intel Level Zero, CPU oneDNN / OpenVINO / ArmCompute / Triton CPU, TPU, or Hexagon) and replayed with minimal per-call overhead.

Read [DSP Framework Overview](./dsp-framework.md) for the complete architecture, and [Backend Classifiers & `-compile` Variants](../backends/classifiers.md) to pick the right backend and classifier (`base` vs. `-compile`) for your silicon.

---

## Coming from Classic DL4J?

If you already have a `MultiLayerNetwork` or `ComputationGraph` (or prefer starting with DL4J's high-level layer builders before moving to custom SameDiff graphs), you can convert an initialized DL4J model directly into SameDiff in one call:

```java
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.multilayer.MultiLayerNetworkSameDiffConverter;
import org.nd4j.autodiff.samediff.SameDiff;

// Convert a MultiLayerNetwork to SameDiff
SameDiff fromMln = MultiLayerNetworkSameDiffConverter.toSameDiff(multiLayerNetwork);

// Convert a ComputationGraph to SameDiff
SameDiff fromCg = computationGraph.toSameDiff();
```

Both converters preserve layer structure and trained parameters so you can immediately run DSP-compiled inference, inspect or extend the graph with custom SameDiff ops, or export it for standalone SDX deployment.

---

## Next Steps

- [SameDiff Overview](./overview.md) — variables, graph semantics, and choosing between SameDiff and the classic DL4J layer API
- [Variables](./variables.md) and [Operations](./operations.md) — building custom architectures (transformers, CNNs, GNNs, sparse ops)
- [Training](./training.md) and [Execution & Inference](./execution.md) — listeners, custom losses, `outputDirect()`, and freezing shapes
- [DSP Framework Overview](./dsp-framework.md) — compilation, caching, multi-backend lowering, and diagnostics
- [Model Import](../../model-import/overview.md) — load pretrained ONNX, TensorFlow, SafeTensors, TorchScript, and GGUF models directly into SameDiff
- [LLM, VLM, Audio & Diffusion](../../deeplearning4j/llm/overview.md) — production generative pipelines built on SameDiff + DSP
- [Classic DL4J Quickstart](../../deeplearning4j/quickstart.md) — if you prefer the legacy `MultiLayerNetwork` layer-builder API
