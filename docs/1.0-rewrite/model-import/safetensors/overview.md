---
title: SafeTensors Model Import
description: Zero-copy SafeTensors weight loading, LLM/VLM architecture builders (Qwen3.5, Qwen4, Muse Glimmer, SmolVLM2, Qwen3-VL), and NVIDIA ModelOpt NVFP4 quantization.
---

# SafeTensors Model Import

The `samediff-pipeline-safetensors` module provides native JVM support for HuggingFace's SafeTensors (`.safetensors`) format: zero-copy header inspection, selective tensor reads, full-model `AutoModel` loading, built-in LLM/VLM architecture builders, and NVIDIA ModelOpt `W4A16_NVFP4` quantization/import.

## Maven Dependency

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>samediff-pipeline-safetensors</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

## Inspecting and Reading `.safetensors` Files

```java
import org.eclipse.deeplearning4j.safetensors.SafeTensorsHeader;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsPipelineLoader;
import org.eclipse.deeplearning4j.safetensors.SafeTensorsReader;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.File;
import java.util.Map;

// 1. Inspect header metadata without reading tensor payload bytes
SafeTensorsHeader header = SafeTensorsPipelineLoader.inspectFile(new File("model.safetensors"));
for (String name : header.getTensorNames()) {
    SafeTensorsHeader.TensorInfo info = header.getTensorInfo(name);
    System.out.println(name + " : " + info.getDtype() + " " + java.util.Arrays.toString(info.getShape()));
}

// 2. Selectively read a single tensor
try (SafeTensorsReader reader = SafeTensorsReader.open(new File("model.safetensors"))) {
    INDArray w = reader.readTensor("fc1.weight");
}

// 3. Bulk load all tensors
Map<String, INDArray> weights = SafeTensorsPipelineLoader.loadWeights(new File("model.safetensors"));
```

## Built-In LLM & VLM Architecture Builders (`SafeTensorsArchitectureRegistry`)

`SafeTensorsArchitectureRegistry` maps HuggingFace `config.json` `"architectures"` and `"model_type"` fields to native SameDiff graph builders:

| Builder | Target Model Families |
|---|---|
| `Qwen35SafeTensorsBuilder` | Qwen 3.5 |
| `Qwen4SafeTensorsBuilder` | Qwen 4 (dense, MoE, FP8, PLE/Engram, QSA, GDN, MTP) |
| `MuseGlimmerSafeTensorsBuilder` | Meta Muse Glimmer 1.0 / 1.5 (BF16 / NVFP4 / INT4) |
| `SmolVLM2SafeTensorsBuilder` | SmolVLM2 / Idefics3 vision-language models |
| `Qwen3VLSafeTensorsBuilder` | Qwen3-VL multimodal models |

```java
import org.eclipse.deeplearning4j.pipeline.AutoModel;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitecture;
import org.eclipse.deeplearning4j.safetensors.architecture.SafeTensorsArchitectureRegistry;
import org.nd4j.autodiff.samediff.SameDiff;

import java.io.File;

// Auto-detect from a HuggingFace model directory containing config.json + *.safetensors
SameDiff model = AutoModel.fromPretrained(new File("/models/qwen4-dir"));
```

## NVIDIA ModelOpt NVFP4 (`W4A16_NVFP4`)

`ModelOptQwenImporter` imports ModelOpt-quantized checkpoints, and `ModelOptNvfp4Quantizer` quantizes dense `[N, K]` (`K % 16 == 0`) weights using ModelOpt's exact FP32 recipe into packed E2M1 nibbles (`UBYTE [N, K/2]`), FP8 E4M3FN per-16-element block scales (`FLOAT8 [N, K/16]`), and an FP32 global scale:

```java
import org.eclipse.deeplearning4j.safetensors.ModelOptNvfp4Quantizer;
import org.nd4j.linalg.api.ndarray.INDArray;

ModelOptNvfp4Quantizer.Quantized q = ModelOptNvfp4Quantizer.quantize(denseWeight);
// q.packed (UBYTE), q.blockScales (FLOAT8), q.globalScale (FLOAT scalar)
```

See `SafeTensorsImportExample` in `deeplearning4j-examples/onnx-import-examples` for a self-contained runnable example.
