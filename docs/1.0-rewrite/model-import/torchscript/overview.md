---
title: TorchScript & PyTorch Model Import
description: Import PyTorch TorchScript (.pt) and PyTorch-layout SafeTensors models into SameDiff computation graphs and .sdz archives via nd4j-torchscript.
---

# TorchScript & PyTorch Model Import

The `nd4j-torchscript` module imports PyTorch TorchScript archives (`.pt`) and PyTorch-layout `.safetensors` models directly into SameDiff computation graphs and DL4J `.sdz` archives with no Python runtime required.

## Maven Dependency

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-torchscript</artifactId>
    <version>${dl4j.version}</version>
</dependency>
```

## Core Workflow (`TorchScriptModelImport`)

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.torchscript.TorchScriptModelImport;
import org.nd4j.torchscript.convert.ConversionOptions;
import org.nd4j.torchscript.format.TorchScriptFormat;
import org.nd4j.torchscript.format.TorchScriptMetadata;

import java.io.File;

File modelFile = new File("model.pt");

// 1. Validate and detect archive format
boolean supported = TorchScriptModelImport.isSupportedFile(modelFile);
TorchScriptFormat format = TorchScriptModelImport.detectFormat(modelFile);

// 2. Inspect tensor layout and detected architecture without loading full weights
TorchScriptMetadata metadata = TorchScriptModelImport.inspectModel(modelFile);

// 3. Import into a runnable SameDiff graph
ConversionOptions options = ConversionOptions.forInference();
SameDiff sd = TorchScriptModelImport.importModel(modelFile, options);

// 4. Convert directly to DL4J's native .sdz archive for fast reloads
TorchScriptModelImport.convertToSDZ(modelFile, new File("model.sdz"), options);
```

## Vision `ArchitectureRegistry` & ATen `OpMappingRegistry`

- **`org.nd4j.torchscript.architecture.ArchitectureRegistry`**: Auto-detects standard PyTorch vision architectures by priority (`resnet` — ResNet/ResNeXt/WideResNet, `vgg` — VGG11–19 with/without BN, `efficientnet` — B0–B7, and `generic_cnn` fallback).
- **`org.nd4j.torchscript.convert.OpMappingRegistry`**: Maps **159 PyTorch ATen/prim operators** to SameDiff operations matching PyTorch tensor conventions (NCHW activations, `OIYX` convolution weights, `[out, in]` linear weights), including convolutions (`aten::conv1d`/`conv2d`/`conv3d`/`_convolution`), pooling, normalization (`aten::layer_norm`, `aten::batch_norm`, `aten::rms_norm`), activations, spectral/complex ops, and transformer primitives (`aten::linear`, `aten::scaled_dot_product_attention`). Custom mappings can be registered at runtime via `OpMappingRegistry.register(...)`.

See `TorchScriptImportExample` in `deeplearning4j-examples/onnx-import-examples` for a self-contained runnable example.
