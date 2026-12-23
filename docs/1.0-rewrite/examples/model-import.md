---
title: "Model Import Walkthrough (GGUF, SafeTensors, TorchScript, ONNX)"
description: "Step-by-step walkthrough of runnable GGUF/GGML, SafeTensors, TorchScript/PyTorch, ONNX, and OmniHub import examples"
---

# Model Import Walkthrough (GGUF, SafeTensors, TorchScript, ONNX)

This walkthrough steps through the four primary model import formats in [`onnx-import-examples`](https://github.com/eclipse/deeplearning4j-examples/tree/1.0.0-rewrite/onnx-import-examples). Three of the examples run completely self-contained with zero downloads by default and also accept your own local model files via CLI arguments or system properties.

```bash
cd deeplearning4j-examples/onnx-import-examples
```

---

## 1. GGUF / GGML Import & Export (`GGMLModelImportExample`)

**Source:** [`onnx-import-examples/.../omnihub/GGMLModelImportExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/GGMLModelImportExample.java)

```bash
# Self-contained export -> detect -> inspect -> import demo
mvn exec:java -Dexec.mainClass="org.deeplearning4j.modelimportexamples.omnihub.GGMLModelImportExample"

# Inspect and import your own .gguf file
mvn exec:java -Dexec.mainClass="org.deeplearning4j.modelimportexamples.omnihub.GGMLModelImportExample" \
    -Dexample.gguf.path=/path/to/model.Q4_K_M.gguf
```

### Step-by-Step Breakdown

1. **Detect format and inspect metadata without allocating weights**:

```java
boolean isGGML = GGMLModelImport.isGGMLFile(ggufFile);
GGMLFormat format = GGMLModelImport.detectFormat(ggufFile);
GGMLMetadata metadata = GGMLModelImport.inspectModel(ggufFile);
```

2. **Choose precision/quantization mode via `ConversionOptions` and import into SameDiff**:

```java
// Options: forInference() (FP32), fp16() (FP16), or preserveQuantization() (keep quantized weights)
SameDiff sd = GGMLModelImport.importModel(ggufFile, ConversionOptions.forInference());
```

3. **Round-trip export a SameDiff model back to GGUF** via `GGMLModelExport.exportModel(demoModel, ggufFile, ExportOptions.f32())`.

> For high-level one-line HuggingFace GGUF loading with `AutoModel`, see [`HuggingFaceGGUFImport.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/HuggingFaceGGUFImport.java).

---

## 2. SafeTensors Inspection & Weight Loading (`SafeTensorsImportExample`)

**Source:** [`onnx-import-examples/.../omnihub/SafeTensorsImportExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/SafeTensorsImportExample.java)

```bash
# Self-contained round-trip demo
mvn exec:java -Dexec.mainClass="org.deeplearning4j.modelimportexamples.omnihub.SafeTensorsImportExample"

# Inspect/load an existing .safetensors file or HuggingFace directory
mvn exec:java -Dexec.mainClass="org.deeplearning4j.modelimportexamples.omnihub.SafeTensorsImportExample" \
    -Dexec.args="/path/to/model.safetensors-or-hf-dir"
```

### Step-by-Step Breakdown

1. **Zero-load header inspection** via `SafeTensorsPipelineLoader.inspectFile`:

```java
SafeTensorsHeader header = SafeTensorsPipelineLoader.inspectFile(file);
for (String name : header.getTensorNames()) {
    SafeTensorsHeader.TensorInfo info = header.getTensorInfo(name);
    System.out.printf("%s: dtype=%s shape=%s bytes=%d%n",
            name, info.getDtype(), Arrays.toString(info.getShape()), info.getDataLength());
}
```

2. **Selective single-tensor reads** via `SafeTensorsReader` (reads only the requested byte range):

```java
try (SafeTensorsReader reader = SafeTensorsReader.open(file)) {
    INDArray w = reader.readTensor("fc1.weight");
}
```

3. **Bulk weight loading into a SameDiff graph** via `SafeTensorsPipelineLoader.loadWeights(file)` (or full architecture reconstruction from a HuggingFace model directory with `config.json` + sharded `.safetensors` files via `SafeTensorsArchitectureRegistry`).

---

## 3. TorchScript & PyTorch Weight Import (`TorchScriptImportExample`)

**Source:** [`onnx-import-examples/.../omnihub/TorchScriptImportExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/omnihub/TorchScriptImportExample.java)

```bash
# Self-contained PyTorch-layout MLP demo
mvn exec:java -Dexec.mainClass="org.deeplearning4j.modelimportexamples.omnihub.TorchScriptImportExample"

# Import your own TorchScript .pt or PyTorch .safetensors file
mvn exec:java -Dexec.mainClass="org.deeplearning4j.modelimportexamples.omnihub.TorchScriptImportExample" \
    -Dexample.torchscript.path=/path/to/model.pt
```

### Step-by-Step Breakdown

```java
boolean supported = TorchScriptModelImport.isSupportedFile(modelFile);
TorchScriptFormat format = TorchScriptModelImport.detectFormat(modelFile);
TorchScriptMetadata metadata = TorchScriptModelImport.inspectModel(modelFile);

SameDiff sd = TorchScriptModelImport.importModel(modelFile, ConversionOptions.forInference());
INDArray output = sd.outputSingle(Collections.singletonMap(sd.inputs().get(0), sampleInput), sd.outputs().get(0));
```

The example also demonstrates converting the imported model directly to DL4J's native `.sdz` archive (`TorchScriptModelImport.convertToSDZ(...)`) so production deployments skip format parsing at startup.

---

## 4. ONNX Import, FlatBuffers Pre-Saving & ONNX Runtime (`OnnxImportSave` / `OnnxImportLoad` / `OnnxRuntimeRunnerExample`)

**Sources:**
- [`OnnxImportSave.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/onnx/OnnxImportSave.java)
- [`OnnxImportLoad.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/onnx/OnnxImportLoad.java)
- [`OnnxRuntimeRunnerExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/onnx-import-examples/src/main/java/org/deeplearning4j/modelimportexamples/onnx/OnnxRuntimeRunnerExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.deeplearning4j.modelimportexamples.onnx.OnnxImportSave"
mvn exec:java -Dexec.mainClass="org.deeplearning4j.modelimportexamples.onnx.OnnxImportLoad"
```

### Recommended Two-Step Production Pattern

1. **Import once offline and save as SameDiff FlatBuffers (`.fb` / `.sdz`)**:

```java
OnnxFrameworkImporter importer = new OnnxFrameworkImporter();
SameDiff sd = importer.runImport(onnxModelFile.getAbsolutePath(), Collections.emptyMap(), true, false);
sd.asFlatFile(new File("yolov4.fb"), true);
```

2. **Load the pre-converted `.fb` in production** (`SameDiff.load(new File("yolov4.fb"), false)`) so startup skips ONNX op-mapping and shape inference entirely.

> **Alternative:** Use `OnnxRuntimeRunnerExample` when a model contains custom ONNX ops not yet mapped in SameDiff and you want to run it directly through the bundled ONNX Runtime wrapper while keeping `INDArray` inputs and outputs.

---

## Related Import Examples

| Module / Class | Focus |
|----------------|-------|
| `onnx-import-examples/.../omnihub/OmniHubPretrainedModels` | Downloading pretrained models via `OmniHub` |
| `tensorflow-keras-import-examples/` | TensorFlow Frozen Graph / SavedModel, TensorFlow Lite, and Classic Keras H5 import |

## Next Walkthrough

- [Standalone SDX Runtime & GraalVM Native Image Walkthrough](sdx-mobile-and-native-image.md)
