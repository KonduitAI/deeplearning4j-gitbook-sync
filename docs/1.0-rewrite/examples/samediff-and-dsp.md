---
title: "SameDiff & DSP Execution Walkthrough"
description: "Step-by-step walkthrough of runnable SameDiff modeling, DSP execution modes, graph replay, and persistent plan caching examples"
---

# SameDiff & DSP Execution Walkthrough

This walkthrough steps through four runnable classes in [`samediff-examples`](https://github.com/eclipse/deeplearning4j-examples/tree/1.0.0-rewrite/samediff-examples) that take you from building and training a convolutional neural network in SameDiff to benchmarking Dynamic Shape Plan (DSP) compilation, graph replay, and persistent disk caching across hardware backends.

```bash
git clone -b 1.0.0-rewrite https://github.com/eclipse/deeplearning4j-examples.git
cd deeplearning4j-examples/samediff-examples
```

> **Switching hardware backends:** Every command below defaults to CPU (`nd4j-native`). Add `-Dnd4j.backend=nd4j-cuda-12.9-platform`, `-Dnd4j.backend=nd4j-vulkan-platform`, `-Dnd4j.backend=nd4j-metal`, `-Dnd4j.backend=nd4j-levelzero-platform`, or `-Dnd4j.backend=nd4j-zluda-12.9-platform` to run the exact same Java code on your GPU.

---

## 1. Build and Train a SameDiff CNN (`MNISTCNN`)

**Source:** [`samediff-examples/.../quickstart/modeling/MNISTCNN.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/MNISTCNN.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.MNISTCNN"
```

### Step-by-Step Breakdown

1. **Declare placeholders and reshape the flat MNIST batch** (`-1` marks the dynamic batch dimension):

```java
SameDiff sd = SameDiff.create();
SDVariable in = sd.placeHolder("input", DataType.FLOAT, -1, 28 * 28);
SDVariable label = sd.placeHolder("label", DataType.FLOAT, -1, 10);
SDVariable reshaped = in.reshape(-1, 1, 28, 28);
```

2. **Build two `Conv2D → MaxPool2D → ReLU` stages followed by a linear head and cross-entropy loss**:

```java
Conv2DConfig convConfig = Conv2DConfig.builder().kH(3).kW(3).build();
Pooling2DConfig poolConfig = Pooling2DConfig.builder().kH(2).kW(2).sH(2).sW(2).build();

SDVariable w0 = sd.var("w0", new XavierInitScheme('c', 28 * 28, 26 * 26 * 4), DataType.FLOAT, 3, 3, 1, 4);
SDVariable b0 = sd.zero("b0", 4);
SDVariable relu1 = sd.nn().relu(sd.cnn().maxPooling2d(sd.cnn().conv2d(reshaped, w0, b0, convConfig), poolConfig), 0);

SDVariable w1 = sd.var("w1", new XavierInitScheme('c', 13 * 13 * 4, 11 * 11 * 8), DataType.FLOAT, 3, 3, 4, 8);
SDVariable b1 = sd.zero("b1", 8);
SDVariable relu2 = sd.nn().relu(sd.cnn().maxPooling2d(sd.cnn().conv2d(relu1, w1, b1, convConfig), poolConfig), 0);

SDVariable flat = relu2.reshape(-1, 5 * 5 * 8);
SDVariable wOut = sd.var("wOut", new XavierInitScheme('c', 5 * 5 * 8, 10), DataType.FLOAT, 5 * 5 * 8, 10);
SDVariable bOut = sd.zero("bOut", 10);
SDVariable out = sd.nn().softmax("out", sd.nn().linear("z", flat, wOut, bOut), 1);
SDVariable loss = sd.loss().softmaxCrossEntropy("loss", label, out, null);
sd.setLossVariables(loss);
```

3. **Attach `TrainingConfig` and fit across epochs**:

```java
Evaluation evaluation = new Evaluation();
TrainingConfig config = new TrainingConfig.Builder()
        .l2(1e-4)
        .updater(new Adam(1e-3))
        .dataSetFeatureMapping("input")
        .dataSetLabelMapping("label")
        .trainEvaluation("out", 0, evaluation)
        .build();

sd.setTrainingConfig(config);
sd.addListeners(new ScoreListener(20));

DataSetIterator trainData = new MnistDataSetIterator(32, true, 12345);
History hist = sd.fit().train(trainData, 4).exec();
System.out.println("Accuracy: " + hist.trainingEval(Evaluation.Metric.ACCURACY));
```

**What to observe:** SameDiff automatically derives the backward pass from `loss`, updates only `VariableType.VARIABLE` parameters (`w0`, `b0`, `w1`, `b1`, `wOut`, `bOut`), and logs per-epoch accuracy from `History`.

---

## 2. Inspect Live DSP Segments & Backends (`DSPBackendsAndKernelSelectionExample`)

**Source:** [`samediff-examples/.../advanced/execution/DSPBackendsAndKernelSelectionExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPBackendsAndKernelSelectionExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.execution.DSPBackendsAndKernelSelectionExample"
```

### Step-by-Step Breakdown

1. **Leave `GraphExecutionMode.AUTO` enabled and run a few warmup iterations** so the Dynamic Shape Plan transitions from `SLOT_BY_SLOT` (`0`) → `SHAPES_FROZEN` (`1`) → `REPLAYING` (`2`):

```java
sd.setGraphExecutionMode(GraphExecutionMode.AUTO);
sd.setDspAutoCompileEnabled(true);
sd.setDspNativeAutoCompileEnabled(true);

Map<String, INDArray> ph = Collections.singletonMap("input", Nd4j.randn(8, 64));
for (int i = 0; i < 4; i++) {
    sd.outputSingle(ph, "output");
}
```

2. **Query `DspHandle` (`sd.dsp()`) to see exactly which backend owns each fused segment**:

```java
DspHandle dspLive = sd.dsp();
if (dspLive.isCompiled()) {
    for (int s = 0; s < dspLive.numSegments(); s++) {
        System.out.printf("Segment %d: backend='%s', phase=%d, replays=%d, capturable=%s%n",
                s,
                dspLive.segmentBackendName(s),
                dspLive.segmentExecutionPhase(s),
                dspLive.segmentReplayCount(s),
                dspLive.isSegmentCapturable(s));
    }
    System.out.println("planPhase=" + dspLive.planPhase());
}
```

3. **Compile explicitly with a compilation profile (`REDUCE_OVERHEAD`, `SPLIT_STITCH`, `MAX_AUTOTUNE`)**:

```java
GraphExecutionMode compiledMode = sd2.compileNativeDynamicShapePlan(
        DspCompilationMode.REDUCE_OVERHEAD, "out");

// Or target a specific execution mode with automatic fallback to AUTO
compiledMode = sd2.compileNativeDynamicShapePlan(
        Collections.singleton("out"),
        GraphExecutionMode.TRITON,
        true);
```

---

## 3. Compare DSP Modes, Accuracy & Caching (`DSPModesAndCachingExample`)

**Source:** [`samediff-examples/.../advanced/execution/DSPModesAndCachingExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPModesAndCachingExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.execution.DSPModesAndCachingExample"
```

### What This Example Walks Through

1. **Side-by-side mode comparison matrix:** Uses `BenchmarkConfigApplier` to establish a `SLOT_BY_SLOT` correctness baseline (always resetting to `GraphExecutionMode.AUTO` in a `finally` block), then benchmarks every mode applicable to the active backend (`AUTO`, `PORTABLE_REPLAY`, `EMULATED_REPLAY`, plus `CUDA_GRAPHS` / `PTX_JIT` / `NVRTC_JIT` / `TRITON` on CUDA, `ONEDNN` / `OPENVINO` on CPU, `VULKAN` on Vulkan, `METAL` on macOS, `LEVEL_ZERO` on Intel) and checks `maxAbsDiff` against the baseline.
2. **On-disk DSP Plan Cache (`DspPlanDiskCache`):** Demonstrates cold-compile → disk-store → warm-load cache hit in an isolated temporary directory, `forceRecompile` bypass, explicit `invalidate(hash)`, and pre-compiled artifact policies (`DspHandle#setArtifactPolicy`).
3. **In-memory shape-keyed plan cache:** Alternates multiple batch sizes on a **single** `SameDiff` instance without calling `clearDynamicShapePlanCache()`, showing how shape-keyed caching retains compiled plans for each batch shape and reporting `dsp.replayCacheHits()`, `dsp.replayCacheMisses()`, and `dsp.backendCacheStats()`.
4. **Unified persistent cache report (`DiskCaches`):** Prints every active Java and native disk cache tier and demonstrates safe stale-entry cleanup.

---

## 4. Hardware Replay vs. Emulated Replay & Diagnostics (`DSPReplayModesExample`)

**Source:** [`samediff-examples/.../advanced/execution/DSPReplayModesExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/execution/DSPReplayModesExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.execution.DSPReplayModesExample"
```

Enable structured DSP diagnostics (`DspDiagnostics`) to inspect segment formation, backend choice, and graph capture/replay events without ad-hoc logging:

```java
DspDiagnostics.initialize();
DspDiagnostics.setCategories(
        DspDiagnostics.SEGMENT | DspDiagnostics.GRAPH_REPLAY
        | DspDiagnostics.BACKEND | DspDiagnostics.EMULATED_REPLAY);
DspDiagnostics.setLevel(DspDiagnostics.LEVEL_SUMMARY);
```

- **Hardware graph replay** (`CUDA_GRAPHS`, `VULKAN`, `METAL`, `LEVEL_ZERO`, `PORTABLE_REPLAY`): captures a sequence of GPU kernel launches once and replays them in a single driver submission (~20 µs launch overhead regardless of op count).
- **Emulated replay** (`EMULATED_REPLAY`): executes the exact same compiled segment schedule slot-by-slot with full lifecycle instrumentation — ideal for isolating numerical divergence or non-capturable ops.

---

## 5. Runtime KernelSpec Side-Loading, Tuning Packs, Auto-Tuning & Subgraph Rewrites

Three focused examples demonstrate extending and optimizing DL4J at runtime with JSON v2 bundles (no C++ recompilation required):

- **Custom Kernels & Transactional Verification (`KernelSpecSideLoaderExample`):**
  ```bash
  mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.execution.KernelSpecSideLoaderExample"
  ```
  Loads a custom parametric activation (`example_scaled_swish`), verifies eager + SameDiff DSP + F-order + strided-view parity via `KernelSpecSideLoader.loadVerified(...)`, demonstrates SHA-256 integrity pinning (`loadFromJsonWithSha256`), and unloads cleanly.

- **Per-Backend Tuning Packs & Verify-First Auto-Tuning (`KernelSpecTuningAndAutoTunerExample`):**
  ```bash
  mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.execution.KernelSpecTuningAndAutoTunerExample"
  ```
  Exports a golden starter pack (`KernelSpecAutoTuner.exportStarterPack`), sweeps backend-specific schedule candidates (`autoTune`), emits the winning JSON v2 pack with its SHA-256 digest, and runs `KernelSpecTester.benchmarkAndVerify`.

- **Declarative Subgraph Fusion & Runtime Policies (`KernelSpecRewritesAndPoliciesExample`):**
  ```bash
  mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.execution.KernelSpecRewritesAndPoliciesExample"
  ```
  Loads a `rewrites[]` fusion pack that automatically fuses `x * sigmoid(x)` into a single fused op during `SameDiff.output(...)`, demonstrates external fan-out and protected-output safety via `KernelSpecGraphRewriter.apply(...)`, and applies a `policies[]` pack (`allowGraphCapture`, `forceComputePrecision`, `workspaceBudgetMB`).

> **Full Reference:** See **[KernelSpec Side-Loader, Tuning Packs, Subgraph Rewrites & Auto-Tuning](../nd4j/samediff/kernelspec-sideloader-and-tuning-packs.md)** for the complete JSON v2 schema, Python/TypeScript DSLs, and zero-code `KernelSpecPackProvider` SPI packaging guide.

---

## Related Examples in `samediff-examples`

| Class | Focus |
|---|---|
| `quickstart.basics.Ex1_SameDiff_Basics` / `Ex2_LinearRegression` / `Ex3_Variables` | First steps with `SDVariable`, autograd, and variable types |
| `advanced.execution.DSPExecutionExample` | Core DSP lifecycle and execution walkthrough |
| `advanced.execution.DSPDiskCacheAndTritonExample` | Triton kernel compilation and persistent disk caching |
| `advanced.execution.DSPPlanReuseAndBatchPlanningExample` | Multi-shape plan reuse across dynamic batch sizes |
| `advanced.execution.DSPTrainingSteadyStateExample` | Steady-state DSP replay during training loops |
| `advanced.execution.DSPDiagnosticsAndDebuggingExample` | Full `DspDiagnostics` categories, trace scopes, and debugging |
| `advanced.execution.KernelSpecSideLoaderExample` | Runtime JSON v2 custom kernel side-loading, verification, and SHA-256 pinning |
| `advanced.execution.KernelSpecTuningAndAutoTunerExample` | Per-backend hardware tuning packs, `KernelSpecAutoTuner`, and `benchmarkAndVerify` |
| `advanced.execution.KernelSpecRewritesAndPoliciesExample` | Declarative SameDiff subgraph fusion (`rewrites[]`) and runtime policies (`policies[]`) |

## Next Walkthroughs

- [LLM, VLM, Tool Calling & Multi-LoRA Serving Walkthrough](llm-inference-and-serving.md)
- [LLM Fine-Tuning, PEFT & RL Alignment Walkthrough](llm-finetuning-and-peft.md)
- [Model Import Walkthrough (GGUF, SafeTensors, TorchScript, ONNX)](model-import.md)
