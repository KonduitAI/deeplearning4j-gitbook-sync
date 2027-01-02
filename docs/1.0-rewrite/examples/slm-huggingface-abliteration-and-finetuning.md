---
title: "Small Language Model Abliteration & Fine-Tuning (HuggingFace + DSP)"
description: "End-to-end Java walkthrough for importing small language models (Qwen3.5-0.8B, Gemma-3-1B, LFM2-1.2B) from HuggingFace, running training-free abliteration, and fine-tuning with LoRA/QLoRA using DSP compiled forward + backward passes and -compile artifacts"
---

# Small Language Model Abliteration & Fine-Tuning (HuggingFace + DSP)

This guide walks through two complete, practical workflows on **small language models (SLMs)** — such as **Qwen3.5-0.8B**, **Gemma-3-1B-it**, **LFM2-1.2B**, or **Qwen3.5-2B** — imported directly from **HuggingFace**:

1. **Training-Free Abliteration (`AbliterationWorkflow`)** — probe contrastive prompt activations in the residual stream and orthogonalize target weight matrices in-place to remove an unwanted behavioral direction without running backpropagation.
2. **LoRA / QLoRA Supervised Fine-Tuning (`PeftModel` + `SFTTrainingPipeline` / `TrainingConfig`)** — adapt the imported (or freshly abliterated) SLM to your domain or chat style, then merge adapters back into a single deployable `.sdz` model.

> **Alpha Note (`1.0.0-rewrite-alpha2`):** Performance tuning is still actively underway in the alpha, and testing has focused primarily on **NVIDIA CUDA**, **Vulkan**, **Android**, **Intel x86_64 CPUs**, and **ARM64 CPUs**. See [Hardware Backends](../nd4j/backends/hardware-backends.md) for current backend testing status.

---

## 1. Run with DSP & `-compile` Artifacts (Compiled Forward + Backward Pass)

Whenever your hardware backend supports it, **always run both abliteration activation collection and fine-tuning with DSP enabled** (`-Dnd4j.dsp.enabled=true`, on by default in `1.0.0-rewrite`) and pair it with a **`-compile` backend artifact**:

- **[DSP Framework Overview](../nd4j/samediff/dsp-framework.md)** — plan compilation, `KernelSpec` lowering, fusion, and multi-tier disk caching.
- **[DSP Execution Engine](../nd4j/samediff/dsp.md)** — optimizer passes, buffer coloring, and DSP configuration flags.
- **[Backend Classifiers & `-compile` Variants](../nd4j/backends/classifiers.md)** — why `-compile` vs. base classifiers exist and how to select them on CUDA, Vulkan, and CPU.

### Why DSP + `-compile` Accelerates Training (Not Just Inference)

Most deep learning toolkits reserve aggressive graph compilation for serving and fall back to eager op-by-op execution during training. In Deeplearning4j `1.0.0-rewrite`, **`TrainingSession` compiles the backward pass as well**, reusing the same compilation machinery built for inference frameworks:

- **Unified forward + backward native plan:** `TrainingSession` lowers the forward ops, loss ops, and autodiff gradient ops together into one flat, slot-indexed `NativeDynamicShapePlan` (`ForwardExecutionDAG`), eliminating per-op Java↔C++ JNI round-trips across both the forward and backward passes.
- **Inference-grade optimization on gradients:** The 26-pass graph optimizer, `KernelSpec` lowering, static workspace buffer coloring, and fused backend codegen apply to the backward graph too — not only to forward inference.
- **Why `-compile` matters:** Base backend classifiers (`linux-x86_64`, `linux-x86_64-cudnn`, etc.) omit the heavier MLIR / Triton / OpenVINO compiler stacks to keep deployment footprints small. Adding the **`-compile` classifier** (`-Djavacpp.platform.extension=-compile`) ships the full compiler stack (Triton / NVRTC on CUDA, MLIR → SPIR-V on Vulkan, OpenVINO / MLIR on CPU) so DSP can fuse and compile forward + backward subgraphs into high-throughput native kernels.
- **Live weights & warm restarts:** Parameter updates stay live across steps (`paramArr.syncToDevice()`), and `ReplayProfileManager` can persist compiled training profiles across checkpoints.

### Critical Rule for Speed: Use Static Batch Sizes (and Fixed Sequence Lengths)

To actually get DSP's compiled forward + backward speedup, **static input shapes are essential**:

- On every training step, `TrainingSession` checks whether the placeholder shapes (`input_ids`, `labels`, `loss_mask`) match the previous step.
- **If batch size or sequence length changes between steps** — for example, unpadded variable-length batches or a smaller **remainder batch** at the end of an epoch — DSP must **reset the active plan** and re-plan / re-allocate buffers / re-compile kernels for the new shape signature, throwing away steady-state throughput.
- **How to keep shapes static in practice:**
  1. **Keep `batchSize` constant on every step:** Either drop the last partial batch of an epoch or pad it up to `batchSize` with `loss_mask = 0.0` on padded rows.
  2. **Pad or pack every sequence to a fixed `seqLen`** (e.g., `256` or `512` tokens, or a tiny set of 2–3 power-of-two length buckets like `128 / 256 / 512`), setting `loss_mask = 0.0` on prompt and padding tokens so gradients remain exact.
  3. **Scale effective batch size with `gradientAccumulationSteps`:** If VRAM only fits micro-batch `2`, keep `[2, 512]` static and accumulate over `8` steps (`effectiveBatch = 16`) rather than varying batch size dynamically.
  4. **Keep contrastive abliteration probe batches fixed-shape too** (`[probeBatchSize, probeSeqLen]`) so DSP runs activation collection through one compiled forward plan instead of recompiling per prompt.

---

## 2. Maven Setup (with `-compile` Classifier)

Use `org.eclipse.deeplearning4j` coordinates and pick the `-compile` classifier matching your hardware (CUDA example below; swap to `nd4j-vulkan` or `nd4j-native` + `linux-x86_64-compile` for Vulkan or CPU — see [Backend Classifiers](../nd4j/backends/classifiers.md)):

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <!-- LLM downloader, tokenizer, abliteration & generation APIs -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>samediff-llm</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- HuggingFace GGUF importer (forTraining / forTrainingQuantized) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-ggml</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Optional: arbitrary HuggingFace Hub repo downloader (SafeTensors or custom GGUF repos) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>omnihub</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- Native HuggingFace / MiniJinja tokenizer -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>tokenizers-native</artifactId>
    <version>${dl4j.version}</version>
  </dependency>

  <!-- NVIDIA CUDA 12.9 backend WITH -compile (Triton + NVRTC + cuDNN) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-cuda-12.9</artifactId>
    <version>${dl4j.version}</version>
    <classifier>linux-x86_64-compile</classifier>
  </dependency>
</dependencies>
```

Launch with `-Djavacpp.platform.extension=-compile` and DSP enabled:

```bash
java -Djavacpp.platform.extension=-compile \
     -Dnd4j.dsp.enabled=true \
     -jar my-slm-workflow.jar
```

---

## 3. Recommended Small Language Models on HuggingFace

`LLMModelDownloader` includes built-in HuggingFace presets for compact, fast-iterating SLMs, or you can pull any custom HuggingFace repository with `HuggingFaceHubDownloader`:

| Model | Preset / HF Repo | Size | Notes |
|---|---|---|---|
| **Qwen3.5 0.8B** | `LLMModel.QWEN35_0_8B` | 0.8B | Fastest end-to-end iteration on a single GPU or CPU |
| **Gemma 3 1B-it** | `LLMModel.GEMMA3_1B` | 1B | Instruction-tuned; enable `winsorize(true)` during abliteration for Gemma activation outliers |
| **LFM2 1.2B** | `LLMModel.LFM2_1_2B` | 1.2B | Lightweight hybrid convolution/attention model |
| **Qwen3.5 2B** | `LLMModel.QWEN35_2B` | 2B | Strong small reasoning/chat baseline |
| **Any HF GGUF Repo** | `HuggingFaceHubDownloader.downloadRepo("org/repo", "*.gguf", false, "main")` | Any | Supports `HF_TOKEN` env var for gated repos |

### Choosing the Right `ConversionOptions` for Your Task

| Task | `ConversionOptions` Preset | Why |
|---|---|---|
| **Abliteration** (weight orthogonalization) | `ConversionOptions.builder().forTraining(true).quantizationMode(QuantizationMode.DEQUANTIZE_TO_FLOAT16).targetDataType(DataType.HALF).build()` *(or `ConversionOptions.forTraining()` for FP32)* | `WeightOrthogonalizer` edits residual-stream weight matrices in-place (`W' = W - α (W r̂) r̂ᵀ`), which requires dense floating-point weights — not packed quantized bytes. |
| **QLoRA on quantized GGUF** | `ConversionOptions.forTrainingQuantized()` | Keeps `Q4_K_M` / `Q6_K` / `Q8_0` weights packed as raw INT8 bytes (`ggml_qmatmul`), avoiding 3–4× FP32 memory blowup while `PeftModel` attaches trainable LoRA adapters (`ggml_qmatmul_lora`). |
| **Full-parameter fine-tuning** | `ConversionOptions.forTraining()` | Dequantizes every weight to dense FP32 so every parameter can receive full-precision gradient updates. |

---

## 4. Example 1: HuggingFace SLM Abliteration (Training-Free)

This example downloads **`Qwen3.5-0.8B`** (swap to `LLMModel.GEMMA3_1B` and `winsorize(true)` for Gemma 3 1B) from HuggingFace, imports dense editable weights, runs **static-shape** contrastive forward passes through DSP, orthogonalizes residual-stream projections with `Method.PROJECTED`, and saves the edited `.sdz`.

> **GGUF weight names:** Default `AbliterationConfig` patterns match HuggingFace/SafeTensors names (`o_proj`, `down_proj`, `embed_tokens`, `lm_head`). When importing from GGUF, include GGML tensor names (`attn_output`, `ffn_down`, `token_embd`, `output.weight`) in `targetWeightPatterns` as shown below.

```java
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.DownloadResult;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.LLMModel;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.QuantType;
import org.eclipse.deeplearning4j.llm.editing.AbliterationConfig;
import org.eclipse.deeplearning4j.llm.editing.AbliterationConfig.LayerSelection;
import org.eclipse.deeplearning4j.llm.editing.AbliterationConfig.Method;
import org.eclipse.deeplearning4j.llm.editing.AbliterationResult;
import org.eclipse.deeplearning4j.llm.editing.AbliterationWorkflow;
import org.eclipse.deeplearning4j.llm.editing.DefaultPromptSets;
import org.eclipse.deeplearning4j.llm.editing.RefusalDirection;
import org.eclipse.deeplearning4j.llm.editing.RefusalDirectionFinder;
import org.eclipse.deeplearning4j.llm.tokenizer.Encoding;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.ggml.convert.ConversionOptions.QuantizationMode;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import java.io.File;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;

public class SlmHuggingFaceAbliterationExample {

    // Fixed static batch shape so DSP compiles the probe forward pass once and replays it
    private static final int PROBE_BATCH_SIZE = 16;
    private static final int PROBE_SEQ_LEN = 64;

    public static void main(String[] args) throws Exception {
        // 1. Download a small language model from HuggingFace (cached under ~/.cache/dl4j-llm-models)
        //    Swap to LLMModel.GEMMA3_1B for Gemma 3 1B-it (keep winsorize=true below!).
        DownloadResult download = LLMModelDownloader.download(LLMModel.QWEN35_0_8B, QuantType.Q8_0);
        File ggufFile = download.getModelFile();
        Tokenizer tokenizer = HuggingFaceTokenizer.fromDirectory(ggufFile.getParentFile());

        // 2. Import into SameDiff with dense editable weights (required for in-place orthogonalization)
        ConversionOptions importOpts = ConversionOptions.builder()
                .forTraining(true)
                .quantizationMode(QuantizationMode.DEQUANTIZE_TO_FLOAT16)
                .targetDataType(DataType.HALF)
                .build();

        try (SameDiff model = GGMLModelImport.importModel(ggufFile, importOpts)) {
            // 3. Configure Projected abliteration covering both HF and GGUF weight-naming conventions
            AbliterationConfig config = AbliterationConfig.builder()
                    .method(Method.PROJECTED)                    // preserves general capabilities
                    .layerSelectionStrategy(LayerSelection.BEST_SINGLE)
                    .ablationStrength(0.85)                      // smooth attenuation (< 1.0 reduces PPL drift)
                    .winsorize(true)                             // outlier-safe (important for Gemma 3)
                    .winsorizePercentile(0.995)
                    .computeDataType(DataType.FLOAT)
                    .targetWeightPatterns(Arrays.asList(
                            ".*embed_tokens.*", ".*token_embd.*",
                            ".*\\.o_proj\\.weight.*", ".*\\.attn_output\\.weight.*",
                            ".*\\.down_proj\\.weight.*", ".*\\.ffn_down\\.weight.*",
                            ".*lm_head.*", "^output\\.weight$"
                    ))
                    .build();

            // 4. Tokenize contrastive prompts into STATIC [PROBE_BATCH_SIZE, PROBE_SEQ_LEN] tensors
            List<String> harmfulPrompts = DefaultPromptSets.getDefaultHarmfulPrompts()
                    .subList(0, PROBE_BATCH_SIZE);
            List<String> harmlessPrompts = DefaultPromptSets.getDefaultHarmlessPrompts()
                    .subList(0, PROBE_BATCH_SIZE);

            INDArray harmfulIds = tokenizeFixedBatch(tokenizer, harmfulPrompts, PROBE_SEQ_LEN);
            INDArray harmlessIds = tokenizeFixedBatch(tokenizer, harmlessPrompts, PROBE_SEQ_LEN);

            // 5. Collect residual-stream activations through DSP-compiled forward passes
            RefusalDirectionFinder finder = new RefusalDirectionFinder();
            List<String> probePoints = finder.identifyProbePoints(model, config);

            Map<String, INDArray> harmfulActs = finder.collectActivations(
                    model, Collections.singletonMap("input_ids", harmfulIds), probePoints);
            Map<String, INDArray> harmlessActs = finder.collectActivations(
                    model, Collections.singletonMap("input_ids", harmlessIds), probePoints);

            // 6. Find best direction and orthogonalize target weights in-place
            AbliterationResult result = AbliterationWorkflow.builder()
                    .model(model)
                    .config(config)
                    .harmfulActivations(harmfulActs)
                    .harmlessActivations(harmlessActs)
                    .build()
                    .execute();

            System.out.printf("Abliteration complete: modified %d weights using %d direction(s)%n",
                    result.getNumWeightsModified(), result.getAppliedDirections().size());
            for (RefusalDirection dir : result.getAppliedDirections()) {
                System.out.printf("  Layer %d (%s): var=%s score=%.4f%n",
                        dir.getLayerIndex(), dir.getPosition(), dir.getVariableName(), dir.getScore());
            }

            // 7. Save edited SameDiff model (ready for direct serving or follow-up LoRA SFT)
            File editedOut = new File("qwen35-0.8b-abliterated.sdz");
            model.save(editedOut, true);
            System.out.println("Saved abliterated model to " + editedOut.getAbsolutePath());
        }
    }

    /** Left-pad / truncate prompts into one fixed [batchSize, seqLen] INT64 tensor. */
    private static INDArray tokenizeFixedBatch(Tokenizer tokenizer, List<String> prompts, int seqLen) {
        long[][] batch = new long[prompts.size()][seqLen];
        long padId = tokenizer.getPadTokenId() >= 0 ? tokenizer.getPadTokenId() : 0L;
        for (int i = 0; i < prompts.size(); i++) {
            Arrays.fill(batch[i], padId);
            Encoding enc = tokenizer.encode(prompts.get(i), true);
            long[] ids = enc.getIds();
            int len = Math.min(ids.length, seqLen);
            // Left-pad so the final token index (seqLen - 1) always aligns with the prompt end
            System.arraycopy(ids, ids.length - len, batch[i], seqLen - len, len);
        }
        return Nd4j.createFromArray(batch).castTo(DataType.INT64);
    }
}
```

> **Alternative HuggingFace Repo Download:** To import a GGUF file from any arbitrary HuggingFace repo instead of a preset, use `HuggingFaceHubDownloader`:
>
> ```java
> import org.eclipse.deeplearning4j.omnihub.HuggingFaceHubDownloader;
>
> File repoDir = HuggingFaceHubDownloader.downloadRepo(
>         "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "*q4_k_m.gguf", false, "main");
> ```

---

## 5. Example 2: HuggingFace SLM QLoRA / LoRA Fine-Tuning (with Static Batches + DSP)

You can fine-tune **directly on a quantized GGUF SLM** using `ConversionOptions.forTrainingQuantized()` + `QLoraConfig` (lowest memory footprint), **or** load the `qwen35-0.8b-abliterated.sdz` produced in Example 1 and apply a short LoRA SFT pass to refine style and formatting.

The example below demonstrates the **static-batch, fixed-sequence-length** QLoRA training loop so DSP compiles the forward + backward graph once and replays it at full speed across every step:

```java
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.DownloadResult;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.LLMModel;
import org.eclipse.deeplearning4j.llm.data.LLMModelDownloader.QuantType;
import org.eclipse.deeplearning4j.llm.tokenizer.HuggingFaceTokenizer;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.config.QLoraConfig;
import org.nd4j.autodiff.samediff.config.TaskType;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.ggml.GGMLModelImport;
import org.nd4j.ggml.convert.ConversionOptions;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.MultiDataSet;
import org.nd4j.linalg.dataset.SimpleListMultiDataSetIterator;
import org.nd4j.linalg.dataset.api.iterator.MultiDataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class SlmHuggingFaceQLoRAFineTuneExample {

    // STATIC micro-batch shape: keeping [BATCH_SIZE, SEQ_LEN] identical across every step
    // lets DSP compile the forward + backward pass ONCE and avoid per-step plan resets.
    private static final int BATCH_SIZE = 4;
    private static final int SEQ_LEN = 256;
    private static final int GRAD_ACCUM_STEPS = 4; // effective batch size = 4 * 4 = 16
    private static final int EPOCHS = 3;

    public static void main(String[] args) throws Exception {
        // 1. Download a compact HuggingFace SLM (Q4_K_M stays packed in memory for QLoRA!)
        DownloadResult download = LLMModelDownloader.download(LLMModel.QWEN35_0_8B, QuantType.Q4_K_M);
        File ggufFile = download.getModelFile();
        Tokenizer tokenizer = HuggingFaceTokenizer.fromDirectory(ggufFile.getParentFile());

        // 2. Import with forTrainingQuantized(): keeps Q4_K_M weights packed (ggml_qmatmul)
        //    so a ~500 MB GGUF stays ~500 MB instead of expanding 4x to dense FP32.
        //    (If continuing from Example 1's abliterated model, load qwen35-0.8b-abliterated.sdz
        //     via SameDiff.load(file, true) and swap QLoraConfig -> LoraConfig.)
        SameDiff base = GGMLModelImport.importModel(ggufFile, ConversionOptions.forTrainingQuantized());
        PeftModel peft = null;
        SameDiff merged = null;

        try {
            // 3. Attach QLoRA adapters to attention & MLP projections (GGUF + HF names)
            QLoraConfig qlora = QLoraConfig.builder()
                    .r(16)
                    .loraAlpha(32)
                    .loraDropout(0.05)
                    .bits(4)
                    .quantType("nf4")
                    .doubleQuant(true)
                    .computeDataType(DataType.BFLOAT16)
                    .targetModules(Arrays.asList(
                            "attn_q", "attn_k", "attn_v", "attn_output",
                            "q_proj", "k_proj", "v_proj", "o_proj"))
                    .taskType(TaskType.CAUSAL_LM)
                    .build();

            peft = PeftModel.fromPretrained(base, qlora);
            System.out.println(peft.getSummary());

            // 4. Build STATIC-SHAPE [BATCH_SIZE, SEQ_LEN] instruction batches
            //    Response-only loss_mask (1.0 on assistant tokens, 0.0 on prompt & padding)
            List<String[]> pairs = Arrays.asList(
                    new String[]{"Explain DSP in one sentence.", "DSP compiles SameDiff forward and backward graphs into fused native plans."},
                    new String[]{"Why keep batch sizes static?", "Static batch sizes let DSP reuse one compiled plan without resetting between steps."},
                    new String[]{"What is abliteration?", "Abliteration orthogonalizes weight matrices to remove a behavioral direction without training."},
                    new String[]{"What does -compile add?", "The -compile classifier bundles the MLIR, Triton, or OpenVINO compiler stack for kernel fusion."}
            );
            MultiDataSetIterator staticTrainIter = buildStaticBatches(tokenizer, pairs, BATCH_SIZE, SEQ_LEN);

            // 5. Configure training — DSP automatically compiles forward + backward passes
            TrainingConfig trainCfg = new TrainingConfig.Builder()
                    .updater(new Adam(2e-4))
                    .weightDecay(0.01, true)
                    .gradientAccumulationSteps(GRAD_ACCUM_STEPS)
                    .dataSetFeatureMapping("input_ids")
                    .dataSetLabelMapping("labels")
                    .dataSetFeatureMaskMapping("loss_mask")
                    .build();

            SameDiff trainable = peft.getModel();
            trainable.setTrainingConfig(trainCfg);

            // Step 1 warms up and compiles the forward + backward DSP plan for [4, 256];
            // every subsequent step reuses that compiled plan at steady-state speed.
            trainable.fit(staticTrainIter, EPOCHS);

            // 6. Save lightweight adapter weights OR merge into a standalone deployment .sdz
            peft.savePretrained(new File("qwen35-0.8b-qlora-adapter"));
            merged = peft.mergeAndUnload();
            merged.save(new File("qwen35-0.8b-finetuned.sdz"), true);
            System.out.println("Saved fine-tuned model to qwen35-0.8b-finetuned.sdz");
        } finally {
            if (merged != null) {
                merged.close();
            }
            if (peft != null) {
                peft.getModel().close();
            }
            base.close();
        }
    }

    /**
     * Builds fixed-shape [batchSize, seqLen] MultiDataSet batches.
     * Any trailing partial batch is padded to batchSize with zero loss_mask so
     * DSP never sees a shape change on the final iteration of an epoch.
     */
    private static MultiDataSetIterator buildStaticBatches(
            Tokenizer tokenizer,
            List<String[]> instructionPairs,
            int batchSize,
            int seqLen) {

        long padId = tokenizer.getPadTokenId() >= 0 ? tokenizer.getPadTokenId() : 0L;
        List<MultiDataSet> batches = new ArrayList<>();

        for (int start = 0; start < instructionPairs.size(); start += batchSize) {
            long[][] inputIds = new long[batchSize][seqLen];
            long[][] labels = new long[batchSize][seqLen];
            float[][] lossMask = new float[batchSize][seqLen];

            for (int b = 0; b < batchSize; b++) {
                Arrays.fill(inputIds[b], padId);
                Arrays.fill(labels[b], padId);
                int idx = start + b;
                if (idx >= instructionPairs.size()) {
                    // Remainder row: all-zero lossMask keeps batch shape static with zero gradient impact
                    continue;
                }

                String prompt = "<|im_start|>user\n" + instructionPairs.get(idx)[0]
                        + "<|im_end|>\n<|im_start|>assistant\n";
                String response = instructionPairs.get(idx)[1] + "<|im_end|>";

                long[] promptIds = tokenizer.encode(prompt, true).getIds();
                long[] fullIds = tokenizer.encode(prompt + response, true).getIds();

                int usable = Math.min(fullIds.length - 1, seqLen);
                for (int t = 0; t < usable; t++) {
                    inputIds[b][t] = fullIds[t];
                    labels[b][t] = fullIds[t + 1];
                    // Train only on assistant response tokens (ignore prompt & padding tokens)
                    if (t + 1 >= promptIds.length) {
                        lossMask[b][t] = 1.0f;
                    }
                }
            }

            INDArray inArr = Nd4j.createFromArray(inputIds).castTo(DataType.INT64);
            INDArray lblArr = Nd4j.createFromArray(labels).castTo(DataType.INT64);
            INDArray maskArr = Nd4j.createFromArray(lossMask).castTo(DataType.FLOAT);
            batches.add(new MultiDataSet(
                    new INDArray[]{inArr},
                    new INDArray[]{lblArr},
                    new INDArray[]{maskArr},
                    null));
        }
        return new SimpleListMultiDataSetIterator(new ArrayList<>(batches));
    }
}
```

### High-Level Pipeline Alternative (`SFTTrainingPipeline`)

If you want DL4J to own chat-template formatting, cosine warmup scheduling, and response-token masking automatically, use `SFTTrainingPipeline` with `SFTConfig` — set a fixed `maxSeqLength` and `packSequences(true)` so batches keep static dimensions for DSP:

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.config.SFTConfig;
import org.nd4j.autodiff.samediff.training.SFTTrainingPipeline;
import org.nd4j.linalg.dataset.curation.format.ChatTemplate;

SFTConfig sftConfig = SFTConfig.builder()
        .chatTemplate(ChatTemplate.CHATML)
        .maxSeqLength(512)              // fixed sequence length for static DSP shapes
        .packSequences(true)            // pack short examples instead of varying sequence length
        .learningRate(2e-5)
        .numEpochs(3)
        .gradientAccumulationSteps(4)   // scale effective batch size while keeping micro-batch fixed
        .peftConfig(LoraConfig.defaultTransformer())
        .build();

SFTTrainingPipeline pipeline = new SFTTrainingPipeline(abliteratedModel, sftConfig);
pipeline.trainFromPairs(instructionPairs);
SameDiff merged = pipeline.mergeAndExport();
```

---

## 6. Runnable Reference Examples in `deeplearning4j-examples`

You can also run the existing self-contained and HuggingFace GGUF reference examples directly from `deeplearning4j-examples/samediff-examples`:

```bash
cd deeplearning4j-examples/samediff-examples

# HuggingFace GGUF download -> inspect -> QLoRA / LoRA fine-tuning
mvn exec:java -Djavacpp.platform.extension=-compile \
  -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.training.HuggingFaceGgufQLoRAFineTuneExample"

mvn exec:java -Djavacpp.platform.extension=-compile \
  -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.training.HuggingFaceGgufLoRAFineTuneExample"

# Self-contained abliteration math & API verification
mvn exec:java \
  -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.llm.AbliterationExample"
```

---

## See Also

- [DSP Framework Overview](../nd4j/samediff/dsp-framework.md) — how DSP compiles, fuses, and caches execution plans
- [DSP Execution Engine](../nd4j/samediff/dsp.md) — optimizer passes, buffer coloring, and runtime configuration
- [Backend Classifiers & `-compile` Variants](../nd4j/backends/classifiers.md) — choosing `-compile` vs. base artifacts across CUDA, Vulkan, and CPU
- [Abliteration & Training-Free Model Editing](../deeplearning4j/llm/abliteration-and-model-editing.md) — full math, `DIFF_IN_MEANS` / `PCA` / `PROJECTED`, Winsorization, and validation checklist
- [LLM Fine-Tuning Overview](../deeplearning4j/llm/fine-tuning.md) — SFT, LoRA, QLoRA, distillation, RL alignment, and quantized training
- [SDX Runtime (C ABI, Mobile & AOT)](../nd4j/samediff/sdx-mobile-aot.md) — deploying your merged `.sdz` model to mobile or non-JVM services
