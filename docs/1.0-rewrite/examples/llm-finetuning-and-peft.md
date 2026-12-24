---
title: "LLM Fine-Tuning, PEFT & RL Alignment Walkthrough"
description: "Step-by-step walkthrough of LoRA, QLoRA, HuggingFace GGUF fine-tuning, DPO/GRPO/PPO/KTO/ORPO RL alignment, and knowledge distillation examples"
---

# LLM Fine-Tuning, PEFT & RL Alignment Walkthrough

This walkthrough covers runnable post-training examples in [`samediff-examples`](https://github.com/eclipse/deeplearning4j-examples/tree/1.0.0-rewrite/samediff-examples) demonstrating LoRA and QLoRA parameter-efficient fine-tuning, HuggingFace GGUF adaptation, and Reinforcement Learning / preference alignment with DSP acceleration.

```bash
cd deeplearning4j-examples/samediff-examples
```

---

## 1. End-to-End LoRA Fine-Tuning & Adapter Merging (`LoRAFineTuningExample`)

**Source:** [`samediff-examples/.../quickstart/training/LoRAFineTuningExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/LoRAFineTuningExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.training.LoRAFineTuningExample"
```

### What It Demonstrates

LoRA freezes base weights $W_{\text{frozen}}$ and injects trainable low-rank factors $A \in \mathbb{R}^{r \times d_{\text{in}}}$ (Kaiming-initialized) and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ (zero-initialized) so $W_{\text{eff}} = W_{\text{frozen}} + (\alpha / r)\, B A$ starts as an exact identity transform at step 0.

The example runs completely self-contained and walks through 10 steps:
1. Build a 4-layer base model with named encoder/decoder weights.
2. Wrap it with `PeftModel.fromPretrained(base, LoraConfig)` (comparing standard $\alpha / r$ vs. rsLoRA $\alpha / \sqrt{r}$ scaling).
3. Inspect frozen vs. trainable parameter counts (`peft.getSummary()`).
4. Fit only the LoRA adapter matrices via `peft.fit(...)`.
5. Toggle adapters on/off to verify base weights remained unmodified.
6. Save/reload adapter weights independently of the base model.
7. Merge adapters permanently into a deployment graph via `peft.mergeAndUnload()` and verify numerical parity.
8. Chain layer freezing + LoRA injection in one call with `TransferLearning.Builder`.

---

## 2. HuggingFace GGUF → SameDiff QLoRA Fine-Tuning (`HuggingFaceGgufQLoRAFineTuneExample`)

**Source:** [`samediff-examples/.../quickstart/training/HuggingFaceGgufQLoRAFineTuneExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/HuggingFaceGgufQLoRAFineTuneExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.training.HuggingFaceGgufQLoRAFineTuneExample" \
    -Dexample.epochs=4 -Dexample.qlora.rank=8 -Dexample.lr=0.03
```

### Step-by-Step Breakdown

1. **Configure 4-bit NF4/double-quant QLoRA and wrap a SameDiff graph in `PeftModel`**:

```java
QLoraConfig config = HfGgufFineTuneSupport.qloraConfig(rank);
PeftModel peft = PeftModel.fromPretrained(base, config);
System.out.println(config.getSummary());
System.out.println("Estimated quantized+adapter bytes: " + config.estimateMemoryBytes(baseParams));
```

2. **Measure generation and loss before and after fitting**:

```java
HfGgufFineTuneSupport.TrainingRun run =
        HfGgufFineTuneSupport.trainPeft(peft, batch.dataSet, epochs, learningRate);
```

3. **Merge the trained QLoRA adapter back into a standalone SameDiff model** for deployment without runtime adapter overhead:

```java
SameDiff merged = peft.mergeAndUnload();
```

> **Sibling examples using the same HuggingFace GGUF harness:**
> - `HuggingFaceGgufLoRAFineTuneExample` — standard LoRA on GGUF-imported weights
> - `HuggingFaceGgufFullFineTuneExample` — full-parameter fine-tuning
> - `HuggingFaceGgufDistillationExample` — teacher-student distillation from a GGUF teacher

---

## 3. RL & Preference Alignment Suite (`RLAlignmentTrainingExample`)

**Source:** [`samediff-examples/.../quickstart/training/RLAlignmentTrainingExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/training/RLAlignmentTrainingExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.training.RLAlignmentTrainingExample"
```

Runs out of the box on CPU (or GPU) using a compact policy/reference MLP and executes real training steps for every alignment algorithm in SameDiff:

| Section | Algorithm | Trainer / Config | Reference Model Needed? |
|---------|-----------|------------------|-------------------------|
| 2 | **DPO** (Standard & IPO) | `DPOTrainer` + `DPOConfig` | Yes |
| 3 | **GRPO** (Group Relative Policy Optimization) | `GRPOTrainer` + `GRPOConfig` + `RewardFunction` | Yes |
| 4 | **PPO** (Proximal Policy Optimization) | `PPOTrainer` + `PPOConfig` | Yes |
| 5 | **KTO** (Kahneman-Tversky Optimization) | `KTOTrainer` + `KTOConfig` | Yes |
| 6 | **ORPO** (Odds Ratio Preference Optimization) | `ORPOTrainer` + `ORPOConfig` | **No** (single model) |
| 7–10 | **SimPO / DAPO / DrGRPO / GSPO** | `SimPOConfig`, `DAPOConfig`, `DrGRPOConfig`, `GSPOConfig` | Varies |
| 11 | **Reward Model Training** | `RewardModelTrainer` + `RewardModelConfig` (Bradley-Terry) | No |
| 12–13 | **High-Level Pipeline** | `RLAlignmentPipeline` + `RLPipelineConfig` + `List<PreferencePair>` | Per method |
| 15 | **DSP-Accelerated DPO** | Inspects `DspHandle` + `PlanPhase` during RL optimization | Yes |

---

## Complete Post-Training Examples Catalog (`samediff-examples`)

| Class | Focus |
|-------|-------|
| `quickstart.training.LLMInstructionFineTuningExample` / `SFTTrainingPipelineExample` | Supervised instruction fine-tuning (SFT) end-to-end |
| `quickstart.training.QLoRAAndAdvancedAdaptersExample` | QLoRA, DoRA, AdaLoRA, IA3, and prefix/prompt tuning |
| `quickstart.training.KnowledgeDistillationExample` / `QwenToStudentDistillationExample` | Logit & hidden-state teacher-student distillation |
| `quickstart.training.MixedPrecisionTrainingExample` / `FP8TrainingExample` | AMP (FP16/BF16) and FP8 training workflows |
| `quickstart.training.Adam8bitGradientAccumulationExample` | 8-bit Adam optimizer state compression + gradient accumulation |
| `quickstart.training.GraphOptimizerQuantizedTrainingExample` | Combining `GraphOptimizer` passes with quantized training |
| `quickstart.training.DataCurationPipelineExample` | Deduplication, filtering, and formatting training corpora |
| `quickstart.modeling.llm.AbliterationExample` | Directional representation editing / abliteration on SameDiff LLM weights |

## Next Walkthroughs

- [Small Language Model Abliteration & Fine-Tuning (HuggingFace + DSP)](slm-huggingface-abliteration-and-finetuning.md) — full HuggingFace SLM download/import, abliteration, static-batch QLoRA/LoRA fine-tuning, and compiled backward-pass DSP + `-compile` setup
- [Audio (STT / TTS) & Diffusion Generation Walkthrough](audio-and-diffusion.md)
- [Model Import Walkthrough (GGUF, SafeTensors, TorchScript, ONNX)](model-import.md)
