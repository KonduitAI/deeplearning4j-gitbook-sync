---
title: Fine-Tuning, PEFT & QLoRA Internals
description: Conceptual architecture and Java-to-C++ code overview of DL4J's fine-tuning stack — native fused LoRA/DoRA/QLoRA ops on packed GGUF weights, all 14 PeftType methods, async host-offloaded gradient checkpointing, FP8/mixed precision, and multimodal VLM/TTS training.
---

# Fine-Tuning, PEFT & QLoRA Internals (Conceptual & Code Overview)

Deeplearning4j 1.0.0-rewrite moves parameter-efficient fine-tuning (PEFT), quantized training, mixed precision, and activation checkpointing into first-class **SameDiff + libnd4j native primitives** (ADRs 0057, 0068, 0077, 0108). This page explains how the underlying fine-tuning engine works — from native C++ fused matmul kernels up through `PeftModel` graph injection, async checkpoint offloading, and multimodal training configs.

Related guides in this series:
- [Abliteration & Training-Free Model Editing](./abliteration-and-model-editing.md)
- [Post-Training Alignment (RLVR / Preference), Offline Distillation & Evaluation](./post-training-alignment-and-eval.md)
- [LLM Fine-Tuning Overview](./fine-tuning.md) and [PEFT & RL API Reference](../training/peft-and-rl.md)

---

## 1. End-to-End Training Architecture (Java → SameDiff → libnd4j)

```text
Base Model (SameDiff / GGUF / SafeTensors / ONNX)
   │  • Dense FP32/FP16/BF16 weights, OR
   │  • Runtime-packed GGUF Q4_K / Q6_K / Q8_0 weights via ConversionOptions.forTrainingQuantized()
   ▼
PeftModel / PeftModelFactory (org.nd4j.autodiff.samediff.peft)
   │  • Freezes base weights (VariableType.CONSTANT)
   │  • Injects trainable adapters (LoRA, QLoRA, DoRA, AdaLoRA, LoHa, LoKr, VeRA, DyLoRA, LoftQ, IA3, BitFit, Prefix/Prompt/P-Tuning)
   │  • Rewires consumer ops in the SameDiff graph with replaceVariableUsages()
   ▼
Training Pipelines & Trainers
   ├── SFTTrainingPipeline / StudentFineTuningWorkflow (masked causal-LM SFT)
   ├── ContinuedPretrainingWorkflow
   ├── DistillationTrainer (native KL / feature / attention KD + EMA self-distillation)
   └── RLAlignmentPipeline / RLAlignmentTrainer (GRPO, DrGRPO, DAPO, GSPO, VlmGRPO, PPO, DPO, ORPO, SimPO, KTO)
   ▼
Memory & Precision Runtime (org.nd4j.autodiff.samediff.training)
   ├── TrainingConfig (FP16/BF16 compute + FP32 master weights, LossScaleConfig STATIC/DYNAMIC, LossScaler)
   ├── FP8TrainingConfig + FP8ScaleManager
   ├── GradientAccumulator (always FP32 across micro-batches)
   ├── CheckpointOffloadManager (async D2H offload + lookahead H2D prefetch)
   └── Adam8bit (8-bit quantized optimizer states)
   ▼
Native Fused Kernels (libnd4j/include/ops/declarable/)
   ├── lora_matmul / multi_lora_matmul (+ _bp)       (ADR 0068)
   ├── dora_matmul (+ _bp)                           (DoraMatMul)
   ├── ggml_qmatmul / ggml_qmatmul_bp                (ADR 0108 — frozen packed GGUF base)
   ├── ggml_qmatmul_lora / ggml_qmatmul_lora_bp      (ADR 0108 — fused QLoRA)
   ├── distillation_kl_loss / feature_distillation_loss / attention_distillation_loss (ADR 0077)
   └── CheckpointOffloadD2H / CheckpointPrefetchH2D  (async pinned-host activation offload)
```

---

## 2. Native Fused PEFT & Packed-GGUF QLoRA Internals

### 2.1 Fused `lora_matmul`, `multi_lora_matmul`, and `dora_matmul` (ADR 0068)

Computing LoRA naively as `x @ W^T + scaling * ((x @ A^T) @ B^T)` triggers four kernel launches and three intermediate allocations per linear projection. `libnd4j` collapses the hot path into dedicated custom ops with registered forward and backward passes:

- **`lora_matmul`** (`libnd4j/include/ops/declarable/generic/nn/lora_matmul.cpp`):
  - Inputs: `input` (`[M, K]` or rank-3 `[B, S, K]`), `weight` (`[N, K]`), `loraA` (`[r, K]`), `loraB` (`[N, r]`).
  - Arguments: `T_ARG(0) = scaling` (typically `alpha / r`), `B_ARG(0) = transposeWeight` (default `true`).
  - Exposed in Java via `sd.nn.loraMatmul(...)`; participates in SameDiff autodiff directly.
- **`multi_lora_matmul` + `multi_lora_matmul_bp`**: routes per-request adapter indices in a single batched call for Multi-LoRA serving and multi-adapter training.
- **`dora_matmul` (`DoraMatMul`)**: implements Weight-Decomposed Low-Rank Adaptation (`m * (W + ΔW) / ||W + ΔW||_c`) directly rather than silently routing DoRA to plain LoRA.

### 2.2 QLoRA Directly on Runtime-Quantized GGUF Weights (ADR 0108)

Standard `ConversionOptions.forTraining()` dequantizes GGUF weights to FP32 — turning a 13 GB `Q4_K_M` checkpoint into ~50 GB before any optimizer state or activation is allocated. **ADR 0108 QLoRA** keeps the base model **packed and frozen** in its quantized GGML blocks (`Q4_K`, `Q6_K`, `Q8_0`) while training only floating-point low-rank adapters:

1. **Quantized import (`ConversionOptions.forTrainingQuantized()`):** Configures `RUNTIME_QUANTIZED_MATMUL` + `forTraining(true)` + `HALF` compute, preserving every linear projection as a `ggml_qmatmul` op over packed byte buffers.
2. **Native backward & fused ops (`libnd4j/include/ops/declarable/headers/llm.h`):**
   - `ggml_qmatmul_bp`: computes activation gradient `dA = gradOut @ dequant(W)` with **no weight gradient** for the frozen base.
   - `ggml_qmatmul_lora`: computes `ggml_qmatmul(A, W_packed) + scaling * ((A @ loraA^T) @ loraB^T)` directly on rank-2 `[M, K]` or rank-3 `[B, S, K]` activations (`loraB` zero-initialized so the adapter starts as identity).
   - `ggml_qmatmul_lora_bp`: outputs `(dA, dLoraA, dLoraB)` with zero base-weight gradient.
   - Shared contract check `helpers::ggmlQMatMulWeightsMismatch` validates quantization format (`4=Q8_0`, `8=Q4_K`, `10=Q6_K`), block alignment, and exact packed byte length across both native ops and KernelSpec lanes.
3. **Hybrid graph injection (`PeftModel.applyLora()`):** Runs a quantized pass alongside the dense pass, so models with mixed dense + quantized layers work seamlessly:
   - Finds `ggml_qmatmul` ops whose packed weight tensor name matches `LoraConfig.targetModules`.
   - Marks `packedWeight` as `VariableType.CONSTANT`, injects trainable `loraA` / `loraB`, rewires consumers via `replaceVariableUsages`, and delegates activation gradients through `GgmlQMatMul.doDiff()` → `ggml_qmatmul_bp`.
4. **Adapter-only persistence:** `PeftModel.saveAdapter(...)` / `loadAdapterWeights(...)` persists only `adapter_config.json` and one `.npy` per adapter variable — the multi-gigabyte base GGUF is never rewritten. Calling `mergeAndUnload()` on a quantized base intentionally fails closed (folding a float delta into packed blocks requires explicit requantization).

---

## 3. All 14 `PeftType` Methods & Advanced Initializers

Defined in `org.nd4j.autodiff.samediff.config.PeftType` and orchestrated by `PeftModel` / `PeftModelFactory`:

| `PeftType` | Config Class | Update Formulation / Mechanism | Best Use Case |
|---|---|---|---|
| `LORA` | `LoraConfig` | `W + (alpha/r) * B @ A` (supports `rsLoRA`, **LoRA+**, **PiSSA**, **OLoRA**) | General-purpose default SFT & RLVR |
| `QLORA` | `QLoraConfig` | Frozen 4-bit/quantized base (`ggml_qmatmul`) + float LoRA adapters | Fine-tuning 7B–70B+ models on consumer GPUs |
| `DORA` | `DoraConfig` | `m * (W + BA) / ||W + BA||_c` (magnitude + direction decomposition) | Closing the gap to full fine-tuning at low rank |
| `ADALORA` | `AdaLoraConfig` | SVD-parameterized `P Λ Q` with importance-scored dynamic rank pruning | Optimal parameter budget allocation across layers |
| `LOHA` | `LohaConfig` | Hadamard product `(B1 A1) ⊙ (B2 A2)` (effective rank up to `dim²`) | Higher effective rank with compact adapter size |
| `LOKR` | `LokrConfig` | Kronecker product `(B1 A1) ⊗ (B2 A2)` | Extreme compression for dense/vision/diffusion layers |
| `VERA` | `VeraConfig` | Shared frozen random `(A, B)` from seed + per-layer learned scaling vectors `d`, `b` | Ultra-tiny per-tenant adapters (10× smaller than LoRA) |
| `DYLORA` | `DyLoraConfig` | Truncated nested rank sampling `r ∈ [minRank, r]` per step | Train once, deploy at any latency/rank budget |
| `LOFTQ` | `LoftQConfig` + `LoftQInitializer` | Iterative SVD of quantization residual `W - Q(W)` to initialize `(A, B)` | Eliminates cold-start quantization error in QLoRA |
| `IA3` | `IA3Config` | Learned rescaling vectors multiplying K, V, and FFN activations | Tiny few-shot adaptation with minimal overhead |
| `BITFIT` | `PeftConfig` (`applyBitFit`) | Freezes all weights; trains only bias terms | Ultra-lightweight calibration / minimal drift |
| `PREFIX_TUNING` | `PrefixTuningConfig` | Prepends trainable virtual key/value prefix vectors to every transformer layer | Multi-task conditioning without touching linear weights |
| `PROMPT_TUNING` | `PromptTuningConfig` | Prepends trainable soft prompt embeddings at the input embedding layer only | Simplest zero-weight-modification steering |
| `P_TUNING` | `PromptTuningConfig` | Generates soft prompt embeddings via a trainable LSTM prompt encoder | Structured prompt optimization at arbitrary positions |
| `ADAPTERS` | `AdapterConfig` | Bottleneck residual adapter blocks inserted between transformer sublayers | Modular task adapters |

### High-Impact LoRA Enhancements (`LoraConfig`, ADR 0077)
- **PiSSA (`initLoraWeights = "pissa"`):** Initializes `A` and `B` from the top-`r` singular vectors of `W` and stores the residual `W_res = W - B @ A` as the frozen base — converging significantly faster than Kaiming/zero init.
- **OLoRA (`initLoraWeights = "olora"`):** Uses QR decomposition for orthonormal low-rank initialization with residual subtraction `W_res = W - B @ A`.
- **LoRA+ (`loraLrRatioB`):** Applies a higher learning rate multiplier (e.g. `4×–16×`) to `B` matrices via `TrainingConfig.learningRateMultipliers`, accelerating feature learning in wide transformers.
- **Multi-adapter serving (`LoraAdapterCache`):** Holds multiple named adapters (`adapters` map on `PeftModel`) for hot-swapping per request without reloading base weights.

---

## 4. Memory-Efficient Training Primitives

### 4.1 Mixed Precision & Dynamic Loss Scaling (ADR 0057)
Configured directly on `org.nd4j.autodiff.samediff.TrainingConfig`:
- `computeDataType` (`HALF` or `BFLOAT16`) + `masterWeightDataType` (`FLOAT`) keeps a high-precision FP32 master copy while executing forward/backward in 16-bit (`~3.5W + A/2` memory vs `3W + A` for FP32, with 2–3× throughput on Tensor Core GPUs).
- `LossScaleConfig` (`Mode.NONE`, `STATIC`, `DYNAMIC`; defaults: `initialScale = 65536.0`, `growthInterval = 2000`, `backoffFactor = 0.5`) drives `LossScaler.unscaleAndCheck(...)`, automatically skipping optimizer updates and backing off on any `Inf`/`NaN` gradient.
- `GradientAccumulator` always accumulates micro-batch gradients in **FP32** regardless of compute dtype to prevent underflow over long accumulation windows.

### 4.2 FP8 Training & 8-Bit Optimizer States
- **FP8 (`FP8TrainingConfig`, `FP8ScaleManager`):** Tracks delayed per-tensor amax history and updates FP8 scaling factors across steps for Hopper/Ada/Blackwell GPUs.
- **8-bit Adam (`Adam8bit`):** Block-wise 8-bit quantization of first and second optimizer moments (`m`, `v`), cutting optimizer memory by ~75% with negligible accuracy loss.

### 4.3 Async Host-Offloaded Gradient Checkpointing (`CheckpointOffloadManager`)
Beyond standard recomputation (`GradientCheckpointConfig`), DL4J provides **asynchronous pinned-host activation offloading** (`org.nd4j.autodiff.samediff.training.CheckpointOffloadManager`) backed by native `CheckpointOffloadD2H` and `CheckpointPrefetchH2D` ops:

```java
import org.nd4j.autodiff.samediff.config.GradientCheckpointConfig;
import org.nd4j.autodiff.samediff.training.CheckpointOffloadManager;

// Prefetch 2 layers ahead during backward while offloading to pinned host RAM on forward
GradientCheckpointConfig cfg = GradientCheckpointConfig.asyncOffload(2);
CheckpointOffloadManager offload = new CheckpointOffloadManager(cfg);

// Forward: non-blocking D2H transfer overlaps with next layer's GPU compute
for (int layer = 0; layer < numLayers; layer++) {
    INDArray activation = runLayer(layer);
    offload.offloadCheckpoint("layer_" + layer, activation);
}

// Backward: prefetch layer - prefetchAhead while current layer computes gradients
for (int layer = numLayers - 1; layer >= 0; layer--) {
    offload.prefetchForBackward(layer, numLayers);
    INDArray activation = offload.getCheckpoint("layer_" + layer);
    runBackward(layer, activation);
}
```

### 4.4 Multimodal & Speech Fine-Tuning Configs
The same SameDiff + PEFT substrate extends beyond text LLMs via dedicated training configs in `org.nd4j.autodiff.samediff.config`:
- **Vision-Language Models (VLM):** `VlmFineTuneConfig`, `VlmTrainingConfig`, and `VlmGRPOTrainer` (selective freezing of vision encoder vs. projector vs. language backbone + visual reasoning RL).
- **Text-to-Speech / Audio Models:** `TtsFineTuneConfig` and `TtsTrainingConfig` (speaker/voice adaptation for neural TTS backbones).

---

## 5. End-to-End QLoRA + PiSSA + Mixed-Precision Code Overview

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.TrainingConfig;
import org.nd4j.autodiff.samediff.config.LossScaleConfig;
import org.nd4j.autodiff.samediff.config.LoraConfig;
import org.nd4j.autodiff.samediff.peft.PeftModel;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.learning.config.Adam;

import java.io.File;
import java.util.Arrays;

// 1. Load a SameDiff model (or GGUF via ConversionOptions.forTrainingQuantized())
SameDiff baseModel = SameDiff.load(new File("model.sd"), true);

// 2. Configure LoRA with PiSSA SVD initialization and LoRA+ differential LR
LoraConfig loraConfig = LoraConfig.builder()
        .r(16)
        .loraAlpha(32.0)
        .loraDropout(0.05)
        .initLoraWeights("pissa")
        .loraLrRatioB(8.0)
        .targetModules(Arrays.asList("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"))
        .build();

// 3. Inject adapters and freeze base weights (handles both dense and ggml_qmatmul ops)
PeftModel peftModel = PeftModel.fromPretrained(baseModel, loraConfig);
peftModel.printTrainableParameters();

// 4. Configure mixed-precision training with dynamic loss scaling & gradient accumulation
TrainingConfig trainConfig = TrainingConfig.builder()
        .updater(new Adam(2e-4))
        .computeDataType(DataType.BFLOAT16)
        .masterWeightDataType(DataType.FLOAT)
        .lossScaling(LossScaleConfig.dynamic())
        .gradientAccumulationSteps(8)
        .dataSetFeatureMapping("input_ids", "loss_mask")
        .dataSetLabelMapping("labels")
        .build();

peftModel.getModel().setTrainingConfig(trainConfig);
peftModel.fit(trainingIterator, 3);

// 5. Save lightweight adapter weights only (never rewrites a quantized GGUF base)
peftModel.saveAdapter("adapters/domain-pissa-r16");
```

---

## See Also

- [Abliteration & Training-Free Model Editing](./abliteration-and-model-editing.md)
- [Post-Training Alignment (RLVR / Preference), Offline Distillation & Evaluation](./post-training-alignment-and-eval.md)
- [PEFT & RL Alignment Reference](../training/peft-and-rl.md)
- [Quantized and Memory-Efficient Training](./quantized-training.md)
