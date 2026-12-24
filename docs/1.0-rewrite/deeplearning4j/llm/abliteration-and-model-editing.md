---
title: Abliteration & Training-Free Model Editing
description: Conceptual mathematics and Java code walkthrough of abliteration (training-free behavioral direction removal via residual-stream probing and weight orthogonalization) in samediff-llm.
---

# Abliteration & Training-Free Model Editing

**Abliteration** (*ablation + obliteration*) is a **training-free, gradient-free model editing technique** implemented in `org.eclipse.deeplearning4j.llm.editing` (`samediff-llm`). Based on *"Refusal in Language Models Is Mediated by a Single Direction"* (Arditi et al., NeurIPS 2024), it identifies a low-dimensional linear direction in a transformer's residual stream that mediates a specific behavior (such as refusal) and permanently removes the model's ability to write along that direction by **orthogonalizing target weight matrices**.

Unlike SFT, LoRA, or DPO:
- **Zero backpropagation and zero optimizer state** — runs in seconds to minutes using forward-pass activation statistics and matrix projections.
- **No dataset drift or catastrophic forgetting from gradient steps** — especially when using the **Projected** orthogonalization variant (`Method.PROJECTED`) and partial ablation strength (`ablationStrength < 1.0`).
- **Permanent in-place weight edit** — the modified `SameDiff` model runs at **100% original inference speed** with zero extra runtime hooks or adapter overhead.

---

## 1. Conceptual Model: How Residual-Stream Orthogonalization Works

In a decoder-only transformer, every attention output projection (`o_proj` / `c_proj`), MLP down-projection (`down_proj` / `fc2`), and token embedding (`embed_tokens`) adds a vector into the shared **residual stream** `x ∈ R^d`:

```text
x_{l+1} = x_l + AttnOut_l(x_l) + MlpOut_l(x_l)
```

If a target behavior (e.g. refusal) is linearly mediated by a unit direction `r̂ ∈ R^d` in the residual stream:

1. **Contrastive activation probing:** Run forward passes on two contrastive prompt sets — *harmful* (triggers the behavior) and *harmless* (control prompts) — and record the final-token hidden state at candidate residual stream positions (`PRE_ATTENTION`, `POST_ATTENTION`, `POST_MLP`).
2. **Direction extraction:** Compute a unit vector `r̂` separating the two activation distributions at each candidate layer, and score each layer by `| (μ_harmful - μ_harmless) · r̂ |`.
3. **Weight orthogonalization:** For every weight matrix `W` that writes into the residual stream, project out its component along `r̂`:

```text
If r̂ aligns with input dim (d == inDim):    W' = W - α · (W · r̂) r̂^T
If r̂ aligns with output dim (d == outDim):  W' = W - α · r̂ (r̂^T · W)
For 1D bias vectors b (d == len(b)):        b' = b - α · (b · r̂) r̂
```

When `α = 1.0`, every column/row of `W'` satisfies `W'^T r̂ = 0` (or `r̂^T W' = 0`), mathematically preventing the edited layers from writing along `r̂` into the residual stream. Setting `α ∈ (0, 1)` (e.g. `0.7–0.85`) attenuates the direction smoothly while minimizing perplexity impact.

---

## 2. Direction Estimation Methods (`AbliterationConfig.Method`)

`RefusalDirectionFinder` implements three distinct mathematical estimators:

| `Method` | Formula | Trade-Offs |
|---|---|---|
| **`DIFF_IN_MEANS`** *(default)* | `r̂ = normalize(μ_harmful - μ_harmless)` | Canonical Arditi et al. estimator. Fast, closed-form, strong signal across Llama/Mistral/Qwen families. |
| **`PCA`** | Top right singular vector `v_0` of `SVD(concat(H_harmful, H_harmless) - μ_all)`, sign-aligned so `dot(v_0, μ_harmful - μ_harmless) ≥ 0` | Captures dominant variance axis when behavior spans a noisy distribution rather than a clean mean shift. |
| **`PROJECTED`** *(grimjim variant)* | Decomposes `Δ = μ_harmful - μ_harmless` relative to `ĥ = normalize(μ_harmless)` and keeps only the orthogonal component: `r̂ = normalize(Δ - (Δ · ĥ) ĥ)` | **Recommended for preserving general capabilities.** Prevents ablating the direction shared by ordinary harmless prompts, significantly lowering perplexity drift. |

### Outlier Robustness: Winsorization
Certain architectures (notably **Gemma** families) exhibit massive activation outliers in specific residual channels that dominate L2 norms and skew direction vectors. Enabling `winsorize(true)` with `winsorizePercentile(0.995)` clips extreme activation tails symmetrically before estimating `r̂`.

---

## 3. Code Architecture (`org.eclipse.deeplearning4j.llm.editing`)

| Class | Responsibility |
|---|---|
| **`AbliterationConfig`** | Lombok `@Builder` configuring `Method` (`DIFF_IN_MEANS`, `PCA`, `PROJECTED`), `LayerSelection` (`BEST_SINGLE`, `TOP_K`, `ALL_LAYERS`), `topK`, `ablationStrength` (`α`), `winsorize` / `winsorizePercentile`, `computeDataType`, `residualStreamPositions` (`PRE_ATTENTION`, `POST_ATTENTION`, `POST_MLP`), and `targetWeightPatterns` regexes. |
| **`DefaultPromptSets`** | Built-in contrastive harmful/harmless prompt sets for quick prototyping and baseline calibration. |
| **`RefusalDirectionFinder`** | Discovers probe points (`identifyProbePoints()`), collects final-token activations (`collectActivations()`), optionally Winsorizes, computes directions via `DIFF_IN_MEANS` / `PCA` / `PROJECTED`, scores and ranks candidates descending by `|dot(μ_harmful - μ_harmless, d)|`. |
| **`RefusalDirection`** | Immutable record `{variableName, ResidualStreamPosition, INDArray direction, score, layerIndex}`. |
| **`WeightOrthogonalizer`** | Matches `CONSTANT` and `VARIABLE` tensors against `targetWeightPatterns` (default regexes cover Llama, Mistral, Gemma, Phi, and Qwen: `.*embed_tokens.*`, `.*wte.*`, `.*word_embeddings.*`, `.*\.o_proj\.weight.*`, `.*\.out_proj\.weight.*`, `.*\.attn\.c_proj.*`, `.*\.down_proj\.weight.*`, `.*\.fc_out\.weight.*`, `.*\.fc2\.weight.*`, `.*\.mlp\.c_proj.*`), orthogonalizes 2D matrices and 1D biases, and writes updated arrays back via `model.setArrayForVariable(...)`. |
| **`AbliterationWorkflow`** | High-level orchestrator chaining activation collection → `RefusalDirectionFinder` → layer selection (`BEST_SINGLE` / `TOP_K` / `ALL_LAYERS`) → `WeightOrthogonalizer` → `AbliterationResult`. |
| **`AbliterationResult`** | Structured receipt containing `allCandidates`, `appliedDirections`, `numWeightsModified`, and `modifiedWeightNames`. |

---

## 4. End-to-End Java Walkthrough

### 4.1 Running Abliteration with Pre-Computed Activations (Recommended)

Collecting activations across a balanced batch of contrastive prompts gives full control over chat templating and tokenization:

```java
import org.eclipse.deeplearning4j.llm.editing.AbliterationConfig;
import org.eclipse.deeplearning4j.llm.editing.AbliterationResult;
import org.eclipse.deeplearning4j.llm.editing.AbliterationWorkflow;
import org.eclipse.deeplearning4j.llm.editing.RefusalDirection;
import org.eclipse.deeplearning4j.llm.editing.RefusalDirectionFinder;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.File;
import java.util.List;
import java.util.Map;

// 1. Load model (must have editable dense float weights; not packed GGUF bytes)
SameDiff model = SameDiff.load(new File("llama-3-8b.sd"), true);

// 2. Configure Projected abliteration with Gemma-safe Winsorization and partial strength
AbliterationConfig config = AbliterationConfig.builder()
        .method(AbliterationConfig.Method.PROJECTED)
        .layerSelectionStrategy(AbliterationConfig.LayerSelection.BEST_SINGLE)
        .ablationStrength(0.85)
        .winsorize(true)
        .winsorizePercentile(0.995)
        .computeDataType(DataType.FLOAT)
        .build();

// 3. Collect last-token activations [numSamples, hiddenDim] for each probe point
RefusalDirectionFinder finder = new RefusalDirectionFinder();
List<String> probePoints = finder.identifyProbePoints(model, config);
Map<String, INDArray> harmfulActs = finder.collectActivations(model, harmfulInputFeed, probePoints);
Map<String, INDArray> harmlessActs = finder.collectActivations(model, harmlessInputFeed, probePoints);

// 4. Execute workflow (ranks candidates, selects directions, orthogonalizes weights in-place)
AbliterationResult result = AbliterationWorkflow.builder()
        .model(model)
        .config(config)
        .harmfulActivations(harmfulActs)
        .harmlessActivations(harmlessActs)
        .build()
        .execute();

System.out.printf("Modified %d weights using %d direction(s)%n",
        result.getNumWeightsModified(), result.getAppliedDirections().size());
for (RefusalDirection dir : result.getAppliedDirections()) {
    System.out.printf("  Layer %d (%s): var=%s score=%.4f%n",
            dir.getLayerIndex(), dir.getPosition(), dir.getVariableName(), dir.getScore());
}

// 5. Persist edited model
model.save(new File("llama-3-8b-abliterated.sd"), true);
```

### 4.2 Customizing Target Layers & Multi-Direction Orthogonalization

If a behavior is distributed across multiple middle layers (common in 14B–70B models), switch to `LayerSelection.TOP_K` and tune `ablationStrength` down slightly (`0.6–0.8`) while evaluating perplexity and MMLU/GSM8K before and after:

```java
AbliterationConfig multiDirConfig = AbliterationConfig.builder()
        .method(AbliterationConfig.Method.PROJECTED)
        .layerSelectionStrategy(AbliterationConfig.LayerSelection.TOP_K)
        .topK(3)
        .ablationStrength(0.70)
        .build();
```

---

## 5. Practical Validation Checklist

Always validate an edited model before deployment using the built-in [Evaluation Harness](./post-training-alignment-and-eval.md#4-built-in-llm-evaluation-harness-orgeclipsedeeplearning4jllmeval):

1. **Perplexity check (`PerplexityEvaluator`):** Confirm held-out perplexity delta stays small (typically `< 0.1–0.3` PPL increase); if perplexity spikes, switch from `DIFF_IN_MEANS` to `PROJECTED`, enable `winsorize(true)`, or lower `ablationStrength`.
2. **Capability retention (`EvalRunner`):** Run `MMLUBenchmark`, `Gsm8kBenchmark`, or `HellaSwagBenchmark` before and after editing to verify reasoning accuracy is preserved.
3. **Behavioral verification:** Test both target prompts and benign control prompts — if you still need subtle tone/format alignment after removing a rigid refusal direction, follow abliteration with a short [LoRA SFT or DPO/ORPO pass](./post-training-alignment-and-eval.md).

---

## See Also

- [Small Language Model Abliteration & Fine-Tuning (HuggingFace + DSP)](../../examples/slm-huggingface-abliteration-and-finetuning.md) — end-to-end HuggingFace import (`Qwen3.5-0.8B` / `Gemma-3-1B`), DSP + `-compile` setup, and chaining abliteration with QLoRA/LoRA SFT
- [Fine-Tuning, PEFT & QLoRA Internals](./finetuning-architecture.md)
- [Post-Training Alignment (RLVR / Preference), Offline Distillation & Evaluation](./post-training-alignment-and-eval.md)
- [LLM Fine-Tuning Overview](./fine-tuning.md)
