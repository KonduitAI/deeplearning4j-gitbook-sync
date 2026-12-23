---
title: Post-Training Alignment, Offline Distillation & Evaluation
description: Conceptual and code overview of DL4J's 11 RLVR & preference alignment trainers (GRPO, DrGRPO, DAPO, GSPO, VlmGRPO, PPO, DPO, ORPO, SimPO, KTO), the offline teacher-student sequence distillation workflow, native KD ops, and the built-in LLM evaluation harness.
---

# Post-Training Alignment, Offline Distillation & Evaluation

Modern LLM post-training goes well beyond plain supervised fine-tuning. Deeplearning4j 1.0.0-rewrite provides three integrated post-training pillars across `nd4j-api` and `samediff-llm`:

1. **11 RLVR & Preference Alignment Trainers** (`org.nd4j.autodiff.samediff.rl`) — online reasoning RL (`GRPO`, `DrGRPO`, `DAPO`, `GSPO`, `VlmGRPO`, `PPO`) and offline preference optimization (`DPO`, `ORPO`, `SimPO`, `KTO`).
2. **Offline Sequence Distillation & Masked SFT Workflow** (`org.eclipse.deeplearning4j.llm.finetune`) + **Native Online Knowledge Distillation** (`DistillationTrainer`, ADR 0077).
3. **Built-In LLM Benchmark & Quality Evaluation Harness** (`org.eclipse.deeplearning4j.llm.eval`) — MMLU, GSM8K, ARC, HellaSwag, TruthfulQA, WinoGrande, Perplexity, and n-gram/exact-match metrics.

---

## 1. How RL Alignment Works Inside SameDiff (`RLAlignmentTrainer`)

Every alignment trainer in `org.nd4j.autodiff.samediff.rl` extends `RLAlignmentTrainer<C>` and follows one clean graph-separation pattern:

```text
1. Rollout / Data Prep (Java, no gradients)
   ├── Generate K completions per prompt via SamplingStrategy (e.g., TopKSamplingStrategy)
   ├── Score completions via RewardFunction (RuleBased, SameDiff, or Composite)
   └── Compute detached scalars: old_log_probs, ref_log_probs, group advantages,
       sequence lengths, group masks, or importance weights
   ▼
2. Differentiable Loss Graph (SameDiff)
   ├── External rollout quantities are fed as PLACEHOLDER inputs (zero gradient flow through rollouts)
   ├── Policy log-probs are computed through the live policy SameDiff graph (or PeftModel LoRA adapter)
   └── Trainer builds the exact policy-gradient / preference loss as SameDiff ops
   ▼
3. Backward & Optimizer Step (with optional mixed precision, gradient accumulation, Adam8bit)
```

Because rollout scoring is cleanly decoupled from the SameDiff loss graph, you can pair **any** of the 11 trainers with **any** `PeftModel` (LoRA, QLoRA on packed GGUF, DoRA, PiSSA) and execute rollouts through DSP-accelerated inference.

---

## 2. All 11 Post-Training Alignment Trainers

### 2.1 Online Reasoning & Policy-Gradient Trainers (RLVR / RLHF)

| Trainer | Config | Reference Model? | Key Algorithmic Innovation | When to Use |
|---|---|---|---|---|
| **`GRPOTrainer`** | `GRPOConfig` | Optional KL | Group Relative Policy Optimization: samples `G` completions per prompt and normalizes rewards within each group (`A_i = (r_i - μ_G) / σ_G`), eliminating the critic/value network. | Verifiable math, code, SQL, tool-use reasoning (RLVR). |
| **`DrGRPOTrainer`** | `DrGRPOConfig` | Optional KL | **De-biased Reward GRPO:** divides log-probabilities by completion length (removing GRPO's length bias toward verbose/terse outputs) and subtracts mean baseline for lower variance. | Reasoning tasks where plain GRPO causes runaway completion length. |
| **`DAPOTrainer`** | `DAPOConfig` | Optional KL | **Decoupled Alignment Policy Optimization:** asymmetric clipping `[1 - ε_low, 1 + ε_high]` (clip-higher preserves exploration), token-level KL, **dynamic sampling** (skips prompt groups where all rewards are identical), and overlong completion filtering. | Long-horizon chain-of-thought RL where entropy collapse or zero-advantage groups stall GRPO. |
| **`GSPOTrainer`** | `GSPOConfig` | Optional KL | **Group Stable Policy Optimization:** importance-weighted advantages plus a stability coefficient penalizing large deviations of the probability ratio from `1.0`. | High-variance / off-policy group updates needing strong trust-region stability. |
| **`VlmGRPOTrainer`** | `VlmGRPOConfig` | Optional KL | Multimodal GRPO conditioning rollouts on image + text inputs. | Visual math, chart/document QA, OCR reasoning on VLMs. |
| **`PPOTrainer`** | `PPOConfig` | Yes (+ Value head) | Classic Proximal Policy Optimization with clipped surrogate objective and learned value/reward model (`RewardModelTrainer`). | Learned dense reward models when verifiable rules aren't available. |

### 2.2 Offline Preference Optimization Trainers

| Trainer | Config | Reference Model? | Data Format | Key Innovation |
|---|---|---|---|---|
| **`DPOTrainer`** | `DPOConfig` | Yes (frozen ref) | `(prompt, chosen, rejected)` | Closed-form RLHF objective directly optimizing log-likelihood ratio between chosen and rejected completions. |
| **`ORPOTrainer`** | `ORPOConfig` | **No** | `(prompt, chosen, rejected)` | Combines SFT cross-entropy with an odds-ratio preference penalty in a single stage — halves VRAM by dropping the reference model. |
| **`SimPOTrainer`** | `SimPOConfig` | **No** | `(prompt, chosen, rejected)` | Uses average (length-normalized) log-probability as an implicit reward with a target reward margin `γ` — no reference model needed. |
| **`KTOTrainer`** | `KTOConfig` | Yes | Unpaired `(prompt, completion, is_desirable)` | Prospect-theory loss operating on binary thumbs-up / thumbs-down feedback without requiring paired rankings. |
| **`RewardModelTrainer`** | `RewardModelConfig` | No | `(prompt, chosen, rejected)` | Trains a scalar reward head via Bradley-Terry pairwise ranking loss for downstream PPO or best-of-N reranking. |

### 2.3 Pluggable Reward Functions (`org.nd4j.autodiff.samediff.rl`)
- **`RuleBasedRewardFunction`**: deterministic programmatic verifiers (exact answer match, regex format tags, JSON schema validity, code/unit-test execution).
- **`SameDiffRewardFunction`**: learned neural reward model wrapped as a `RewardFunction`.
- **`CompositeRewardFunction`**: weighted sum of multiple rewards (e.g. `0.8 * correctness + 0.2 * format_compliance`).

---

## 3. Offline Teacher-Student Sequence Distillation (`org.eclipse.deeplearning4j.llm.finetune`)

While online logit distillation (`DistillationTrainer`) requires both teacher and student models in memory simultaneously, `samediff-llm` provides a complete **production offline sequence-distillation pipeline** that generates, validates, splits, masks, trains, and evaluates student models in cleanly resumable stages:

```text
TeacherExampleRequest[]
   │
   ▼  Stage 1: Offline Teacher Generation (OfflineTeacherDataGenerator / TeacherGenerationJob)
   │  • CanonicalContextSerializer renders structured context deterministically
   │  • TeacherGenerator (local GenerationPipeline or external TeacherFallbackProvider) generates responses
   │  • TeacherOutputValidator[] rejects malformed/invalid outputs with structured TeacherGenerationReport
   │  • Persists JSONL + FineTuneManifest (FineTuneJsonl)
   ▼  Stage 2: Deterministic Split (DeterministicDatasetSplitter + DatasetSplitConfig)
   │  • Reproducible train / validation / held-out test splits with zero leakage
   ▼  Stage 3: Assistant-Masked Tokenization (ResponseMaskedDatasetBuilder)
   │  • Applies ChatTemplate across single-turn or multi-turn FineTuneMessage conversations
   │  • Sets loss_mask = 1.0 ONLY on assistant response tokens, 0.0 on system/user/padding tokens
   │  • Enforces TruncationPolicy (RIGHT_TRUNCATE, DROP_OLDEST_TURNS, REJECT) & allowPartialAssistant
   │  • prepare() runs tokenization + rejection reporting WITHOUT initializing an ND4J backend
   ▼  Stage 4: Student Training (StudentFineTuningWorkflow)
   │  • Binds features[0]=input_ids, features[1]=loss_mask, labels[0]=labels
   │  • Runs masked causal-LM fit() and finite-loss evaluateLoss()
   ▼  Stage 5: Held-Out Verification (HeldOutGenerationEvaluator + HeldOutValidator)
      • Generates on held-out prompts and validates task compliance before promotion
```

### Code Overview: Offline Distillation → Response-Masked Student SFT

```java
import org.eclipse.deeplearning4j.llm.finetune.CanonicalContextSerializer;
import org.eclipse.deeplearning4j.llm.finetune.DatasetSplit;
import org.eclipse.deeplearning4j.llm.finetune.DatasetSplitConfig;
import org.eclipse.deeplearning4j.llm.finetune.DeterministicDatasetSplitter;
import org.eclipse.deeplearning4j.llm.finetune.GeneratedTrainingExample;
import org.eclipse.deeplearning4j.llm.finetune.OfflineTeacherDataGenerator;
import org.eclipse.deeplearning4j.llm.finetune.ResponseMaskedDatasetBuilder;
import org.eclipse.deeplearning4j.llm.finetune.StudentFineTuningWorkflow;
import org.eclipse.deeplearning4j.llm.finetune.TeacherExampleRequest;
import org.eclipse.deeplearning4j.llm.finetune.TeacherValidationResult;
import org.eclipse.deeplearning4j.llm.finetune.TruncationPolicy;
import org.eclipse.deeplearning4j.llm.generation.GenerationPipeline;
import org.eclipse.deeplearning4j.llm.tokenizer.Tokenizer;
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.linalg.dataset.api.MultiDataSet;
import org.nd4j.linalg.learning.config.Adam;

import java.util.Collections;
import java.util.List;

// 1. Generate validated teacher completions offline
OfflineTeacherDataGenerator generator = new OfflineTeacherDataGenerator(
        OfflineTeacherDataGenerator.fromPipeline(teacherPipeline),
        new CanonicalContextSerializer(),
        Collections.singletonList((req, resp) ->
                resp.contains("{") ? TeacherValidationResult.accept()
                                   : TeacherValidationResult.reject("Expected JSON payload")),
        512
);
List<GeneratedTrainingExample> examples = generator.generateAll(requests);

// 2. Deterministic train / val / test split
DatasetSplit split = new DeterministicDatasetSplitter(DatasetSplitConfig.defaults()).split(examples);

// 3. Build assistant-only loss-masked MultiDataSets (drops oldest turns cleanly if over context limit)
ResponseMaskedDatasetBuilder builder = new ResponseMaskedDatasetBuilder(
        studentTokenizer,
        2048,
        TruncationPolicy.DROP_OLDEST_TURNS,
        false // disallow partially truncated final assistant turns
);
List<MultiDataSet> trainBatches = builder.build(split.getTrain());
List<MultiDataSet> valBatches = builder.build(split.getValidation());

// 4. Fine-tune student (dense or PeftModel LoRA/QLoRA graph) and verify validation loss
StudentFineTuningWorkflow workflow = new StudentFineTuningWorkflow(studentModel, new Adam(1e-4));
workflow.train(trainBatches, 3);
double valLoss = workflow.evaluateLoss(valBatches, "loss");
```

### Online Native Knowledge Distillation (`DistillationTrainer`, ADR 0077)
When both teacher and student fit in memory (or for **EMA Self-Distillation**), `DistillationTrainer` uses three native C++ forward+backward loss ops (`libnd4j`):
- **`distillation_kl_loss`**: `α · T² · KL(softmax(s / T) || softmax(t / T)) + (1 - α) · CE(s, labels)`
- **`feature_distillation_loss`**: `MSE(projection(student_hidden), teacher_hidden)` across mapped intermediate layers
- **`attention_distillation_loss`**: `MSE(student_attn, teacher_attn)` with head-count alignment

---

## 4. Built-In LLM Evaluation Harness (`org.eclipse.deeplearning4j.llm.eval`)

Every post-training method — SFT, QLoRA, RLVR, distillation, or abliteration — should be gated on quantitative metrics. `samediff-llm` ships a complete evaluation framework with zero external Python dependency:

| Component | Classes (`org.eclipse.deeplearning4j.llm.eval.*`) | Purpose |
|---|---|---|
| **Orchestrator** | `EvalRunner`, `EvalConfig`, `EvalResult`, `SampleResult`, `AnswerExtractor` | Runs few-shot or zero-shot benchmark loops against any `TextGenerator` or custom `SampleGenerator`, logging per-sample outputs and JSON reports. |
| **Benchmarks** | `MMLUBenchmark`, `Gsm8kBenchmark`, `ArcBenchmark`, `HellaSwagBenchmark`, `TruthfulQABenchmark`, `WinograndeBenchmark` | Standard reasoning, math, commonsense, and truthfulness evaluations with built-in prompt formatting and answer extraction. |
| **Metrics** | `ExactMatchMetric`, `F1Metric`, `BleuMetric`, `RougeMetric`, `MultipleChoiceAccuracyMetric` | Extensible `EvalMetric` interface for automated scoring. |
| **Quality & PPL** | `PerplexityEvaluator`, `GenerationQualityValidator` | Measures held-out token perplexity and detects repetition/degeneration regressions after quantization, fine-tuning, or abliteration. |
| **Dataset Loaders** | `HuggingFaceDataset`, `JsonlDataset`, `CsvDataset`, `CustomDataset`, `DatasetCache` | Loads local or cached evaluation sets cleanly. |

```java
import org.eclipse.deeplearning4j.llm.eval.EvalConfig;
import org.eclipse.deeplearning4j.llm.eval.EvalResult;
import org.eclipse.deeplearning4j.llm.eval.EvalRunner;
import org.eclipse.deeplearning4j.llm.eval.benchmark.Gsm8kBenchmark;
import org.eclipse.deeplearning4j.llm.eval.benchmark.MMLUBenchmark;

EvalRunner runner = new EvalRunner();
EvalConfig evalCfg = EvalConfig.builder()
        .numFewShot(5)
        .maxSamples(200)
        .logSamples(false)
        .build();

EvalResult mmlu = runner.evaluate(textGenerator, new MMLUBenchmark(), evalCfg);
EvalResult gsm8k = runner.evaluate(textGenerator, new Gsm8kBenchmark(), evalCfg);
System.out.printf("MMLU: %.2f%% | GSM8K: %.2f%%%n", mmlu.getPrimaryScore() * 100, gsm8k.getPrimaryScore() * 100);
```

---

## See Also

- [Fine-Tuning, PEFT & QLoRA Internals](./finetuning-architecture.md)
- [Abliteration & Training-Free Model Editing](./abliteration-and-model-editing.md)
- [PEFT & RL Alignment Reference](../training/peft-and-rl.md)
- [LLM Fine-Tuning Overview](./fine-tuning.md)
- [Knowledge Distillation](./knowledge-distillation.md)
