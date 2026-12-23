---
title: Advanced Serving, KV Cache, Tool Calling, Pipelines & VLM
description: Multi-LoRA SGMV serving, structured JSON & tool-call parsing/validation, family chat templates, advanced KV caches, multi-model entity resolution pipelines, and VLM fine-tuning/benchmarks.
---

# Advanced Serving, KV Cache, Tool Calling, Pipelines & VLM

Beyond single-stream `GenerationPipeline` decoding (covered in [LLM Inference and Serving](inference-and-serving.md)), `samediff-llm` and `samediff-vlm` provide production building blocks for multi-tenant serving, structured tool execution, long-context KV cache management, multi-stage pipelines, and VLM training/evaluation.

## 1. Multi-LoRA Serving & Continuous Batching

- **`MultiLoraAdapterRegistry`** (`org.eclipse.deeplearning4j.llm.generation.batch`): Registers heterogeneous mixed-rank LoRA adapters per tenant (`register(adapterId, weights)`) with versioned tracking.
- **`MultiLoraSgmv`**: Segmented Gather Matrix-Vector multiplication (`applyProjectionInPlace`, `applyLmHeadInPlace`) that batches mixed-tenant rows in a single step with zero-pad FLOP savings (`SgmvStepStats.getZeroPadWorkSaved()`, `getPaddingSavingsRatio()`), skipping base-only lanes with zero allocations.
- **`ContinuousBatchConfig` & `ContinuousBatchScheduler`**: Configures `maxStreams`, `maxContextLength`, `blockSize`, `prefillChunkSize`, `bucketBatchSizes`, prefix sharing, KV preemption/host swap, and N-gram speculation.

See `MultiLoraServingExample` and `ContinuousBatchingExample` in `samediff-examples`.

## 2. Constrained JSON, Tool Calling & Family Chat Templates

- **`JsonSchemaConstraint` & `ConstraintMasker`**: Token-level logit masking guaranteeing valid JSON matching a JSON Schema, with prefix trie caching.
- **`ToolCallConstraint`**: Restricts emitted tool invocations to an allow-list of declared function names.
- **`ToolCallParser` & `ToolSchemaValidator`**: Schema-aware, fail-closed tool-call parser supporting `Protocol.JSON`, `Protocol.XML` (Qwen 3.5/4 `<tool_call><function=...>`), `Protocol.LFM_NATIVE`, and `Protocol.GEMMA`, paired with `ToolSchemaValidator.validateArguments(ChatTemplate.Tool, Map)` for argument validation.
- **`FamilyChatTemplates`**: Model-family prompt formatters (`qwen4()`, `deepseek()`, `glm()`, etc.) with `FamilyMessage` and `FamilyChatOptions` (including thinking-trace toggles).

See `ConstrainedJsonAndToolCallingExample` in `samediff-examples`.

## 3. Advanced KV Cache Subsystems (`org.eclipse.deeplearning4j.llm.generation.kvcache`)

| Component | Purpose |
|---|---|
| `PagedKVCache` | vLLM-style physical block tables, O(1) ref-counted copy-on-write prefix sharing (`registerPrefixBlocks` / `attachCachedPrefix`), speculative `rollbackSequence`, host swap offload, and active-tier quantization (`QuantizedPagedKVCache.QuantFormat`: `INT8`, `FP8_E4M3`, `FP8_E5M2`, `INT4`) |
| `RadixPrefixCache` | Cross-request radix trie prefix cache with global LRU eviction and disk persistence (`saveToDisk` / `loadFromDisk`) |
| `TurboQuantCodebook` | Lloyd-Max optimal Gaussian scalar quantizer codebooks (Stage 1 of TurboQuant) across 2/3/4-bit widths |
| `StreamingLLMEvictionPolicy` / `H2OEvictionPolicy` | Attention-sink + sliding-window eviction (StreamingLLM) and cumulative attention score Heavy-Hitter Oracle (H2O) eviction |
| `KVCacheCheckpointManager` / `KVCacheCheckpoint` | In-memory & on-disk KV snapshots with FIFO eviction for branching conversations and tool-call resumption |
| `MLAKVCache` | DeepSeek-V2 style Multi-head Latent Attention shared compressed latent KV cache |

See `KVCacheManagementExample` in `samediff-examples`.

## 4. Multi-Model Pipelines & Cross-Document Entity Resolution

- **`ModelType`**: Built-in task roles (`SUMMARIZER`, `CLASSIFIER`, `SORTER`, `RELATION_EXTRACTOR`, `LANGUAGE_DETECTOR`, `NER_MODEL`) with prompt rendering and structured output parsing.
- **`PipelineStage` & `MultiModelPipelineConfig`**: Chains multiple specialized models with stage-to-stage input routing and per-stage memory release.
- **`EntityStore`**: Cross-document entity resolution using `PersonResolutionStrategy`, `OrganizationResolutionStrategy`, and `LocationResolutionStrategy`.

See `MultiModelPipelineExample` in `samediff-examples`.

## 5. VLM Fine-Tuning & Evaluation Benchmarks (`samediff-vlm`)

- **`ImageTiler`**: Adaptive high-resolution document/image tiling into fixed-size tiles plus a global context frame.
- **`VlmFineTuneConfig` / `VlmTrainingConfig` / `VlmTrainingPipeline`**: Freezes vision encoder variables, attaches decoder LoRA adapters, trains, and merges adapters for deployment (`mergeAndExport`).
- **Benchmarks & Metrics**: `DocVQABenchmark` (`AnlsMetric`), `ChartQABenchmark` (`RelaxedAccuracyMetric`), `TextVQABenchmark` (`VqaAccuracyMetric`), and `PopeBenchmark` (hallucination F1).

See `VlmTrainingAndEvalExample`, `SmolDoclingVLMExample`, and `SmolDoclingPdfToMarkdownExample` in `samediff-examples`.
