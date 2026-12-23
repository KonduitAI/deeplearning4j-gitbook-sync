---
title: "LLM, VLM, Tool Calling & Multi-LoRA Serving Walkthrough"
description: "Step-by-step walkthrough of Qwen GGUF generation, SmolDocling VLM, JSON-schema constrained decoding, tool calling, KV cache management, and multi-tenant LoRA serving"
---

# LLM, VLM, Tool Calling & Multi-LoRA Serving Walkthrough

This walkthrough covers five runnable examples in [`samediff-examples`](https://github.com/eclipse/deeplearning4j-examples/tree/1.0.0-rewrite/samediff-examples) spanning end-to-end LLM text generation, Vision-Language document understanding, constrained JSON/tool calling, paged & compressed KV caches, and multi-tenant Punica-style SGMV LoRA serving.

```bash
cd deeplearning4j-examples/samediff-examples
```

> **Package note:** New generative AI modules (`samediff-llm`, `samediff-vlm`, `samediff-audio`, `samediff-pipeline-core`) live under `org.eclipse.deeplearning4j.*`, while core SameDiff/ND4J classes use `org.nd4j.*`.

---

## 1. End-to-End Qwen GGUF Text Generation (`QwenTextGenerationExample`)

**Source:** [`samediff-examples/.../quickstart/modeling/llm/QwenTextGenerationExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/llm/QwenTextGenerationExample.java)

```bash
# CPU
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.llm.QwenTextGenerationExample"

# NVIDIA CUDA 12.9 (or -Dnd4j.backend=nd4j-vulkan-platform / nd4j-metal)
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.llm.QwenTextGenerationExample" \
    -Dnd4j.backend=nd4j-cuda-12.9-platform
```

### Step-by-Step Breakdown

1. **Download a quantized GGUF model** (cached in `~/.cache/dl4j-llm-models/`, override with `-Dllm.model.cache.dir=/path`):

```java
DownloadResult downloadResult = LLMModelDownloader.download(LLMModel.QWEN35_0_8B, QuantType.Q4_K_M);
File ggufFile = downloadResult.getModelFile();
```

2. **Import the GGUF file into a SameDiff graph and load the native Rust-backed HuggingFace tokenizer**:

```java
SameDiff model = GGMLModelImport.importModel(ggufFile, ConversionOptions.forInference());
Tokenizer tokenizer = HuggingFaceTokenizer.fromDirectory(ggufFile.getParentFile());
```

3. **Run greedy or stochastic text generation via `GenerationPipeline`**:

```java
GenerationPipelineConfig config = GenerationPipelineConfig.builder()
        .decoder(model)
        .tokenizer(tokenizer)
        .samplingConfig(SamplingConfig.greedy())   // or SamplingConfig.builder().temperature(0.8).topK(40).topP(0.9).repetitionPenalty(1.1).doSample(true).build()
        .maxNewTokens(50)
        .graphOptimizerEnabled(true)
        .build();

try (GenerationPipeline pipeline = GenerationPipeline.create(config)) {
    GenerationResult result = pipeline.generate("The capital of France is");
    System.out.printf("Generated (%d tokens, %.1f tok/s): %s%n",
            result.getGeneratedTokenCount(), result.getTokensPerSecond(), result.getText());
}
```

4. **Format multi-turn chats with `ChatTemplate.Message`**:

```java
List<ChatTemplate.Message> messages = Arrays.asList(
        ChatTemplate.Message.system("You are a helpful AI assistant. Answer concisely."),
        ChatTemplate.Message.user("What are the three laws of thermodynamics? List them briefly.")
);
```

---

## 2. Constrained JSON Schema Decoding & Tool Calling (`ConstrainedJsonAndToolCallingExample`)

**Source:** [`samediff-examples/.../advanced/generation/ConstrainedJsonAndToolCallingExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/ConstrainedJsonAndToolCallingExample.java)

This self-contained example requires **no model download** and exercises every layer of DL4J's structured-output and agentic tool-use stack:

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.generation.ConstrainedJsonAndToolCallingExample"
```

### Step-by-Step Breakdown

1. **Force token-level JSON Schema compliance with `JsonSchemaConstraint` + `ConstraintMasker`** (invalid tokens are masked to `-Infinity` before sampling):

```java
JsonSchemaConstraint schemaConstraint = JsonSchemaConstraint.fromJson(personSchemaJson);
ConstraintMasker masker = new ConstraintMasker(schemaConstraint, vocab.length);

float[] masked = masker.maskLogits(rawLogits, eosId, idToPiece);
int picked = argmax(masked);
masker.tokenEmitted(picked, idToPiece);
```

2. **Restrict tool names via `ConstraintConfig.toolCall(...)`**:

```java
ConstraintConfig toolCfg = ConstraintConfig.toolCall("get_weather", "search_docs");
TextConstraint toolConstraint = toolCfg.buildConstraint();
boolean ok = toolConstraint.isAccepting("{\"tool\": \"get_weather\", \"args\": {\"city\": \"Tokyo\"}}");
```

3. **Parse XML/JSON tool invocations and validate arguments against JSON Schema**:

```java
ToolCallParser.ParseResult parsed = ToolCallParser.parse(
        modelResponse, Collections.singletonList(weatherTool), ToolCallParser.Protocol.XML);
for (ChatTemplate.ToolCall call : parsed.getToolCalls()) {
    List<String> errors = ToolSchemaValidator.validateArguments(weatherTool, call.getArguments());
}
```

4. **Render family-accurate chat and thinking templates** (`FamilyChatTemplates` for Qwen, DeepSeek, GLM, and MuseGlimmer).

---

## 3. Advanced KV Cache Management (`KVCacheManagementExample`)

**Source:** [`samediff-examples/.../advanced/generation/KVCacheManagementExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/KVCacheManagementExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.generation.KVCacheManagementExample"
```

Runs completely self-contained and walks through six KV-cache subsystems:

1. **`PagedKVCache` + Copy-on-Write Prefix Sharing + Rollback:**

```java
try (PagedKVCache cache = new PagedKVCache(
        maxBatch, maxSeqLen, numKvHeads, headDim, blockSize, DataType.FLOAT, 1.25)) {
    cache.append(0, keysA, valsA);
    int registered = cache.registerPrefixBlocks(0, promptA);

    // Sequence 1 reuses all matching full prefix blocks from sequence 0 without recomputing prefill
    int attached = cache.attachCachedPrefix(1, promptB);
    cache.append(1, suffixKeys, suffixVals);

    // Rewind rejected draft tokens during speculative decoding
    cache.rollbackSequence(1, 17);
}
```

2. **Active-tier INT8 quantization** (`new PagedKVCache(..., QuantizedPagedKVCache.QuantFormat.INT8)` — prints exact byte savings and compression ratio).
3. **`RadixPrefixCache`**: cross-request radix trie with global LRU eviction and disk persistence for shared system prompts.
4. **`TurboQuantCodebook`**: Lloyd-Max Gaussian scalar quantizer codebooks across bit-widths.
5. **Eviction policies**: `StreamingLLMEvictionPolicy` (attention sinks + sliding window) and `H2OEvictionPolicy` (Heavy-Hitter Oracle).
6. **`KVCacheCheckpointManager`** (branching/resuming KV state) and **`MLAKVCache`** (DeepSeek-V2 shared compressed latent KV cache).

---

## 4. Multi-Tenant LoRA Serving with SGMV (`MultiLoraServingExample`)

**Source:** [`samediff-examples/.../advanced/generation/MultiLoraServingExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/advanced/generation/MultiLoraServingExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.advanced.generation.MultiLoraServingExample"
```

Demonstrates serving heterogeneous mixed-rank LoRA adapters (rank 2, rank 4, rank 8) alongside base-only (`null`) requests in a **single batched forward pass** without rank padding or weight swapping:

```java
try (MultiLoraAdapterRegistry registry = new MultiLoraAdapterRegistry()) {
    MultiLoraAdapterRegistry.LoraAdapter tenantA = MultiLoraAdapterRegistry.LoraAdapter
            .builder("tenant-legal", 4, 8.0f)
            .projection("blk.0.attn_q", loraA, loraB)
            .lmHead(lmA, lmB)
            .build();
    registry.register(tenantA);

    String[] batchAdapterIds = {"tenant-legal", "tenant-medical", null, "tenant-legal", "tenant-code", null};
    MultiLoraSgmv.SgmvStepStats stats = MultiLoraSgmv.applyProjectionInPlace(
            hiddenStates, sgmvOutput, batchAdapterIds.length, batchAdapterIds, registry, "blk.0.attn_q");
}
```

The example verifies bit-accurate parity against independent per-row matmuls and prints `zeroPadWorkSaved` and `paddingSavingsRatio`.

---

## 5. Vision-Language Document Understanding (`SmolDoclingVLMExample`)

**Source:** [`samediff-examples/.../quickstart/modeling/vlm/SmolDoclingVLMExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/vlm/SmolDoclingVLMExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.vlm.SmolDoclingVLMExample" \
    -Dnd4j.backend=nd4j-cuda-12.9-platform
```

Walks through the 4-component multimodal pipeline:
1. Download SigLIP vision encoder, token embedder, SmolLM2 decoder, tokenizer, and preprocessor config via `VLMModelDownloader`.
2. Import ONNX components into SameDiff with automatic `.sdz` disk caching (`OnnxModelCache`).
3. Tile and normalize a document image (`VLMImagePreprocessor` + `ImageTiler`), run `VisionEncoder` with `pixel_values` + `pixel_attention_mask`, splice embeddings with `EmbeddingMerger`, and decode structured markdown/DocTags via `GenerationPipeline`.

---

## More LLM & VLM Examples in `samediff-examples`

| Class | Focus |
|-------|-------|
| `quickstart.modeling.llm.StructuredExtractionExample` | End-to-end typed structured extraction from text |
| `quickstart.modeling.llm.QuantizationPerplexityComparisonExample` | Measuring perplexity across GGUF quantization levels |
| `quickstart.modeling.llm.LLMGraphOptimizerExample` | Applying horizontal/vertical fusion passes to imported LLM graphs |
| `quickstart.modeling.vlm.SmolDoclingPdfToMarkdownExample` | Multi-page PDF → Markdown conversion with SmolDocling |
| `quickstart.modeling.vlm.VideoVLMExample` | Multi-frame video understanding with VLMs |
| `advanced.generation.ContinuousBatchingExample` | Iteration-level continuous batching scheduler |
| `advanced.generation.SpeculativeDecodingExample` / `DraftModelSpeculativeDecodingExample` / `MtpSpeculativeDecodingExample` | Draft-model and Multi-Token Prediction (MTP) speculative decoding |
| `advanced.generation.GenerationSessionContinuationExample` | Resuming multi-turn generation sessions cleanly |
| `advanced.evaluation.LLMEvalBenchmarkExample` | Benchmarking accuracy and tok/s across configurations |

## Next Walkthroughs

- [LLM Fine-Tuning, PEFT & RL Alignment Walkthrough](llm-finetuning-and-peft.md)
- [Audio (STT / TTS) & Diffusion Generation Walkthrough](audio-and-diffusion.md)
