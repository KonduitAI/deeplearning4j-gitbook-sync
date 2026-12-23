---
title: "Audio (STT / TTS) & Diffusion Generation Walkthrough"
description: "Step-by-step walkthrough of Kokoro-82M & Piper neural TTS, Whisper speech-to-text, and SameDiff image/video diffusion examples"
---

# Audio (STT / TTS) & Diffusion Generation Walkthrough

This walkthrough covers three runnable examples in [`samediff-examples`](https://github.com/eclipse/deeplearning4j-examples/tree/1.0.0-rewrite/samediff-examples) demonstrating DL4J's native JVM audio synthesis (`KokoroTtsModel`, `PiperTtsModel`), automatic speech recognition (`WhisperModel`), and generative diffusion/flow-matching image & video pipelines (`SameDiffImageGenerator`, `SameDiffVideoGenerator`).

```bash
cd deeplearning4j-examples/samediff-examples
```

---

## 1. Neural Text-to-Speech: Kokoro-82M & Piper VITS (`TtsSpeechSynthesisExample`)

**Source:** [`samediff-examples/.../quickstart/modeling/audio/TtsSpeechSynthesisExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/audio/TtsSpeechSynthesisExample.java)

```bash
# Self-contained mode (runs out of the box with a synthetic SameDiff graph)
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.audio.TtsSpeechSynthesisExample"

# With real Kokoro-82M ONNX or .sdz weights and voice pack
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.audio.TtsSpeechSynthesisExample" \
    -Dexample.kokoro.model=/path/to/kokoro-v1.0.onnx \
    -Dexample.kokoro.voices=/path/to/voices
```

### Step-by-Step Breakdown

1. **Apply custom spoken-form and inline IPA pronunciation overrides**:

```java
Map<String, String> glossary = new LinkedHashMap<>();
glossary.put("DL4J", "deep learning for java");
glossary.put("SQL", "sequel");
glossary.put("Kokoro", "/koʊkəɹoʊ/");
PronunciationReplacer replacer = PronunciationReplacer.of(glossary);
String normalized = replacer.apply("DL4J runs Kokoro TTS and SQL pipelines natively on the JVM.");
```

2. **Configure `KokoroTtsModel` (with optional voice-style blending via `KokoroVoicePack#blendStyles`)**:

```java
KokoroTtsModel.Builder builder = KokoroTtsModel.builder()
        .pronunciationReplacer(replacer)
        .defaultVoice("af_heart")
        .defaultLanguage("en-us")
        .sampleRateHz(KokoroTtsModel.DEFAULT_SAMPLE_RATE_HZ)   // 24 kHz
        .outOfRangeBehavior(PcmWavFileWriter.OutOfRangeBehavior.PEAK_NORMALIZE)
        .modelPath(Paths.get(kokoroModelPath))
        .voicesPath(Paths.get(kokoroVoicesPath));

try (KokoroTtsModel kokoro = builder.build()) {
    AudioSynthesisRequest req = new AudioSynthesisRequest(
            UUID.randomUUID(), "Hello from DL4J Kokoro synthesis!", "af_heart", ...);
    // Supports streaming AudioChunk callbacks and direct 16-bit PCM WAV export
}
```

3. **Run Piper VITS synthesis (`PiperTtsModel` + `PiperVoiceConfig`)** with configurable `lengthScale` / `noiseScale`, and **resample output audio** (e.g., 24 kHz → 16 kHz / 22.05 kHz) using `AudioResampler`'s Hann-windowed sinc filter.

> **Training TTS voices:** See [`TtsTrainingPipelineExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/audio/TtsTrainingPipelineExample.java) for end-to-end TTS fine-tuning.

---

## 2. Whisper Speech-to-Text (`WhisperSpeechToTextExample`)

**Source:** [`samediff-examples/.../quickstart/modeling/audio/WhisperSpeechToTextExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/audio/WhisperSpeechToTextExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.modeling.audio.WhisperSpeechToTextExample"
```

### Step-by-Step Breakdown

1. **Download and cache Whisper ONNX weights** (`TINY`, `BASE`, `SMALL`, `MEDIUM`, `LARGE_V2`, `LARGE_V3`, or `TURBO` — cached in `~/.cache/dl4j-whisper-models/`):

```java
WhisperModelDownloader downloader = new WhisperModelDownloader();
DownloadResult downloadResult = downloader.downloadOnnx(WhisperModelSize.TINY);
WhisperConfig config = downloadResult.getConfig();
```

2. **Load audio and extract 80-bin Log-Mel spectrograms**:
   - `AudioLoader` loads raw WAV samples as an `INDArray`.
   - `AudioPreprocessor` handles resampling to 16 kHz, normalization, and pre-emphasis filtering.
   - `WhisperMelSpectrogram` builds the 80-bin × 3000-frame log-Mel tensor expected by the encoder; `AudioFeatureExtractor` provides general MFCC / Mel / log-Mel extraction.
3. **Decode speech with `WhisperModel` + `WhisperTokenizer`** and read text, detected language, and timestamped segments from `WhisperDecoderResult`.

> Also see [`WhisperTranscriptionExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/modeling/audio/WhisperTranscriptionExample.java) for a concise file-transcription workflow.

---

## 3. Image & Video Diffusion / Flow Matching (`DiffusionGenerationExample`)

**Source:** [`samediff-examples/.../quickstart/pipeline/DiffusionGenerationExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/pipeline/DiffusionGenerationExample.java)

```bash
mvn exec:java -Dexec.mainClass="org.nd4j.examples.samediff.quickstart.pipeline.DiffusionGenerationExample"
```

Runs completely self-contained with synthetic SameDiff graphs matching the exact HuggingFace Diffusers / `samediff-pipeline-core` tensor contract:

1. **Step noise schedulers (`ddim`, `euler`, `flow_match`) via `NoiseSchedulerFactory`**:

```java
NoiseScheduler scheduler = NoiseSchedulerFactory.create("flow_match", null);
float[] timesteps = scheduler.setTimesteps(4);
INDArray scaled = scheduler.scaleModelInput(sample, 0);
INDArray next = scheduler.step(predictedNoise, 0, sample);
```

2. **Run latent image diffusion with Classifier-Free Guidance (CFG) and write PNG via `SameDiffImageGenerator`**:

```java
try (SameDiffImageGenerator imageGen = SameDiffImageGenerator.builder()
        .denoiser(denoiserGraph)
        .vaeDecoder(vaeDecoderGraph)
        .scheduler(NoiseSchedulerFactory.create("ddim", null))
        .defaultWidth(512).defaultHeight(512)
        .defaultSteps(20).defaultGuidanceScale(3.5)
        .defaultFormat(ImageFileWriter.Format.PNG)
        .tensorLayout(ImageFileWriter.TensorLayout.NCHW)
        .valueRange(ImageFileWriter.ValueRange.MINUS_ONE_TO_ONE)
        .build()) {

    MediaGenerationRequest req = MediaGenerationRequest.builder()
            .prompt("a sunrise over alpine peaks")
            .negativePrompt("blurry, low contrast")
            .seed(1234L)
            .build();
    GeneratedMediaArtifact artifact = imageGen.generate(req, outDir);
}
```

3. **Run spatio-temporal flow-matching video generation with `SameDiffVideoGenerator`** exporting pure-Java MJPEG `.avi` artifacts (`VideoFileWriter.Format.AVI_MJPEG`) with zero external FFmpeg dependency.

> **Chaining modalities:** See [`MultiModelPipelineExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/samediff-examples/src/main/java/org/nd4j/examples/samediff/quickstart/pipeline/MultiModelPipelineExample.java) for composing multiple SameDiff models inside a single pipeline.

## Next Walkthroughs

- [Model Import Walkthrough (GGUF, SafeTensors, TorchScript, ONNX)](model-import.md)
- [Standalone SDX Runtime & GraalVM Native Image Walkthrough](sdx-mobile-and-native-image.md)
