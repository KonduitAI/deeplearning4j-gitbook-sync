---
title: Audio (STT / TTS) & Diffusion Media Generation
description: Whisper speech-to-text, Kokoro-82M & Piper VITS neural text-to-speech, pronunciation & resampling utilities, and SameDiff diffusion image/video generation pipelines.
---

# Audio (STT / TTS) & Diffusion Media Generation

Deeplearning4j `1.0.0-rewrite` ships end-to-end audio processing (`samediff-audio`) and latent diffusion / flow-matching media generation (`samediff-pipeline-core`) running natively on SameDiff and DSP.

## 1. Speech-to-Text & Neural Text-to-Speech (`samediff-audio`)

Add `org.eclipse.deeplearning4j:samediff-audio` alongside your ND4J backend.

### Whisper Speech-to-Text
- `WhisperModel`, `WhisperConfig`, `WhisperTokenizer`, and `AudioPreprocessing` load Whisper checkpoints, compute log-mel spectrograms, and run autoregressive transcription on the JVM. See `WhisperSpeechToTextExample` in `samediff-examples`.

### Kokoro-82M & Piper VITS Text-to-Speech
- **`KokoroTtsModel`** (`org.eclipse.deeplearning4j.audio.synthesis.KokoroTtsModel`): Supports streaming chunk callbacks (`synthesizeStreaming(request, chunkConsumer)`), full WAV file export (`generate(request, outputDir)` returning `GeneratedAudioFile`), voice style embeddings and voice blending via `KokoroVoicePack.blendStyles(voiceA, voiceB, ratio, tokenCount)`, and `KokoroTokenizer`.
- **`PiperTtsModel`** (`org.eclipse.deeplearning4j.audio.synthesis.PiperTtsModel`): Runs Piper VITS `.onnx`/SameDiff graphs with `PiperVoiceConfig` JSON configs, `Phonemizer` pipelines, and `PcmWavFileWriter` peak normalization.
- **`PronunciationReplacer`**: Normalizes acronyms, domain terms, and inline IPA overrides (e.g., `"Kokoro" -> "/koʊkəɹoʊ/"`) prior to phonemization.
- **`AudioResampler`**: High-quality sinc resampling across sample rates (e.g., 24 kHz Kokoro output → 16 kHz telephony/ASR input).
- **TTS Fine-Tuning**: `TtsTrainingPipelineExample` demonstrates live SameDiff acoustic training with LoRA adapters and merge-and-export.

See `TtsSpeechSynthesisExample` and `TtsTrainingPipelineExample` in `samediff-examples` for complete runnable code.

---

## 2. Diffusion & Flow-Matching Image/Video Generation (`samediff-pipeline-core`)

`samediff-pipeline-core` provides executable image and video diffusion pipelines backed by SameDiff graphs:

### Noise Schedulers (`NoiseSchedulerFactory`)
- **`DdimScheduler`** (`"ddim"`, `"ddpm"`, `"pndm"`, `"lms"`)
- **`EulerDiscreteScheduler`** (`"euler"`)
- **`FlowMatchEulerScheduler`** (`"flow_match"`, `"rectified"`)

All implement `NoiseScheduler` (`setTimesteps(int)`, `initialNoiseSigma()`, `scaleModelInput(sample, stepIndex)`, `step(modelOutput, stepIndex, sample)`).

### Image & Video Generators
- **`SameDiffImageGenerator`**: Supports both single-shot image graphs and multi-component latent diffusion (`textEncoder` + UNet/DiT `denoiser` with Classifier-Free Guidance + `vaeDecoder`), writing PNG/JPEG artifacts via `ImageFileWriter` and returning `GeneratedMediaArtifact`.
- **`SameDiffVideoGenerator`**: Supports spatio-temporal video diffusion / flow-matching (`[B, C, T, H, W]` or `[B, T, C, H, W]` latents), writing pure-Java MJPEG `.avi` or `.mp4` files via `VideoFileWriter`.
- **`MediaGenerationRequest`**: Immutable request builder carrying `prompt`, `negativePrompt`, `width`, `height`, `numFrames`, `fps`, `numInferenceSteps`, `guidanceScale`, `seed`, and conditioning media paths.

See `DiffusionGenerationExample` in `samediff-examples` for a self-contained runnable example covering all three schedulers, PNG image generation, and MJPEG `.avi` video generation.
