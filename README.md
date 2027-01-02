---
title: "Eclipse Deeplearning4j"
description: "Comprehensive documentation for Eclipse Deeplearning4j 1.0.0-rewrite — SameDiff, DSP, ND4J, multi-backend hardware acceleration, LLM/VLM/Audio/Diffusion, Model Import, DataVec, and Classic DL4J"
---

# Eclipse Deeplearning4j

Eclipse Deeplearning4j (1.0.0-rewrite) is an open-source deep learning and scientific computing framework for the JVM. In 1.0.0-rewrite, **SameDiff** — powered by the **Dynamic Shape Plan (DSP)** execution engine and **ND4J** — is the primary API for building, importing, training, and deploying neural networks across CPUs (x86_64/ARM64), NVIDIA CUDA GPUs, cross-vendor Vulkan GPUs (NVIDIA, AMD, Intel, Broadcom V3D, mobile, MoltenVK), Apple Silicon Metal/MLX, Intel Level Zero, AMD ROCm (ZLUDA), Google Cloud TPUs, and Qualcomm Hexagon NPUs.

> **SameDiff vs. Classic DL4J (`MultiLayerNetwork` / `ComputationGraph`):** New projects — especially custom architectures, transformers/LLMs/VLMs, model imports, and DSP-accelerated serving — should start with **[SameDiff](docs/1.0-rewrite/nd4j/samediff/quickstart.md)**. Existing `MultiLayerNetwork` / `ComputationGraph` users can follow the **[Classic DL4J → SameDiff Migration Guide](docs/1.0-rewrite/migration/dl4j-to-samediff.md)** and **[Namespace Migration Guide](docs/1.0-rewrite/migration/namespace-migration.md)** (including the upcoming post-alpha full-project renamespacing to `org.eclipse.deeplearning4j`).
>
> **Alpha Performance & Backend Testing Disclaimer (`1.0.0-rewrite-alpha2`):** The `1.0.0-rewrite-alpha2` release is an early preview focused on architecture, correctness, and packaging — **performance optimization is still actively underway**, so alpha throughput, latency, and cold-start compilation times should not be treated as representative of final release performance. In addition, testing so far has focused primarily on **NVIDIA CUDA**, **Vulkan**, **Android**, **Intel x86_64 CPUs**, and **ARM64 CPUs**. Other backends — including **Apple Metal / MPS / MLX (macOS & iOS)**, **AMD ROCm / ZLUDA**, **Intel Level Zero**, **Google Cloud TPU**, and **Qualcomm Hexagon** — are **untested or experimental** in this alpha even where CI builds or packages artifacts for them. See the [Release Notes](docs/1.0-rewrite/release-notes/1.0.0-rewrite.md) and [Hardware Backends](docs/1.0-rewrite/nd4j/backends/hardware-backends.md) for current backend status.

## Upgrading from 1.0.0-M2.1 or Classic DL4J?

If you are coming from `1.0.0-M2.1` (or earlier) and wondering why Maven `groupId`s, backend classifiers, or API entry points changed, start with these migration guides:

- **[Namespace Migration (`org.nd4j` / `org.datavec` / `org.deeplearning4j` → `org.eclipse.deeplearning4j`)](docs/1.0-rewrite/migration/namespace-migration.md)** — how to migrate Maven/Gradle `groupId`s now for `1.0.0-rewrite-alpha2`, plus the announcement and prep checklist for the **upcoming full-project Java package renamespacing after the alpha release**
- **[Migrating from Classic DL4J (`MultiLayerNetwork` / `ComputationGraph`) to SameDiff](docs/1.0-rewrite/migration/dl4j-to-samediff.md)** — convert existing trained models with `toSameDiff()` or rewrite MLP, CNN, DAG, and RNN models natively in SameDiff to unlock DSP
- **[Backend Classifiers & `-compile` Variants](docs/1.0-rewrite/nd4j/backends/classifiers.md)** — how `nd4j-*` artifacts, `<os>-<arch>` classifiers, `-Djavacpp.platform.extension`, and `-compile` vs. base work on every backend

## Getting Started

New to Deeplearning4j 1.0.0-rewrite? Start here:

- **[SameDiff Quickstart](docs/1.0-rewrite/nd4j/samediff/quickstart.md)** — *(Recommended)* build, train, save, and run a DSP-compiled neural network in 10 minutes
- **[Ecosystem Overview](docs/1.0-rewrite/core-concepts/ecosystem-overview.md)** — understand how SameDiff, DSP, ND4J, Model Import, DataVec, and Classic DL4J fit together
- **[Maven Setup](docs/1.0-rewrite/config/maven.md)** — add `nd4j-api` + a hardware backend (CPU, CUDA, Vulkan, Metal, etc.) to your project
- **[Backend Classifiers & `-compile` Variants](docs/1.0-rewrite/nd4j/backends/classifiers.md)** & **[Hardware Backends](docs/1.0-rewrite/nd4j/backends/hardware-backends.md)** — choose the right backend and classifier for your silicon
- **[Examples Walkthroughs](docs/1.0-rewrite/deeplearning4j/examples-tour.md)** — step-by-step runnable walkthroughs for SameDiff/DSP, LLM/VLM/Multi-LoRA, PEFT/RL, Audio/Diffusion, Model Import, and SDX/GraalVM
- **[Beginners Guide](docs/1.0-rewrite/deeplearning4j/beginners.md)** — learning roadmap (SameDiff + classic DL4J starter path)

## The Ecosystem

| Library | Purpose | Start Here |
|---------|---------|------------|
| **SameDiff** *(Primary API)* | Symbolic computation graphs, autodiff, custom architectures, training, and DSP inference | [Quickstart](docs/1.0-rewrite/nd4j/samediff/quickstart.md) · [Overview](docs/1.0-rewrite/nd4j/samediff/overview.md) · [Op Coverage](docs/1.0-rewrite/nd4j/samediff/op-coverage.md) |
| **DSP & Hardware Backends** | Dynamic Shape Plans, KernelSpec lowering, CUDA, Vulkan meta-backend, Metal/MLX, Level Zero, ZLUDA, CPU, TPU, Hexagon | [DSP Overview](docs/1.0-rewrite/nd4j/samediff/dsp-framework.md) · [Hardware Backends](docs/1.0-rewrite/nd4j/backends/hardware-backends.md) |
| **SDX Runtime (Mobile, C ABI, AOT & WebGPU)** | Portable C ABI (`dsp_runtime_c.h`), native LLM sessions with L1/L3 KV prefix caching, offline AOT bundles, Android/iOS, 6-language bindings, and browser WebGPU/WASM | [SDX Overview & Guide](docs/1.0-rewrite/nd4j/samediff/sdx-mobile-aot.md) · [WebGPU & WASM](docs/1.0-rewrite/nd4j/samediff/sdx-webgpu-wasm.md) · [Walkthrough](docs/1.0-rewrite/examples/sdx-mobile-and-native-image.md) |
| **ND4J** | N-dimensional array library (`INDArray`, NumPy for Java) | [Quickstart](docs/1.0-rewrite/nd4j/quickstart.md) · [Overview](docs/1.0-rewrite/nd4j/overview.md) |
| **LLM, VLM, Audio & Diffusion** | Generation, Multi-LoRA, KV caches, Kokoro/Piper TTS, Whisper, diffusion, PEFT/RL | [Overview](docs/1.0-rewrite/deeplearning4j/llm/overview.md) |
| **Model Import** | Import models from GGUF, SafeTensors, TorchScript, ONNX, TensorFlow, Keras into SameDiff | [Overview](docs/1.0-rewrite/model-import/overview.md) |
| **DataVec** | Data loading, transformation, and ETL | [Overview](docs/1.0-rewrite/datavec/overview.md) |
| **Classic DL4J Layer API** | Legacy `MultiLayerNetwork` / `ComputationGraph` builders (with `toSameDiff()` migration) | [Classic Quickstart](docs/1.0-rewrite/deeplearning4j/quickstart.md) |
| **OmniHub** | Pretrained model registry | [Overview](docs/1.0-rewrite/omnihub/overview.md) |
| **Python4J** | Python interop from Java via CPython embedding | [Overview](docs/1.0-rewrite/python4j/overview.md) |

## Core Concepts

Before diving into specific libraries, review the foundational concepts:

- [Tensors and NDArrays](docs/1.0-rewrite/core-concepts/tensors-and-ndarrays.md) — the fundamental data structure
- [Data Pipelines](docs/1.0-rewrite/core-concepts/data-pipelines.md) — loading and transforming data for training
- [Neural Network Fundamentals](docs/1.0-rewrite/core-concepts/neural-net-fundamentals.md) — layers, activations, loss functions
- [The Training Loop](docs/1.0-rewrite/core-concepts/training-loop.md) — how training works end-to-end
- [Evaluation](docs/1.0-rewrite/core-concepts/evaluation.md) — measuring model performance
- [Memory and Workspaces](docs/1.0-rewrite/core-concepts/memory-and-workspaces.md) — off-heap memory management
- [Memory Pools, Multi-Device Failover & DSP Lifecycle](docs/1.0-rewrite/core-concepts/memory-pools-failover-and-dsp-lifecycle.md) — `CudaMemoryPool` / `VulkanMemoryPool`, P2P & non-peer failover, and DSP Tier 1–3 plan memory

## Quick Links

| Task | Page |
|------|------|
| Build & train your first model (SameDiff) | [SameDiff Quickstart](docs/1.0-rewrite/nd4j/samediff/quickstart.md) |
| Migrate namespaces (`org.nd4j`/`org.datavec` → `org.eclipse.deeplearning4j`) | [Namespace Migration Guide](docs/1.0-rewrite/migration/namespace-migration.md) |
| Migrate classic `MultiLayerNetwork` / `ComputationGraph` to SameDiff | [DL4J → SameDiff Migration Guide](docs/1.0-rewrite/migration/dl4j-to-samediff.md) |
| Configure Maven/Gradle dependencies | [Maven Setup](docs/1.0-rewrite/config/maven.md) |
| Choose a backend & classifier (`-compile` vs. base) | [Backend Classifiers](docs/1.0-rewrite/nd4j/backends/classifiers.md) · [Hardware Backends](docs/1.0-rewrite/nd4j/backends/hardware-backends.md) |
| Understand DSP compilation, caching & replay | [DSP Framework Overview](docs/1.0-rewrite/nd4j/samediff/dsp-framework.md) |
| Check op coverage (native ops vs. DSP / KernelSpec lanes) | [Operation Coverage](docs/1.0-rewrite/nd4j/samediff/op-coverage.md) |
| Side-load custom ops, tuning packs, rewrites & policies | [KernelSpec Side-Loader, Tuning Packs & Rewrites](docs/1.0-rewrite/nd4j/samediff/kernelspec-sideloader-and-tuning-packs.md) |
| Deploy portable AOT / mobile / non-JVM models (SDX) | [SDX Runtime (C ABI, Mobile & AOT)](docs/1.0-rewrite/nd4j/samediff/sdx-mobile-aot.md) |
| Run SameDiff & GGUF models in the browser (WebGPU + WASM) | [SDX WebGPU & WebAssembly Runtime](docs/1.0-rewrite/nd4j/samediff/sdx-webgpu-wasm.md) |
| Run LLMs, VLMs, TTS/STT, or Diffusion | [LLM & VLM Stack](docs/1.0-rewrite/deeplearning4j/llm/overview.md) · [Audio & Diffusion](docs/1.0-rewrite/deeplearning4j/llm/audio-and-diffusion.md) |
| Abliterate & fine-tune a HuggingFace SLM with DSP | [SLM Abliteration & Fine-Tuning (HuggingFace + DSP)](docs/1.0-rewrite/examples/slm-huggingface-abliteration-and-finetuning.md) |
| Import GGUF, SafeTensors, TorchScript, ONNX, or TF | [Model Import Overview](docs/1.0-rewrite/model-import/overview.md) |
| Use the classic `MultiLayerNetwork` API | [Classic DL4J Quickstart](docs/1.0-rewrite/deeplearning4j/quickstart.md) |
| Debug memory issues | [Memory Configuration](docs/1.0-rewrite/config/memory.md) |
| Call Python from Java | [Python4J](docs/1.0-rewrite/python4j/overview.md) |

## Versions

This branch documents the **Eclipse Deeplearning4j `1.0.0-rewrite`** release line. **`1.0.0-rewrite-alpha2` is now published on Maven Central** (`org.eclipse.deeplearning4j`), and the [`deeplearning4j-examples`](https://github.com/deeplearning4j/deeplearning4j-examples) `master` branch targets `1.0.0-rewrite-alpha2` (with legacy `1.0.0-M2.1` examples preserved on the [`1.0.0-M2.1`](https://github.com/deeplearning4j/deeplearning4j-examples/tree/1.0.0-M2.1) branch).

| Version | Status | Docs |
|---------|--------|------|
| **1.0.0-rewrite-alpha2** | **Published on Maven Central**; current branch | You are here — see the [release notes](docs/1.0-rewrite/release-notes/1.0.0-rewrite.md) and [Maven setup](docs/1.0-rewrite/config/maven.md) |
| 1.0.0-SNAPSHOT | Optional nightly development artifacts for the rewrite line | [Snapshot setup](docs/1.0-rewrite/config/snapshots.md) |
| 1.0.0-M2.1 | Previous stable documentation line | [Release notes](docs/1.0-rewrite/release-notes/1.0.0-m2.1.md) |
| 1.0.0-M1.1 | Previous | [View docs](https://deeplearning4j.konduit.ai/v/en-1.0.0-m1.1/) |
| 1.0.0-M1 | Previous | [View docs](https://deeplearning4j.konduit.ai/v/en-1.0.0-m1/) |
| 1.0.0-beta7 | Legacy | [View docs](https://deeplearning4j.konduit.ai/v/en-1.0.0-beta7/) |
| 1.0.0-beta6 | Legacy | [View docs](https://deeplearning4j.konduit.ai/v/en-1.0.0-beta6/) |

## Built on DL4J & Commercial Support

- **[Kompile](https://www.getkompile.com/)** — Open-core federated agent runtime, reasoning knowledge graphs, and local model platform powered by Eclipse Deeplearning4j & SameDiff ([Documentation](https://docs.getkompile.com/) · [Managed Cloud & On-Premise](https://www.getkompile.com/#contacts)).
- **[Konduit](https://www.konduit.ai/)** — Commercial support, AI runtime engineering, custom hardware kernels, and custom AI systems built on Kompile ([DL4J & Runtime Consulting](https://www.konduit.ai/dl4j-consulting)).
