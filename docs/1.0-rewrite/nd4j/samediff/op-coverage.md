---
title: "Operation Coverage: Native Ops vs. DSP & KernelSpec Lanes"
description: "Complete overview of the ~1,115 native operations in Deeplearning4j 1.0.0-rewrite, how native libnd4j ops relate to DSP KernelSpec lowering and vendor delegation lanes, per-lane coverage numbers, and how to query live catalog coverage"
---

# Operation Coverage: Native Ops vs. DSP & KernelSpec Lanes

Deeplearning4j `1.0.0-rewrite` ships **~1,115 registered native operations** in `libnd4j` spanning core tensor math, linear algebra, CNNs/RNNs, modern LLM/VLM attention and state-space models, quantized/PEFT training, sparse linear algebra, signal/audio processing, and image transforms.

Understanding how those operations execute requires separating **three layers**:

1. **Native Ops (`libnd4j`):** The complete catalog of ~1,115 registered C++ operations (`OpRegistrator` declarable ops + legacy op families). Native ops define the authoritative numerical semantics of the library.
2. **KernelSpec-Backed DSP Lowering Lanes (`~789` KernelSpec rows):** Operations specified once in `libnd4j`'s central **KernelSpec IR** (`libnd4j/include/graph/kernelspec/`) so DSP's Meta Emitter can fuse and compile them across **Triton**, **NVRTC**, **PTX**, **Vulkan SPIR-V**, **CPU MLIR**, **Level Zero SPIR-V**, **Apple MLX**, **StableHLO (TPU)**, and **Hexagon**.
3. **Graph & Eager Vendor Delegation Lanes:** Translating ops and subgraphs directly into vendor accelerator libraries — **OpenVINO**, **oneDNN Graph**, **oneDNN**, **cuDNN**, **cuSOLVER**, **MIOpen**, **ARM Compute Library (ACL)**, **Android NNAPI**, and **Apple Accelerate / MPS**.

> **Coverage rule:** A lane is only counted as covering an op when that compiler or library **directly compiles or translates the op itself** — falling back to a native `libnd4j` op is **not** counted as lane coverage.
>
> **Alpha testing note:** Compiler-table coverage tells you what a lane can lower or emit; hardware validation in `1.0.0-rewrite-alpha2` has focused primarily on **NVIDIA CUDA**, **Vulkan**, **Android**, **Intel x86_64 CPUs**, and **ARM64 CPUs** (backends such as Apple Metal/MLX, ZLUDA/ROCm, Level Zero, TPU, and Hexagon remain untested on real hardware in this alpha). See [Hardware Backends](../backends/hardware-backends.md).

---

## 1. What Operations Are in the Library

Operations are exposed through `SameDiff` (`sd.math`, `sd.nn`, `sd.cnn`, `sd.rnn`, `sd.loss`, `sd.random`, `SDVariable` methods) and `Nd4j`, backed by 30+ operator families in `libnd4j/include/ops/declarable/generic/` and `legacy_ops.h`:

| Domain | Representative Operations | Typical DSP / KernelSpec Path |
|---|---|---|
| **Elementwise Math, Broadcast & Logic** (`transforms`, `broadcastable`, `boolean`, `bitwise`, `datatypes`, `legacy_ops`) | Arithmetic (`add`, `sub`, `mul`, `div`, `pow`, `fma`), trig & hyperbolic (`sin`, `cos`, `tan`, `tanh`, `atan2`, `sinh`, `cosh`), exp/log/special (`exp`, `expm1`, `log`, `log1p`, `sqrt`, `rsqrt`, `erf`, `erfc`, `lgamma`, `digamma`, `polygamma`), comparisons, `select`/`where`, bitwise shifts/masks, `cast` | **KernelSpec** — fused into elementwise chains across all lowering & delegation lanes |
| **Linear Algebra & BLAS** (`blas`, `linalg`) | `matmul`, `batched_gemm`, `tensormmul`, `xw_plus_b`, `einsum`, `dot`, `svd`, `qr`, `cholesky`, `lu`, `solve`, `triangular_solve`, `eig`, `matrix_inverse`, `matrix_determinant`, `trace`, `diag` | **KernelSpec** for contractions (`matmul`, `xw_plus_b`, `einsum`, `tensormmul`) + vendor BLAS/cuBLAS/oneDNN/cuSOLVER helpers for decompositions |
| **Reductions & Prefix Scans** (`reduce`, `transforms`) | `sum`, `mean`, `prod`, `max`, `min`, `amax`, `amin`, `norm1`, `norm2`, `normmax`, `std`, `variance`, `argmax`, `argmin` (NaN-first), `cumsum`, `cumprod`, `segment_sum`/`max`/`min`/`mean`/`prod`, `unsorted_segment_*` | **KernelSpec** — single- and multi-stage fused reductions & scans |
| **Core Neural Networks** (`nn`, `activations`, `convo`, `pooling`, `recurrent`) | `conv1d`/`conv2d`/`conv3d`, `depthwise_conv2d`, `sconv2d`, `deconv2d`/`deconv3d`, `maxpool2d`/`3d`, `avgpool2d`/`3d`, `batchnorm`, `fusedBatchNorm`, `layer_norm`, `rms_norm`, `group_norm`, `softmax`, `log_softmax`, `dropout`, `embedding_lookup`, `relu`, `leaky_relu`, `elu`, `gelu`, `silu`, `swiglu`, `squared_relu`, `lstm`, `gru`, `sru` | **KernelSpec** + vendor graph/eager delegation (`cuDNN`, `oneDNN`, `OpenVINO`, `ACL`, `NNAPI`) |
| **LLM, VLM, Attention & State-Space** (`nn/`, `nn/attention`) | `dot_product_attention`, `dot_product_attention_v2`, `multi_head_dot_product_attention`, `onnx_multi_head_attention`, `paged_attention`, `decoder_masked_mha`, `shared_kv_attention`, `cascade_attention`, `lightning_attention`, `linear_attention_decode`, `two_way_cross_attention`, `turbo_quant_attention`, `kv_scatter`, `dual_rope`, `unpad_input`, `mamba2_ssm`, `selective_scan`, `gated_delta_rule`, `gated_delta_net_block`, `gated_linear_attn`, `causal_conv1d`, `rwkv`, `moe_gate`, `moe_weighted_sum`, `moe_shared_experts`, `token_sample`, `gpu_top_k_sample`, `gpu_top_p_sample`, `sampling_penalties`, `speculative_verify`, `vision_encode_patches` | **KernelSpec** — fused Flash/paged attention, KV scatter, RoPE, MoE routing, SSM scans, and GPU/Vulkan token sampling |
| **Quantized, PEFT & Training** (`nn/`, `grad`, `loss`, `updaters`) | `ggml_qmatmul`, `ggml_qmatmul_lora`, `ggml_quantize`, `lora_matmul`, `dora_matmul`, `loha_matmul`, `lokr_matmul`, `multi_lora_matmul`, `awq_matmul`, `marlin_matmul`, `fp8_matmul`, `fp8_quantize`/`dequantize`, `modelopt_fp8_linear`, `modelopt_nvfp4_linear`, `smooth_quant`, `fused_norm_quantize`, `mlx_affine_linear`, `async_checkpoint_offload`, `ema_update`, `simpo_loss`, `kl_divergence_per_layer`, `loftq_init`, autodiff `*_bp` backward ops, losses (`softmax_cross_entropy`, `cosine_distance`, `huber`, `l2`), updaters (`adam`, `sgd`, `rmsprop`, `adagrad`) | **KernelSpec** for core dense/quantized/LoRA forward & backward ops; select specialized quantization helpers run via native CUDA/CPU kernels |
| **Shape, Indexing & Control Flow** (`shape`, `tensor`, `flow`, `list`) | `reshape`, `permute`, `transpose`, `concat`, `split`/`split_v`, `slice`/`strided_slice`, `gather`/`gather_nd`, `scatter_nd`/`scatter_nd_add`/`scatter_nd_update`, `pad`, `tile`, `broadcast_to`, `top_k`, `unique`, `nonzero`, `TensorArray` (`list/`), `Switch`/`Merge`/`Enter`/`Exit`/`NextIteration`/`LoopCond` (`flow/`) | **KernelSpec** for static-shape indexing/views/gathers/scatters; control flow & host-effect ops (`Assert`, `Conditional`, `OpScope`) are `NATIVE_DEFERRED` plan mechanisms |
| **Sparse, Signal, Audio, Images & Strings** (`sparse`, `signal`, `audio`, `images`, `random`, `strings`, `nlp`, `tsne`, `decoder`) | CSR/CSC/BSR sparse ops (`csr_spmm`, `csr_sddmm_sparse`, `bsr_spmm`), `fft`/`rfft`/`irfft`/`stft`, `mel_spectrogram`, `audio_resample`, `audio_normalize`, `resize_bilinear`/`bicubic`/`nearest`, `crop_and_resize`, `non_max_suppression`, PRNG distributions (`random_normal`, `random_uniform`, `random_bernoulli`, `multinomial`), `ctc_greedy_decoder`, string ops, Barnes-Hut t-SNE | **Mixed:** core image resize, FFT/windowing, and PRNG have KernelSpec rows; sparse CSR/CSC/BSR, string ops, Barnes-Hut t-SNE, and legacy word2vec (`cbow`) run as **native ops** |

---

## 2. Native Ops vs. KernelSpec-Accelerated DSP Ops

The `libnd4j/KERNELSPEC_COVERAGE.md` catalog tracks every registered native op identity against the KernelSpec registry. Here is the current headline split across backend artifacts:

| Backend Artifact | Registered Native Identities | Exempt *(test fixtures & string split)* | Non-Exempt Target | Covered by a KernelSpec Row | KernelSpec Coverage | Native-Only (`NO_ROW`) |
|---|---|---|---|---|---|---|
| **`nd4j-native` (CPU)** | 1,115 | 8 | 1,107 | **800** | **72.3%** | 307 |
| **`nd4j-cuda-12.9` (CUDA)** | 1,111 | 8 | 1,103 | **755** | **68.4%** | 348 |
| **`nd4j-vulkan` (Vulkan)** | 1,111 | 8 | 1,103 | **731** | **66.3%** | 372 |
| **`nd4j-tpu` (TPU)** | 1,111 | 8 | 1,103 | **726** | **65.8%** | 377 |

*(The 800 covered native identities map onto **789 distinct KernelSpec rows** with 0 catalog facts violations, because some overloaded native identities share a single parameterized KernelSpec row.)*

### What Happens at Runtime: KernelSpec Op vs. Native-Only Op

| Aspect | Op WITH a KernelSpec Row (~789 rows) | Native-Only Op (`NO_ROW`, ~307 ops) |
|---|---|---|
| **Compilation & Fusion** | Lowered through DSP's Meta Emitter into fused Triton / NVRTC / PTX / Vulkan SPIR-V / CPU MLIR / Level Zero / MLX / StableHLO / Hexagon kernels, or translated into OpenVINO / oneDNN Graph / ACL / NNAPI subgraphs. | Executed directly by its native `libnd4j` C++ CPU or CUDA kernel (no KernelSpec fusion). |
| **Captured Graph / Command-Buffer Replay** | Runs inside captured CUDA graphs, Vulkan command buffers, or compiled CPU/accelerator plans with zero per-op JNI overhead. | On **CPU & CUDA**, DSP executes surrounding KernelSpec segments as compiled/captured subgraphs and dispatches the native op cleanly at a segment boundary. On **device-only backends (Vulkan)**, an op without a device/KernelSpec path fails explicitly rather than silently falling back to CPU. |
| **Examples** | Virtually all standard inference & training ops: elementwise math, reductions, scans, `matmul`, `conv*`, `pool*`, `layer_norm`, `rms_norm`, `softmax`, Flash/paged attention, RoPE, MoE, SSMs, `ggml_qmatmul`, `lora_matmul`, `gather`, `slice`, `pad`, `top_k`. | Specialized sparse CSR/CSC/BSR ops (`csr_spmm`, `bsr_spmm`), Barnes-Hut t-SNE, `cbow`, specialized audio resampling, `confusion_matrix`, certain adaptive pooling / custom backward ops, and string ops. Plan control-flow/host-effect ops (`Assert`, `Conditional`, `OpScope`) are explicitly marked `NATIVE_DEFERRED`. |

---

## 3. KernelSpec Coverage Across DSP Lanes

Because every lowering lane reads the same **789 KernelSpec rows** through the single Meta Emitter (`KernelExprEmitter.h` + `KernelLaneTables.h`), general code-generating lanes cover **~90%–99%** of the KernelSpec catalog automatically, while vendor delegation lanes cover the subset of ops natively supported by each vendor runtime:

| Lane | Kind | Implemented (`I`) | Conditional (`C`) *(device/dtype/shape gated)* | Native Fallback (`N`) | Notes |
|---|---|---:|---:|---:|---|
| **`triton`** (CUDA / CPU) | Lowering | **768** | 15 | 5 | Requires `-compile` classifier for JIT compilation |
| **`nvrtc`** (CUDA) | Lowering | **768** | 15 | 0 | CUDA runtime C++ kernel JIT |
| **`ptx`** (CUDA) | Lowering | **768** | 15 | 0 | Direct PTX emission |
| **`vulkan`** (SPIR-V) | Lowering | **768** | 15 | 0 | Cross-vendor GPU SPIR-V (NVIDIA, AMD, Intel, Broadcom V3D, Android) |
| **`cpu_mlir`** (CPU) | Lowering | **768** | 15 | 5 | MLIR CPU JIT (`-compile` classifier) |
| **`hexagon`** (Qualcomm NPU) | Lowering | **768** | 15 | 5 | Host `hexagon-mlir` AOT compilation *(untested on hardware in alpha)* |
| **`levelzero`** (Intel GPU) | Lowering | **768** | 15 | 0 | SPIR-V kernel flavor *(source-build / untested in alpha)* |
| **`stablehlo`** (Google TPU) | Lowering | **717** | 24 | 47 | StableHLO MLIR → PJRT/XLA *(untested on hardware in alpha)* |
| **`mlx`** (Apple Silicon) | Lowering | **707** | 39 | 42 | Whole-array MLX lowering *(untested on hardware in alpha)* |
| **`openvino`** (Intel/x86 CPU) | Graph Delegation | **520** | 91 | 177 | Translates admitted subgraphs into OpenVINO IR |
| **`acl`** (ARM Compute Library) | Graph Delegation | **373** | 129 | 287 | ARM64 CPU/mobile graph delegation |
| **`nnapi`** (Android NNAPI) | Graph Delegation | **373** | 129 | 287 | Android accelerator delegation (Tensor G3 / NPU) |
| **`onednn_graph`** (CPU) | Graph Delegation | **293** | 99 | 397 | Fused oneDNN Graph partitions (matmul/conv/norm/attention) |

In addition to graph lanes, **eager vendor helpers** accelerate individual native ops when enabled on supported dtypes and shapes: **oneDNN** (116 mapped rows with admitted dtypes on `nd4j-native`), **cuDNN** and **cuSOLVER** (`nd4j-cuda-*`), **MIOpen** (`nd4j-zluda-*`), **ARM Compute Library**, and **Apple Accelerate / MPS**.

---

## 4. Querying Live Op & KernelSpec Coverage at Runtime

You do not have to guess whether an op in your model has a KernelSpec row or is admitted by a specific lane on your hardware. `NativeOps` exposes lightweight, programmatic catalog inspection APIs:

```java
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.nativeblas.NativeOps;

public class InspectOpCoverageExample {
    public static void main(String[] args) {
        NativeOps ops = Nd4j.getNativeOps();

        // 1. Fast catalog inventory (every KernelSpec row, FMA policy, dtype tables; no device sweep)
        String inventory = ops.kernelSpecCatalogInventoryReport();
        System.out.println("Inventory length: " + inventory.length() + " chars");

        // 2. Check exact per-lane, per-dtype verdicts for specific ops on your active backend
        String sweep = ops.kernelSpecRowSweepReport("matmul,layer_norm,softmax,dot_product_attention_v2");
        System.out.println(sweep);

        // 3. Request just the coverage section without running unrelated catalog audits
        String coverageSection = ops.kernelSpecCatalogSectionReport("coverage");
        System.out.println(coverageSection);
    }
}
```

> **Performance tip:** Prefer `kernelSpecCatalogInventoryReport()`, `kernelSpecRowSweepReport(...)`, or `kernelSpecCatalogSectionReport("coverage")` over the full unfiltered `kernelSpecCatalogReport()` — the full report executes reference-lane device samples for every row and is meant for CI qualification rather than quick inspection.

For the full, auto-generated per-op matrix (updated from CI censuses), inspect `libnd4j/KERNELSPEC_COVERAGE.md` in the `deeplearning4j` source repository.

---

## See Also

- [SameDiff Operations](./operations.md) — Java API reference for `SDVariable` methods and `sd.math`, `sd.nn`, `sd.cnn`, `sd.rnn`, `sd.loss`, `sd.random`
- [KernelSpec IR, Meta Emitter & Multi-Lowering](./dsp-meta-emitter-and-lowering.md) — how one KernelSpec row lowers across every compiler lane
- [DSP Lowering & Delegation Backends](./dsp-backends.md) — Triton, NVRTC, PTX, Vulkan, OpenVINO, oneDNN Graph, ACL, NNAPI, MLX, StableHLO, and Hexagon
- [DSP Framework Overview](./dsp-framework.md) — plan compilation, segment partitioning, and disk caches
- [Hardware Backends](../backends/hardware-backends.md) — silicon-to-backend alignment and alpha hardware testing status
