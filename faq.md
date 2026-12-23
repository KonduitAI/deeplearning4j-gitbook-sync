---
title: Frequently Asked Questions
short_title: FAQ
description: Commonly asked questions about Eclipse Deeplearning4j, deep learning, and artificial intelligence.
layout: default
---

<div class="row">
	<div class="col-md-2"></div>
		<div class="col-md-8 mb40">
		 <div id="accordion" class="mb70" role="tablist" aria-multiselectable="true">

			<div class="card mb10">
					<div class="card-header accordion-header" role="tab" id="q1">
							<h5 class="mb-0">
									<a data-toggle="collapse" data-parent="#accordion" href="#a1" aria-expanded="false" aria-controls="a1">
											Why Deeplearning4j?
									</a>
							</h5>
					</div>
						<div id="a1" class="collapse in" role="tabpanel" aria-labelledby="q1">
								<div class="card-body">
										Eclipse Deeplearning4j 1.0.0-rewrite brings compiled, multi-backend deep learning to the JVM (Java, Kotlin, Scala). Its primary API — <strong>SameDiff</strong> — runs on the <strong>Dynamic Shape Plan (DSP)</strong> execution engine and <strong>ND4J</strong>, supporting CPUs (x86_64/ARM64), NVIDIA CUDA, cross-vendor Vulkan GPUs (NVIDIA, AMD, Intel, Broadcom V3D, mobile, MoltenVK), Apple Metal/MLX, AMD ROCm via ZLUDA, Google Cloud TPUs, and Qualcomm Hexagon NPUs. It supports importing GGUF, SafeTensors, TorchScript, ONNX, TensorFlow, and Keras models, as well as LLMs, VLMs, TTS/STT audio, and diffusion models.
								</div>
						</div>
				</div>

				<div class="card mb10">
						<div class="card-header accordion-header" role="tab" id="q2">
								<h5 class="mb-0">
										<a data-toggle="collapse" data-parent="#accordion" href="#a2" aria-expanded="false" aria-controls="a2">
												What's the use case for AI and machine learning?
										</a>
								</h5>
						</div>
						<div id="a2" class="collapse in" role="tabpanel" aria-labelledby="q2">
								<div class="card-body">
										Eclipse Deeplearning4j can be applied to LLM/VLM serving and fine-tuning (LoRA/QLoRA), speech-to-text (Whisper) and text-to-speech (Kokoro/Piper), diffusion generation, computer vision, fraud detection, anomaly detection, recommender systems, and on-device mobile/edge inference via Android and iOS SDX runtimes.
								</div>
						</div>
				</div>

				<div class="card mb10">
						<div class="card-header accordion-header" role="tab" id="q3">
								<h5 class="mb-0">
										<a data-toggle="collapse" data-parent="#accordion" href="#a3" aria-expanded="false" aria-controls="a3">
												How can I contribute?
										</a>
								</h5>
						</div>
						<div id="a3" class="collapse in" role="tabpanel" aria-labelledby="q3">
								<div class="card-body">
										Developers who would like to contribute to Eclipse Deeplearning4j can get started by reading our <a href="https://deeplearning4j.konduit.ai/">Contributor's Guide</a> and opening issues or pull requests on <a href="https://github.com/eclipse/deeplearning4j">GitHub</a>.
								</div>
						</div>
				</div>

				<div class="card mb10">
						<div class="card-header accordion-header" role="tab" id="q4">
								<h5 class="mb-0">
										<a data-toggle="collapse" data-parent="#accordion" href="#a4" aria-expanded="false" aria-controls="a4">
												Is DL4J multi-threaded and multi-GPU capable?
										</a>
								</h5>
						</div>
						<div id="a4" class="collapse in" role="tabpanel" aria-labelledby="q4">
								<div class="card-body">
										Yes. ND4J and libnd4j parallelize across CPU cores (OpenBLAS, oneDNN, OpenVINO, ArmCompute, Triton CPU) and GPUs (multi-GPU DSP placement, tensor/pipeline parallelism, and <code>ParallelWrapper</code> for classic DL4J), and are compatible with Java, Kotlin, Scala, and Clojure as well as standalone C/Python/Rust/Swift/C# SDX bindings.
								</div>
						</div>
			</div>

			</div>
		</div>
	<div class="col-md-2"></div>
</div>
