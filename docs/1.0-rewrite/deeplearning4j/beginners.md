---
title: "Beginner's Guide"
description: "Getting started with deep learning and Deeplearning4j — prerequisites, learning path, and recommended resources"
---

## Getting Started with Deeplearning4j

This guide is for people who are new to deep learning, new to Deeplearning4j, or both. It maps out what you need to know, in what order, and points you to the best free resources to fill each gap.

Deep learning is applied mathematics meeting software engineering. The prerequisites differ depending on whether you want to understand how it works or just use it in an application. Both are valid goals, and the roadmap below covers both.

---

## Do You Need to Understand the Math?

**If you want to build and run applications right away:** Start with the **[SameDiff Quickstart](../nd4j/samediff/quickstart.md)** (the primary API in 1.0.0-rewrite) once you are comfortable with Java and Maven. If you prefer a higher-level sequential layer builder while learning the basics, you can also start with the [Classic DL4J Quickstart](quickstart.md) (`MultiLayerNetwork`) and move to SameDiff (`MultiLayerNetworkSameDiffConverter.toSameDiff(model)`) once you are ready for more complex architectures, model imports, or DSP acceleration.

**If you want to choose architectures, debug training problems, and tune hyperparameters:** You need a working knowledge of linear algebra (matrix multiplication, dot products, vector spaces) and calculus (gradients, the chain rule). Probability and statistics help for understanding loss functions and evaluation metrics. You do not need a PhD — undergraduate-level familiarity with these topics is sufficient.

---

## Prerequisites

### 1. Java

DL4J is a Java library. You should be comfortable with Java before using it. The most important concepts to know:

- Object-oriented programming (classes, interfaces, inheritance)
- Collections (List, Map) and generics
- Exception handling
- Maven or Gradle for dependency management
- Using an IDE such as IntelliJ IDEA

If you are new to Java, these resources can help:

- [Think Java (interactive)](https://books.trinket.io/thinkjava/) — free, browser-based Java environment
- [Learn Java the Hard Way](https://learnjavathehardway.org/)
- [Head First Java](http://www.amazon.com/gp/product/0596009208) — highly readable book for beginners
- [Intro to Programming in Java at Princeton](http://introcs.cs.princeton.edu/java/home/)
- [JShell in 5 Minutes](https://dzone.com/articles/jshell-in-five-minutes) — experiment with Java without a full project setup

### 2. Linear Algebra

The core data structure in DL4J is the N-dimensional array (NDArray). Understanding how matrices and vectors work will help you debug shape errors, understand layer configurations, and interpret model outputs.

Key topics: vectors, matrices, matrix multiplication, transpose, dot product, norms.

- [Andrew Ng's 6-Part Linear Algebra Review](https://www.youtube.com/playlist?list=PLnnr1O8OWc6boN4WHeuisJWmeQHH9D_Vg) — concise video series
- [Khan Academy Linear Algebra](https://www.khanacademy.org/math/linear-algebra) — free, self-paced
- [Immersive Linear Algebra](http://immersivemath.com/ila/learnmore.html) — interactive visuals
- [3Blue1Brown: Essence of Linear Algebra](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) — outstanding geometric intuition

### 3. Calculus (Gradients)

Neural networks train by gradient descent. You need to understand what a gradient is and how the chain rule enables backpropagation. You do not need to derive backpropagation by hand — understanding the intuition is enough.

Key topics: derivatives, partial derivatives, the chain rule, gradient descent.

- [3Blue1Brown: Calculus series](https://www.youtube.com/playlist?list=PLZHQObOWTQDMsr9K-rj53DwVRMYO3t5Yr)
- [Calculus Made Easy (free book)](http://www.gutenberg.org/ebooks/33283)

### 4. Machine Learning Concepts

Before deep learning, it helps to understand what machine learning is solving: learning a function from data by minimizing a loss. Key concepts:

- Supervised learning (classification, regression)
- Overfitting and generalization
- Train/validation/test splits
- Evaluation metrics (accuracy, F1, RMSE)
- Regularization (L1, L2, dropout)

- [Andrew Ng's Machine Learning Course (YouTube)](https://www.youtube.com/watch?v=qeHZOdmJvFU) — the standard introduction
- [ML@Berkeley: Machine Learning Crash Course Part 1](https://ml.berkeley.edu/blog/2016/11/06/tutorial-1/) and [Part 2](https://ml.berkeley.edu/blog/2016/12/24/tutorial-2/)

---

## The DL4J Ecosystem

DL4J is not just a neural network library. It is a suite of libraries designed to work together:

| Library | Purpose |
|---|---|
| **ND4J** | N-dimensional array computation (the "NumPy of the JVM"); provides INDArray and GPU/CPU ops |
| **DataVec** | Data ingestion, transformation, and vectorization pipeline |
| **Deeplearning4j** | Neural network layers, training, model serialization |
| **SameDiff** | Automatic differentiation (TensorFlow-style define-and-run computation graphs) |
| **Arbiter** | Hyperparameter optimization (grid search, random search) |
| **DL4J Spark** | Distributed training on Apache Spark |
| **Model Zoo** | Pretrained model architectures and weights |

For most applications, you will interact primarily with DL4J and DataVec. ND4J is the foundation that everything runs on, but you only manipulate it directly when working with raw arrays.

---

## Recommended Learning Path

1. **Install Java and IntelliJ** — Use JDK 11 or later. IntelliJ Community Edition is free and has excellent Maven integration.

2. **Start with the SameDiff Quickstart** — Follow the [SameDiff Quickstart](../nd4j/samediff/quickstart.md) to define, train, save, and run a DSP-compiled neural network with only `nd4j-api` + a hardware backend.

3. **Clone the examples repository (`master` targets `1.0.0-rewrite-alpha2`)** — The fastest way to see runnable code:
   ```
   git clone https://github.com/deeplearning4j/deeplearning4j-examples.git
   ```
   *(Legacy `1.0.0-M2.1` examples are preserved on the [`1.0.0-M2.1`](https://github.com/deeplearning4j/deeplearning4j-examples/tree/1.0.0-M2.1) branch.)*
   Start in `samediff-examples/` (`Ex1_SameDiff_Basics`, `Ex2_LinearRegression`, `MNISTFeedforward`, `MNISTCNN`), or browse `dl4j-examples/` if you want to try the classic `MultiLayerNetwork` layer builder first.

4. **Learn SameDiff graphs & DSP** — Read [SameDiff Overview](../nd4j/samediff/overview.md), [Variables](../nd4j/samediff/variables.md), [Training](../nd4j/samediff/training.md), and [DSP Framework Overview](../nd4j/samediff/dsp-framework.md) to understand how SameDiff compiles and accelerates inference across CPU, CUDA, Vulkan, Metal, and other backends.

5. **Optional: Classic DL4J starter path** — If you prefer starting with declarative sequential layers, follow the [Classic DL4J Quickstart](quickstart.md) and [MultiLayerNetwork](nn/multilayernetwork.md). When you are ready for custom architectures or DSP compilation, convert your model with `MultiLayerNetworkSameDiffConverter.toSameDiff(model)` or `graph.toSameDiff()`.

6. **Import pretrained models & explore generative AI** — Try [Model Import](../model-import/overview.md) (ONNX, TensorFlow, SafeTensors, TorchScript, GGUF) and the [LLM, VLM, Audio & Diffusion](llm/overview.md) pipelines built on SameDiff + DSP.

---

## Key Concepts to Understand Early

**INDArray** — ND4J's off-heap multidimensional array type. Most bugs for beginners come from array shape mismatches. Learn to read `.shape()` output and understand NCHW vs. NHWC ordering for images.

**SameDiff & `SDVariable`** — The primary way to define models in 1.0.0-rewrite. Variables form a computation graph that SameDiff differentiates automatically during `sd.fit(...)` and compiles through DSP during `sd.output(...)`.

**DataSetIterator** — The interface for feeding minibatches to both SameDiff and classic DL4J. Built-in iterators cover MNIST, CSV files, image directories, sequences, and DataVec pipelines.

**Classic `MultiLayerNetwork` / `ComputationGraph` → SameDiff** — `MultiLayerNetwork` (straight layer stack) and `ComputationGraph` (layer-builder DAG) are still available as the classic API for simpler networks; use SameDiff directly (or convert via `toSameDiff()`) for complex architectures, model imports, and DSP acceleration.

---

## Free Online Courses

- [Andrew Ng's Deep Learning Specialization (Coursera)](https://www.coursera.org/specializations/deep-learning) — the most complete structured course; can be audited for free
- [Geoff Hinton's Neural Networks on YouTube](https://youtu.be/2fRnHVVLf1Y)
- [Andrej Karpathy's CS231n: CNNs for Visual Recognition](http://cs231n.github.io) — best treatment of convolutional networks; all materials are publicly available
- [Fast.ai Practical Deep Learning](https://course.fast.ai) — top-down, practical approach; uses Python but the concepts transfer directly

---

## Recommended External Reading

- **Deep Learning** (Goodfellow, Bengio, Courville) — the standard textbook; [free online](https://www.deeplearningbook.org/)
- [The Matrix Calculus You Need for Deep Learning](https://explained.ai/matrix-calculus/) — concise, practical
- [Seeing Theory: Visual Introduction to Probability and Statistics](http://students.brown.edu/seeing-theory/)
- [Probability Cheatsheet](https://static1.squarespace.com/static/54bf3241e4b0f0d81bf7ff36/t/55e9494fe4b011aed10e48e5/1441352015658/probability_cheatsheet.pdf)

---

## Getting Help

- **Documentation:** [deeplearning4j.konduit.ai](https://deeplearning4j.konduit.ai/)
- **GitHub Issues:** [github.com/eclipse/deeplearning4j/issues](https://github.com/eclipse/deeplearning4j/issues)
- **Community Forum:** [community.konduit.ai](https://community.konduit.ai)
- **Stack Overflow:** Tag your question with `deeplearning4j`

When asking for help, include: your DL4J version, the full stack trace, and a minimal reproducible example. Most questions are answered faster when the code can be run directly.
