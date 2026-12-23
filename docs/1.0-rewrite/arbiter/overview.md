---
title: Arbiter Overview
short_title: Overview
description: "Introduction to using Arbiter for hyperparameter optimization."
category: Arbiter
weight: 0
---

# Arbiter Overview

> **Removed in 1.0.0-rewrite:** The Arbiter hyperparameter optimization modules (`arbiter-deeplearning4j`, `arbiter-ui`) were removed from the `1.0.0-rewrite` codebase and are no longer published. This page is retained solely as historical reference for `1.0.0-M2.1` and earlier releases.

Arbiter was the Deeplearning4j hyperparameter optimization library. It let you define a search space for model configuration, generate candidate networks, train and score each candidate, and keep the best result according to a metric you chose.

Use Arbiter when you know the model family you want to train but need to search over choices such as learning rate, layer size, regularization, activation functions, updater settings, or early-stopping settings.

## Maven Dependencies

Add the Arbiter modules alongside your Deeplearning4j and ND4J backend dependencies:

```xml
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>arbiter-deeplearning4j</artifactId>
    <version>{{page.version}}</version>
</dependency>
<dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>arbiter-ui_2.11</artifactId>
    <version>{{page.version}}</version>
</dependency>
```

## Main Concepts

A typical Arbiter run has these parts:

1. A hyperparameter search space such as `MultiLayerSpace` or `ComputationGraphSpace`.
2. A candidate generator such as random search or grid search.
3. A data source for training and evaluation data.
4. A score function such as accuracy, F1, AUC, MSE, or another DL4J evaluation metric.
5. A model saver for preserving configurations, parameters, and scores.
6. Termination conditions such as maximum candidates or maximum runtime.
7. An optimization runner that executes the search.

## Basic Flow

```java
OptimizationConfiguration configuration = new OptimizationConfiguration.Builder()
    .candidateGenerator(candidateGenerator)
    .dataSource(dataSourceClass, dataSourceProperties)
    .modelSaver(modelSaver)
    .scoreFunction(scoreFunction)
    .terminationConditions(terminationConditions)
    .build();

IOptimizationRunner runner = new LocalOptimizationRunner(
    configuration,
    new MultiLayerNetworkTaskCreator());

runner.execute();
```

Use `MultiLayerNetworkTaskCreator` when the search space produces `MultiLayerNetwork` candidates. Use `ComputationGraphTaskCreator` for `ComputationGraph` candidates.

## Search Spaces

`MultiLayerSpace` and `ComputationGraphSpace` mirror DL4J network configuration builders, but each tunable value can be fixed or represented by a parameter space. Common parameter spaces include:

- `ContinuousParameterSpace` for values such as learning rate or L2 regularization.
- `IntegerParameterSpace` for layer sizes or other integer choices.
- `DiscreteParameterSpace` for enumerated choices such as activation functions or loss functions.
- `MathOp` and derived spaces for values that depend on another sampled parameter.

## Candidate Generation

Random search is usually the best starting point because it explores more independent combinations when only a few hyperparameters dominate model quality. Grid search can be useful for small, well-bounded spaces where you want deterministic coverage.

```java
CandidateGenerator candidateGenerator = new RandomSearchGenerator(multiLayerSpace);
```

For grid search, specify the discretization count and ordering mode:

```java
CandidateGenerator candidateGenerator = new GridSearchCandidateGenerator(
    multiLayerSpace,
    4,
    GridSearchCandidateGenerator.Mode.Sequential);
```

## Scoring and Termination

Choose a score function that matches the task. Classification jobs commonly use `EvaluationScoreFunction` or `ROCScoreFunction`; regression jobs use `RegressionScoreFunction`.

```java
ScoreFunction scoreFunction = new EvaluationScoreFunction(Evaluation.Metric.ACCURACY);
```

Termination conditions stop the run once enough candidates have been evaluated or a time budget has elapsed:

```java
TerminationCondition[] terminationConditions = {
    new MaxTimeCondition(15, TimeUnit.MINUTES),
    new MaxCandidatesCondition(10)
};
```

## Tips

- Start with random search and broad ranges, then narrow the range around promising candidates.
- Use short runs or early stopping for the coarse search before spending time on longer training.
- Search learning rate, regularization, and layer size before sweeping many low-impact parameters.
- Save every candidate configuration and score so runs are reproducible.
- Use the Arbiter UI module to inspect candidate scores and compare optimization runs.
