---
title: "Namespace Migration (org.nd4j / org.datavec / org.deeplearning4j → org.eclipse.deeplearning4j)"
description: "Migrating Maven/Gradle coordinates to org.eclipse.deeplearning4j today in 1.0.0-rewrite-alpha2 and preparing for the upcoming post-alpha full project Java package renamespacing"
---

# Namespace Migration: Legacy Namespaces → `org.eclipse.deeplearning4j`

> **Upcoming Renamespacing Announcement (Post-Alpha):**
> In **`1.0.0-rewrite-alpha2`**, all **Maven/Gradle `groupId` coordinates** across the entire project have already been unified under **`org.eclipse.deeplearning4j`**, and all new rewrite modules (`samediff-llm`, `samediff-vlm`, `samediff-audio`, `samediff-pipeline-*`, `nd4j-tokenizers`, `sdx-aot`, `omnihub`) already use **`org.eclipse.deeplearning4j.*`** Java packages.
>
> **Immediately after the `1.0.0-rewrite-alpha2` release**, the project will complete **full Java package renamespacing across the entire codebase**: every remaining legacy package root (`org.nd4j.*`, `org.datavec.*`, `org.deeplearning4j.*`, and `org.python4j.*`) — along with JPMS module descriptors and SPI service files — will move under **`org.eclipse.deeplearning4j.*`** to conform to Eclipse Foundation namespace policy. Plan for a mechanical import migration when upgrading from `1.0.0-rewrite-alpha2` to subsequent `1.0.0-rewrite` milestones/GA.

---

## 1. Two-Phase Transition Timeline

To let the community test the `1.0.0-rewrite` execution engine (SameDiff, DSP, multi-backend classifiers, LLM/VLM/Audio stacks) without forcing a massive Java import rewrite on day one, the Eclipse namespace transition is split into two phases:

| Phase | Release | What Changes | What Stays Compatible |
|---|---|---|---|
| **Phase 1 (Now)** | `1.0.0-rewrite-alpha2` | **All Maven/Gradle `groupId`s** move to `org.eclipse.deeplearning4j`. All **new rewrite modules** use `org.eclipse.deeplearning4j.*` Java packages. | Existing core Java packages (`org.nd4j.*`, `org.datavec.*`, `org.deeplearning4j.*`) remain unchanged for the alpha so existing Java imports continue to compile while you validate coordinates, classifiers, and runtime behavior. |
| **Phase 2 (Post-Alpha)** | First post-alpha `1.0.0-rewrite` release | **Every remaining Java package in the entire project** (`org.nd4j.*`, `org.datavec.*`, `org.deeplearning4j.*`, `org.python4j.*`), JPMS `module-info.java` exports, and `META-INF/services/*` SPI descriptors renamespace under `org.eclipse.deeplearning4j.*`. | Maven/Gradle `groupId` (`org.eclipse.deeplearning4j`) and artifact IDs remain unchanged — no second coordinate churn. |

---

## 2. Phase 1 (Required Now): Migrating Maven & Gradle `groupId`s

In `1.0.0-M2.1` and earlier releases, artifacts were split across three separate `groupId`s: `org.nd4j`, `org.datavec`, and `org.deeplearning4j`. In `1.0.0-rewrite-alpha2` and all future releases, **every artifact uses `<groupId>org.eclipse.deeplearning4j</groupId>`**.

### Coordinate Mapping Table

| Legacy `groupId` (`1.0.0-M2.1` and earlier) | New `groupId` (`1.0.0-rewrite-alpha2+`) | Example Artifacts |
|---|---|---|
| `org.nd4j` | `org.eclipse.deeplearning4j` | `nd4j-api`, `nd4j-common`, `nd4j-native-platform`, `nd4j-native`, `nd4j-cuda-12.9-platform`, `nd4j-vulkan-platform`, `nd4j-zluda-12.9-platform`, `nd4j-sdx`, `nd4j-ggml`, `nd4j-onnxruntime`, `nd4j-tensorflow`, `nd4j-torchscript` |
| `org.datavec` | `org.eclipse.deeplearning4j` | `datavec-api`, `datavec-local`, `datavec-data-image`, `datavec-arrow`, `datavec-excel`, `datavec-jdbc` |
| `org.deeplearning4j` | `org.eclipse.deeplearning4j` | `deeplearning4j-core`, `deeplearning4j-nn`, `deeplearning4j-modelimport`, `deeplearning4j-zoo`, `deeplearning4j-nlp`, `deeplearning4j-ui`, `deeplearning4j-parallel-wrapper` |
| *(New in `1.0.0-rewrite`)* | `org.eclipse.deeplearning4j` | `samediff-llm`, `samediff-vlm`, `samediff-audio`, `samediff-pipeline-core`, `samediff-pipeline-ggml`, `samediff-pipeline-onnx`, `samediff-pipeline-safetensors`, `nd4j-tokenizers`, `omnihub`, `sdx-aot` |

### Maven (`pom.xml`) Before and After

**Before (`1.0.0-M2.1`):**

```xml
<properties>
  <dl4j.version>1.0.0-M2.1</dl4j.version>
</properties>

<dependencies>
  <dependency>
    <groupId>org.deeplearning4j</groupId>
    <artifactId>deeplearning4j-core</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.nd4j</groupId>
    <artifactId>nd4j-native-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.datavec</groupId>
    <artifactId>datavec-api</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```

**After (`1.0.0-rewrite`):**

```xml
<properties>
  <dl4j.version>1.0.0-rewrite-alpha2</dl4j.version>
</properties>

<dependencies>
  <!-- Primary SameDiff / ND4J API (omit deeplearning4j-core if migrating to SameDiff) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-api</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <!-- Optional: only needed while still using classic MultiLayerNetwork / ComputationGraph -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>deeplearning4j-core</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <!-- Exactly one backend (see Backend Classifiers guide for -compile / CUDA / Vulkan / ZLUDA) -->
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>nd4j-native-platform</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
  <dependency>
    <groupId>org.eclipse.deeplearning4j</groupId>
    <artifactId>datavec-api</artifactId>
    <version>${dl4j.version}</version>
  </dependency>
</dependencies>
```

### Gradle (`build.gradle`) Before and After

**Before (`1.0.0-M2.1`):**

```groovy
dependencies {
    implementation 'org.deeplearning4j:deeplearning4j-core:1.0.0-M2.1'
    implementation 'org.nd4j:nd4j-cuda-11.2-platform:1.0.0-M2.1'
    implementation 'org.datavec:datavec-api:1.0.0-M2.1'
}
```

**After (`1.0.0-rewrite`):**

```groovy
def dl4jVersion = '1.0.0-rewrite-alpha2'

dependencies {
    implementation "org.eclipse.deeplearning4j:nd4j-api:${dl4jVersion}"
    implementation "org.eclipse.deeplearning4j:nd4j-cuda-12.9-platform:${dl4jVersion}"
    implementation "org.eclipse.deeplearning4j:datavec-api:${dl4jVersion}"
}
```

### Removed or Replaced Artifacts to Clean Up at the Same Time

| Legacy Artifact (`1.0.0-M2.1`) | Status in `1.0.0-rewrite` | Replacement |
|---|---|---|
| `org.deeplearning4j:deeplearning4j-cuda-*` | **Removed** | cuDNN 9.x is built directly into `org.eclipse.deeplearning4j:nd4j-cuda-12.9` (`-cudnn` classifier) |
| `org.nd4j:nd4j-cuda-10.*` / `11.*` | **Removed** | `org.eclipse.deeplearning4j:nd4j-cuda-12.6-platform`, `12.9-platform`, or `13.1-platform` |
| `org.deeplearning4j:dl4j-spark*`, `nd4j-parameter-server*` | **Removed** | Multi-GPU DSP / `ParallelWrapper` (single-node) |
| `org.deeplearning4j:arbiter*` | **Removed** | Standard Java / external hyperparameter orchestration |
| `org.nd4j:nd4j-tvm` | **Removed** | Native DSP lowering (`KernelSpec` + Triton / MLIR / Vulkan / OpenVINO / oneDNN / PJRT) |
| `deeplearning4j-bom` | **Not published** | Pin a single `<dl4j.version>` property in your POM / Gradle file |

> **Watch out for mixed `groupId`s on the classpath!** Because Maven and Gradle treat `org.nd4j:nd4j-api` and `org.eclipse.deeplearning4j:nd4j-api` as **two different coordinates**, leaving any transitive dependency pointing at `org.nd4j:*`, `org.datavec:*`, or `org.deeplearning4j:*` will put duplicate classes from M2.1 and `1.0.0-rewrite` on the same classpath and cause `NoSuchMethodError` or native library conflicts. Run `mvn dependency:tree` (or `./gradlew dependencies`) and exclude any transitive legacy `org.nd4j` / `org.datavec` / `org.deeplearning4j` artifacts.

---

## 3. Java Package Status in `1.0.0-rewrite-alpha2` vs. Post-Alpha

### Modules Already Using `org.eclipse.deeplearning4j.*` Today

If you use any of the new rewrite modules in `1.0.0-rewrite-alpha2`, your Java imports **already** target `org.eclipse.deeplearning4j.*` and will not break in Phase 2:

| Module(s) | Current Java Package Root (Already Migrated) |
|---|---|
| `samediff-llm` | `org.eclipse.deeplearning4j.llm.*` |
| `samediff-vlm` | `org.eclipse.deeplearning4j.vlm.*` |
| `samediff-audio` | `org.eclipse.deeplearning4j.audio.*` |
| `samediff-pipeline-core`, `samediff-pipeline-ggml`, `samediff-pipeline-onnx`, `samediff-pipeline-safetensors` | `org.eclipse.deeplearning4j.pipeline.*` |
| `nd4j-tokenizers` | `org.eclipse.deeplearning4j.tokenizers.*` |
| `omnihub` | `org.eclipse.deeplearning4j.omnihub.*` |
| `sdx-aot` | `org.eclipse.deeplearning4j.sdx.*` |

### Modules Renamespacing Immediately After `1.0.0-rewrite-alpha2`

The following legacy package roots stay intact during `1.0.0-rewrite-alpha2` and will be migrated under `org.eclipse.deeplearning4j.*` immediately after the alpha release:

| Current Package Root (`1.0.0-rewrite-alpha2`) | Modules Covered | Post-Alpha Target Namespace |
|---|---|---|
| `org.nd4j.*` | `nd4j-api`, `nd4j-common`, `nd4j-native`, `nd4j-cuda-*`, `nd4j-vulkan`, `nd4j-zluda-*`, `nd4j-metal`, `nd4j-levelzero`, `nd4j-tpu`, `nd4j-hexagon`, `nd4j-sdx`, `nd4j-ggml`, `nd4j-onnxruntime`, `nd4j-tensorflow*`, `nd4j-torchscript`, `nd4j-serde` | `org.eclipse.deeplearning4j.nd4j.*` |
| `org.datavec.*` | `datavec-api`, `datavec-local`, `datavec-data-*`, `datavec-arrow`, `datavec-excel`, `datavec-jdbc` | `org.eclipse.deeplearning4j.datavec.*` |
| `org.deeplearning4j.*` | `deeplearning4j-nn`, `deeplearning4j-core`, `deeplearning4j-data`, `deeplearning4j-modelimport`, `deeplearning4j-nlp*`, `deeplearning4j-zoo`, `deeplearning4j-ui*`, `deeplearning4j-parallel-wrapper` | `org.eclipse.deeplearning4j.*` |
| `org.python4j.*` | `python4j-core`, `python4j-numpy` | `org.eclipse.deeplearning4j.python4j.*` |

> **SPI & JPMS Impact (Phase 2):** When Java packages move under `org.eclipse.deeplearning4j.*`, ServiceLoader files such as `META-INF/services/org.nd4j.linalg.factory.Nd4jBackend` and custom `META-INF/services/` registrations will move to their matching `org.eclipse.deeplearning4j.*` service interface names. If you build shaded fat JARs with `maven-shade-plugin`, keep `ServicesResourceTransformer` enabled so SPI descriptors merge cleanly across both phases.

---

## 4. How to Prepare Your Codebase Today

Follow these four practices during `1.0.0-rewrite-alpha2` so the post-alpha Java package rename is a 5-minute automated import update:

1. **Always use `import` statements — never inline fully-qualified class names** in Java source files. Clean `import` blocks update automatically with a single IDE/regex/OpenRewrite pass.
2. **Avoid hardcoding package strings** in `Class.forName(...)`, Spring `@ComponentScan`, custom Jackson `@JsonTypeInfo` class-name discriminators, or Logback `<logger name="org.nd4j..."/>` rules without centralizing them.
3. **Prefer portable model formats over Java-class-coupled formats:** Save SameDiff models as `.sd` FlatBuffers or `.sdx` standalone bundles, and load pretrained weights from **GGUF**, **SafeTensors**, **ONNX**, or **TorchScript**. Legacy DL4J JSON configurations embed `org.deeplearning4j.*` / `org.nd4j.*` class names; migrating classic models to SameDiff (see [Migrating from Classic DL4J to SameDiff](./dl4j-to-samediff.md)) removes that coupling completely.
4. **Verify clean dependency closure today:**

```bash
# Confirm zero legacy groupIds remain in your resolved dependency tree
mvn dependency:tree | grep -E "org\.(nd4j|datavec|deeplearning4j):"
# Expected: no output (all DL4J/ND4J/DataVec artifacts appear under org.eclipse.deeplearning4j:)
```

### Related Guides

- [Migrating from Classic DL4J (`MultiLayerNetwork` / `ComputationGraph`) to SameDiff](./dl4j-to-samediff.md)
- [Backend Classifiers & `-compile` Variants](../nd4j/backends/classifiers.md)
- [Maven Setup](../config/maven.md)
- [Release Notes — 1.0.0-rewrite](../release-notes/1.0.0-rewrite.md)
