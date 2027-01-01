---
title: "Standalone SDX Runtime & GraalVM Native Image Walkthrough"
description: "Step-by-step walkthrough of embedding the standalone SDX runtime across Java, Kotlin, Swift, Rust, Python, C#, and WebAssembly, plus compiling ND4J + SameDiff to a GraalVM Native Image"
---

# Standalone SDX Runtime & GraalVM Native Image Walkthrough

When deploying models to mobile devices (Android / iOS), non-JVM services (Rust, Swift, C#, Python, WebAssembly), or fast-startup cloud microservices, DL4J 1.0.0-rewrite provides two deployment paths:

1. **Standalone SDX Runtime (`nd4j-sdx` / `libsdx_runtime`)** — execute `.sdz` model bundles through a lightweight C ABI with zero JVM dependency (or via thin language bindings in Java, Kotlin, Swift, Rust, Python, C#, and TypeScript/WASM).
2. **GraalVM Native Image** — ahead-of-time compile a JVM ND4J + SameDiff application into a standalone native binary with sub-second startup.

---

## 1. Standalone SDX Runtime Walkthrough (`sdx-runtime-examples`)

**Quickstart sources:** [`deeplearning4j-examples/sdx-runtime-examples`](https://github.com/eclipse/deeplearning4j-examples/tree/1.0.0-rewrite/sdx-runtime-examples)
**Full lifecycle & conformance suite:** `deeplearning4j/nd4j/sdx-runtime-examples` (enable with Maven profile `-Psdx`).

Every language binding follows the exact same 3-step lifecycle: **create `Runtime` → load `.sdz` `Model` → create execution `Context`**.

### Java (`sdx-runtime-examples/java/BasicUsage.java`)

```java
import org.nd4j.dsp.runtime.SdxRuntime;

public class BasicUsage {
    public static void main(String[] args) {
        String modelPath = args.length > 0 ? args[0] : "path/to/model.sdz";
        try (SdxRuntime runtime = SdxRuntime.create()) {
            System.out.println("ABI version: " + runtime.abiVersion());
            try (SdxRuntime.SdxModel model = runtime.loadModel(modelPath, null);
                 SdxRuntime.SdxContext ctx = model.createContext(null)) {
                System.out.println("Runtime created successfully.");
            }
        }
    }
}
```

### Kotlin / Android (`sdx-runtime-examples/kotlin/BasicUsage.kt`)

```kotlin
import org.nd4j.dsp.runtime.KotlinSdxRuntime

fun main(args: Array<String>) {
    val modelPath = args.firstOrNull() ?: "path/to/model.sdz"
    KotlinSdxRuntime.create().use { runtime ->
        println("ABI version: ${runtime.abiVersion()}")
        runtime.loadModel(modelPath).use { model ->
            model.createContext().use { _ ->
                println("Runtime created successfully.")
            }
        }
    }
}
```

### Swift / iOS (`sdx-runtime-examples/swift/BasicUsage.swift`)

```swift
import SdxRuntime

do {
    let modelPath = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "path/to/model.sdz"
    let runtime = try SdxRuntime()
    print("ABI version: \(runtime.abiVersion())")

    let model = try runtime.loadModel(path: modelPath)
    let ctx = try model.createContext()
    print("Runtime created successfully.")

    ctx.close()
    model.close()
    runtime.close()
} catch {
    print("Error: \(error)")
}
```

### Rust (`sdx-runtime-examples/rust/basic_usage.rs`)

```rust
use sdx_runtime::{runtime_abi_version, Runtime};

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "path/to/model.sdz".to_string());

    println!("ABI version: {}", runtime_abi_version());
    let runtime = Runtime::create(None).expect("Failed to create runtime");
    let _model = runtime
        .load_model(&model_path, None)
        .expect("Failed to load model");
    println!("Runtime created successfully.");
}
```

### Additional Targets

- **Python (`sdx-runtime-examples/python/basic_usage.py`)** and **C# (`sdx-runtime-examples/csharp/BasicUsage.cs`)** wrap the same `libsdx_runtime` C ABI.
- **Browser WebAssembly & WebGPU (`sdx-runtime-examples/typescript/wasm/` and `SdxWebRunner`):** Export compiled DSP plans to WebGPU-legal SPIR-V 1.3 (`SDWP v1`) and execute directly in the browser via `sdx-web-runtime` — see [SDX WebGPU & WebAssembly Runtime](../nd4j/samediff/sdx-webgpu-wasm.md).
- **Android / iOS Accelerator Bundles:** See [Mobile & Standalone SDX Runtime](../nd4j/samediff/sdx-mobile-aot.md) for Vulkan, Hexagon, and Metal/CoreML accelerator packaging (`AAR` / `XCFramework`).

---

## 2. GraalVM Native Image Walkthrough (`NativeImageInferenceExample`)

**Source:** [`graalvm-native-image-example/.../NativeImageInferenceExample.java`](https://github.com/eclipse/deeplearning4j-examples/blob/1.0.0-rewrite/graalvm-native-image-example/src/main/java/org/nd4j/examples/graalvm/NativeImageInferenceExample.java)

```bash
cd deeplearning4j-examples/graalvm-native-image-example

# Run on standard JVM first to verify behavior
mvn -nsu compile exec:java

# Build ahead-of-time GraalVM native binary (requires GraalVM JDK with native-image)
mvn -nsu -Pnative package
./target/nd4j-native-inference
```

### What It Demonstrates

1. **Eager ND4J operations inside a native binary:** creates a fixed `[3, 4]` `INDArray` and runs `RectifiedLinear`, `Nd4j.nn().softmax(input, 1)`, `sumNumber()`, `meanNumber()`, and `Nd4j.argMax(input, 1)`.
2. **SameDiff 2-layer MLP forward pass:** constructs `input(4) → linear(8) → relu → linear(2) → softmax` in memory and executes inference with deterministic seeds and zero external I/O.
3. **Zero manual native-image reflection boilerplate:** DL4J's artifacts ship `META-INF/native-image/native-image.properties` pre-configuring runtime initialization for:
   - `org.nd4j.linalg.factory.Nd4j` (ServiceLoader backend discovery)
   - `org.nd4j.nativeblas.NativeOpsHolder` & `Nd4jCpu` (JNI binding loading)
   - `org.bytedeco.javacpp.Loader` / `Pointer` (native library extraction)
   - `org.nd4j.common.config.ND4JClassLoading` (context classloader capture)

See [GraalVM Native Image Configuration](../config/graalvm.md) for full details on packaging native images with CUDA, CPU, or Vulkan backends.

---

## Next Steps

- Return to the [Examples Tour](../deeplearning4j/examples-tour.md) for the complete repository map (including ND4J linear algebra, DataVec ETL, and Classic DL4J `MultiLayerNetwork` examples).
- Read [SameDiff Quickstart](../nd4j/samediff/quickstart.md) to bootstrap a brand-new Maven project.
