---
title: "Memory Pools, Multi-Device Failover & DSP Plan Lifecycle Memory"
description: "How Deeplearning4j 1.0.0-rewrite manages GPU and host memory — single-route allocation, CudaMemoryPool and VulkanMemoryPool, the shared multi-device failover cascade (P2P, non-peer managed UVA, pinned host), and DSP plan lifecycle memory (coloring, capture workspaces, pins, pooling, and passivation)"
---

# Memory Pools, Multi-Device Failover & DSP Plan Lifecycle Memory

Deeplearning4j `1.0.0-rewrite` replaces ad-hoc per-tensor allocations with a coordinated three-layer native memory architecture:

1. **Single-Route Allocation** — Java always allocates on the thread's current device; the native memory pool is the sole authority for trimming, budgets, and multi-device failover.
2. **Backend Memory Pools & Shared Multi-Device Failover (`CudaMemoryPool`, `VulkanMemoryPool`, `DeviceFailoverPolicy`)** — stream-ordered CUDA pools and 64 MiB Vulkan block suballocators backed by one backend-neutral OOM failover cascade across peer GPUs, non-peer GPUs, and bounded host spillover.
3. **DSP Plan Lifecycle Memory** — interval-graph buffer coloring (Tier 1), capture workspaces and graph-baked address pins, cross-plan buffer pooling (Tier 2), and LRU plan passivation (Tier 3).

> For JVM `-Xmx` / JavaCPP `-Dorg.bytedeco.javacpp.maxbytes` basics and classic ND4J `MemoryWorkspace` usage, see [Memory and Workspaces](./memory-and-workspaces.md) and [Memory Configuration](../config/memory.md).

---

## 1. The Single Allocation Route

In `1.0.0-rewrite`, **`OpaqueDataBuffer` never tries to route allocations across GPUs from Java**. Every Java allocation targets the thread's current device, and the native backend pool (`CudaMemoryPool` or `VulkanMemoryPool`) owns all OOM handling and failover:

- **Why Java-side free-memory routing was removed:** Driver queries like `cudaMemGetInfo` count **reclaimable memory-pool reservations** as "used" VRAM. Routing from Java based on `cudaMemGetInfo` triggers false OOMs and prematurely scatters tensors onto other GPUs even when gigabytes of cached pool memory are immediately reclaimable on the current GPU.
- **One source of truth:** Allocating locally first lets the native pool reuse cached blocks in nanoseconds, trim its own unused reservations if tight, and only fail over to another device or host memory when the current device is genuinely exhausted (or a proactive soft limit is reached).

---

## 2. Native Device Memory Pools

### CUDA / ZLUDA: `CudaMemoryPool`

`CudaMemoryPool` wraps CUDA 11.2+ stream-ordered memory pools (`cudaMallocAsync` / `cudaFreeAsync`) and coordinates stream ordering, capture safety, and multi-GPU failover:

| Allocation Entry Point | Failover Allowed? | Intended Lifetime / Use Case |
|---|---|---|
| **`allocate(...)`** | **Yes** (trim → other GPUs → pinned host) | General `INDArray` / `DataBuffer` allocations on the current device. |
| **`allocateLocalAsync(...)`** | **No** (strictly local, zero host sync) | Stream-ordered context-local buffers and DSP capture workspaces where changing placement or synchronizing the host would invalidate graph capture/replay. |
| **`allocateDirect(...)`** | **No** (standalone persistent lifetime) | Persistent device buffers whose addresses are baked into captured graphs (such as TAD-offset tables) and must outlive transient capture-workspace rebuilds. |

Key safety mechanisms built into `CudaMemoryPool`:

- **Stream-ordered readiness (`AllocationReadiness`):** Tracks per-allocation readiness events so cross-stream copies (`memcpyAsync`, `memcpyPeerAsync`, `memsetAsync`) wait for allocation readiness without stalling unrelated streams.
- **Dirty-free stream tracking & capture-claim protocol (`claimCaptureStream` / `releaseCaptureStream`):** Before a pool trim host-synchronizes streams carrying deferred `cudaFreeAsync` calls, it checks the capture-claim table. While a stream is claimed for CUDA graph capture, pool trims never synchronize that stream (preventing illegal operations that invalidate an in-flight capture).
- **Graph-baked address pins:** Live captured CUDA graph segments pin every device address baked into their kernel arguments so deferred frees cannot recycle an address until every referencing graph segment has retired.

### Vulkan: `VulkanMemoryPool`

Commodity Vulkan drivers limit `maxMemoryAllocationCount` to ~4,096 total `vkAllocateMemory` calls process-wide — allocating one `VkDeviceMemory` per `INDArray` exhausts the driver immediately. `VulkanMemoryPool` solves this with mandatory block suballocation:

- **Block suballocation:** Allocates large `VkDeviceMemory` slabs (default **`BLOCK_SIZE = 64 MiB`**) and suballocates individual `VkBuffer` slices from them; standalone dedicated allocations are used only above `DEDICATED_THRESHOLD` (`block / 2`).
- **Discrete vs. UMA placement:**
  - *Discrete GPUs (NVIDIA, AMD, Intel Arc):* allocates pure `DEVICE_LOCAL` VRAM (never the small host-visible PCIe BAR window) and returns stable non-dereferenceable registry tokens with monotonic **generation counters** (preventing ABA reuse hazards in recorded command buffers). Host transfers stage through `VulkanExecutionStream`'s host-visible staging buffers.
  - *UMA devices (Android SoCs, Raspberry Pi V3D, integrated GPUs, Apple Silicon):* detects `VulkanDeviceCaps::uma` and allocates `HOST_VISIBLE | DEVICE_LOCAL` directly from unified memory.
- **Shared failover policy:** On exhaustion or soft-limit trigger, `VulkanMemoryPool` delegates to the **exact same `DeviceFailoverPolicy.h` engine** as `CudaMemoryPool`.

---

## 3. Multi-Device Failover Cascade (`DeviceFailoverPolicy`)

Both `CudaMemoryPool` and `VulkanMemoryPool` share one backend-neutral failover engine (`libnd4j/include/memory/DeviceFailoverPolicy.h` and `DeviceFailoverTypes.h`):

```text
  allocate(size, currentDevice)
       │
       ├── Context-fatal GPU error? (e.g., cudaErrorIllegalAddress / ECC)
       │     └── Fail immediately — NEVER treat a corrupt GPU context as OOM
       │
       ├── Fast path succeeds (within soft limit & device budget) ──▶ Return local device ptr
       │
       ▼ [Primary OOM  OR  Proactive soft-limit / per-process device budget exceeded]
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ STEP 1: Local Pool Trim & Retry   (skipped on proactive soft-limit)     │
  │   Release cached unused blocks on currentDevice back to driver → retry  │
  └──────────────────────────────────┬──────────────────────────────────────┘
                                     │ still full
                                     ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ STEP 2: Probe All Other Devices  (never currentDevice, never excluded)  │
  │   Admit candidate d iff:                                                │
  │     • freeMem > 1.1 × size  (10% safety margin)                         │
  │     • freeMem - size >= max(5% of d's VRAM, 512 MiB)  (failover floor)  │
  │   Order candidates:  Peer (P2P/NVLink) FIRST  ▶  Non-Peer (by free MB)  │
  │                                                                         │
  │   • Peer candidate (CUDA w/ P2P): cudaMallocAsync on peer pool          │
  │   • Non-peer candidate (CUDA no-NVLink / Vulkan):                       │
  │       Host-resident UVA/mapped memory pre-mapped into both GPUs         │
  │       (counted against shared host-fallback budget; zero page faults)   │
  └──────────────────────────────────┬──────────────────────────────────────┘
                                     │ no candidate / budget exceeded
                                     ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ STEP 3: Last-Resort Pinned Host Spillover                               │
  │   cudaMallocHost / VulkanFailoverPlacement::PINNED_HOST                 │
  │   Admitted only if within BOTH:                                         │
  │     • MemoryCounter HOST limit (SD_MAX_PRIMARY_BYTES)                   │
  │     • Host-fallback limit (SD_CUDA_PINNED_HOST_LIMIT, default 8 GB)     │
  └──────────────────────────────────┬──────────────────────────────────────┘
                                     │ exceeded or vetoed by callback
                                     ▼
                          Throw detailed OOM error
```

### Important Design Details

- **Per-device failover floor (`max(5% VRAM, 512 MiB)`):** Failover never drains a secondary GPU down to zero free bytes. Every target GPU keeps at least 512 MiB (or 5% of its VRAM, whichever is larger) free so library workspaces, module loads, and cuBLAS/driver scratch on that GPU never cascade into handle-creation failures.
- **Non-peer multi-GPU systems are first-class (never blocked):** Multi-GPU workstations without NVLink (for example, an RTX 4090 + RTX 3070 Ti on consumer PCIe) have no P2P access, yet non-peer devices remain valid candidates. Rather than triggering unstable GPU-to-GPU demand-paging faults on an already full primary GPU, CUDA's non-peer branch allocates **host-resident managed memory** (`cudaMallocManaged` + `cudaMemAdviseSetPreferredLocation(CPU)` + `cudaMemAdviseSetAccessedBy` on both GPUs + `cudaMemPrefetchAsync`), so kernels read over PCIe with zero page faults. Vulkan uses the analogous `VulkanFailoverPlacement::HOST_RESIDENT` path.
- **Unified host-fallback budget:** Both Step-2 host-resident managed failover bytes and Step-3 pinned-host failover bytes count against the same host-fallback limit (`SD_CUDA_PINNED_HOST_LIMIT`, default **8192 MB = 8 GB**) and `MemoryCounter`'s `HOST` group (`SD_MAX_PRIMARY_BYTES`). Runaway failover fails cleanly with an actionable OOM error rather than starving the OS and tripping the Linux OOM killer.
- **Subprocess isolation (`FailoverDeviceExclusions`) & pressure callbacks (`MemoryPressureCallback`):** Multi-process deployments can exclude specific GPU indices from failover (`addExcludedFailoverDevice`) so one worker never spills onto another worker's GPU, and can register a `MemoryPressureCallback` to observe or veto `MemoryPressureEvent` transitions (`FAIL`, `FAILOVER`, `USE_PINNED_HOST`).

---

## 4. DSP Plan Lifecycle Memory

When running models through **SameDiff + DSP**, intermediate activation memory follows a structured lifecycle designed to minimize both peak VRAM and per-step allocation overhead:

```text
  Phase 0: SLOT_BY_SLOT (Warmup)
    Dynamic shapes inferred per op; intermediates allocated via device pool.
        │
        ▼  shapes stabilize
  Phase 1: SHAPES_FROZEN  ──▶  Tier-1 Buffer Coloring (Within a Plan)
    Greedy interval-graph coloring maps non-overlapping slot live ranges
    of matching (shape, dtype, device) onto shared physical buffers (5–10× fewer buffers).
        │
        ▼  graph/command-buffer capture (when supported)
  Capture Window  ──▶  tl_captureWorkspace + allocateDirect + Address Pins
    • Transient capture scratch bump-allocates from a local workspace (allocateLocalAsync)
    • Capture-claimed streams block host-sync pool trims (claimCaptureStream)
    • Persistent kernel-arg metadata uses allocateDirect; captured segments hold address pins
        │
        ▼  capture complete
  Phase 2: REPLAYING (Steady State)
    Zero per-step allocations; inputs update in place and colored buffers are reused.
        │
        ├── Plan releases buffers ──▶ Tier-2 Cross-Plan Buffer Pool (per device, by numElements+dtype)
        │                              e.g., prefill plan releases buffers → decode plan acquires at 0 alloc cost
        │
        └── Plan cache under pressure ──▶ Tier-3 LRU Passivation
                                          1. Passivate LRU plan: return GPU buffers to Tier-2 pool,
                                             keep lightweight CPU metadata (~10–50 MB) cached
                                          2. Reactivate on next hit from Tier-2 pool
                                          3. Full eviction only if passivation + pool trim aren't enough
```

### Practical DSP Memory Rules

1. **Let the shape-keyed plan cache persist during inference:** Do **not** call `clearDynamicShapePlanCache()` mid-generation or between identical-shape frames — the plan cache separates prefill and decode shapes automatically, and Tier-3 passivation reclaims inactive plan VRAM without destroying compiled plans. Only clear the cache at true workload boundaries (for example, unloading a model or permanently switching to a different model/page geometry).
2. **Use static batch sizes in DSP training:** `TrainingSession` tracks placeholder shapes (`input_ids`, `labels`, `loss_mask`) across steps and resets the active plan (`resetForNextPage()`) whenever shapes change. Keeping `[batchSize, seqLen]` constant avoids repeated plan resets, re-coloring, and buffer reallocations. See [SLM Abliteration & Fine-Tuning (HuggingFace + DSP)](../examples/slm-huggingface-abliteration-and-finetuning.md#critical-rule-for-speed-use-static-batch-sizes-and-fixed-sequence-lengths).
3. **Never disable DSP during prefill or force `SLOT_BY_SLOT`:** Leaving DSP enabled across every phase ensures Tier-1 buffer coloring, Tier-2 pooling, and steady-state replay stay active and session state stays intact.

---

## 5. Configuration & Diagnostics Reference

### Environment Variables & Java `Environment` Controls

| Environment Variable | Java API (`Nd4j.getEnvironment()`) | Default | Purpose |
|---|---|---|---|
| `SD_CUDA_SOFT_LIMIT_PERCENT` | *(pool `setSoftLimitPercent`)* | `0` *(disabled)* | Proactive failover threshold (`1–100`% of device VRAM). Routes new allocations through Step 2 before hard OOM occurs. |
| `SD_CUDA_PINNED_HOST_LIMIT` | `setCudaPinnedHostLimit(long limitInMB)` | `8192` (8 GB) | Maximum host-fallback memory (MB) combining Step-2 host-resident managed failover and Step-3 pinned-host spillover. |
| `SD_MAX_DEVICE_BYTES` | `setMaxDeviceMemory(long maxBytes)` | *(unbounded)* | Per-process device VRAM budget enforced proactively before local allocation. |
| `SD_MAX_PRIMARY_BYTES` | `setMaxPrimaryMemory(long maxBytes)` | *(unbounded)* | Per-process host primary RAM cap enforced by `MemoryCounter` (also gates host-fallback admission). |
| *(system-RAM counter)* | `setMemoryCounterSoftLimitPercent(int percent)` | `0` *(disabled)* | Proactive system-RAM soft limit on the native `MemoryCounter` (CUDA backend). |

### Configuring Limits & Inspecting DSP Memory Diagnostics in Java

```java
import org.nd4j.autodiff.samediff.SameDiff;
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics;
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics.Category;
import org.nd4j.autodiff.samediff.dsp.DspDiagnostics.Level;
import org.nd4j.autodiff.samediff.execution.DspHandle;
import org.nd4j.linalg.factory.Environment;
import org.nd4j.linalg.factory.Nd4j;

public class MemoryPoolAndDspDiagnosticsExample {
    public static void configureAndInspect(SameDiff sd, int deviceId) {
        // 1. Configure native device & host-fallback budgets before loading large models
        Environment env = Nd4j.getEnvironment();
        env.setMaxDeviceMemory(20L * 1024 * 1024 * 1024);   // 20 GB per-process VRAM budget
        env.setCudaPinnedHostLimit(8192L);                  // 8 GB max host failover spillover

        // 2. Enable DSP MEMORY + COLORING diagnostics (records failover events, coloring savings,
        //    Tier-2 pool acquires/releases, and Tier-3 passivations)
        DspDiagnostics diag = sd.getDspExecutor().getDiagnostics();
        diag.enable(Category.MEMORY, Level.SUMMARY);
        diag.enable(Category.COLORING, Level.SUMMARY);

        // ... run inference or training ...

        // 3. Inspect Tier-1 buffer coloring & Tier-2 cross-plan buffer pool metrics
        DspHandle handle = sd.getDspExecutor().getDspHandle();
        System.out.printf(
                "Coloring applied=%b colors=%d saved=%,d bytes | Pool: %,d bytes (%d buffers, %,d reuses)%n",
                handle.bufferColoringApplied(),
                handle.bufferColoringNumColors(),
                handle.bufferColoringBytesSaved(),
                DspHandle.bufferPoolPooledBytes(deviceId),
                DspHandle.bufferPoolPooledCount(deviceId),
                DspHandle.bufferPoolTotalReused(deviceId));
    }
}
```

When `Category.MEMORY` is enabled (or verbose mode is active), `DeviceFailoverPolicy` emits structured trace events (`ALLOCATE_FAILOVER_BEGIN`, `ALLOCATE_FAILOVER_CANDIDATES`, `ALLOCATE_FAILOVER_CANDIDATE_SKIP`, and the chosen placement) alongside `COLORING_COMPUTE_DONE`, `POOL_ACQUIRE`/`POOL_RELEASE`, and `CACHE_PASSIVATE`.

---

## See Also

- [Memory and Workspaces](./memory-and-workspaces.md) — off-heap fundamentals, JVM `-Xmx`/`maxbytes`, and `MemoryWorkspace`
- [Memory Configuration](../config/memory.md) — sizing recommendations for CPU and GPU deployments
- [DSP Execution Engine — Buffer Coloring, Pooling & Passivation](../nd4j/samediff/dsp.md#buffer-coloring-pooling-and-passivation-adr-0094) — deep dive into Tier 1/2/3 internals and `DspHandle`
- [DSP Framework Overview](../nd4j/samediff/dsp-framework.md) — plan phases, compilation, and multi-tier disk caches
- [Hardware Backends](../nd4j/backends/hardware-backends.md) — multi-GPU and cross-vendor backend overview
