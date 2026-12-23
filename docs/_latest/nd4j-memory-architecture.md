---
title: ND4J Memory Architecture and Lifecycle Reference
short_title: Memory Architecture
description: Comprehensive reference for all memory subsystems, caches, pools, and lifecycle management in ND4J and libnd4j
category: Configuration
weight: 2
---

# ND4J Memory Architecture and Lifecycle Reference

This document is a comprehensive inventory of every memory management subsystem in the ND4J / libnd4j stack. It covers Java workspaces, C++ workspaces, CUDA memory pools, trie-based caches, the deallocator service, session memory managers, the MmulHelper cast cache, the NativePlanCache, and the DeviceMemoryManager. Each section describes the component, its lifecycle, and known leak vectors.

---

## 1. Memory Workspaces (Java)

Memory workspaces are the primary mechanism for avoiding per-array malloc/free overhead. A workspace pre-allocates a large memory region and bump-allocates arrays from it. When the scope closes, the offset resets and memory is reused without deallocation.

### 1.1 Core Abstractions

| Class | Path | Purpose |
|-------|------|---------|
| `MemoryWorkspace` | `nd4j-api/.../api/memory/MemoryWorkspace.java` | Interface — `notifyScopeEntered()`, `notifyScopeLeft()`, `alloc()` |
| `Nd4jWorkspace` | `nd4j-api/.../memory/abstracts/Nd4jWorkspace.java` | Abstract base — offset tracking, spill lists, cycle counting |
| `CpuWorkspace` | `nd4j-cpu-backend-common/.../workspace/CpuWorkspace.java` | CPU implementation — `malloc`/`free` for host memory |
| `CudaWorkspace` | `nd4j-cuda/.../workspace/CudaWorkspace.java` | CUDA implementation — `cudaMalloc`/`cudaFree` plus device memory |
| `DummyWorkspace` | `nd4j-api/.../memory/abstracts/DummyWorkspace.java` | No-op workspace, all allocations fall through to regular allocator |
| `NativeMultiBackendWorkspace` | `nd4j-api/.../memory/abstracts/NativeMultiBackendWorkspace.java` | Multi-device workspace with MESI-like coherence tracking |

### 1.2 Configuration

Workspaces are configured via `WorkspaceConfiguration` (builder pattern):

```java
WorkspaceConfiguration config = WorkspaceConfiguration.builder()
    .initialSize(100 * 1024 * 1024)       // 100 MB initial
    .policyAllocation(AllocationPolicy.OVERALLOCATE)
    .policyLearning(LearningPolicy.FIRST_LOOP)
    .policyReset(ResetPolicy.BLOCK_LEFT)
    .policySpill(SpillPolicy.EXTERNAL)
    .overallocationLimit(0.3)             // 30% extra
    .build();
```

**Policies:**

| Policy | Values | Description |
|--------|--------|-------------|
| `AllocationPolicy` | `STRICT`, `OVERALLOCATE` | Whether to allocate exactly the learned/initial size or add extra headroom |
| `LearningPolicy` | `FIRST_LOOP`, `OVER_TIME`, `NONE` | How the workspace learns the required size |
| `ResetPolicy` | `BLOCK_LEFT`, `ENDOFBUFFER_REACHED` | When to reset the bump pointer — at scope close or when buffer end is reached (circular mode) |
| `SpillPolicy` | `EXTERNAL`, `REALLOCATE`, `FAIL` | What happens when an allocation exceeds workspace capacity |
| `LocationPolicy` | `RAM`, `MMAP` | Whether workspace memory is heap-allocated or memory-mapped from a file |
| `MirroringPolicy` | `FULL` | Controls host-device mirroring on CUDA |

### 1.3 Workspace Lifecycle

```
┌──────────────────────────────────────────────────────────┐
│  try (ws = Nd4j.getWorkspaceManager()                    │
│           .getAndActivateWorkspace(config, "MY_WS")) {   │
│                                                          │
│     ┌─ notifyScopeEntered() ──────────────────────┐      │
│     │  • If FIRST_LOOP learning: track allocations │      │
│     │  • If BLOCK_LEFT: reset offset to 0          │      │
│     │  • If CIRCULAR: advance step counter          │      │
│     └──────────────────────────────────────────────┘      │
│                                                          │
│     INDArray arr = Nd4j.create(1000);                    │
│     // bump-allocated from workspace, no malloc           │
│                                                          │
│     ┌─ notifyScopeLeft() (AutoCloseable) ─────────┐      │
│     │  • Mark scope as closed                      │      │
│     │  • Purge external (spill) allocations         │      │
│     │  • Purge circular pinned allocations           │      │
│     └──────────────────────────────────────────────┘      │
│  }                                                       │
└──────────────────────────────────────────────────────────┘
```

**Circular (ENDOFBUFFER_REACHED) mode:** The workspace acts as a ring buffer. The offset advances with each allocation and only resets when the end of the buffer is reached. This is used for pipelined workloads where arrays from the previous iteration must survive until the next iteration begins.

### 1.4 Workspace Managers

| Class | Purpose |
|-------|---------|
| `BasicWorkspaceManager` | Abstract base — thread-local workspace registry, UUID generation |
| `CpuWorkspaceManager` | CPU backend workspace factory |
| `CudaWorkspaceManager` | CUDA backend workspace factory |
| `MultiBackendWorkspaceManager` | Manages workspaces across CPU and CUDA devices |

### 1.5 Workspace Deallocators

| Class | Purpose |
|-------|---------|
| `CpuWorkspaceDeallocator` | Frees host memory when CPU workspace is GC'd |
| `CudaWorkspaceDeallocator` | Frees device + host memory when CUDA workspace is GC'd |

### 1.6 DL4J Layer Workspace Manager

`LayerWorkspaceMgr` (`deeplearning4j-nn/.../workspace/LayerWorkspaceMgr.java`) maps `ArrayType` enums (e.g., `ACTIVATIONS`, `FF_WORKING_MEM`, `BP_WORKING_MEM`) to specific workspace IDs and configurations. This ensures each layer type uses appropriately-sized workspaces for its forward/backward passes.

### 1.7 Leak Vectors — Workspaces

- **Spill allocations not purged:** If a workspace scope is never closed (exception path), external/spill allocations leak.
- **Circular mode pinned delay:** Pinned allocations in circular mode are freed with a delay. If the workspace is destroyed before they're purged, they leak.
- **Workspace not destroyed:** Workspaces are tracked in `BasicWorkspaceManager`'s thread-local maps. If a thread dies without closing its workspaces, the GC/deallocator eventually cleans up — but with a delay.

---

## 2. C++ Workspace (libnd4j)

The C++ `Workspace` class (`libnd4j/include/memory/Workspace.h`) provides bump allocation for native op temporaries.

### 2.1 Structure

```
Workspace
├── _ptrHost       — host (CPU) memory buffer
├── _ptrDevice     — device (GPU) memory buffer (CUDA only)
├── _offset        — current bump pointer for primary (device) allocations
├── _offsetSecondary — current bump pointer for secondary (host) allocations
├── _spills        — vector of overflow allocations (when workspace is too small)
├── _spillsSecondary — overflow allocations for host side
└── _canaryEnabled — debug mode: 4096 bytes of 0xDE after buffer to detect overruns
```

### 2.2 Key Methods

| Method | Description |
|--------|-------------|
| `allocateBytes(numBytes)` | Bump-allocate from workspace. Falls back to spill list if full |
| `allocateBytes(type, numBytes)` | Type-aware allocation (primary = device, secondary = host) |
| `scopeIn()` / `scopeOut()` | Reset offsets — memory is reused |
| `expandBy()` / `expandTo()` | Grow the workspace for next cycle |
| `enableCanary()` / `checkCanary()` | Debug: detect buffer overruns beyond workspace boundary |

### 2.3 ExternalWorkspace

`ExternalWorkspace` (`libnd4j/include/memory/ExternalWorkspace.h`) wraps externally-managed memory as a workspace. Used when Java-side workspace memory is passed to C++ ops via `OpContext.attachWorkspace()`.

### 2.4 Java-to-C++ Workspace Bridge

`WorkspaceSessionMemMgr` creates a native C++ workspace via `NativeOps.createNativeWorkspace()` and passes its pointer to `OpContext.attachWorkspace()`. This allows C++ ops to use the same bump-allocation strategy for their internal temporaries, reducing `cudaMalloc` calls per op from O(n) to O(1).

---

## 3. CUDA Memory Pool (CudaMemoryPool)

**File:** `libnd4j/include/memory/cuda/CudaMemoryPool.h`

Singleton that wraps CUDA 11.2+ memory pool APIs (`cudaMallocAsync` / `cudaFreeAsync`) for GPU memory management.

### 3.1 Architecture

```
CudaMemoryPool (singleton)
├── pools_[MAX_DEVICES=16]         — cudaMemPool_t per device
├── hostAllocations_               — tracked pinned host allocations (failover)
├── dirtyFreeStreams_[MAX_DEVICES]  — streams with pending cudaFreeAsync (for trim)
├── peerAccessEnabled_[16][16]     — P2P access matrix
├── captureWorkspaceRanges_        — active CUDA graph capture workspace ranges
├── directAllocations_             — non-pool allocations (cudaMalloc, for weights)
├── excludedFailoverDevices_       — devices excluded from failover
├── softLimitPercent_              — proactive failover threshold (0 = disabled)
├── pinnedHostBytesUsed_           — current pinned host usage
└── pinnedHostBytesLimit_          — max pinned host bytes (0 = unlimited)
```

### 3.2 Allocation Strategy

```
allocate(size, deviceId, stream)
  │
  ├─ softLimitPercent_ > 0 && usage > threshold?
  │     └─ allocateFailover(skipSameDeviceRetry=true)
  │
  ├─ cudaMallocAsync(pool, stream)
  │     └─ success? → return pointer
  │
  └─ allocateFailover()
        ├─ Step 1: trimPool + retry on same device
        ├─ Step 2: try peer-accessible devices
        ├─ Step 2b: try non-peer devices (UVA)
        └─ Step 3: cudaMallocHost (pinned host fallback)
```

### 3.3 Capture Workspace Tracking

During CUDA graph capture, intermediate arrays are bump-allocated from a capture workspace. The pool tracks these ranges via `registerCaptureWorkspace()` so that `free()` silently skips interior pointers (freeing interior pointers would corrupt the CUDA context).

### 3.4 Direct Allocation Tracking

Weight buffers are migrated from the async pool to direct `cudaMalloc` via `registerDirectAllocation()`. This prevents long-lived weights from pinning pool blocks, which would block `trimPool()` from reclaiming freed intermediate memory.

### 3.5 Pool Trim

`trimPool(deviceId)` syncs only the streams that have had `cudaFreeAsync` issued (tracked in `dirtyFreeStreams_`), then calls `cudaMemPoolTrimTo()`. This avoids blocking unrelated compute work on other streams.

### 3.6 Leak Vectors — CudaMemoryPool

- **Missing trimPool after releaseGpuIntermediates:** Arrays are freed via `cudaFreeAsync`, but pool reserved memory is not returned to the OS until `trimPool()` is called.
- **Capture workspace not unregistered:** If a CUDA graph is destroyed without calling `unregisterCaptureWorkspace()`, the range stays in the registry indefinitely.
- **Pinned host accumulation:** Failover to `cudaMallocHost` allocations are tracked but only freed when `free()` recognizes the pointer. If the pointer provenance is lost, pinned memory leaks.

---

## 4. Trie-Based Caches

The codebase uses trie data structures for high-performance caching of shape information and TAD (Tensor Along Dimension) metadata. These caches are permanent (no eviction) and grow monotonically during the process lifetime.

### 4.1 DirectShapeTrie

**File:** `libnd4j/include/helpers/DirectShapeTrie.h`

Caches `ConstantShapeBuffer` objects keyed by shape-info arrays (rank + dimensions + strides + dtype + flags). Used by `ConstantShapeHelper` to deduplicate shape buffers.

```
DirectShapeTrie
├── 256 striped roots (ShapeTrieNode*)     — hash-partitioned for concurrency
├── 256 striped mutexes                     — per-stripe locking
├── _current_entries / _peak_entries        — cache statistics
└── _shutdownInProgress                     — prevents cleanup during JVM exit
```

**Key properties:**
- **No eviction.** Entries are never removed during normal operation. `clearCache()` exists but is only called during test cleanup.
- **Shutdown safety.** Destructor intentionally leaks all memory to avoid SIGSEGV during JVM static destruction (memory allocators may already be destroyed).
- **Striped locking.** 256 stripes (up from 32) to reduce contention on concurrent shape lookups.
- **Padded allocation.** `ShapeTrieNode::operator new` adds 4096 bytes of padding to protect adjacent glibc chunks from overruns.

### 4.2 DirectTadTrie

**File:** `libnd4j/include/helpers/DirectTadTrie.h`

Caches `TadPack` objects (TAD shapes + offsets) keyed by (original shape + dimension list). Used by `ConstantTadHelper`.

```
DirectTadTrie
├── Striped roots (TadTrieNode*)
├── TadPackSignature per node              — stores original shape, rank, dtype, numTads for validation
└── shared_ptr<TadPack> ownership          — prevents deletion while TAD is in use
```

**Key properties:**
- **No eviction.** Same as shape trie — permanent cache.
- **Signature validation.** `TadPackSignature` stores the original array's shape (not the TAD sub-array shape) to prevent collisions between arrays with same TAD shape but different original shapes.

### 4.3 TypedTrie (Generic)

**File:** `libnd4j/include/helpers/generic/TypedTrie.h`

Template trie parameterized on key/value types. Used as the underlying storage for both shape and TAD caches:

```cpp
template class TypedTrie<std::vector<unsigned char>, std::shared_ptr<ConstantShapeBuffer>, 32>;
template class TypedTrie<std::vector<LongType>, std::shared_ptr<TadPack>, 32>;
```

Provides `get()`, `insert()`, `remove()`, `cleanup()`, and per-stripe statistics.

### 4.4 ConstantShapeHelper

**File:** `libnd4j/include/helpers/ConstantShapeHelper.h`

Singleton facade over `DirectShapeTrie`. All shape buffer creation in the system goes through this class. Provides convenience methods for creating shape buffers with various flag combinations (view, copy-offset, needs-copy, etc.).

**Key methods:**
- `bufferForShapeInfo(DataType, char order, vector<LongType> shape)` — create or retrieve cached shape buffer
- `createFromExisting(LongType* shapeInfo)` — cache an externally-created shape info
- `clearCache()` — empty the trie (test cleanup only)
- `getCachedEntries()` / `getCachedBytes()` — statistics

### 4.5 ConstantTadHelper

**File:** `libnd4j/include/helpers/ConstantTadHelper.h`

Singleton facade over `DirectTadTrie`. All TAD calculations go through this class.

**Key methods:**
- `tadForDimensions(LongType* originalShape, LongType* dimensions, LongType dimLength)` — compute or retrieve TAD
- `clearCache()` — empty the trie (test cleanup only)
- `getCachedEntries()` / `getCachedBytes()` — statistics

### 4.6 Leak Vectors — Tries

- **Monotonic growth.** These caches never evict. For long-running processes with many distinct shapes (e.g., dynamic sequence lengths), memory usage grows unboundedly.
- **Shutdown leaks are intentional.** The destructors deliberately leak to avoid SIGSEGV. This is correct behavior — the OS reclaims everything at exit.

---

## 5. MmulHelper Cast Cache

**File:** `libnd4j/include/helpers/cuda/MmulHelper.cu`

Thread-local cache of FP16/FP32 cast buffers used during mixed-precision matrix multiplication on CUDA. When a matmul receives FP16 inputs but the BLAS library requires FP32 (or vice versa), the inputs are cast into pre-allocated staging buffers.

### 5.1 Structure

```cpp
static thread_local std::vector<NDArray*> tl_castCacheA;  // Cast buffers for A operand
static thread_local std::vector<NDArray*> tl_castCacheB;  // Cast buffers for B operand
static thread_local size_t tl_castIdxA = 0;                // Current index into A cache
static thread_local size_t tl_castIdxB = 0;                // Current index into B cache
static thread_local std::vector<const void*> tl_castCacheSourcePtrA;  // Source pointer tracking
static thread_local std::vector<const void*> tl_castCacheSourcePtrB;  // Source pointer tracking
```

### 5.2 Lifecycle

| Method | Purpose |
|--------|---------|
| `resetCastCacheIndices()` | Reset A/B indices to 0. Called before CUDA graph capture to ensure deterministic cache slot ordering |
| `resetCastCacheIndicesTo(hwmA, hwmB)` | Reset to high-water mark. Used in composite replay — merged graphs own slots [0, hwm), gap matmuls start from hwm |
| `getCastCacheHighWaterMark()` | Return current (idxA, idxB) pair. Recorded after merged capture to track graph ownership |
| `clearCastCache()` | Delete all buffers and reset. Called on shape change (prefill → decode transition) |

### 5.3 Staleness Protection

Source pointer tracking (`tl_castCacheSourcePtrA/B`) detects when the input data has changed even though the cast buffer shape matches. During CUDA graph replay, the cast cache used pointer-identity to skip re-casting — this caused stale FP16 data to be used when the activation content changed between decode steps.

### 5.4 Leak Vectors — Cast Cache

- **Thread-local lifetime.** Cast buffers persist for the thread's lifetime. They are only freed when the thread exits or `clearCastCache()` is called explicitly.
- **Shape change without clear.** If a model transitions from prefill (large sequence) to decode (single token) without calling `clearCastCache()`, the old large buffers remain allocated.

---

## 6. NativePlanCache (DSP Plan Cache)

**File:** `libnd4j/include/graph/NativePlanCache.h`

LRU cache of compiled `NativeDynamicShapePlan` objects. Each plan represents a compiled execution schedule (slot ordering, CUDA graph segments, matmul configurations) for a specific set of input shapes.

### 6.1 Key Structure

```
NativePlanCache
├── Key: (outputSetHash, phShapeContentHash, phCount, graphExecutionMode, threadId)
├── LRU list: front = MRU, back = LRU
├── map_: Key → LRU iterator (O(1) lookup)
└── pinnedPlans_: plans currently in use (eviction-protected)
```

### 6.2 Budget Enforcement

Two eviction triggers on every insert:
1. **Hard cap:** `lru_.size() > DspConfig::planCacheMaxPlans()` — evict LRU until under limit
2. **Memory soft cap:** estimated cache footprint > `planCacheBudgetFraction * freeDeviceMem` — evict LRU until under budget

**Estimated per-plan cost:** 64 MiB (conservative estimate; each plan owns CUDA graph handles, intermediate arrays, staging buffers).

### 6.3 Pinning

Plans returned by `getOrInsert()` are automatically pinned. The caller must call `unpinPlan()` when done to make it eligible for eviction. This prevents mid-execution eviction of the active plan.

### 6.4 Thread Isolation

Each thread gets its own plan instance (keyed by `threadId`). Mutable execution state (output slots, staging buffers, segment lifecycle) is never shared across concurrent `sd.output()` calls.

### 6.5 Shutdown Safety

`setShutdownInProgress(true)` prevents CUDA API calls during JVM teardown. When set, `unpinPlan()` and eviction skip plan deletion entirely — the OS reclaims all memory at process exit.

### 6.6 Leak Vectors — Plan Cache

- **Pinned plans not unpinned.** If an exception prevents `unpinPlan()`, the plan becomes permanently eviction-protected.
- **Per-thread instances.** In thread-pool scenarios, each thread holds its own plan copy. Thread pool size × plan count can be significant.
- **64 MiB estimate.** The per-plan estimate may undercount actual GPU memory (CUDA graph handles, intermediate arrays).

---

## 7. Plan-Based Memory Management (DSP)

The Dynamic Shape Plan (DSP) system is the execution engine for SameDiff inference. Each plan owns substantial GPU memory — intermediate arrays, CUDA graph handles, capture workspaces, staging buffers, and cuBLAS workspace. Understanding the plan lifecycle is critical for memory management in production inference.

### 7.1 NativeDynamicShapePlan — Memory Ownership

**File:** `libnd4j/include/graph/NativeDynamicShapePlan.h`

A compiled plan owns the following memory:

| Field | Type | What It Owns | Freed By |
|-------|------|--------------|----------|
| `outputSlots_` | `NDArray**` | One NDArray per slot — intermediate computation results | `releaseGpuIntermediates()` (non-weight slots) |
| `planOwnedArrays_` | `unordered_set<NDArray*>` | Registry of arrays allocated by the plan (vs. external inputs) | Destructor deletes only these |
| `contextPool_` | `Context**` | Pre-allocated Context objects per slot | Destructor |
| `placeholderStagingBuffers_` | `NDArray**` | Device-side staging for variable external inputs | Destructor |
| `effectiveExternals_` | `NDArray**` | Resolved external inputs (staging for variable, original for constant) | Destructor |
| `segments_` | `vector<GraphSegment>` | CUDA graph segments with replay handles | `releaseGpuIntermediates()` |
| `frozenProtectedRefBuffers_` | `vector<DataBuffer*>` | DataBuffers with frozen refs added by this plan | Released on unfreeze |
| `frozenOutputRefBuffers_` | `vector<DataBuffer*>` | Output slot DataBuffers with frozen refs | Released on unfreeze |
| `protectedWeightBuffers_` | `unordered_set<DataBuffer*>` | Model weight buffers — NEVER freed during cleanup | Never (weight lifetime) |
| `slotOwnership_` | `SlotBufferInfo*` | Per-slot buffer ownership tracking (SLOT_OWNED, WEIGHT, VIEW_OF_SLOT, etc.) | Destructor |
| `colorMap_` | `DspBufferColorMap` | Compile-time buffer sharing for non-overlapping slots | Ejected on shape change |
| `trace_` | `DspExecutionTrace*` | Execution trace ring buffer | Destructor |
| `steadyStateExecCtx_` | `void*` | Cached execution context for steady-state replay | `releaseGpuIntermediates()` / Destructor |

On CUDA, additional per-plan resources:
- `executionCompleteEvent_` — cudaEvent_t for cross-stream sync
- `steadyStateCrossStreamEvent_` — reused cudaEvent_t
- `lastCaptureAudit_` — per-op CUDA node contribution tracking

### 7.2 Plan Phase Lifecycle

Plans follow a strict phase progression that cannot go backwards:

```
SLOT_BY_SLOT ──→ SHAPES_FROZEN ──→ REPLAYING
     │                  │                │
     │                  │                └─ Steady state: graph replay
     │                  │                   active, pointers stable
     │                  │
     │                  └─ All output shapes are constant.
     │                     Shape inference skipped.
     │                     Per-segment generation counters track
     │                     pointer stability.
     │
     └─ No assumptions. Shapes and pointers may change.
        Each op executed individually.
```

**Phase transitions are one-way.** To change shapes (e.g., prefill → decode), the plan must be destroyed and a new one compiled from the cache. This is enforced by `resetForNextPage()`.

### 7.3 Slot Lifecycle State Machine

Each slot within a plan has its own lifecycle managed by `SlotPhase`:

```
BUILDING ──→ SEALED
  │              │
  │              ├─ isConstant = true  → FROZEN_CONSTANT (skip execution entirely)
  │              ├─ isViewProducer     → output aliases input buffer
  │              └─ shapeCacheValid    → shape inference skipped
  │
  └─ Shape cache being populated, view status being determined
```

### 7.4 Segment Lifecycle

Plans are divided into segments for CUDA graph capture:

```
GraphSegment
├── SegmentLifecycleState
│   ├── NEEDS_WARMUP       → Run slot-by-slot to determine shapes/pointers
│   ├── NEEDS_COMPILE      → Ready for graph capture
│   ├── CAPTURE_PENDING    → Capture in progress
│   ├── REPLAYING          → Captured graph being replayed
│   └── FAILED             → Capture failed, fall back to slot-by-slot
│
├── GraphReplayHandle*     → Platform-specific replay (CUDA graph, CPU functional)
│   ├── captureWorkspacePtr_    → Pre-allocated workspace for capture temporaries
│   ├── capturedExternalAddrs_  → Address snapshot for stale detection
│   └── capturedHostPtrs_       → Pinned host pointers that must persist
│
└── ReplayState
    ├── EMPTY → CAPTURING → CAPTURED → READY
    └── ERRORED
```

### 7.5 GraphReplayHandle — Capture Workspace Memory

**File:** `libnd4j/include/graph/GraphReplayHandle.h`

Each replay handle (CUDA graph, CPU functional, future Metal/Vulkan) owns:

1. **Capture workspace** (`captureWorkspacePtr_`): Pre-allocated GPU buffer for PointersManager temporaries during capture. Can be external (shared across segments) or self-owned.
2. **Address snapshots** (`capturedExternalAddrs_`): Device buffer addresses of external inputs at capture time. Mismatch on replay = stale graph.
3. **Pinned host pointers** (`capturedHostPtrs_`): Host memory allocated during capture that the graph reads from recorded addresses. Must persist for graph lifetime.

### 7.6 DspBufferPool — Cross-Plan Buffer Reuse

**File:** `libnd4j/include/graph/DspBufferPool.h`

Per-device singleton pool of reusable GPU `DataBuffer` objects. Eliminates `cudaMalloc` overhead when plans are passivated and reactivated.

```
DspBufferPool (per-device singleton)
├── available_: (numElements, dtype) → vector<DataBuffer*>
├── pooledSet_: double-release detection
├── Stats: totalAcquired, totalReused, pooledBytes, pooledCount
│
├── acquire(numElements, dtype)  → return pooled buffer or allocate fresh
├── release(buffer, numElements, dtype) → return buffer to pool
└── trim(targetFreeBytes) → free pooled buffers under memory pressure
```

**Cross-plan sharing example:** Plan A (decode, active) releases colored buffers → Plan B (prefill, passivated) can acquire them on reactivation. For same-model plans with matching intermediate shapes, pool hit rate is very high.

### 7.7 Plan Lifecycle — Complete Flow

```
┌─────────────────────────────────────────────────────────────────────┐
│  Java: DynamicShapePlanExecutor.executeNative()                     │
│                                                                     │
│  1. NativePlanCache.getOrInsert(key, factory)                      │
│     ├── Cache hit?  → pin plan, return existing                     │
│     └── Cache miss? → factory() compiles new plan, insert, pin      │
│                                                                     │
│  2. execute(plan, externalInputs)                                   │
│     ├── Phase SLOT_BY_SLOT:                                         │
│     │   ├── Shape inference per slot                                │
│     │   ├── Allocate output slots (bump or cudaMalloc)             │
│     │   ├── Execute each op individually                            │
│     │   └── Detect shape stability → advance to SHAPES_FROZEN      │
│     │                                                               │
│     ├── Phase SHAPES_FROZEN:                                        │
│     │   ├── Detect pointer stability                                │
│     │   ├── Segment warmup (determine capture boundaries)           │
│     │   ├── Freeze slot states                                      │
│     │   └── Advance to REPLAYING when all segments ready            │
│     │                                                               │
│     └── Phase REPLAYING:                                            │
│         ├── Sync external inputs (D2D staging for variables)       │
│         ├── Refresh gap ops (matmuls excluded from graphs)          │
│         └── Replay captured CUDA graphs per segment                 │
│                                                                     │
│  3. Extract outputs (zero-copy from outputSlots_)                   │
│                                                                     │
│  4. NativePlanCache.unpinPlan(plan)  ← MUST call to allow eviction │
└─────────────────────────────────────────────────────────────────────┘
```

### 7.8 Plan Cleanup Methods

| Method | Scope | What It Frees | When Used |
|--------|-------|---------------|-----------|
| `releaseGpuIntermediates()` | GPU memory only | Non-weight outputSlots_, CUDA graph handles, replay workspaces, cuBLAS workspace, MmulHelper cast cache, batch arrays | Between VLM decode runs |
| `passivate()` | GPU buffers | Releases colored buffers to DspBufferPool | When plan evicted from active use but kept in cache |
| `reactivate()` | N/A | Clears passivated flag, re-warmup on next execute | On cache hit for passivated plan |
| `resetForNextPage()` (Java) | Full reset | releaseGpuIntermediates + destroy native handle + unpin from cache + clear Java state | Between VLM pages (shape change) |
| `resetForNextPageDecode()` (Java) | Minimal | No-op (decode shapes are invariant) | Between decode pages (no shape change) |
| `close()` (Java) | Final | All resources + native handle | Executor disposal |
| `~NativeDynamicShapePlan()` (C++) | Everything | All owned arrays, contexts, segments, staging, traces | Cache eviction or Java close |

### 7.9 Leak Vectors — Plan Memory

- **Plan not unpinned from cache.** If `unpinPlan()` is not called (exception path), the plan is permanently eviction-protected, holding GPU memory indefinitely.
- **releaseGpuIntermediates without trimPool.** GPU memory is freed via `cudaFreeAsync` but pool reserved memory remains until `trimPool()` is explicitly called. `releaseGpuIntermediates()` includes trimPool internally.
- **Frozen refs not released.** `frozenProtectedRefBuffers_` and `frozenOutputRefBuffers_` hold addRef counts on DataBuffers. If the plan is destroyed without releasing these refs, the DataBuffers' ref counts never reach zero.
- **Cross-plan staging leak.** `placeholderStagingBuffers_` are allocated once and persist for the plan's lifetime. With many concurrent threads, each thread holds its own plan with its own staging buffers.
- **Buffer pool accumulation.** `DspBufferPool` holds freed buffers indefinitely until `trim()` is called or the pool is destroyed.

### 7.10 GraphExecutionMode — Backend Selection

**File:** `nd4j-api/.../execution/GraphExecutionMode.java`

Each DSP plan runs under one `GraphExecutionMode`. Set via `sd.setGraphExecutionMode(mode)`.

| Mode | Code | Description |
|------|------|-------------|
| `AUTO` | 0 | Default. Tries Triton → NVRTC → PTX → CUDA Graphs → slot-by-slot |
| `SLOT_BY_SLOT` | 1 | No fusion, no graph capture. Correctness baseline |
| `CUDA_GRAPHS` | 2 | CUDA graph capture/replay. Near-zero launch overhead |
| `NVRTC_JIT` | 3 | CUDA C++ source fusion, compiled with NVRTC at runtime |
| `PTX_JIT` | 4 | PTX assembly generation for element-wise fusion |
| `TRITON` | 5 | MLIR-based fusion (TTIR → TTGIR → LLVM → PTX). Best optimization |
| `MLX` | 6 | Apple Silicon Metal Performance Shaders |
| `ARM_HYBRID` | 7 | MLIR + NEON/SVE + optional Vulkan GPU offload |
| `NNAPI` | 8 | Android Neural Networks API (Hexagon DSP, NPU) |
| `HIP_GRAPHS` | 9 | AMD ROCm graph capture/replay |
| `LEVEL_ZERO` | 10 | Intel mutable command list replay |
| `VULKAN` | 11 | Cross-vendor compute command buffer replay |
| `METAL` | 12 | Apple indirect command buffer replay |
| `TPU` | 13 | Google TPU via PJRT/XLA |
| `HEXAGON` | 14 | Qualcomm NPU via hexagon-mlir |
| `OPENVINO` | 15 | Intel OpenVINO CPU graph backend |
| `EMULATED_REPLAY` | 17 | Slot-by-slot with full lifecycle diagnostics (diagnostic bridge) |
| `SHAPE_INFERENCE_ONLY` | 18 | Shape propagation only, no compute kernels |

**Mode classification:**
- `requiresGraphBackend()`: AUTO, CUDA_GRAPHS, TRITON, NVRTC_JIT, PTX_JIT, HIP_GRAPHS, LEVEL_ZERO, VULKAN, METAL
- `isSlotBySlot()`: SLOT_BY_SLOT, EMULATED_REPLAY, SHAPE_INFERENCE_ONLY

Each mode gets its own plan in the cache — the mode code is part of the cache key.

### 7.11 Plan Swapping (redispatchForCurrentShapes)

**File:** `nd4j-api/.../execution/DynamicShapePlanExecutor.java`

When placeholder shapes change between executions (e.g., prefill seq=N → decode seq=1), the executor swaps to a different plan in the C++ `NativePlanCache`. This is the core mechanism that lets VLM models alternate between prefill and decode without recompilation.

```
executeNative()
  │
  ├── computePlaceholderShapeHash(placeholderArrays)
  │
  ├── shapesChanged = (currentHash != lastDispatchedShapeHash)?
  │
  ├── needsRedispatch = (handle null || not frozen || shapesChanged)?
  │
  └── if needsRedispatch:
        redispatchForCurrentShapes(placeholderArrays)
          │
          ├── nativeOps.dispatchNativePlan(cache, planBytes, outputs, phShapes, mode)
          │     └── C++ NativePlanCache::getOrInsert(key)
          │           ├── Cache hit?  → return existing pinned plan
          │           └── Cache miss? → compile new plan, insert, pin, return
          │
          └── if newHandle.address() != oldHandle.address():
                ├── SAME shapes + frozen? → BUG: PLAN_CACHE_BUG error
                ├── DIFFERENT shapes + frozen? → FROZEN MULTI-PLAN SWITCH
                │     ├── Accept new handle (both stay pinned)
                │     ├── Clear per-shape caches (cachedInputArrays, etc.)
                │     ├── setPlanShapesFrozen(newHandle, true)
                │     └── Close zero-copy output cache
                ├── SAME shapes + wasEverFrozen? → SUPPRESSED (keep old handle)
                └── NORMAL (pre-freeze):
                      ├── unpinNativePlan(cache, oldHandle)
                      ├── Accept new handle
                      ├── Clear cached inputs and frozen state
                      └── Reset frozenCallCount to 0
```

**Key invariants:**
- Plan swaps after freeze for the SAME shapes are treated as a bug (throws `PLAN_CACHE_BUG`)
- Plan swaps for DIFFERENT shapes during frozen state are legitimate (VLM multi-page pattern)
- The C++ cache owns plan lifetimes — Java never frees plan handles directly
- Both prefill and decode plans stay pinned simultaneously for fast switching

### 7.12 Segment Execution Model (Islands and Gaps)

The DSP divides the op graph into **segments** — contiguous ranges of slots that are executed together. Segments are classified as either **capturable** (can be recorded into a CUDA graph / compiled by a JIT backend) or **non-capturable** (must run slot-by-slot, typically because they contain ops with value-dependent output shapes or require external workspace).

#### 7.12.1 GraphSegmentDef — Segment Definition

**File:** `libnd4j/include/graph/NativeDynamicShapePlan.h`

```cpp
struct GraphSegmentDef {
  int startSlot;                  // First slot index (inclusive)
  int endSlot;                    // Last slot index (exclusive)
  bool isCapturable;              // Can this segment be captured into a graph?
  bool hasValueDepOps;            // Any slot has outputShapeDependsOnInputValues?
  ShapeKeyState shapeKeyState;    // Shape stability tracking
  std::string backendOverride;    // Force a specific backend ("" = auto)
  bool allFrozenConstants;        // Every slot is FROZEN_CONSTANT (skip entirely)
  SelectedBackend selectedBackend; // Resolved at buildSegments() time
  SegmentContract contract;       // Integrity invariants
};
```

#### 7.12.2 GraphSegmentExec — Segment Runtime State

```cpp
struct GraphSegmentExec {
  SegmentPhase segPhase;                    // PRIMARY lifecycle state machine
  SegmentLifecycleState lifecycleState;     // Legacy (derived from segPhase)
  SegmentExecutor* segExecutor;             // New-style 3-phase executor
  GraphReplayHandle* replayHandle;          // CUDA graph / backend replay handle
  int warmupExecCount;                      // Number of warmup executions
  LongType shapeKey;                        // Content hash of all output shapes
  LongType lastCapturedShapeKey;            // Shape key when graph was captured
};
```

#### 7.12.3 SegmentExecutor — 3-Phase Lifecycle

**File:** `libnd4j/include/graph/SegmentExecutor.h`

The modern segment executor uses a simplified 3-state machine:

```
BUILDING ──→ SEALED     (capture success — irreversible)
    │
    └──→ FAILED          (permanent — slot-by-slot fallback)
```

| Phase | Description |
|-------|-------------|
| `BUILDING` | Warmup, compile, capture all happen here. Shapes mutable |
| `SEALED` | Replay only. Handle, arg table, shape key are ALL immutable |
| `FAILED` | Terminal. Slot-by-slot fallback. Never retried |

**Shape drift handling:** If shapes change after SEALED, the executor is destroyed and replaced with a fresh BUILDING executor (executor replacement pattern). This replaced the fragile demoteFrozenSlotStates/restoreSlotStates approach.

**Arg table stability:** The old `argTableStable` boolean (manually managed in 5+ locations) was replaced with address-key comparison: `computeInputAddrKey()` returns a hash of all input buffer addresses. If unchanged, replay proceeds without refreshing arg tables (zero-cost hot path).

#### 7.12.4 Gap Operations

Gaps are ops that cannot be captured into CUDA graphs — primarily cuBLAS matmuls that require external workspace allocation. Gap ops are:
- Excluded from CUDA graph capture (recorded as separate, non-graph segments)
- Re-executed during replay (their kernel arguments must be refreshed)
- Optionally batch-zeroed (`batchZero` config) for efficient memory initialization

The `DspConfig.maxCapturableGapSlots()` controls how many gap slots can be included in a captured segment (default: 32). `gapCaptureBlockExternalWorkspace` blocks cuBLAS matmul from gap capture to prevent OOM in composite replay.

### 7.13 DspConfig — Configuration Reference

**File:** `libnd4j/include/system/config/DspConfig.h`

All DSP behavior is controlled through `DspConfig` (C++ singleton, accessed via `sd::Environment::getInstance().dspConfig()`). Each setting is initialized from environment variables via `initFromEnvironment()`.

#### 7.13.1 Batch Operations

| Setting | Default | Env Var | Description |
|---------|---------|---------|-------------|
| `batchZero` | `true` | `ND4J_DSP_BATCH_ZERO` | Batch zero-fill operations |
| `batchZeroVerbose` | `false` | `ND4J_DSP_BATCH_ZERO_VERBOSE` | Log batch zero operations |
| `batchZeroGapOnly` | `true` | `ND4J_DSP_BATCH_ZERO_GAP_ONLY` | Only batch-zero gap ops |
| `batchZeroKernel` | `false` | `ND4J_DSP_BATCH_ZERO_KERNEL` | Use custom kernel for batch zero |
| `batchedGemm` | `true` | `ND4J_DSP_BATCHED_GEMM` | Batch matmul operations |

#### 7.13.2 Optimization Flags

| Setting | Default | Env Var | Description |
|---------|---------|---------|-------------|
| `castElimination` | `true` | `ND4J_DSP_CAST_ELIMINATION` | Eliminate redundant casts |
| `matmulSegmentation` | `false` | `ND4J_DSP_MATMUL_SEGMENTATION` | Segment at matmul boundaries |
| `fp16Compute` | `false` | `ND4J_DSP_FP16_COMPUTE` | Use FP16 for intermediate compute |
| `cublasTf32Enabled` | `false` | `ND4J_DSP_CUBLAS_TF32` | Enable cuBLAS TF32 math mode |
| `cublasCaptureWorkspace` | `true` | `ND4J_DSP_CUBLAS_CAPTURE_WORKSPACE` | Pre-allocate cuBLAS workspace for capture |
| `castSinkMatmul` | `false` | `ND4J_DSP_CAST_SINK_MATMUL` | Sink cast ops into matmul |
| `gapTensorCores` | `false` | `ND4J_DSP_GAP_TENSOR_CORES` | Tensor cores for gap matmuls (overhead > benefit) |
| `cublasLtGapEnabled` | `true` | `ND4J_DSP_CUBLASLT_GAP` | Use cublasLt for gap matmuls |

#### 7.13.3 Capture and Workspace Configuration

| Setting | Default | Env Var | Description |
|---------|---------|---------|-------------|
| `capturePoolEnabled` | `true` | `ND4J_DSP_CAPTURE_POOL` | Enable capture workspace pool |
| `capturePoolMaxBytes` | 1 GB | `ND4J_DSP_CAPTURE_POOL_MAX_BYTES` | Max pool size |
| `captureHostWorkspaceMb` | 32 MB | `ND4J_DSP_CAPTURE_HOST_WS_MB` | Host workspace for capture |
| `captureWorkspaceMb` | 512 MB | `ND4J_DSP_CAPTURE_WS_MB` | Device workspace for capture |
| `cublasWorkspaceMb` | 256 MB | `ND4J_DSP_CUBLAS_WS_MB` | cuBLAS workspace size |
| `graphMetadataSafetyMb` | 256 MB | `ND4J_DSP_GRAPH_METADATA_SAFETY_MB` | Reserved for graph metadata |

#### 7.13.4 OOM Recovery

| Setting | Default | Env Var | Description |
|---------|---------|---------|-------------|
| `captureOomMaxRetries` | 3 | `ND4J_DSP_CAPTURE_OOM_MAX_RETRIES` | Max OOM retry attempts |
| `captureOomRetryInterval` | 4 | `ND4J_DSP_CAPTURE_OOM_RETRY_INTERVAL` | Steps between OOM retries |
| `proactiveEvictBeforeCapture` | `true` | `ND4J_DSP_PROACTIVE_EVICT` | Evict cached plans before capture |
| `lruEviction` | `true` | `ND4J_DSP_LRU_EVICTION` | Enable LRU eviction |

#### 7.13.5 Plan Cache

| Setting | Default | Env Var | Description |
|---------|---------|---------|-------------|
| `planCacheBudgetFraction` | 0.25 | `ND4J_DSP_PLAN_CACHE_BUDGET_FRACTION` | Fraction of free device memory |
| `planCacheMaxPlans` | 64 | `ND4J_DSP_PLAN_CACHE_MAX_PLANS` | GPU hard cap on cached plans |
| `planCacheMaxPlansCpu` | 4 | `ND4J_DSP_PLAN_CACHE_MAX_PLANS_CPU` | CPU hard cap |
| `planCacheDiskEnabled` | `true` | `ND4J_DSP_PLAN_CACHE_DISK_ENABLED` | Persist plans to disk |
| `planCacheDiskForceRecompile` | `false` | `ND4J_DSP_PLAN_CACHE_FORCE_RECOMPILE` | Force recompile (ignore disk cache) |

#### 7.13.6 Frozen-Shape Transition

| Setting | Default | Env Var | Description |
|---------|---------|---------|-------------|
| `freezeMergeSegments` | `true` | `ND4J_DSP_FREEZE_MERGE_SEGMENTS` | Merge adjacent capturable segments on freeze |
| `freezeRecompile` | `false` | `ND4J_DSP_FREEZE_RECOMPILE` | Force recompile on freeze |
| `symbolicShapes` | `true` | `ND4J_DSP_SYMBOLIC_SHAPES` | Enable symbolic shape tracking |
| `symbolicShapeWarmup` | 2 | (compile-time) | Warmup steps for symbolic shapes |

#### 7.13.7 Diagnostics

| Setting | Default | Env Var | Description |
|---------|---------|---------|-------------|
| `diagnosticsTrace` | `false` | `ND4J_DSP_TRACE` | Enable execution trace ring buffer |
| `diagnosticsTiming` | `false` | `ND4J_DSP_TIMING` | Enable per-segment timing |
| `diagnosticsNativeDump` | `false` | `ND4J_DSP_NATIVE_DUMP` | Dump native plan state |
| `diagExecLimit` | 0 | `ND4J_DSP_DIAG_EXEC_LIMIT` | Max exec count for verbose output (0 = unlimited) |
| `diagDetailLimit` | 20 | `ND4J_DSP_DIAG_DETAIL_LIMIT` | Max mismatch entries to log |
| `traceSlot` | -1 | `ND4J_DSP_TRACE_SLOT` | Specific slot index to trace (-1 = none) |
| `traceExtInput` | -1 | `ND4J_DSP_TRACE_EXT_INPUT` | Specific ext input to trace (-1 = none) |

#### 7.13.8 Java-Side DSP Flags

| Property / API | Default | Description |
|----------------|---------|-------------|
| `SameDiff.dspAutoCompileEnabled` | `true` | Auto-compile plans when shapes stabilize |
| `SameDiff.dspNativeAutoCompileEnabled` | `true` | Use native C++ executor for compiled plans |
| `InferenceSession.DYNAMIC_SHAPE_PLAN_ENABLED` | `true` | Master switch for DSP compilation |
| `nd4j.dsp.nativeExecutor.enabled` (system property) | `"true"` | System-wide native executor toggle |
| `SameDiff.setGraphExecutionMode(mode)` | `AUTO` | Backend selection per SameDiff instance |
| `sd.setDspAutoCompileEnabled(true/false)` | - | Per-instance auto-compile toggle |

### 7.14 Buffer Coloring (DspBufferColorMap)

**File:** `libnd4j/include/graph/DspBufferColorMap.h`

Buffer coloring is a compile-time memory optimization analogous to **register allocation** — the "registers" are physical GPU buffers. Slots with non-overlapping live ranges that have compatible shapes share a single physical `DataBuffer`, reducing peak GPU memory usage.

#### 7.14.1 Algorithm

```
Liveness Analysis (from NativePlanCompiler)
  │  producerStep[i] = step where slot i is produced
  │  lastConsumerStep[i] = step where slot i is last consumed
  │
  ├── Extend liveness for view parents
  │     (VIEW_OF_SLOT children extend parent's lastConsumer)
  │
  ├── Group slots by (shape, dtype, device)
  │
  ├── Within each group: greedy interval coloring
  │     Slots with non-overlapping [producer, lastConsumer] get same color
  │
  └── Each color → one physical DataBuffer (master slot keeps its buffer,
      others get new NDArrays wrapping the master's buffer)
```

#### 7.14.2 Safety Rules

Slots that are **never colored:**
- `VIEW_OF_SLOT` — their parent's buffer is not ours to share
- View parents (slots with `viewRefCount > 0`) — children need stable buffer addresses
- Requested output slots — user needs dedicated buffers
- Non-`SLOT_OWNED` buffers — weights, workspace allocations

#### 7.14.3 Lifecycle

| Method | When | What |
|--------|------|------|
| `compute()` | After SHAPES_FROZEN | Assigns colors from liveness + ownership data |
| `apply()` | After compute | Replaces per-slot buffers with shared color buffers |
| `eject()` | On shape change / OOM | Restores per-slot dedicated buffers from pool |
| `validate()` | Debug mode, every execute | Checks invariants (same-color = same DataBuffer, no overlaps) |
| `reset()` | On unfreeze / shape change | Clears assignments (call eject first if applied) |

#### 7.14.4 Introspection

```cpp
DspBufferColorMap::ColoringReport r = colorMap_.report();
// r.totalSlots, r.coloredSlots, r.numColors
// r.bytesBefore, r.bytesAfter, r.bytesSaved
// r.numShapeGroups, r.largestGroupSize
```

### 7.15 SlotBufferOwnership — Buffer Classification

**File:** `libnd4j/include/graph/SlotBufferOwnership.h`

Every output slot has a `SlotBufferInfo` that classifies who owns its buffer. This replaces ad-hoc tracking (protectedWeightBuffers_, slotViewOutputs_, dedup sets) with a single source of truth.

```cpp
enum class BufferOwnership : uint8_t {
  UNSET,           // Not yet determined (first execution)
  SLOT_OWNED,      // Allocated by this slot — freeable on reuse/cleanup
  VIEW_OF_SLOT,    // View into another slot's buffer (parentSlotIdx set)
  VIEW_OF_WEIGHT,  // View into an external weight/constant (never free)
  WEIGHT,          // External constant/variable buffer (never free)
  WORKSPACE,       // Workspace-allocated (freed by workspace)
};

struct SlotBufferInfo {
  BufferOwnership ownership;
  int parentSlotIdx;      // VIEW_OF_SLOT: which slot this views
  int deviceId;           // Which GPU (-1 = CPU/auto)
  DataBuffer* dataBuffer; // Weak ref for identity check
  int viewRefCount;       // Number of VIEW_OF_SLOT children

  bool canFree() const;     // SLOT_OWNED?
  bool canFreeNow() const;  // SLOT_OWNED && viewRefCount == 0?
  bool isView() const;      // VIEW_OF_SLOT || VIEW_OF_WEIGHT?
  bool isProtected() const; // WEIGHT || VIEW_OF_WEIGHT?
};
```

**Memory impact:** Correct buffer ownership classification prevents:
- Double-frees (freeing a VIEW_OF_SLOT that shares its parent's buffer)
- Use-after-free (freeing a SLOT_OWNED buffer while VIEW_OF_SLOT children exist)
- Weight corruption (freeing WEIGHT buffers during intermediate cleanup)

### 7.16 DspExecutionTrace — Ring Buffer Tracing

**File:** `libnd4j/include/graph/DspExecutionTrace.h`

Lock-free ring buffer of structured execution events. 512 events × 48 bytes = 24 KB per plan. Zero-allocation at record time.

#### 7.16.1 Event Kinds

| Kind | Description |
|------|-------------|
| `SEGMENT_DISPATCH` | Segment dispatched to a backend |
| `SLOT_WRITTEN` | Output slot array was written/replaced |
| `BUFFER_REPLACED` | Buffer pointer changed for a slot |
| `EXT_INPUT_SYNCED` | External input synced to device |
| `GRAPH_CAPTURED` | CUDA graph capture completed |
| `GRAPH_REPLAYED` | CUDA graph replay launched |
| `PHASE_TRANSITION` | Plan or segment phase changed |
| `ARRAY_FREED` | Plan-owned array freed |
| `SHAPE_KEY_CHANGED` | Segment shape key changed (triggers rebuild) |
| `CAPTURE_ABORTED` | CUDA graph capture aborted |
| `ERROR_OCCURRED` | Error during execution |
| `LIFECYCLE_TRANSITION` | Segment lifecycle state transition |

#### 7.16.2 Event Structure

```cpp
struct DspTraceEvent {       // 48 bytes, zero-alloc
  TraceEventKind kind;       // Event type
  int8_t segIdx;             // Segment (-1 = plan-level)
  uint8_t backendId;         // SelectedBackend enum
  uint8_t prevState;         // For transitions
  uint8_t newState;          // For transitions
  int32_t slotIdx;           // Slot (-1 = N/A)
  int32_t slotRangeEnd;      // End slot (segments)
  uint32_t seqNo;            // Monotonic sequence number
  uint32_t execCount;        // Plan execution count at event time
  uint64_t bufAddrHash;      // FNV-1a of relevant buffer addresses
  uint64_t timestampNs;      // Nanoseconds since plan creation
  uint64_t detail;           // Event-specific (shape key, error code, etc.)
};
```

#### 7.16.3 Usage

```cpp
// Recording (via macros — no-op when trace is null)
DSP_TRACE_SEG_DISPATCH(trace_, segIdx, backendId, startSlot, endSlot, execCount, shapeKey);
DSP_TRACE_GRAPH_CAPTURED(trace_, segIdx, execCount, startSlot, endSlot, nodeCount);
DSP_TRACE_PHASE(trace_, segIdx, prevPhase, newPhase, execCount);

// Dump on error (last 64 events, oldest first)
DSP_TRACE_DUMP(trace_, stderr, 64);
```

Enable via `ND4J_DSP_TRACE=true` environment variable or `DspConfig::setDiagnosticsTrace(true)`.

### 7.17 AutoTuner — Cost-Model Execution Mode Selection

**File:** `nd4j-api/.../execution/AutoTuner.java`

Analyzes a compiled plan's structural properties and recommends the optimal `GraphExecutionMode`. Recommendations are cached per shape key.

#### 7.17.1 Cost Model Heuristics

| Graph Property | Recommended Mode | Rationale |
|---------------|-----------------|-----------|
| ≤5 slots | `SLOT_BY_SLOT` | Compile overhead not worth it |
| >50% value-dependent ops | `SLOT_BY_SLOT` | Graph capture can't handle dynamic shapes |
| >15% compute ops (matmul/conv) | `TRITON` | Benefits from kernel fusion |
| >60% element-wise ops | `CUDA_GRAPHS` | Benefits from reduced launch overhead |
| Mixed | `AUTO` | Let C++ backend make per-segment decisions |

#### 7.17.2 Empirical Override

After warmup executions, `recordTrialResult(shapeKey, mode, wallNanos)` feeds actual timing data. Empirical measurements override the cost model when available.

#### 7.17.3 Op Classification

- **Compute ops:** matmul, mmul, batchedgemm, conv2d, conv1d, conv3d, dot, tensordot, etc.
- **Element-wise ops:** add, multiply, relu, sigmoid, tanh, gelu, swish, cast, assign, etc.
- **Reduction ops:** reduce_sum, reduce_mean, reduce_max, norm2, etc.

### 7.18 ArrayCacheMemoryMgr — Array Reuse

**File:** `nd4j-api/.../internal/memory/ArrayCacheMemoryMgr.java`

Thread-local array cache that reuses `INDArray` objects between DSP executions. When a slot's output is released, its backing array goes into the cache keyed by `(numElements, dtype)`. On the next execution, if a slot needs an array of the same shape and type, the cached array is reused instead of allocating fresh GPU memory.

```
ArrayCacheMemoryMgr
├── DEFAULT_MAX_MEM_FRACTION = 0.25       // Max fraction of heap for cached arrays
├── DEFAULT_SMALL_ARRAY_THRESHOLD = 1024  // Arrays below this are always cached
├── DEFAULT_LARGE_ARRAY_MAX_MULTIPLE = 2.0 // Large array reuse tolerance
├── growthFactor = 1.05                   // 5% over-allocation for growing KV cache
│
├── released (ThreadLocal<Map>)           // Currently cached arrays
├── closeDeferredBuffers(protected)       // Flush deferred DataBuffer closes
└── clearCacheState()                     // Reset between pages
```

### 7.19 Frozen Input Handling — External Input Fast Paths

During frozen (steady-state) execution, the executor caches external input arrays and only re-resolves the minimal subset that changes each step.

#### 7.19.1 Input Classification

| Category | Count (typical LLM) | Behavior |
|----------|---------------------|----------|
| Constants | ~1300 | Cached once, never re-resolved |
| Variables | 0-5 | Checked for rebind via `associateArrayWithVariable()` |
| Placeholders | 2-3 | Re-resolved every step (input_ids, attention_mask, position_ids) |
| Control inputs | 0-2 | Small integral arrays driving value-dependent shape chains |
| Derived externals | 0-10 | Produced by upstream ops, re-resolved every step |

#### 7.19.2 Cached Index Arrays

To avoid iterating 1300+ external inputs every decode step, the executor builds index arrays on the first frozen call:

```java
placeholderIndices[]             // ~3 entries (input_ids, attention_mask, position_ids)
cachedVariableTypeIndices[]      // ~0-5 entries (cos/sin caches, embedding weights)
frozenControlInputIndices[]      // ~0-2 entries
frozenDerivedExternalInputIndices[] // ~0-10 entries
```

Only these indexed entries are re-resolved each step. Constants use cached arrays from `cachedInputArrays[]`.

#### 7.19.3 Zero-Copy Output Cache

When `shapesFrozen`, output arrays are wrapped via `dbCreateExternalDataBuffer` pointing directly to C++ output slot memory — no `allocate + copyBuffer` per step. These INDArrays point to C++ memory and must NOT be closed by callers.

### 7.20 DynamicShapePlanExecutor — Java Orchestration

**File:** `nd4j-api/.../execution/DynamicShapePlanExecutor.java`

The Java-side orchestrator that owns the lifecycle of a native plan handle. Key state:

| Field | Purpose |
|-------|---------|
| `nativePlanHandle` | C++ plan handle, swapped by redispatchForCurrentShapes |
| `shapesFrozen` | Java-side frozen state (mirrors C++ PlanPhase) |
| `wasEverFrozen` | Blocks same-shape plan swaps after first freeze |
| `lastDispatchedShapeHash` | Detects placeholder shape changes |
| `executionCount` | Skips cache probe on first execution |
| `cachedInputArrays[]` | External input array cache for frozen fast path |
| `zeroCopyOutputCache` | Direct C++ memory wrapping for outputs |
| `protectedConstantBuffers` | Prevents session cleanup from closing shared constants |
| `nativeExecLock` | Synchronizes execute + readback across threads |
| `directOutputMode` | Controls whether zero-copy outputs are safe to cache |

**Thread safety:** The `nativeExecLock` (ReentrantLock) spans the execute + readback window. Without it, thread A's readback races with thread B's execute, producing stale outputs. The C++ plan shares `outputSlots_` across all executions.

### 7.21 Composite Replay Schedule

When a segment contains both capturable ops (Triton islands) and non-capturable gap ops (cuBLAS matmuls, reshape), the DSP uses a **composite replay schedule** — an ordered list of alternating island and gap units.

**File:** `libnd4j/include/graph/NativeDynamicShapePlan.h`

```cpp
enum ReplayUnitKind {
  REPLAY_UNIT_TRITON_ISLAND,  // Captured graph → replay via handle
  REPLAY_UNIT_GAP,             // Execute slots directly (cuBLAS, etc.)
};

struct ReplayScheduleUnit {
  ReplayUnitKind kind;
  int startSlot, endSlot;       // Slot range for this unit
  int islandIndex;              // Index into compositeReplayHandles
  int mergedGroupId;            // ID for merged groups (freezeMergeSegments)
  bool isMergedLeader;          // Leader of a merged group
};

struct ReplaySchedule {
  vector<ReplayScheduleUnit> units;
  vector<unique_ptr<GraphReplayHandle>> compositeReplayHandles;  // per-island
  vector<unique_ptr<GraphReplayHandle>> mergedReplayHandles;     // merged groups
};
```

**Replay modes** (per segment):
- **NONE (0):** No replay — slot-by-slot execution
- **MONOLITHIC (1):** Single CUDA graph covers ALL ops in the segment
- **COMPOSITE (2):** Alternating island replay + gap slot-by-slot execution
- **SLOT_BY_SLOT (3):** Explicit slot-by-slot (no capture attempted)

**Critical invariant:** If `gapUnits > 0`, replay mode MUST be `COMPOSITE`, never `MONOLITHIC`. Monolithic replay skips gap ops entirely, producing stale/wrong output.

**Merged capture (`freezeMergeSegments=true`):** Adjacent Triton islands are merged through capture-safe gap ops into a single CUDA graph. The cuBLAS kernel call is recorded into the merged graph. Faster but can cause accuracy regression — the baked-in matmul replays stale results.

### 7.22 C++ Fusion Pass (Memory Impact)

**File:** `libnd4j/include/graph/FusionPass.h` / `impl/FusionPass.cpp`

`FusionPass::detectFusions()` runs during plan compilation and identifies fusion opportunities that eliminate intermediate buffers:

| Pass | Pattern | Memory Impact |
|------|---------|---------------|
| Cast elimination | A→B followed by B→A | Both slots marked identity — no intermediate buffers |
| Cast sink through matmul | FP16→FP32 cast before matmul | Cast marked identity; MmulHelper handles mixed precision |
| Elementwise chain | Consecutive unary/binary ops, single consumer each | Chain head executes all; tail slots skip — eliminates O(N) intermediates |
| Reduction epilogue | reduce_* → elementwise chain | Tail ops fused into reduction |
| Normalization epilogue | rms_norm/layer_norm/softmax → elementwise chain | Tail ops fused into normalization |
| Bias+activation | add(bias) → relu/sigmoid/tanh/gelu | Activation reuses add's output buffer |

Fused chain slots are marked with `isFusedChainHead` and `isFusedChainTail`. Tail slots are skipped during execution — their work is done by the chain head via a fused kernel.

### 7.23 Graph Optimizer (Java Pre-DSP Passes)

**File:** `nd4j-api/.../optimize/GraphOptimizer.java`

`GraphOptimizer.optimize()` runs before DSP compilation in a fixed-point loop (max 3 iterations). Passes that affect memory:

**Simplification (reduce slot count):**
- `UnusedFunctionOptimizations` — dead code elimination
- `ConstantFunctionOptimizations` — constant folding
- `CommonSubexpressionElimination` — deduplicates identical ops

**Fusion (eliminate intermediate buffers):**
- `AttentionFusionOptimizations` — Q/K/V attention → single SDPA op
- `HorizontalFusionOptimizations` — parallel matmuls sharing same input
- `ActivationFusionOptimizations` — sigmoid(x)*x → swish, SwiGLU detection
- `NormalizationFusionOptimizations` — RMSNorm decomposition → single op
- `RematerializationOptimizations` — duplicates cheap ops to shorten live ranges

Skip control: `-Dnd4j.optimizer.skip=PassName1,PassName2`

### 7.24 Graph Replay Backend Implementations

**File:** `libnd4j/include/graph/GraphReplayHandle.h`

Abstract interface with `ReplayState`: `EMPTY → CAPTURING → CAPTURED → READY → ERRORED`.

| Backend | File | API Surface |
|---------|------|-------------|
| `CudaGraphReplayHandle` | `graph/cuda/CudaGraphReplayHandle.h` | `cudaStreamBeginCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch` |
| `FunctionalReplayHandle` | `graph/cpu/FunctionalReplayHandle.h` | CPU: caches op dispatch, skips shape inference on replay |
| `HipGraphReplayHandle` | `graph/hip/HipGraphReplayHandle.h` | AMD ROCm `hipGraph_t` capture/replay |
| `TpuReplayHandle` | `graph/tpu/TpuReplayHandle.h` | Google TPU via PJRT/HLO compilation |
| `VulkanReplayHandle` | `graph/vulkan/VulkanReplayHandle.h` | `VkCommandBuffer` replay |
| `MetalReplayHandle` | `graph/metal/MetalReplayHandle.h` | Apple `MTLIndirectCommandBuffer` replay |
| `LevelZeroReplayHandle` | `graph/levelzero/LevelZeroReplayHandle.h` | Intel mutable command list |
| `HexagonReplayHandle` | `graph/hexagon/HexagonReplayHandle.h` | Qualcomm Hexagon NPU |

Factory: `GraphReplayFactory.cpp` selects the appropriate handle based on `GraphExecutionMode`.

### 7.25 Control Flow in DSP

Control flow ops (if/while) create non-capturable segments in the DSP graph.

**File:** `nd4j-api/.../execution/DynamicShapeSlot.java`

```java
public static final byte CF_NONE = 0;
public static final byte CF_SWITCH = 1;        // Branch selection
public static final byte CF_MERGE = 2;          // Branch convergence
public static final byte CF_ENTER = 3;          // Enter loop frame
public static final byte CF_EXIT = 4;           // Exit loop frame
public static final byte CF_NEXT_ITERATION = 5; // Loop back edge
public static final byte CF_LOOP_COND = 6;      // Loop condition
```

Each slot has a `controlFlowType` (default `CF_NONE`). For `NextIteration` ops, `loopBackSlot` gives the index of the `Merge` slot to jump back to. `FrameInfo` tracks the TF-style frame (loop scope) context with `frameName`, `iteration`, and `parentFrame`.

**Memory impact:** Control flow ops force segment boundaries (non-capturable segments). Dead branches from Switch/Merge produce arrays with no live data.

### 7.26 DspDiagnostics — Full Diagnostics System

**Files:** `libnd4j/include/graph/DspDiagnostics.h` (C++), `nd4j-api/.../diagnostics/DspDiagnostics.java` (Java)

The full diagnostics system is a C++ ring buffer (65,536 events, 512 bytes each) with Java JNI wrappers. It is much broader than the per-plan `DspExecutionTrace` (section 7.16).

**20 diagnostic categories** (bitfield):

| Bit | Category | Description |
|-----|----------|-------------|
| 0 | `COMPILE` | Backend compilation |
| 1 | `JIT` | Kernel generation, PTX/cubin, cache hits |
| 2 | `EXECUTE` | Per-step execution flow, segment dispatch |
| 3 | `TIMING` | Detailed timing (COMPOSITE_REPLAY_TIMING) |
| 4 | `MEMORY` | Allocations, OOM, failover, pool state |
| 5 | `BACKEND` | Backend selection, device placement |
| 6 | `SHAPE` | Shape analysis, frozen detection |
| 7 | `SEGMENT` | Segment building, boundaries |
| 8 | `FUSION` | Op fusion, identity elimination |
| 9 | `VERIFY` | Golden comparison, output validation |
| 10 | `KV_CACHE` | KV cache config, retention |
| 11 | `FALLBACK` | Error recovery events |
| 12 | `TRANSFER` | Device transfers (H2D, D2H, D2D) |
| 13 | `EMULATED_REPLAY` | Emulated replay lifecycle diagnostics |
| 14 | `STREAM_SYNC` | CUDA stream sync events |
| 15 | `MULTI_DEVICE` | P2P, device selection, migrations |
| 16 | `GRAPH_REPLAY` | Capture/instantiate/launch/address validation |
| 17 | `SEGMENT_BUCKETS` | Segment bucket classification |
| 18 | `LIFECYCLE` | Plan/segment state transitions |
| 19 | `COLORING` | Buffer coloring compute/apply/eject/validate |

**Configuration:**
```
-Dnd4j.dsp.diagnostics=COMPILE,EXECUTE,TIMING
-Dnd4j.dsp.diagnostics.level=detailed   # SUMMARY | DETAILED | FULL
-Dnd4j.dsp.diagnostics.file=/tmp/dsp-report.json
```

**Java API:**
```java
DspDiagnostics.record(DspDiagnostics.EXECUTE, "message");
String planReport = DspDiagnostics.getPlanReport();
String jsonReport = DspDiagnostics.getJsonReport();
int stepCount = DspDiagnostics.dspDiagGetStepCount();
```

---

## 8. Deallocator Service (Java GC Integration)

**File:** `nd4j-api/.../memory/deallocation/DeallocatorService.java`

The bridge between Java GC and native memory deallocation. Uses `PhantomReference` + `ReferenceQueue` to trigger native cleanup when Java objects are collected.

### 8.1 Architecture

```
DeallocatorService (singleton)
├── deallocatorThreads[]               — background threads polling reference queues
├── queues[] (ReferenceQueue)          — JVM enqueues phantom references here when objects are GC'd
├── referenceMap (ConcurrentHashMap)   — tracks all live Deallocatable references by unique ID
├── referenceTypes                     — type names for each reference (debugging)
├── allocated / deallocated (Counter)  — per-type allocation/deallocation counts
└── blockDeallocator (AtomicBoolean)   — pause deallocation (for graph capture, etc.)
```

### 8.2 How It Works

1. When a `Deallocatable` object (INDArray, DataBuffer, OpContext, Workspace) is created, it registers with the DeallocatorService
2. A `DeallocatableReference` (extends `PhantomReference`) is created, holding the object's `Deallocator`
3. When the JVM GC collects the Java object, the phantom reference is enqueued
4. A `DeallocatorServiceThread` polls the queue and calls `deallocator.deallocate()` to free native memory
5. If `isConstant()` returns true (shape buffers), deallocation is skipped

### 8.3 Key Deallocatable Types

| Java Class | Deallocator | What It Frees |
|------------|-------------|---------------|
| `BaseCpuDataBuffer` | `CpuDeallocator` | Host memory (malloc/free) |
| `BaseCudaDataBuffer` | `CudaDeallocator` | Device memory (cudaFree) + host memory |
| `CpuWorkspace` | `CpuWorkspaceDeallocator` | Workspace host buffer |
| `CudaWorkspace` | `CudaWorkspaceDeallocator` | Workspace device + host buffers |
| `CpuOpContext` | `CpuOpContextDeallocator` | Native OpContext |
| `CudaOpContext` | `CudaOpContextDeallocator` | Native OpContext |
| `OpaqueNDArray` | `OpaqueNDArrayDeallocator` | C++ NDArray wrapper |
| `OpaqueNDArrayArr` | `OpaqueNDArrayArrDeallocator` | C++ NDArray array wrapper |
| `OpaqueDataBuffer` | `OpaqueDataBufferDeallocator` | C++ DataBuffer wrapper |

### 8.4 Leak Vectors — Deallocator Service

- **GC lag.** The JVM may not collect objects promptly, causing native memory to remain allocated longer than expected.
- **Reference map growth.** Each live `Deallocatable` holds an entry in `referenceMap`. Under memory pressure, if GC doesn't run, this map grows.
- **Blocked deallocation.** During CUDA graph capture (`blockDeallocator=true`), no native memory is freed. If capture takes long or fails, memory accumulates.
- **Constant flag.** Setting `setCloseable(false)` marks a DataBuffer as constant, permanently blocking its deallocation even when the Java object is GC'd.

---

## 9. Session Memory Managers

Session memory managers control array allocation/deallocation during SameDiff inference and training sessions.

### 9.1 SessionMemMgr Interface

**File:** `nd4j-api/.../internal/SessionMemMgr.java`

| Method | Purpose |
|--------|---------|
| `allocate(detached, dataType, shape)` | Allocate array — detached = survives scope close |
| `release(array)` | Return array for reuse/deallocation |
| `scopeIn()` / `scopeOut()` | Bracket a forward pass — workspace implementations reset here |
| `close()` | Final cleanup |
| `getNativeWorkspacePointer()` | C++ workspace for OpContext attachment |

### 9.2 Implementations

| Class | Strategy | Use Case |
|-------|----------|----------|
| `NoOpMemoryMgr` | Standard `Nd4j.create()` / GC | Simple execution, debugging |
| `WorkspaceSessionMemMgr` | Bump-allocate from Java workspace + native C++ workspace | Autoregressive inference, repeated forward passes |
| `MultiGpuWorkspaceSessionMemMgr` | Per-device workspaces for multi-GPU | Multi-GPU inference |
| `MultiBackendWorkspaceSessionMemMgr` | CPU + GPU workspaces with coherence | Cross-device execution |

### 9.3 WorkspaceSessionMemMgr Details

**File:** `nd4j-api/.../internal/memory/WorkspaceSessionMemMgr.java`

The production session memory manager for inference:

```
WorkspaceSessionMemMgr
├── workspaceConfig (WorkspaceConfiguration)
│   ├── STRICT allocation policy
│   ├── FIRST_LOOP learning
│   ├── BLOCK_LEFT reset
│   └── REALLOCATE spill policy
├── workspace (MemoryWorkspace)    — Java-side bump allocator
├── nativeWorkspacePtr (Pointer)   — C++ Workspace for OpContext
└── scopeActive (boolean)          — tracks open/close state
```

**Lifecycle:**
1. `scopeIn()` → opens workspace scope, resets bump pointer
2. Intermediate arrays bump-allocated from workspace
3. Output arrays allocated as "detached" (heap-allocated, survive scope close)
4. `scopeOut()` → closes scope, workspace memory available for reuse
5. `close()` → destroys both Java workspace and native C++ workspace

### 9.4 Leak Vectors — Session Managers

- **Detached arrays not released.** Output arrays allocated as detached rely on GC. If references are held, they leak.
- **Native workspace double-free.** The native workspace pointer carries a JavaCPP deallocator. If both GC and explicit `close()` run, the workspace is freed twice. Mitigated by `nativeWorkspaceDestroyed` flag.
- **Scope mismatch.** If `scopeIn()` is called without matching `scopeOut()` (exception path), workspace arrays may leak or the workspace may be in an inconsistent state.

---

## 10. DeviceMemoryManager

**File:** `nd4j-api/.../device/DeviceMemoryManager.java`

Singleton that tracks per-device memory allocation, enforces caps, and routes allocations to the best available device.

### 10.1 Features

| Feature | Description |
|---------|-------------|
| Per-device tracking | Atomic counters for allocated and peak memory per device |
| Memory caps | Configurable per-device limits (0 = unlimited) |
| Device prioritization | Higher priority = preferred for allocation routing |
| Auto-fallback | When primary device is full, route to fallback device |
| Memory pressure callbacks | Registered callbacks invoked when usage exceeds threshold (default 90%) |
| Device routing policies | `MEMORY_PRIORITY`, `ROUND_ROBIN`, etc. |

### 10.2 Device Descriptors

Devices are identified by `DeviceDescriptor`:
- `DeviceDescriptor.cpu()` — CPU (type 0)
- `DeviceDescriptor.cuda(deviceId)` — CUDA GPU (type 1)

---

## 11. Constant Handlers (Java)

Java-side constant management for efficient reuse of constant buffers.

| Class | Purpose |
|-------|---------|
| `BasicConstantHandler` | Abstract base — constant buffer management |
| `ConstantBuffersCache` (CPU) | CPU constant buffer caching |
| `CudaConstantHandler` | CUDA constant memory management (extends `BasicConstantHandler`) |
| `ProtectedCudaConstantHandler` | CUDA constant memory with thread-safety guarantees |

---

## 12. Pointer Deallocators (C++)

C++ classes for cleaning up native pointers:

| Class | File | Purpose |
|-------|------|---------|
| `PointerDeallocator` | `libnd4j/include/array/PointerDeallocator.h` | Base class — virtual `deallocate()` |
| `PrimaryPointerDeallocator` | `libnd4j/include/array/PrimaryPointerDeallocator.h` | Frees host memory |
| `CudaPointerDeallocator` | `libnd4j/include/array/CudaPointerDeallocator.h` | Frees CUDA device memory |
| `DeallocatorServiceLifecycleTracker` | `libnd4j/include/array/DeallocatorServiceLifecycleTracker.h` | Tracks DeallocatorService singleton lifecycle — prevents SIGSEGV from late cleanup |

---

## 13. Memory Subsystem and Workspace Subsystem (Framework)

### 13.1 MemorySubsystem

**File:** `nd4j-api/.../framework/memory/MemorySubsystem.java`

Centralized access to memory management APIs:
- `MemoryManagerAccess` — access to `MemoryManager` implementations
- `DeallocatorAccess` — access to `DeallocatorService`

### 13.2 WorkspaceSubsystem

**File:** `nd4j-api/.../framework/workspace/WorkspaceSubsystem.java`

Centralized workspace state and environment access:
- `WorkspaceEnvironmentAccess` — workspace environment configuration
- `WorkspaceState` — current workspace state tracking
- `WorkspaceStats` — workspace statistics (sampled by `WorkspaceSampler`)

### 13.3 DeviceSubsystem

**File:** `nd4j-api/.../framework/device/DeviceSubsystem.java`

Device management access:
- `DeviceMemoryManagerAccess` — access to `DeviceMemoryManager` singleton

---

## 14. Memory Lifecycle Summary

### 14.1 Array Allocation Sources

| Source | Backing | Lifecycle | Cleanup Mechanism |
|--------|---------|-----------|-------------------|
| `Nd4j.create()` (no workspace) | Off-heap malloc/cudaMalloc | Until GC | DeallocatorService phantom refs |
| `Nd4j.create()` (in workspace) | Workspace bump allocation | Until scope close | Workspace offset reset |
| `SessionMemMgr.allocate(detached=true)` | Off-heap malloc/cudaMalloc | Until GC | DeallocatorService phantom refs |
| `SessionMemMgr.allocate(detached=false)` | Workspace | Until scopeOut() | Workspace offset reset |
| C++ op internal temporaries | C++ Workspace (via OpContext) | Until scopeOut() | C++ Workspace::freeSpills() |
| MmulHelper cast buffers | Thread-local NDArray cache | Thread lifetime | clearCastCache() or thread exit |
| CUDA graph intermediates | Capture workspace | Graph lifetime | unregisterCaptureWorkspace() |
| NativePlanCache entries | LRU-managed C++ heap | Until eviction | NativePlanCache::clear() or eviction |
| Plan outputSlots_ (intermediates) | Plan-owned NDArrays | Plan execution | `releaseGpuIntermediates()` or plan destructor |
| Plan staging buffers | Plan-owned NDArrays | First frozen execute | `releaseGpuIntermediates()` or plan destructor |
| CUDA graph handles | Per-segment GraphReplayHandle | Segment capture | `releaseGpuIntermediates()` or plan destructor |
| Capture workspace | cudaMalloc (shared across segments) | Plan creation | Plan destructor |
| cuBLAS workspace (~256 MB) | cudaMalloc | First matmul in plan | `releaseGpuIntermediates()` or plan destructor |
| DspBufferPool entries | Per-device pooled DataBuffers | Plan release | `DspBufferPool::trim()` or shutdown |
| Frozen ref counts | DataBuffer addRef/release | Phase freeze | `releasePlanFrozenRefsForTeardown()` |
| Shape buffers (ConstantShapeHelper) | Trie cache | Process lifetime | Never (intentional) |
| TAD packs (ConstantTadHelper) | Trie cache | Process lifetime | Never (intentional) |

### 14.2 Cleanup Order (Shutdown)

```
1. DeallocatorService stops polling
     ↓
2. NativePlanCache::setShutdownInProgress(true)
     ↓
3. ConstantShapeHelper::setShutdownInProgress(true)
   ConstantTadHelper::setShutdownInProgress(true)
     ↓
4. CudaMemoryPool::releaseAll()
     ↓
5. OS reclaims all process memory
```

### 14.3 Known Leak Sources and Mitigations

| Leak Source | Symptom | Mitigation |
|-------------|---------|------------|
| Missing `trimPool()` after `releaseGpuIntermediates()` | GPU reserved memory stays high | Always call `trimPool()` after bulk frees |
| Unpinned plan in NativePlanCache | Plan permanently eviction-protected | Ensure `unpinPlan()` in finally block |
| Cast cache not cleared on shape change | Old large buffers remain allocated | Call `clearCastCache()` on prefill→decode |
| Detached output arrays not released | Off-heap memory grows | Ensure consumer releases or closes references |
| `setCloseable(false)` on DataBuffer | Buffer permanently non-deallocatable | Use only for true constants (shape buffers) |
| Thread-local caches on dying threads | Delayed cleanup | Thread pools prevent premature thread death |
| Circular workspace pinned allocations | Memory freed with delay | Workspace purges on next cycle |
| GC lag under memory pressure | Native memory accumulates | Call `Nd4j.getMemoryManager().invokeGc()` proactively |
| Capture workspace not unregistered | Registry grows indefinitely | Always pair register/unregister |
| Session not closed (exception path) | Native workspace leaks | Use try-with-resources for sessions |

---

## 15. Debugging Memory Issues

### 15.1 Java-Side Tools

```java
// Check workspace stats
WorkspaceStats stats = WorkspaceSubsystem.getStats();

// Check deallocator service
DeallocatorService ds = Nd4j.getDeallocatorService();
Map<Long, DeallocatableReference> refs = ds.getReferenceMap();
Counter<String> allocated = ds.getAllocated();
Counter<String> deallocated = ds.getDeallocated();

// Check device memory
DeviceMemoryManager dmm = DeviceMemoryManager.getInstance();
long allocated = dmm.getAllocatedMemory(device);
long peak = dmm.getPeakMemory(device);

// Check shape/TAD cache stats (via native)
long shapeEntries = ConstantShapeHelper.getInstance().getCachedEntries();
long tadEntries = ConstantTadHelper.getInstance().getCachedEntries();
```

### 15.2 C++ Canary Detection

```cpp
// Enable canary on a C++ workspace
workspace->enableCanary();
// ... use workspace ...
LongType corruption = workspace->checkCanary();
if (corruption >= 0) {
    // Buffer overrun detected at offset 'corruption' past workspace end
}
```

### 15.3 CUDA Pool Diagnostics

```cpp
CudaMemoryPool& pool = CudaMemoryPool::getInstance();
size_t used, reserved;
pool.getStats(deviceId, used, reserved);
// used = actively allocated, reserved = pool holding for reuse
// If reserved >> used after frees, call pool.trimPool(deviceId)
```

### 15.4 System Properties

| Property | Effect |
|----------|--------|
| `org.bytedeco.javacpp.maxbytes` | Off-heap memory limit |
| `org.bytedeco.javacpp.maxphysicalbytes` | Total process memory limit |
| `org.nd4j.noarraygc=true` | Disable DeallocatorService (debugging only) |
| `org.nd4j.linalg.api.ops.verbose=true` | Verbose op execution logging |
| `org.nd4j.linalg.api.ops.debug=true` | Debug mode — sync after each op |

---

## 16. Test Usage Patterns

The test suite exercises every memory subsystem with patterns that serve as reference implementations.

### 16.1 Workspace Patterns

**Basic try-with-resources (scoped workspace):**

From `BasicWorkspaceTests.testMinSize1`:
```java
// Configuration
WorkspaceConfiguration conf = WorkspaceConfiguration.builder()
    .minSize(10 * 1024 * 1024)
    .overallocationLimit(1.0)
    .policyAllocation(AllocationPolicy.OVERALLOCATE)
    .policyLearning(LearningPolicy.FIRST_LOOP)
    .policySpill(SpillPolicy.EXTERNAL).build();

// First loop — learning phase (workspace size = 0)
try (Nd4jWorkspace ws = (Nd4jWorkspace) Nd4j.getWorkspaceManager()
        .getAndActivateWorkspace(conf, "WT")) {
    INDArray array = Nd4j.create(100);
    assertEquals(0, ws.getCurrentSize());
}

// Second loop — workspace allocated with learned size
try (Nd4jWorkspace ws = (Nd4jWorkspace) Nd4j.getWorkspaceManager()
        .getAndActivateWorkspace(conf, "WT")) {
    INDArray array = Nd4j.create(100);
    assertEquals(10 * 1024 * 1024, ws.getCurrentSize());
}
```

**Nested workspaces with `leverageTo`:**

From `BasicWorkspaceTests.testLeverage3`:
```java
try (Nd4jWorkspace wsOne = (Nd4jWorkspace) Nd4j.getWorkspaceManager()
        .getAndActivateWorkspace(basicConfig, "EXT")) {
    INDArray array = null;
    try (Nd4jWorkspace wsTwo = (Nd4jWorkspace) Nd4j.getWorkspaceManager()
            .getAndActivateWorkspace(basicConfig, "INT")) {
        INDArray matrix = Nd4j.create(32, 1, 40);
        INDArray view = matrix.tensorAlongDimension(0, 1, 2);
        array = view.leverageTo("EXT");  // move to outer workspace
    }
    assertEquals(40.0f, array.sumNumber().floatValue(), 0.01f);
}
```

**Circular workspace (ring buffer pattern):**

From `CyclicWorkspaceTests.testBasicMechanics_1`:
```java
WorkspaceConfiguration configuration = WorkspaceConfiguration.builder()
    .minSize(10 * 1024L * 1024L)
    .overallocationLimit(prefetchSize + 1)
    .policyReset(ResetPolicy.ENDOFBUFFER_REACHED)  // circular mode
    .policyLearning(LearningPolicy.FIRST_LOOP)
    .policyAllocation(AllocationPolicy.OVERALLOCATE)
    .policySpill(SpillPolicy.REALLOCATE).build();

for (int e = 0; e < 100; e++) {
    try (var ws = Nd4j.getWorkspaceManager()
            .getAndActivateWorkspace(configuration, "cyclic_ws")) {
        Nd4j.create(fShape).assign(e);  // bump-allocated, reused at buffer end
        Nd4j.create(lShape).assign(e);
    }
}
```

**Required teardown pattern:**

From `BasicWorkspaceTests.shutdown`:
```java
@AfterEach
public void shutdown() {
    Nd4j.getMemoryManager().setCurrentWorkspace(null);
    Nd4j.getWorkspaceManager().destroyAllWorkspacesForCurrentThread();
}
```

### 16.2 Session Memory Manager Patterns

**Autoregressive inference (workspace-backed):**

From `WorkspaceSessionMemMgrTest.testAutoregressive_StyleRepeatedInference`:
```java
try (WorkspaceSessionMemMgr mgr = new WorkspaceSessionMemMgr(10 * 1024 * 1024)) {
    for (int step = 0; step < 50; step++) {
        mgr.scopeIn();

        // Intermediate arrays — workspace-backed, freed at scopeOut
        INDArray hidden = mgr.allocate(false, DataType.FLOAT, 1, 768);
        INDArray attention = mgr.allocate(false, DataType.FLOAT, 1, 12, 1, 64);
        INDArray ffn = mgr.allocate(false, DataType.FLOAT, 1, 3072);

        // Output array — detached (heap-allocated), survives scopeOut
        INDArray logits = mgr.allocate(true, DataType.FLOAT, 1, 50257);

        mgr.scopeOut();
        assertEquals(DataType.FLOAT, logits.dataType());  // still valid
    }
}
```

**Detached arrays survive workspace scope:**

From `WorkspaceSessionMemMgrTest.testDetachedArraysSurviveScope`:
```java
try (WorkspaceSessionMemMgr mgr = new WorkspaceSessionMemMgr(10 * 1024 * 1024)) {
    mgr.scopeIn();
    INDArray detachedArr = mgr.allocate(true, DataType.DOUBLE, 5, 5);
    detachedArr.assign(42.0);
    mgr.scopeOut();

    // Detached array survives scope close
    assertEquals(42.0, detachedArr.getDouble(0, 0), 1e-6);
}
```

**SameDiff with workspace mode:**

From `WorkspaceInferenceSessionTest.testBasicSameDiffWithWorkspace`:
```java
sd.enableWorkspaceMode(10 * 1024 * 1024);
Map<String, INDArray> result = sd.output(placeholders, "product");
// Output must NOT be attached to workspace — it's heap-allocated
assertFalse(result.get("product").isAttached());
```

**`detach()` from active workspace:**

From `WorkspaceInferenceSessionTest.testDetachPatternWithWorkspaceInference`:
```java
try (MemoryWorkspace ws = Nd4j.getWorkspaceManager()
        .getAndActivateWorkspace(wsConfig, "DETACH_TEST_WS")) {
    INDArray wsArr = Nd4j.create(new float[]{10, 20, 30, 40, 50});
    assertTrue(wsArr.isAttached());
    detachedArr = wsArr.detach();            // copies data to heap
    assertFalse(detachedArr.isAttached());
}
assertFalse(detachedArr.wasClosed());  // valid after workspace closes
```

### 16.3 Cast Cache Test Patterns

**Mixed-precision staleness regression test:**

From `MmulMixedPrecisionRegressionTest.testChangingInputsProduceDifferentOutputs`:
```java
// FLOAT placeholder × HALF constant weight → triggers cast cache
SDVariable a = sd.placeHolder("a", DataType.FLOAT, 1, K);
SDVariable b = sd.constant("b", Nd4j.randn(DataType.HALF, K, N));
SDVariable result = sd.mmul("result", a, b);

// Each execution with different input content MUST produce different output
// (tests cast cache freshness — not reusing stale FP16 data)
for (int i = 0; i < 5; i++) {
    inputs[i] = Nd4j.randn(DataType.FLOAT, 1, K);
    outputs[i] = sd.output(Map.of("a", inputs[i]), "result")
                    .get("result").castTo(DataType.FLOAT).dup();
}
for (int i = 0; i < 5; i++)
    for (int j = i + 1; j < 5; j++)
        assertTrue(maxAbsError(outputs[i], outputs[j]) > 1e-3,
            "Cast cache reusing stale FP16 data!");
```

**DSP capture with mixed precision (parameterized by execution mode):**

From `DspExtInputMixedPrecisionCaptureTest.testMixedPrecisionCastCacheStaleness`:
```java
sd.setGraphExecutionMode(mode);  // AUTO, TRITON, or CUDA_GRAPHS
sd.setDspAutoCompileEnabled(true);
sd.setDspNativeAutoCompileEnabled(true);

INDArray x = Nd4j.randn(DataType.FLOAT, 1, dim);
for (int step = 0; step < 20; step++) {
    // Same pointer, different content → tests cast cache invalidation
    x.assign(Nd4j.randn(DataType.FLOAT, 1, dim).muli(0.5f + step * 0.1f));
    sums.add(sd.output(ph, "out").get("out").sumNumber().doubleValue());
}
// At most 2 steps with identical sum (FP precision noise is acceptable)
assertTrue(stuckCount < 3, mode + ": MIXED_PRECISION_CAST_CACHE_STALE!");
```

### 16.4 CUDA Memory Pool Patterns

**Pool trim after bulk free:**

From `CudaMemoryPoolTest.testTrimPool`:
```java
INDArray arr = Nd4j.zeros(DataType.FLOAT, 10 * 1024 * 1024);  // 40MB
arr.close();  // freed via cudaFreeAsync, pool holds reserved memory
NativeOpsHolder.getInstance().getDeviceNativeOps().trimMemoryPool(0);
// Pool reserved memory returned to CUDA
```

**Soft limit routing to less-loaded device:**

From `CudaMemoryPoolSoftLimitTest.testSoftLimitTriggersJavaRoutingToLessLoadedDevice`:
```java
memoryManager.setSimulatedFreeMemory(0, 100L * 1024 * 1024);      // GPU 0: 100MB free
memoryManager.setSimulatedFreeMemory(1, 20L * 1024 * 1024 * 1024); // GPU 1: 20GB free
memoryManager.setMemorySimulationEnabled(true);
var selected = memoryManager.selectDeviceForAllocation(500L * 1024 * 1024);
assertTrue(selected.getDeviceId().contains(":1"));  // routed to GPU 1
```

### 16.5 Plan Lifecycle Test Patterns

**Phase linearity verification:**

From `DspNativeOnlyCaptureTest.test1_PhaseLinearity`:
```java
sd.setGraphExecutionMode(mode);  // AUTO, TRITON, or CUDA_GRAPHS
sd.setDspAutoCompileEnabled(true);
sd.setDspNativeAutoCompileEnabled(true);

for (int i = 0; i < 40; i++) {
    sd.output(ph, "out");
    int planPhase = DspPlanAssertions.getPlanPhase(sd);
    // 0=SLOT_BY_SLOT, 1=SHAPES_FROZEN, 2=REPLAYING
    if (reachedReplaying) {
        assertTrue(planPhase == 2, "Phase must never regress!");
    }
    if (planPhase == 2) reachedReplaying = true;
}
```

**Intermediate release tracking:**

From `InferenceSessionLifecycleTest.testIntermediateArraysReleasedDuringExecution`:
```java
InferenceSession.setDynamicShapePlanEnabled(false);
ArrayCacheMemoryMgr.setEnableCache(false);
sd.bindInferenceFactory(factory);  // ReleaseTrackingFactory

// 5-op linear chain: x → a → b → c → d → e
Map<String, INDArray> outputs = sd.output(placeholders, "e");
ReleaseTrackingMemMgr memMgr = factory.getLastMemMgr();
int midExecReleases = memMgr.getMidExecutionReleaseCount();
// Consumer-based liveness must release intermediates during execution
assertTrue(midExecReleases >= 2);
```

**Session clear + resume (plan reset):**

From `DspNativeOnlyCaptureTest` test 47:
```java
// Phase 1: build and freeze plan
for (int i = 0; i < 25; i++) sd.output(ph, "out");
assertEquals(2, DspPlanAssertions.getPlanPhase(sd));  // REPLAYING

// Phase 2: session clear — simulates resetForNextPage / destroySession
sd.getSessions().clear();

// Phase 3: resume — must recompile from scratch (no stale graph replay)
for (int i = 0; i < 25; i++) sd.output(ph, "out");
assertEquals(2, DspPlanAssertions.getPlanPhase(sd));  // reaches REPLAYING again
```

### 16.6 Native Workspace API Pattern

**Low-level C++ workspace lifecycle from Java:**

From `WorkspaceInferenceSessionTest.testNativeWorkspaceCreateDestroyCycle`:
```java
NativeOps nativeOps = NativeOpsHolder.getInstance().getDeviceNativeOps();
Pointer wsPtr = nativeOps.createNativeWorkspace(1024L * 1024);  // 1MB

nativeOps.workspaceScopeIn(wsPtr);     // activate
// ... ops can use workspace for bump allocation ...
nativeOps.workspaceScopeOut(wsPtr);    // deactivate

nativeOps.destroyNativeWorkspace(wsPtr);  // free
```
