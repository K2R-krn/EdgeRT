# EdgeRT architecture

This document explains *why* EdgeRT is built the way it is. Each section ends with the file to read next.

## 1. The life of a model

```
            Python (offline)                         C++ (on device)
┌──────────────────────────────┐   ┌─────────────────────────────────────────────────────┐
│ model.onnx                   │   │ load_model()      mmap the file, weights stay in it │
│   │ onnx_to_ert.py           │   │ optimize()        lower → fold BN → fuse → DCE      │
│   ▼                          │   │ plan_memory()     lifetimes → arena offsets         │
│ model.ert ───────────────────┼──▶│ make_op()         one kernel per node, packed W     │
│ (+ test vectors from ORT)    │   │ run()             copy in → kernels → copy out      │
└──────────────────────────────┘   └─────────────────────────────────────────────────────┘
                                      quantize_model(): calibrate → rewrite → int8 graph
```

Everything expensive happens once, when the `Session` is constructed. `run()` is a loop over a vector of pre-built ops that read and write fixed addresses inside one arena.

## 2. Why a custom file format instead of reading ONNX directly?

ONNX is protobuf: parsing it needs a protobuf library and copies every weight into freshly allocated memory. `.ert` is laid out so the loader can `mmap` the file and point tensors straight into it:

* **Zero-copy loading.** MobileNetV2 (14 MB) loads in ~17 ms, most of which is building the plan rather than reading weights. The OS pages weights in on first touch and can share them between processes.
* **Alignment by construction.** Every weight starts on a 64-byte boundary (a cache line), so SIMD loads never straddle lines. `mmap` returns page-aligned memory, so file offsets that are multiples of 64 give pointers that are too.
* **Lifetime safety.** Each constant `Tensor` holds a `shared_ptr` to the mapping, so the file stays mapped as long as any weight is still referenced, even after the `Graph` is gone.

→ `include/edgert/format.h`, `src/format.cpp`

## 3. The graph IR

Values (edges) and nodes live in two `std::vector`s and refer to each other by **integer index, never by pointer**. Passes can then append constants or nodes without invalidating anything, and saving to a file is trivial. Removing a node is done by clearing its op name and compacting afterwards, which avoids index shuffling in the middle of a pass.

The optimiser lowers 16 ONNX ops to 9 canonical float ops (plus Quantize/Dequantize for int8 graphs), so the kernels only need to understand one spelling of each idea. Relu, Clip and a fused activation are all a `Clamp{min, max}`. Flatten, Reshape, Squeeze and Unsqueeze are all a zero-cost `Reshape`.

→ `include/edgert/graph.h`, `src/passes.cpp`

## 4. Graph passes

| pass | rewrite | why it is worth it |
|---|---|---|
| BatchNorm folding | `Conv(W, b) → BN(γ, β, μ, σ²)` ⇒ `Conv(W·s, (b−μ)·s+β)`, `s = γ/√(σ²+ε)` | removes a whole read + write of every activation, for free, with no loss of accuracy |
| Activation fusion | `Conv/Gemm/Add → Clamp` ⇒ op with `act_min/act_max` | the clamp happens while results are still in registers |
| Dead-code elimination | drop nodes whose outputs nobody reads | iterated to a fixed point |

Every pass checks that the intermediate value has exactly one consumer and is not a graph output. Folding is only legal if nobody else needs the unfolded value.

## 5. Memory planning

Each non-constant tensor gets a lifetime `[first step that writes it, last step that reads it]`. Graph inputs live from step 0, outputs until the end, and Reshape outputs are aliases of their input, so they share its buffer and extend its lifetime.

Placing buffers in an arena so that overlapping lifetimes never overlap in memory is a 2-D packing problem (NP-hard in general). EdgeRT uses TFLite's **greedy-by-size** heuristic: sort by size, largest first, then put each buffer at the lowest offset that doesn't collide with an already-placed buffer alive at the same time. Two reference numbers are reported:

* **naive** = sum of all buffer sizes (one `malloc` per tensor)
* **lower bound** = the most bytes alive at any single step; no plan can beat this

On MobileNetV2 the plan *equals* the lower bound: 5.7 MiB instead of 26.9 MiB.

→ `src/planner.cpp`, `tests/test_planner.cpp` (randomised validity tests)

## 6. Kernels

### GEMM is the centre of everything

`C[M×N] = act(A[M×K] · Bᵀ + bias)` with A = weights and B = activations. B is passed with two strides, so one routine serves:

* **FC layers**: `B = x[N, K]`
* **1×1 convolutions**: `B = x[K, H·W]`. No im2col and no copy, and this is ~95 % of MobileNetV2's FLOPs.
* **other convolutions**: `B = im2col(x)[K, OH·OW]`

The structure follows BLIS/GotoBLAS:

1. **Pack A once at load time** into panels of 8 rows, interleaved by k (`[k][8]`). Weights never change, so this costs nothing at run time.
2. **Pack B per call** into panels of 8 columns (`[k][8]`). Now the micro-kernel reads both operands strictly sequentially.
3. **8×8 register tile.** The micro-kernel keeps all 64 partial sums in 16 vector registers for the whole k loop. Per k step it loads 2 vectors of A and 2 of B and does 16 FMAs, so every loaded value is reused 8 times.
4. **Epilogue in place.** Bias, activation clamp and (for int8) requantisation are applied to the tile before it is stored.
5. **Threads** take 32×128 output tiles from an atomic counter.

| build | fp32 micro-kernel | int8 micro-kernel |
|---|---|---|
| ARM64 | NEON `vfmaq_laneq_f32` | NEON `vdotq_laneq_s32` (SDOT: 16 int8 MACs per instruction) |
| x86 / other | GCC/Clang vector extensions (SSE/AVX) | scalar (AVX-VNNI is on the roadmap) |

Why vector extensions instead of plain loops? Measured: GCC `-O3` vectorised the plain triple loop *badly* (7 GFLOP/s), while the explicit vector-type tile reached 26 (SSE2) / 61 (AVX2). Don't trust auto-vectorisation in a hot loop; check it.

### Depthwise convolution

There's one filter per channel, so the arithmetic per byte is far too low for GEMM. The kernel works a row at a time: for each tap `(kh, kw)` it adds `w · shifted input row` into the output row. The valid range of each tap is computed once, so the inner loop has no bounds checks and vectorises for stride 1.

→ `src/kernels/gemm.cpp`, `src/kernels/conv.cpp`, `bench/bench_gemm.cpp`

## 7. int8 quantisation

`real = scale · (q − zero_point)`. Activations are asymmetric per-tensor (ReLU6 outputs use the full [−128, 127] for [0, 6]). Weights are **symmetric per output channel** (zero point 0). Per-channel matters a lot for depthwise convs, where channel ranges can differ by 100×.

A quantised conv computes `Σ (qx − zx)·qw = Σ qx·qw − zx·Σ qw`. The second term is a per-channel constant, folded into the int32 bias when weights are packed. That makes the hot loop a pure int8·int8→int32 dot product. The result is rescaled by `M = sx·sw/sy`, encoded as a Q31 integer multiplier and a shift, so the whole pipeline is integer-only. This is the form DSPs and NPUs (Hexagon, APUs) execute. The NEON epilogue uses `vqrdmulhq_s32` plus a rounding fix-up to stay bit-exact with the scalar reference.

Calibration runs the float model over sample inputs and records each tensor's min/max through a `Session` observer. Outputs of MaxPool, Reshape and Clamp reuse their input's parameters, because those ops commute with an affine map. Quantize/Dequantize nodes are inserted only where int8 and float regions meet: for the digits CNN, exactly one of each.

→ `include/edgert/quantize.h`, `src/quantizer.cpp`, `tests/test_quantize.cpp`

## 8. Threading

* Workers are created once and parked on a condition variable. Creating a thread per layer would cost more than many layers take to run.
* Work is handed out by `fetch_add` on one atomic counter (dynamic scheduling), and the calling thread works too.
* Workers copy the job description *under the lock*, so a late-waking worker can never run a job that has already finished or mix up two jobs. ThreadSanitizer checks this.
* `TaskRef` (two pointers) replaces `std::function`, which may heap-allocate for large lambdas.

→ `src/thread_pool.cpp`

## 9. Testing strategy

* **Reference kernels** are written as obviously-correct loops with double accumulation and hand-checked numbers.
* **Every optimised kernel** is compared against them over awkward shapes (1×1×1, 7×13×5, …), because edge tiles are where packing bugs hide.
* **Integer kernels** are compared *bit-exactly* against a scalar implementation of the same formula.
* **End-to-end** results are compared against ONNX Runtime outputs saved by the converter.
* **Properties**: memory plans on 200 random interval sets must be valid and between the lower bound and naive; `run()` heap allocations are counted.
* **Sanitizers** (ASan, UBSan, TSan), plus the full suite on emulated AArch64.
