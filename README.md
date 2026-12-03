# EdgeRT

**A from-scratch int8 neural-network inference runtime for ARM CPUs, in C++20.**

EdgeRT takes a trained model (ONNX), optimises its graph, plans all of its memory ahead of time, quantises it to 8-bit integers, and runs it with hand-written NEON kernels: the same pipeline production on-device runtimes (TFLite/LiteRT, ONNX Runtime Mobile, Qualcomm QNN, MediaTek NeuroPilot) use, small enough to understand line by line.

```
 model.onnx --converter--> model.ert --Session--> optimise --> plan memory --> pick kernels --> run
              (Python)       (mmap)                 BN fold      1 arena,        NEON fp32 FMA
                                                    act fusion   zero mallocs    NEON int8 SDOT
```

## Highlights (all measured, all reproducible)

| | |
|---|---|
| **Correct** | MobileNetV2 output matches ONNX Runtime to **6e-5** (cosine 1.000000); 50 unit and end-to-end tests |
| **Graph optimiser** | folds all **52** BatchNorms into their convs, fuses all **35** ReLU6s: 152 ONNX nodes become 65 |
| **Memory planner** | MobileNetV2 activations: **26.9 MiB → 5.7 MiB** (4.7× less), *equal to the theoretical lower bound* |
| **int8 quantisation** | digits CNN: **96.44 % int8 vs 96.22 % float32** on 450 held-out images; MobileNetV2 file **14.2 MB → 3.9 MB** |
| **Bit-exact integer maths** | fixed-point requantisation matches gemmlowp/TFLite semantics; the NEON SDOT GEMM and NEON requant are tested bit-for-bit against a scalar reference |
| **Faster than ONNX Runtime on ARM** | Apple M5, MobileNetV2: **1.18× faster at 4 threads, 1.35× at 10** (int8: 1.23× / 1.42×) |
| **Fast GEMM** | hand-written NEON kernels on Apple M5: **101 GFLOP/s fp32 and 254 GOP/s int8 (SDOT) on one core, 30× the naive loop**; 286 / 605 on 4 cores |
| **Zero-allocation inference** | `run()` makes exactly 3 heap allocations (the returned output tensor), down from 37; a test fails if any kernel regresses |
| **Verified on ARM64** | full suite passes natively on Apple M5 with the NEON FMA + SDOT backend, and on Linux AArch64 under `qemu-aarch64` |
| **Sanitizer-clean** | AddressSanitizer + UBSan on all tests, ThreadSanitizer on all threaded tests; builds warning-free (`-Werror`) with GCC 13 and Clang |

## Honest status

* **On a single thread ONNX Runtime is still 1.3× faster** on MobileNetV2 (9.6 ms vs 12.6 ms). Profiling shows why: the int8 **depthwise kernel is 60 % of int8 run time** because it is still mostly scalar, which is also why int8 is barely faster than float32 end to end even though the int8 GEMM is 2.5× faster. A NEON depthwise kernel is the next item on the roadmap.
* Tiny models (the digits CNN) get *slower* with more threads: waking workers costs more than the work. A per-layer "is this worth threading?" heuristic is on the roadmap.
* `converter/make_mobilenetv2.py` builds MobileNetV2 with **random weights**: fine for correctness and speed, not for ImageNet accuracy. `converter/export_torchvision.py` exports the real pretrained weights on a machine with PyTorch.
* On x86 the int8 path uses a *scalar* fallback (no AVX-VNNI kernel yet), so int8 is slower than float32 there.

## Results: Apple M5 (10 cores, Apple Clang, `-mcpu=native`)

Reproduce with `./scripts/run_all.sh`; the full output is in [`results/`](results/).

End-to-end median latency, MobileNetV2, batch 1 (ONNX Runtime 1.19 CPU, same thread count):

| threads | ONNX Runtime fp32 | EdgeRT fp32 | EdgeRT int8 |
|---|---|---|---|
| 1 | 9.63 ms | 12.64 ms (0.76×) | 12.51 ms (0.77×) |
| 4 | 6.50 ms | **5.51 ms (1.18×)** | **5.26 ms (1.23×)** |
| 10 | 8.25 ms | **6.09 ms (1.35×)** | **5.81 ms (1.42×)** |

GEMM ladder (`bench/bench_gemm`), 256×256×256:

| | naive loop | packed + NEON tile, 1 core | 2 cores | 4 cores |
|---|---|---|---|---|
| fp32 (GFLOP/s) | 3.4 | 101 (**30×**) | 183 | 286 (**85×**) |
| int8 SDOT (GOP/s) | n/a | 254 | 416 | 605 |

Where int8 MobileNetV2 time goes (1 thread): depthwise 60 %, 1×1 GEMM 33 %, im2col conv 4 %, residual add 3 %.

## Results: x86 cloud VM (Intel Xeon @ 2.1 GHz, 2 vCPU, GCC 13, `-O3`)

End-to-end median latency, batch 1:

| model | threads | ONNX Runtime fp32 | EdgeRT fp32 | EdgeRT int8 (scalar on x86) |
|---|---|---|---|---|
| digits_cnn | 1 | 0.012 ms | 0.010 ms | 0.027 ms |
| mobilenetv2 | 1 | 9.7 ms | 48.6 ms | 173 ms |
| mobilenetv2 | 2 | 5.4 ms | 33.2 ms | 97 ms |

GEMM optimisation ladder (`bench/bench_gemm`, GFLOP/s, single precision):

| shape (M×N×K) | naive loop | packed + 8×8 tile, 1 thread | 2 threads |
|---|---|---|---|
| 256×256×256 | 1.6 | 17–20 (**~12×**) | 34 (**~21×**) |
| 96×12544×16 (MobileNetV2 1×1 expand) | 3.8 | 12.4 | 18.4 |

With `-DEDGERT_NATIVE=ON` (lets the compiler use AVX2 on this VM; `scripts/run_all.sh` uses it), EdgeRT float32 MobileNetV2 drops to **29 ms** on 1 thread.

Where MobileNetV2 float32 time goes (`edgert_run --profile`): 1×1 convolutions (GEMM) 68 %, depthwise 23 %, im2col conv 4 %, FC 3 %, residual adds 2 %.

## Quick start (macOS / Linux)

```bash
# prerequisites
brew install cmake                     # or: apt install cmake g++
pip3 install numpy onnx onnxruntime scikit-learn

# everything: build, generate models, test, benchmark -> results/<hostname>.md
./scripts/run_all.sh
```

Or step by step:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DEDGERT_NATIVE=ON
cmake --build build -j
python3 converter/make_mobilenetv2.py         # writes models/mobilenetv2.{onnx,ert} + test vectors
./build/tests/edgert_tests

./build/edgert_run models/mobilenetv2.ert --describe            # graph, passes, memory plan, kernels
./build/edgert_run models/mobilenetv2.ert --input models/mobilenetv2.input.bin \
                   --expect models/mobilenetv2.expected.bin     # vs ONNX Runtime
./build/edgert_run models/mobilenetv2.ert --bench 50 --threads 4 --profile
./build/edgert_run models/digits_cnn.ert --quantize models/digits_cnn_int8.ert \
                   --calib models/digits_calib_images.bin --calib-count 100
./build/edgert_run models/digits_cnn_int8.ert --eval models/digits_test_images.bin models/digits_test_labels.bin
python3 bench/compare_onnxruntime.py --threads 1 4
```

Build options: `-DEDGERT_SANITIZE=ON` (ASan + UBSan), `-DEDGERT_DISABLE_NEON=ON` (force the portable kernels on ARM to measure what NEON buys), `-DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-linux-gnu.cmake` (cross-compile for ARM64 Linux).

## How it works

| stage | file | what it does |
|---|---|---|
| Converter | `converter/onnx_to_ert.py` | ONNX → `.ert`, copying ops 1:1 and resolving shapes. Deliberately dumb: all optimisation is in C++ |
| File format | `src/format.cpp` | compact header + 64-byte-aligned weight blob; **memory-mapped**, so weights are never copied |
| Graph IR | `src/graph.cpp` | values and nodes referenced by index; Kahn topological sort; validation |
| Passes | `src/passes.cpp` | lower ONNX ops → canonical set, **fold BatchNorm into Conv weights**, **fuse activations**, dead-code elimination |
| Memory planner | `src/planner.cpp` | tensor lifetimes → offsets in one arena via greedy-by-size; reports naive and lower-bound sizes |
| Session | `src/session.cpp` | binds every tensor into the arena, picks a kernel per node, **pre-packs weights**, runs with zero allocations |
| GEMM | `src/kernels/gemm.cpp` | packed, 8×8 register-tiled GEMM: NEON FMA (fp32) and **NEON SDOT** (int8) micro-kernels, vectorised epilogues |
| Conv | `src/kernels/conv.cpp` | 1×1 conv = GEMM with no copy; im2col for the rest; dedicated depthwise kernels; integer-only add/pool |
| Quantiser | `src/quantizer.cpp` | calibration, per-channel symmetric weights, asymmetric activations, Quantize/Dequantize only at boundaries |
| Fixed-point | `include/edgert/quantize.h` | `M = M0·2^shift` requantisation, rounding rules, zero-point folding: the integer maths NPUs use |
| Threads | `src/thread_pool.cpp` | persistent workers, atomic work counter, caller participates, `TaskRef` instead of `std::function` |

Details and design decisions: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). A study guide per milestone, with likely interview questions and answers: [`docs/learning/`](docs/learning/).

## Repository layout

```
include/edgert/   public headers (each starts with a comment explaining the idea)
src/              runtime: format, graph, passes, planner, session, quantizer, kernels/
converter/        Python: ONNX converter, digits CNN trainer (numpy), MobileNetV2 builder
tests/            GoogleTest: kernels vs reference, quantisation maths, end-to-end vs ONNX Runtime
bench/            Google Benchmark GEMM ladder, ONNX Runtime comparison
tools/            edgert_run command-line tool
cmake/            ARM64 cross-compilation toolchain
docs/             architecture and learning notes
```

## Roadmap

Roughly in order of expected impact on ARM:

1. **NEON int8 depthwise kernel** (widening `vmlal_s16` + vector requantisation): it is 60 % of int8 MobileNetV2 time on Apple M5.
2. **Per-layer threading heuristic**: only split a layer across threads when it has enough work.
3. **Android demo**: NDK build + JNI wrapper + small Kotlin app showing live latency on a phone.
4. **K-blocking** in the GEMM (keep A and B panels in L1/L2 for large K) and **bigger tiles** on ARM (12×8: AArch64 has 32 vector registers).
5. **i8mm `SMMLA`** micro-kernel (ARMv8.6, available on recent Apple and Snapdragon cores): 2× the int8 throughput of SDOT.
6. **Fused depthwise + pointwise** blocks to avoid writing the expanded tensor to memory at all (MobileNet is memory-bound in the 1×1 layers with small K).
7. **AVX-VNNI** int8 micro-kernel so x86 int8 is fast too.
8. Percentile / entropy calibration, quantisation-aware fine-tuning hooks, transformer ops (LayerNorm, GELU, attention).

## License

MIT
