# EdgeRT results on Karansinhs-Mac

- CPU: Apple M5
- cores: 10
- backend: NEON (fp32 FMA, int8 SDOT)

## Memory planner (MobileNetV2)
```
graph:   65 nodes (Add x10, Conv x52, Gemm x1, GlobalAveragePool x1, Reshape x1), 172 values, 13624 KiB of weights
passes:  lowered 89 ops, removed 0 identity ops, folded 52 batch-norms, fused 35 activations, removed 0 dead nodes
memory:  arena 5880.0 KiB (naive 27528.6 KiB, lower bound 5880.0 KiB), scratch 1323.0 KiB
threads: 1, gemm backend: NEON (fp32 FMA, int8 SDOT)
```

## Accuracy (digits, 450 held-out images)
```
accuracy: 433 / 450 = 96.22%
accuracy: 434 / 450 = 96.44%
```

## End-to-end latency vs ONNX Runtime
| model | threads | ONNX Runtime fp32 | EdgeRT fp32 | EdgeRT int8 |
|---|---|---|---|---|
| digits_cnn | 1 | 0.005 ms | 0.004 ms (1.34x) | 0.004 ms (1.34x) |
| digits_cnn | 4 | 0.008 ms | 0.019 ms (0.44x) | 0.017 ms (0.49x) |
| digits_cnn | 10 | 0.014 ms | 0.089 ms (0.16x) | 0.087 ms (0.16x) |
| mobilenetv2 | 1 | 9.632 ms | 12.644 ms (0.76x) | 12.510 ms (0.77x) |
| mobilenetv2 | 4 | 6.496 ms | 5.510 ms (1.18x) | 5.263 ms (1.23x) |
| mobilenetv2 | 10 | 8.249 ms | 6.090 ms (1.35x) | 5.807 ms (1.42x) |

(x) = speed relative to ONNX Runtime; >1 means EdgeRT is faster.

## Where the time goes (MobileNetV2, int8, 1 thread)
```

kernel                       ms/run   share
depthwise_s8                  8.104   60.3%
gemm_s8(1x1)                  4.390   32.7%
im2col+gemm_s8                0.494    3.7%
add_s8                        0.346    2.6%
quantize                      0.055    0.4%
gemm_s8(fc)                   0.046    0.3%
global_avg_pool_s8            0.004    0.0%
dequantize                    0.000    0.0%
alias (no copy)               0.000    0.0%
```

## GEMM ladder
```
Benchmark                            Time             CPU   Iterations     GFLOPS
BM_Naive_f32/0                    5.29 ms         5.28 ms           53  7.29345/s 96x12544x16
BM_Naive_f32/1                    3.09 ms         3.09 ms           91  7.00839/s 144x3136x24
BM_Naive_f32/2                    2.89 ms         2.89 ms           94  7.50751/s 32x12544x27
BM_Naive_f32/3                    3.64 ms         3.64 ms           77   4.1406/s 960x49x160
BM_Naive_f32/4                    9.91 ms         9.91 ms           28  3.38599/s 256x256x256
BM_Packed_f32/0/1/real_time      0.745 ms        0.744 ms          375  51.7444/s 96x12544x16
BM_Packed_f32/1/1/real_time      0.364 ms        0.363 ms          788  59.5292/s 144x3136x24
BM_Packed_f32/2/1/real_time      0.504 ms        0.504 ms          554  42.9932/s 32x12544x27
BM_Packed_f32/3/1/real_time      0.157 ms        0.157 ms         1782  95.8644/s 960x49x160
BM_Packed_f32/4/1/real_time      0.333 ms        0.333 ms          840   100.79/s 256x256x256
BM_Packed_f32/0/2/real_time      0.431 ms        0.428 ms          648  89.3313/s 96x12544x16
BM_Packed_f32/1/2/real_time      0.204 ms        0.202 ms         1369  106.122/s 144x3136x24
BM_Packed_f32/2/2/real_time      0.327 ms        0.324 ms          858  66.2743/s 32x12544x27
BM_Packed_f32/3/2/real_time      0.094 ms        0.089 ms         2985  159.997/s 960x49x160
BM_Packed_f32/4/2/real_time      0.183 ms        0.179 ms         1531  183.108/s 256x256x256
BM_Packed_f32/0/4/real_time      0.286 ms        0.277 ms          933  134.854/s 96x12544x16
BM_Packed_f32/1/4/real_time      0.135 ms        0.128 ms         2075  160.147/s 144x3136x24
BM_Packed_f32/2/4/real_time      0.204 ms        0.196 ms         1373  106.125/s 32x12544x27
BM_Packed_f32/3/4/real_time      0.066 ms        0.060 ms         4228   227.49/s 960x49x160
BM_Packed_f32/4/4/real_time      0.117 ms        0.108 ms         2385  286.367/s 256x256x256
BM_Packed_s8/0/1/real_time       0.515 ms        0.515 ms          534   74.846/s 96x12544x16
BM_Packed_s8/1/1/real_time       0.197 ms        0.197 ms         1346  109.942/s 144x3136x24
BM_Packed_s8/2/1/real_time       0.385 ms        0.384 ms          728  56.3537/s 32x12544x27
BM_Packed_s8/3/1/real_time       0.055 ms        0.055 ms         5081  273.301/s 960x49x160
BM_Packed_s8/4/1/real_time       0.132 ms        0.132 ms         2119   254.07/s 256x256x256
BM_Packed_s8/0/2/real_time       0.288 ms        0.285 ms          972  133.863/s 96x12544x16
BM_Packed_s8/1/2/real_time       0.126 ms        0.122 ms         2337  171.942/s 144x3136x24
BM_Packed_s8/2/2/real_time       0.241 ms        0.240 ms         1165  89.7674/s 32x12544x27
BM_Packed_s8/3/2/real_time       0.040 ms        0.036 ms         7074  378.115/s 960x49x160
BM_Packed_s8/4/2/real_time       0.081 ms        0.076 ms         3471  415.871/s 256x256x256
BM_Packed_s8/0/4/real_time       0.207 ms        0.199 ms         1257  185.771/s 96x12544x16
BM_Packed_s8/1/4/real_time       0.090 ms        0.083 ms         3095  240.017/s 144x3136x24
BM_Packed_s8/2/4/real_time       0.161 ms        0.155 ms         1731  134.257/s 32x12544x27
BM_Packed_s8/3/4/real_time       0.033 ms        0.028 ms         8428   454.45/s 960x49x160
BM_Packed_s8/4/4/real_time       0.055 ms        0.048 ms         5071  604.884/s 256x256x256
```
