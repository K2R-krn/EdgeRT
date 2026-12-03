#!/usr/bin/env bash
# run_all.sh - build, test and benchmark EdgeRT on this machine, end to end.
#
#   ./scripts/run_all.sh            # writes results/<hostname>.md
#
# Needs: CMake >= 3.20, a C++20 compiler, Python 3 with numpy, onnx,
# onnxruntime and scikit-learn  (pip install numpy onnx onnxruntime scikit-learn)
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS=$( (command -v nproc >/dev/null && nproc) || sysctl -n hw.ncpu)
mkdir -p results
OUT="results/$(hostname -s).md"

echo "==> configure + build (Release, $JOBS jobs)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DEDGERT_NATIVE=ON >/dev/null
cmake --build build -j "$JOBS"

echo "==> generate models"
[ -f models/digits_cnn.ert ] || python3 converter/train_digits_cnn.py
[ -f models/mobilenetv2.ert ] || python3 converter/make_mobilenetv2.py

echo "==> unit + end-to-end tests"
./build/tests/edgert_tests --gtest_brief=1

{
  echo "# EdgeRT results on $(hostname -s)"
  echo
  echo "- CPU: $( (sysctl -n machdep.cpu.brand_string 2>/dev/null) || grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
  echo "- cores: $JOBS"
  echo "- backend: $(./build/edgert_run models/digits_cnn.ert --bench 1 | sed -n 's/.*threads, \(.*\)): .*/\1/p')"
  echo
  echo "## Memory planner (MobileNetV2)"
  echo '```'
  ./build/edgert_run models/mobilenetv2.ert --describe | sed -n '2,5p'
  echo '```'
  echo
  echo "## Accuracy (digits, 450 held-out images)"
  echo '```'
  ./build/edgert_run models/digits_cnn.ert --eval models/digits_test_images.bin models/digits_test_labels.bin | tail -1
  ./build/edgert_run models/digits_cnn.ert --quantize models/digits_cnn_int8.ert \
      --calib models/digits_calib_images.bin --calib-count 100 >/dev/null
  ./build/edgert_run models/digits_cnn_int8.ert --eval models/digits_test_images.bin models/digits_test_labels.bin | tail -1
  echo '```'
  echo
  echo "## End-to-end latency vs ONNX Runtime"
  python3 bench/compare_onnxruntime.py --threads 1 4 "$JOBS"
  echo
  echo "## Where the time goes (MobileNetV2, int8, 1 thread)"
  echo '```'
  ./build/edgert_run models/mobilenetv2_int8.ert --profile --bench 20 | tail -n +4
  echo '```'
  echo
  echo "## GEMM ladder"
  echo '```'
  ./build/bench/bench_gemm --benchmark_min_time=0.2s --benchmark_counters_tabular=true 2>/dev/null | grep -E "^BM_|GFLOPS"
  echo '```'
} | tee "$OUT"
echo "==> wrote $OUT"
