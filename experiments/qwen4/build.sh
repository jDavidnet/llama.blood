#!/usr/bin/env bash
# Builds qwen4_cuda.dll beside blood_cpp.exe. Run it from Git Bash with the MSVC tools and nvcc on PATH:
# bash experiments/qwen4/build.sh
# QWEN4_ARCH=sm_89 picks the GPU generation. Only sm_89 (RTX 4090) has been tested.
set -euo pipefail
cd "$(dirname "$0")"
nvcc -O3 -arch="${QWEN4_ARCH:-sm_89}" -std=c++17 --shared --cudart static -o ../../qwen4_cuda.dll qwen4.cu
rm -f ../../qwen4_cuda.lib ../../qwen4_cuda.exp
echo "qwen4_cuda.dll ok"
