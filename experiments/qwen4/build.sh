#!/usr/bin/env bash
# Builds qwen4_cuda.dll (Windows) or qwen4_cuda.so (Linux) beside blood_cpp. nvcc must be on PATH, and on Windows run it from
# Git Bash with the MSVC tools on PATH too: bash experiments/qwen4/build.sh
# QWEN4_ARCH=sm_89 picks the GPU generation. Only sm_89 (RTX 4090) has been tested.
set -euo pipefail
cd "$(dirname "$0")"
flags=(-O3 -arch="${QWEN4_ARCH:-sm_89}" -std=c++17 --shared --cudart static)
if [ "$(uname -s)" = Linux ]; then
    nvcc "${flags[@]}" -Xcompiler -fPIC,-pthread -o ../../qwen4_cuda.so qwen4.cu -ldl
    echo "qwen4_cuda.so ok"
else
    nvcc "${flags[@]}" -o ../../qwen4_cuda.dll qwen4.cu
    rm -f ../../qwen4_cuda.lib ../../qwen4_cuda.exp
    echo "qwen4_cuda.dll ok"
fi
