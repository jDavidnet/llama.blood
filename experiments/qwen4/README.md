# Qwen4 (experiment)

This branch runs one real Qwen4 file in Blood. It is a pilot for [issue 67](https://github.com/Heman10x-NGU/llama.blood/issues/67)
and is not meant to be merged as it is. The branch `dev-qwen4` has the same model code without the expert cache.
[FOLLOWUPS.md](FOLLOWUPS.md) splits the useful parts into small PRs, and [REPORT.md](REPORT.md) has the full benchmark.

For every token, each of the 40 layers routes to 8 of its 256 experts. The experts stay in system memory. `--qwen4` copies the 8 in use
to the GPU each time (540 MiB per token). `--chonk` keeps the 128 most recently used experts of each layer on the GPU and copies only
the missing ones. The idea comes from [chonk.cpp](https://github.com/V3sr/chonk.cpp); the cache here is our own code.

| RTX 4090, 256 tokens | First request | Same request again | GPU memory |
|---|---:|---:|---:|
| `--qwen4` | 12 tok/s | 13 to 14 tok/s | 4.5 GiB |
| `--chonk` | 35 to 41 tok/s | 59 to 65 tok/s | 12.4 GiB |

Both gave the same 256 tokens as llama.cpp with its experts on the CPU. This is one short coding prompt, and repeating a prompt favors
a cache. Expect less on changing topics.

## Limits

- Windows and an NVIDIA GPU only. On macOS and Linux both flags stop with an error, and everything else works as on `main`.
- One file only: Qwen4-35B-A3B Q4_K_M from ggml-org, at the revision in `model.json`. `layout.h` holds fixed tensor offsets for it.
- Greedy decoding of raw text, one sequence, at most 2,048 tokens. No chat, sampling, server or speculative decoding.
- The output is close to llama.cpp's but not proven correct. The prompt in `expected.json` matches for all 256 tokens. Of 8 other short
  prompts, 1 matched for 48 tokens and 7 split after 0 to 43. The choices were often near ties: in 4 of the 7 splits llama.cpp itself
  preferred Blood's token when it read the same text as one prompt. The largest gap the other way was 0.88 in log probability.
  Nobody has compared the layers one by one yet, so a small error in the model code is possible. Prompt tokens were the same in all 9.
- Tested on an RTX 4090 (sm_89) with CUDA 13.4.

## Files

| Path | What it does |
|---|---|
| `src/qwen4.blood` | Decode loop |
| `src/chonk.blood`, `src/chonk_tests.blood` | The expert cache and its tests |
| `src/cuda_bridge.c`, `bc_q4` | Loads `qwen4_cuda.dll` from the folder of the executable |
| `qwen4.cu`, `build.sh` | The model's CUDA operations, and the script that compiles them |
| `layout.py`, `meta.py`, `layout.h` | Tensor offsets, generated from the GGUF headers |
| `check.py`, `model.json`, `expected.json` | Checks of the model files and of the generated tokens |
| `bench.py`, `summary.py`, `check_results.py` | Benchmark, result table, and checks of the recorded runs |
| `results/`, `results.csv` | The recorded runs |

## Build

Set up the Windows tools as the main README describes. Then, in Git Bash at the repo root:

```sh
BC_ARCHS=89 bash tools/build_cuda.sh
bash experiments/qwen4/build.sh
blood pkg fetch
blood build bcpp.main --release -o blood_cpp.exe
```

`qwen4_cuda.dll` must stay beside `blood_cpp.exe`. Rebuild both after you switch branches.

## Run

Download the three Q4_K_M shards (about 31 GiB) from
[ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06) into one folder.
In that folder, with `REPO` set to this checkout:

```sh
python "$REPO/experiments/qwen4/check.py" weights
"$REPO/blood_cpp.exe" generate Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --qwen4 --prompt 'The capital of France is' -n 16
python "$REPO/experiments/qwen4/check.py" tokens
python "$REPO/experiments/qwen4/check.py" tokens --chonk
```

Replace `--qwen4` with `--chonk` to use the cache. `--repeat` runs the prompt twice and keeps only the cached experts in between.

## Benchmark

`bench.py` runs in the model folder and also needs the Q4_0 MTP file from the same place. The C++ runs need
[llama.cpp b13874](https://github.com/ggml-org/llama.cpp/releases/tag/b13874) (Windows CUDA 13.5 build with its runtime) in `cpp/` and
[chonk.cpp 2.6.0](https://github.com/V3sr/chonk.cpp/releases/tag/v2.6.0) in `patched/`. Run one line at a time:

```sh
python "$REPO/experiments/qwen4/bench.py" local- 256 2 blood-lru blood
python "$REPO/experiments/qwen4/bench.py" local- 256 2 cpu-mtp split-mtp fit-mtp fixed-mtp chonk-fixed-mtp fixed chonk-fixed
python "$REPO/experiments/qwen4/bench.py" local- 256 2 hybrid-mtp chonk-hybrid-mtp chonk-pin-hybrid-mtp chonk-fixed-small fixed-small
```

The first argument is a prefix for the files in `results/`. A run overwrites files with the same prefix. The recorded runs have the
prefixes `run-` and `reverse-`. `summary.py` rebuilds `results.csv` from them, and `check_results.py` checks them.

`chonk-pin-hybrid-mtp` locks about 10 GiB of RAM. It needs 24 GiB free, and stops if less than 1 GiB is left. The harness refuses to
lock all experts, because that used up the RAM of a 64 GiB machine. Fitted runs reserve 8,800 MiB of GPU memory so that the model
does not fit without a cache.
