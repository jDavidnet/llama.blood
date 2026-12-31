# Qwen4 (experiment)

This branch runs one real Qwen4 file in Blood. It is a pilot for [issue 67](https://github.com/Heman10x-NGU/llama.blood/issues/67)
and is not meant to be merged as it is. The branch `dev-qwen4-chonk` adds an expert cache on top of it.

For every token, each of the 40 layers routes to 8 of its 256 experts. The experts stay in system memory, and the 8 in use are copied
to the GPU each time (540 MiB per token). On an RTX 4090 that gives 12 to 14 tok/s and uses about 4.5 GiB of GPU memory.

## Limits

- Windows and an NVIDIA GPU only. On macOS and Linux `--qwen4` stops with an error, and everything else works as on `main`.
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
| `src/cuda_bridge.c`, `bc_q4` | Loads `qwen4_cuda.dll` from the folder of the executable |
| `qwen4.cu`, `build.sh` | The model's CUDA operations, and the script that compiles them |
| `layout.py`, `meta.py`, `layout.h` | Tensor offsets, generated from the GGUF headers |
| `check.py`, `model.json`, `expected.json` | Checks of the model files and of the generated tokens |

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
```

`--repeat` runs the prompt twice, for timing.
