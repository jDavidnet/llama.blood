# Qwen4 (experiment)

This branch runs Qwen4-35B-A3B in Blood. It is a pilot for [issue 67](https://github.com/Heman10x-NGU/llama.blood/issues/67)
and is not meant to be merged as it is.

For every token, each of the 40 layers routes to 8 of its 256 experts. All experts together take 16.9 GiB. When the model loads, the
experts of as many whole layers as fit go to the GPU and stay there. For the other layers, the experts in use are copied from the model
file in system memory each time. Nothing moves in or out later, so this is a fixed placement and not a cache.

## Speed

RTX 4090, Windows, on an otherwise idle machine, with room for 4,096 tokens. The prompt is a real text of 2,048 tokens, and the output
is 192 tokens after a short prompt. The ranges cover all runs.

| Layers with their experts on the GPU | GPU memory | Prompt, tok/s | Output, tok/s |
|---|--:|--:|--:|
| 38 (as many as fitted) | 19.9 GiB | 1,483 to 1,677 | 106 to 116 |
| 20 | 12.3 GiB | 604 to 791 | 34 to 47 |
| 0 | 3.9 GiB | 406 to 452 | 19 to 27 |

All 40 layers fit (20.4 GiB) when other programs use less than about 1 GiB of the GPU. Then the output ran at 127 to 142 tok/s.
When other programs used 3 to 4 GiB of the GPU and most of the CPU, 35 or 36 layers fitted and the output ran at 50 to 88 tok/s.
The first commit of this branch copied all experts in use for every token and read the prompt one token at a time: 13 to 15 tok/s.

## What it does

- Reads the split GGUF at run time and checks its keys, types and shapes. No offsets are built in.
- Prompts run in batches of up to 512 tokens. A batch gives the same bits as the same tokens one by one
  (checked on a text of 3,101 tokens with a test program that is not in this branch).
- One token runs as recorded CUDA graphs, because on Windows starting about 1,000 kernels one by one took longer than running them.
- Text over 2,048 tokens uses the model's sparse attention: each token attends to the 512 best blocks of 4 tokens.
- `--chat` with `--system` and `--no-think`, in the format of the model's own template, and all sampling flags.

## Limits

- An NVIDIA GPU, on Windows or Linux. On macOS `--qwen4` stops with an error, and everything else works as on `main`.
- Tested with one file only: Q4_K_M from ggml-org, at the revision in `model.json`. Other quantizations are refused.
- `--qwen4` is outside the zero-network guarantee of the CLI. Our code in the library has no network calls, but NVIDIA's CUDA runtime,
  which is linked into it, contains socket functions. On Linux and macOS `blood_cpp` itself still has none, which
  `tests/check_seal.sh` checks. On Windows it has the four Winsock imports that the main README lists.
- One sequence. No server, tools in chat, images, or speculative decoding.
- Tested on an RTX 4090 (sm_89) only.

## Is the output right?

`check.py tokens` compares 256 tokens with llama.cpp's, with the experts on the GPU and without. All match, on Windows and on Linux (WSL).

That alone proves little, because this model turns small rounding differences into large ones. Two setups of llama.cpp (b13874, experts on
the GPU or on the CPU) differ from each other by 0.2 to 0.9 in the log probability of the top tokens (median per prompt), and pick
different tokens on 6 of 8 short prompts. Blood differs from llama.cpp by 0.2 to 0.6 on 7 of them. For the eighth our reference
data was incomplete. So we compared the layers one by one, each with llama.cpp's result for the layer before as the input:

| Update of a layer, compared with llama.cpp's | Recurrent layers (30) | Attention layers (10) |
|---|--:|--:|
| Blood, which does not round the inputs of a matrix product | 0.6 to 1.7% off | 1.2 to 2.0% off |
| Blood, rounding them to 8 bits as llama.cpp does (test build only) | 0 to 0.6% off | 0.5 to 1.0% off |

With the same rounding, 22 of the 30 recurrent layers agree to 4 digits, so the difference is llama.cpp's rounding and not another
formula. The attention layers keep a small difference that we did not trace. llama.cpp runs a part of its attention in half precision,
which may be it.

At 3,100 tokens, where sparse attention leaves out a third of the blocks, Blood and llama.cpp pick the same ones for 97 to 99.8% (median
per layer). Chance would give about 66%.

## Files

| Path | What it does |
|---|---|
| `src/qwen4.blood` | Chat prompt, decode loop, sampling |
| `src/cuda_bridge.c`, `bc_q4` | Loads the library below from the folder of the executable |
| `qwen4.cu` | The model: kernels, placement of the experts, graphs |
| `gguf.h` | GGUF reader |
| `build.sh` | Compiles `qwen4_cuda.dll` or `qwen4_cuda.so` |
| `check.py`, `model.json`, `expected.json` | Checks of the model files and of the generated tokens |

## Build

Set up the tools for your system as the main README describes. Then, at the repo root (on Windows in Git Bash):

```sh
BC_ARCHS=89 bash tools/build_cuda.sh
bash experiments/qwen4/build.sh
blood pkg fetch
blood build bcpp.main --release -o blood_cpp.exe    # on Linux: -o blood_cpp
```

This builds for the RTX 40 series. For another GPU generation, set `BC_ARCHS` and `QWEN4_ARCH`, for example `BC_ARCHS=120` and
`QWEN4_ARCH=sm_120` for the RTX 50 series, which is untested. The library must stay beside the executable. Rebuild both after you switch
branches.

## Run

Download the three Q4_K_M shards (about 31 GiB) from
[ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06) into one folder.
In that folder, with `REPO` set to this checkout (on Linux the executable is `blood_cpp`, and `check.py` needs Python 3.11 or later):

```sh
python "$REPO/experiments/qwen4/check.py" weights
"$REPO/blood_cpp.exe" generate Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --qwen4 --chat --prompt 'Why is the sky blue?' -n 500
python "$REPO/experiments/qwen4/check.py" tokens
```

`--expert-layers N` puts the experts of at most N layers on the GPU, for example to leave memory for other programs. Loading leaves
1 GiB of the GPU free. The prompt and `-n` together reserve about 42 KB of the GPU per token, so a very large `-n` leaves room for fewer
experts. `--repeat` runs the prompt twice, for timing.
