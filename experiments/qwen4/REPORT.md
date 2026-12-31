# Qwen4 on a Windows RTX 4090

31 December 2026 | [Evaluation issue 67](https://github.com/Heman10x-NGU/llama.blood/issues/67) | [Reproduction](README.md) | [Proposed work](FOLLOWUPS.md) | [All measurements](results.csv)

**Prioritize a correct short-context Qwen4 baseline, then add a bounded expert cache.** The experimental Blood cache improved decode by 3.31x on the first request and 4.55x on the immediate repeat. All 256 IDs matched the uncached path and the llama.cpp CPU-expert reference. A pinned chonk.cpp configuration was fastest here, with a substantial memory and startup cost. The relative benefit of chonk.cpp depended on host memory placement.

## What was measured

- Windows, Ryzen 9 9950X, 64 GiB RAM, RTX 4090 24 GB, driver 621.47. No A4000 was tested. One process and one active sequence at a time. No desktop applications were stopped to free memory.
- [Qwen4-35B-A3B Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06), three verified shards. Draft tests used the separate Q4_0 MTP, maximum two draft tokens. SHA-256 values are in `model.json`.
- [llama.cpp b13874](https://github.com/ggml-org/llama.cpp/releases/tag/b13874) at 7b4e98e2c and [chonk.cpp 2.6.0](https://github.com/V3sr/chonk.cpp/releases/tag/v2.6.0) at engine 2e9fb79b. Different bases and compilers mean this compares distributed builds. It cannot isolate the patch alone. The patched server reported prefetch off. Both used CUDA, flash attention, 12 threads, batch 256, microbatch 128, memory mapping, lazy embeddings and no startup warmup.
- The original [Blood source](https://github.com/Heman10x-NGU/llama.blood/blob/7accbc030a445b399b7f8cfc548fdd378aa971d1/src/gguf_loader.blood#L139) rejected qwen4exp in a real generate call. The separate lab build uses Blood 0.0.28, CUDA 13.4 and SM 89. It performs native inference with the existing quantization decoders, new CUDA operations and a Blood-managed LRU. It does not invoke either C++ engine. It implements the residency idea independently and lacks chonk.cpp's complete policy, pinned graph path and prefetch.
- Every measured run used the same 23-token raw coding prompt, greedy sampling, EOS ignored, 256 output tokens and 255 timed intervals. Context is allocated capacity. The prompt did not fill it. Each pair used a new process, then a second identical request with prompt state reset. The C++ timings reported zero reused prompt tokens. No OS cache purge. These are single observations per condition, with selected pairs rechecked in reverse order.
- TTFT starts after model setup and includes prompt processing. C++ uses local HTTP time to the first token event and process launch to healthy for readiness. Blood times the engine directly and reports weight setup separately, excluding process launch and tokenizer setup. GPU delta is the largest observed drop in system-wide free VRAM sampled every 500 ms. Matched prefix counts consecutive output IDs shared with llama.cpp CPU experts, out of 256. Hashes cover little-endian uint32 IDs.

## 16K capacity with MTP-2

| Configuration | First tok/s | Repeat tok/s | First / repeat TTFT ms | Ready or load s | GPU delta MiB | Matched prefix |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp, CPU experts | 24.79 | 51.45 | 1422 / 322 | 5.14 | 4,506 | 256 |
| llama.cpp, 21 CPU layers | 27.79 | 32.55 | 1194 / 346 | 10.37 | 12,690 | 165 |
| llama.cpp, fitted cache | 68.63 | 136.24 | 923 / 178 | 18.27 | 14,669 | 146 |
| llama.cpp, 8,640 MiB | 88.73 | 137.31 | 905 / 162 | 6.86 | 13,203 | 146 |
| chonk.cpp, 8,640 MiB, pageable | 66.25 | 130.19 | 896 / 155 | 6.67 | 13,124 | 194 |

The fitted setup used a requested 10,156 MiB expert cache and 0% CPU miss computation. Its repeated decode was 2.65x CPU experts. A pilot with a 2,048 MiB margin reported enough GPU memory and disabled caching. GPU headroom dropped below 500 MiB, so that pilot was stopped. An 8,800 MiB reserve forced the intended offload regime. The fixed split used -ncmoe 21, with the first 21 layers' experts on the CPU. It was one placement, not an exhaustive search.

### Pinning and placement

The following runs kept 16 layers' experts on the GPU, placed 24 layers' experts in host memory and requested a 3,244 MiB cache. That gives the same approximate combined VRAM budget for experts as fitted caching. Pinning enabled in-graph lookup in chonk.cpp. Both pageable and pinned chonk.cpp emitted the same 256 IDs here.

| Configuration | First tok/s | Repeat tok/s | First / repeat TTFT ms | Ready or load s | GPU delta MiB | Matched prefix |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp | 65.48 | 130.87 | 1001 / 170 | 11.35 | 14,658 | 146 |
| chonk.cpp, pageable | 63.34 | 112.31 | 1830 / 198 | 7.94 | 14,672 | 194 |
| chonk.cpp, pinned | 151.35 | 170.21 | 553 / 151 | 13.73 | 14,623 | 194 |

Pinning 10.12 GiB raised repeated throughput by 51.6% over pageable chonk.cpp, with in-graph lookup changing at the same time. Readiness took 13.73 seconds instead of 7.94. The server logged 1.2 GiB available RAM at initialization and a low of 0.81 GiB during the run, before the cutoff below existed. A rerun may stop early for that reason. A separate attempt to pin the full 16.88 GiB reported 0.4 GiB remaining, then Windows reported about 71 MiB free. That child was stopped, RAM recovered and no incomplete timing is included. The harness now blocks that configuration and adds a low-memory cutoff for the hybrid test.

## 2K capacity without a draft

| Configuration | First tok/s | Repeat tok/s | First / repeat TTFT ms | Ready or load s | GPU delta MiB | Matched prefix |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp, 8,640 MiB | 68.86 | 106.24 | 795 / 130 | 6.17 | 11,976 | 151 |
| chonk.cpp, 8,640 MiB, pageable | 70.97 | 94.80 | 720 / 162 | 4.74 | 11,967 | 194 |
| Blood, reload all routed experts | 12.27 | 14.07 | 2804 / 1485 | 1.19 | 4,588 | 256 |
| Blood, 8,640 MiB LRU | 40.64 | 64.04 | 2052 / 355 | 1.22 | 12,666 | 256 |

The Blood baseline uploads all eight active experts per layer and reuses eight scratch slots per layer. It computes the experts on CUDA. The CPU-expert C++ control computes them on CPU. Each Blood expert contains three 589,824-byte matrices. Over 278 model steps the baseline requested 88,960 expert loads, or 146.60 GiB of weight uploads. The cache retained 128 of 256 experts per layer, costing 8,100 MiB more than the 540 MiB scratch baseline. It hit 80,876 times on the first request and 83,959 times on the second. Calculated uploads fell to 13.32 and 8.24 GiB respectively. These are payload counts, not PCIe counter readings.

### 16K capacity without a draft

| Configuration | First tok/s | Repeat tok/s | First / repeat TTFT ms | Ready or load s | GPU delta MiB | Matched prefix |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp, 8,640 MiB | 69.58 | 98.82 | 754 / 141 | 4.58 | 12,305 | 151 |
| chonk.cpp, 8,640 MiB, pageable | 51.31 | 100.45 | 986 / 173 | 6.48 | 12,324 | 194 |

## Reverse-order controls

The first pass ran stock C++ before chonk.cpp at the fixed cache size and cached Blood before uncached Blood. The second pass reversed both pairs. As with the first pass, each process served two requests.

| Configuration | First tok/s | Repeat tok/s | First / repeat TTFT ms | Ready or load s | GPU delta MiB | Matched prefix |
|---|---:|---:|---:|---:|---:|---:|
| chonk.cpp, 8,640 MiB, pageable | 79.79 | 139.43 | 970 / 199 | 7.47 | 13,121 | 194 |
| llama.cpp, 8,640 MiB | 78.50 | 142.24 | 922 / 159 | 6.54 | 13,132 | 146 |
| Blood, reload all routed experts | 12.23 | 12.76 | 2649 / 1913 | 1.29 | 4,601 | 256 |
| Blood, 8,640 MiB LRU | 40.44 | 64.49 | 1959 / 361 | 1.15 | 12,666 | 256 |

Reversed Blood gains were 3.31x first and 5.06x repeated. The two warm Blood gains span 4.55x to 5.06x.

## Limits and decision

One short, highly repeatable coding prompt is favorable to reuse. A new topic, several agents or a long context may behave differently. The fixed C++ engines also diverged in generated text, so small throughput differences do not establish superiority. The Qwen4 pilot is limited to this exact layout, one greedy sequence, a maximum of 2,048 total tokens and Windows CUDA. It uses generated offsets and a separate DLL. General split-file validation, tokenizer parity across languages, long-context sparse indexing, sampling, chat, server lifecycle, MTP and other platforms remain outside this test. These numbers come from the original lab build, before the code moved to this branch. The original build called the reload path and the cache from one file; the branch keeps the same operations and cache policy.

The most defensible engineering result is the paired Blood test. Build a validated reference path, track exact expert hits and transferred bytes, and require cache on/off parity. Evaluate pinned host allocation separately with an explicit RAM budget and fallback. See FOLLOWUPS.md for the proposed PR boundaries.
