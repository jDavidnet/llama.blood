# Qwen4 support and expert caching in llama.blood

Proposed sequence for [issue 67](https://github.com/Heman10x-NGU/llama.blood/issues/67). Each item can be reviewed independently. None has been submitted as a PR.

## 1. Read split GGUFs without uploading the whole file

**Problem**  The Q4_K_M model has a metadata-only first shard, a roughly 10.7 GiB table of hashed embeddings and 16.875 GiB of expert weights. A single device buffer for the full file defeats offload.

**Small first PR**  Teach inspection to index shards by tensor name, shard number and validated byte range. Keep parsing independent of CUDA. Reject missing, mismatched or repeated shards, overlapping spans, truncated data and invalid tensor dimensions. Test with small generated fixtures, including an empty first tensor index. Keep the existing single-file tests passing.

## 2. Validate Qwen4 text processing independently

**Problem**  The pilot used the existing byte BPE path for a prompt whose IDs matched the reference. One English prompt cannot establish tokenizer compatibility.

**Small first PR**  Add tokenizer fixtures with upstream reference IDs, Unicode, whitespace, digits, special markers and EOS boundaries. Exercise the 16 n-gram embedding indices independently, including the first two positions and EOS reset. Admit the new tokenizer only after that coverage. Verify the IQ4_NL row decoder with known byte patterns.

## 3. Establish a native greedy Qwen4 baseline

**Problem**  Accepting the architecture name alone would execute the wrong model. This model mixes four residual streams, recurrent and full attention, a hashed embedding table, shared and routed experts.

**PR boundaries**  Land independently tested CUDA primitives for the residual mixer and recurrent state before wiring the model graph. Test the eight routed experts and the shared expert against an independent single-layer reference. Integrate the Qwen4 graph behind explicit capability checks. Start with single-stream, short-context raw prompts, reject longer contexts until sparse selection is implemented, and preserve all current dense paths.

**Acceptance**  Record per-layer differences, top-logit gaps and first divergence on multiple prompts. Verify state reset, cancellation, cleanup, invalid input and no output drift on supported dense models. Replace the pilot's generated tensor offsets, separate DLL and process-lifetime allocations before merging.

## 4. Add bounded expert residency to the validated baseline

**Problem**  The reload path uploads 540 MiB of routed weights per token. Reusing already resident weights can reduce transfers without approximating the router.

**Small first PR**  Implement a backend-independent slot allocator keyed by model, layer and expert. Make each selection atomic, protect all eight current entries, and define behavior when the budget is too small. Expose a disabled control, explicit memory budget, hits, misses, upload bytes and peak residency. Test duplicate routes, eviction, overwrite protection and model changes.

**CUDA follow-up**  Compare on and off using the same quantized weights and token IDs. Require exact token equality within Blood. Test cold starts, repeats, alternating unrelated prompts and long contexts under VRAM pressure. Measure host memory, prompt speed, first-token latency and steady decode. Evaluate pinning separately and keep a pageable fallback.

## 5. Evaluate auto-sizing and speculation separately

A fitted cache must account for context, scratch, draft allocations and memory already in use. Report the selected placement and explicitly indicate when no cache is active. Evaluate MTP-2 only after greedy parity and cache correctness are established. Keep speculative decoding, prefetch, multi-agent support and broader GPU portability separate from the first cache PR.
