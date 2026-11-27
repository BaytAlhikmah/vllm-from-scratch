# Implementation roadmap

Build nano-vLLM through commits that explain why each feature is needed.
Students start with the Qwen3 forward pass from the previous session. Explain
request handling, token generation, and cache ownership before using those ideas.

The reference is nano-vLLM commit
[`bb823b3e06983d71485a8e1f23715ebd87d98ef8`](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8).
This plan follows its actual classes, files, and scheduling behavior.

## Rules for every commit

- Start with the current limitation. Explain the new concept, implement it, check
  correctness, and run the same benchmark. Explain what changed in the result.
- Use nano-vLLM's class names and module paths. Intermediate implementations may
  be smaller than upstream. The final `nanovllm/` package must match the pin exactly.
- Add only files, fields, branches, and dependencies used by that commit.
  Add configuration fields when their behavior first exists.
- Keep HTTP and validation code in `benchmarks/`. Keep inference in `nanovllm/`.
- Report flat results and regressions honestly. Some features increase capacity
  or provide a required interface; they need not increase tokens/s in this test.
- Keep one benchmark. Small correctness checks can exercise boundary cases;
  they are not extra throughput workloads.

The checker can change with the execution backend. The current FP32 comparison
checks commit 0's SDPA path. For kernels that require BF16, check the actual
benchmark dtype and document numerical tolerances. Keep failures visible; do
not retain an inactive production backend just to satisfy the checker.

## Shared experiment

Use the one GuideLLM command in [README.md](README.md) for each implementation
snapshot and for vLLM. Keep the model snapshot, GPU, BF16 dtype, and settings fixed:

| Setting | Value |
| --- | --- |
| Model | Qwen3-1.7B, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Input / output tokens | 4,096 / 64 |
| Synthetic prompt pool | 32 prompts |
| Concurrent clients | 1, 2, 4 |
| Warmup / measured requests per client count | 4 / 32 |
| Temperature / GuideLLM seed | 0.6 / 42 |
| GuideLLM version | 0.8.1 |

Change the target URL and report filenames to select an engine or commit.
Save GuideLLM's native JSON and HTML reports. Do not add a custom load generator.
Restart the selected server before a comparison run. The prompt pool is reused
within the run, so later concurrency points can benefit from prefix caching once
that feature exists. Record this behavior when interpreting those results.

The prompt plus output needs at least 4,160 context positions. The current model
configuration allows this. When `Config` is introduced, pass `max_model_len=8192`
from the benchmark adapter. Upstream defaults to 4,096; keep that upstream default
intact when restoring exact source compatibility.

## Commit sequence

| Commit | Change | Limitation it addresses | State |
| --- | --- | --- | --- |
| 00 | Serial full-history generation | Establish the basic server and its cost | Complete |
| 01 | KV caching for one request | Repeated forward passes recalculate earlier tokens | Complete |
| 02 | Upstream FlashAttention backend | Establish the attention interface used by nano-vLLM | Complete |
| 03 | Paged KV storage | Cache growth and allocation need explicit ownership | Planned |
| 04 | Continuous batching and scheduling | A complete request holds the model while others wait | Planned |
| 05 | Prefix cache reuse | Repeated prompts rebuild the same cached prefix | Planned |
| 06 | Chunked prefill | A prompt may exceed one iteration's token budget | Planned |
| 07 | Compile the small tensor operations | Many eager operations add launch overhead | Planned |
| 08 | CUDA graph replay | Decode repeatedly launches the same computation | Planned |
| 09 | Tensor parallelism | Model weights and computation may need multiple GPUs | Planned |
| 10 | Published API and exact upstream parity | Finish the full pinned package | Planned |

The order keeps a working engine at each step. Caching comes before cache memory
management. The upstream attention backend and page pool come before concurrent
scheduling. Compilation comes before graph capture. Multiple GPUs come after a
validated single-GPU implementation.

## 00: Serial full-history baseline

**Explain:** An HTTP request supplies a prompt and an output limit. The engine
samples one token, appends it, and runs the entire history again. Other requests
wait for the server lock. EOS and `max_tokens` determine when generation stops.

**Implementation:** Existing `LLMEngine`, `ModelRunner`, `Qwen3ForCausalLM`, required
layers, and loader. Uncached SDPA attention. Sampling temperature is fixed at 0.6.
There is no scheduler, block manager, cache, or `SamplingParams` object.

**Check and measure:** Compare logits with Hugging Face and check the streaming
adapter. Run the shared 4K-prompt benchmark. Expect more waiting as concurrency
increases; clients do not yet share a model batch. The completed 4K run replaces the
earlier short-prompt measurements; results are linked from the README.

## 01: Cache K and V for one request

**Explain:** Define K and V from the existing attention forward pass. Prefill
processes the prompt and stores its K/V tensors. Decode processes the latest token
and attends to stored K/V. Explain which tensors belong to the active request and
when they must be reset.

**Implementation:** Introduce upstream `SamplingParams` and the parts of `Sequence`
needed for token history, limits, temperature, and cached positions. Introduce
only the currently used `Config` and `Context` fields. Add
`ModelRunner.prepare_prefill` and `prepare_decode`, and grow contiguous
`Attention.k_cache` / `v_cache` storage for this one request. Keep serial execution.
All three sampling parameters must control actual behavior.

**Check and measure:** Cached and uncached logits must agree. Check token positions,
decode attention visibility, EOS, output limits, and cache reset between requests.
Run the same GuideLLM command to measure the cost removed by cache reuse.

## 02: Use the upstream attention backend

**Explain:** Show the difference between prompt attention and a one-token decode
query. Introduce the packed token layout and sequence boundaries needed by the
upstream kernels.

**Implementation:** Use `flash_attn_varlen_func` for prefill and
`flash_attn_with_kvcache` for decode in `Attention`. Extend `Context` and
`ModelRunner` input preparation only as these calls require. Keep contiguous
storage and one active request. Add the FlashAttention dependency here.

**Check and measure:** Compare with the preceding cached implementation. Run the
shared benchmark. SDPA can already select fused attention, so a speedup from this
backend change is not guaranteed. This step establishes the upstream interface.

## 03: Allocate KV storage in blocks

**Explain:** Separate a token's logical position from its physical cache location.
Show allocation, block boundaries, reuse, and release with a small block table.

**Implementation:** Introduce `Block`, `BlockManager`, and `Sequence.block_table`.
Add `ModelRunner.warmup_model`, `allocate_kv_cache`, and `prepare_block_tables`
when calculating and using the page pool. Use upstream-shaped paged tensors,
`Context.slot_mapping`, decode block tables, and the Triton cache-store kernel.
Add GPU memory and block-size configuration here. Keep serial execution.
Do not add prefix hashes or sharing branches yet.

**Check and measure:** Cross block boundaries, use non-contiguous physical blocks,
and verify release after completion. Compare logits with contiguous storage.
The shared benchmark now uses multiple 256-token blocks per prompt. Paging is
memory management; a tokens/s improvement is not required for this commit.

## 04: Schedule and batch requests continuously

**Explain:** Introduce `WAITING`, `RUNNING`, and `FINISHED`. Trace admission,
prefill, decode, completion, and memory release. Show why the next waiting request
can enter before all current requests finish. Explain preemption as releasing
cache space and later rebuilding a request's cache from its token history.

**Implementation:** Introduce upstream `Scheduler`, `SequenceStatus`, and the used
batch limits. Add `LLMEngine.add_request`, `step`, and `is_finished`; extend
`ModelRunner` to prepare packed batches. Implement completion, release, and
preemption so a full cache pool cannot deadlock the scheduler.

Update the HTTP adapter in this same commit: replace the whole-request lock with
one engine-driver loop that admits requests, calls `step`, and sends new tokens
to the correct clients. `Scheduler` owns inference scheduling. The adapter only
bridges HTTP streams to existing `Sequence` objects. Do not add another scheduler.

**Check and measure:** Check output routing, different completion times, request
limits, and memory pressure. Reject a request that cannot fit in the cache even
when run alone. Run the same benchmark. Concurrency can now increase
useful work per model call. Preserve upstream's separate prefill and decode
batches and its prefill-first policy.

## 05: Reuse cached prompt prefixes

**Explain:** A new request can reuse K/V for an identical prefix. Reusing a block
requires matching both its tokens and preceding prefix. Shared blocks must remain
valid until all active users release them.

**Implementation:** Extend `Block` and `BlockManager` with chained hashes, token
verification, reference counting for sharing, and `hash_blocks`. Add `xxhash` and
the directly used NumPy code here. Update `can_allocate`, `allocate`, prefill
positions, and prefill attention to read existing cache blocks.

**Check and measure:** Verify hits, misses, mismatched prefixes, shared ownership,
and safe block reuse. The one benchmark already repeats its 32 long prompts
across concurrency points. Use that existing reuse; do not add a prefix workload.

## 06: Split prompt processing into chunks

**Explain:** A prompt may be larger than one iteration's token budget. Intermediate
chunks populate the cache; they must not emit completion tokens.

**Implementation:** Extend `Scheduler.schedule`, `postprocess`, `Sequence`, and
`ModelRunner.prepare_prefill` with the upstream scheduled-token counts and partial
prefill behavior. Schedule only the allowed tokens, then resume from the cached
position. Only the first scheduled sequence may receive a partial prefill, as in
the pinned source.

**Check and measure:** Force a token budget below 4,096 in a correctness check.
Verify continuation and that sampling begins only after the complete prompt.
Keep the same throughput workload. At upstream's 16,384-token default, four 4K
prompts fit the budget, so this benchmark may not activate chunking. Record the
token budget with results instead of claiming a benefit that was not exercised.
The pinned scheduler still prioritizes prefill; chunking does not introduce
vLLM's mixed prefill/decode policy or guarantee fair decode service.

## 07: Compile activation, normalization, and sampling

**Explain:** Small eager tensor operations can add overhead even after attention
and caching are efficient.

**Implementation:** Restore upstream `torch.compile` use in `SiluAndMul`,
`RMSNorm`, rotary operations, and `Sampler` where the pinned source uses it.
Preserve the model's dtype and residual semantics. Add no unrelated compilation
framework or model implementation.

**Check and measure:** Compare compiled outputs with the preceding engine.
Complete compilation before timed requests. Recheck cache memory sizing after
warm-up, then run the shared benchmark. Document numerical differences explicitly.

## 08: Replay decode with CUDA graphs

**Explain:** Decode repeats the same computation with new token IDs, positions,
and cache metadata. Graph replay reduces repeated launch work but needs stable
buffer addresses and captured batch sizes.

**Implementation:** Add upstream `ModelRunner.capture_cudagraph`, graph pools,
input/output buffers, captured batch sizes, and the `run_model` replay path.
Introduce `enforce_eager` when it becomes a real alternative to replay. Keep
prefill eager and preserve upstream's large-batch fallback.

**Check and measure:** Compare eager and replay outputs. Check padded slots,
changing block tables, and batches between capture sizes. Run the same benchmark
after graph capture completes.

## 09: Use tensor parallelism

**Explain:** Split weights and heads across GPUs, then combine results with
collectives. Define rank, process ownership, command delivery, and shutdown.

**Implementation:** Restore upstream distributed `LinearBase` and derived layers,
vocabulary sharding, Qwen3 head partitioning, and rank-aware loading. Add worker
processes, `ModelRunner.call`, shared memory, events, `Sequence` serialization,
and cleanup together when they are used. Add `tensor_parallel_size` here.

**Check and measure:** Keep the one-GPU path correct. Validate a two-GPU run before
calling this step complete. Use the same workload for any performance comparison
and label the GPU count. Qwen3-1.7B fits on one GPU; sharding can be slower for this
model. If only one GPU is available, this commit remains planned.

## 10: Finish the published upstream package

**Explain:** Distinguish the serving adapter from nano-vLLM's published inference
API. The upstream engine is an offline engine; our HTTP bridge stays external.

**Implementation:** Finish `LLM`, package exports, public `generate` behavior,
configuration, and any remaining upstream layer/loading interfaces. Make the
adapter use the published classes and existing engine stepping/sequence state.
Keep intermediate cache logic and serving hooks out of the final package.

**Check and measure:** Compare every path and file byte under `nanovllm/` with the
pin. An unexplained difference fails the endpoint check. Validate the restored
public API and generic layer contracts, including helpers beyond the one Qwen3
demo. Run the shared GuideLLM benchmark against this final package and vLLM.
Keep the HTTP adapter and reports outside the upstream package.

## Completion rule

Mark a step complete only after its code, correctness checks, and benchmark
results are reviewable. A missing speedup is a result to explain. A feature that
the workload did not exercise must be identified as such. Update this document's
status as each implementation commit is completed.
