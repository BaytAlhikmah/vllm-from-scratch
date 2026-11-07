# nano-vLLM from scratch

Build nano-vLLM one measured commit at a time. Only code used by the current
stage belongs in the repository. The final `nanovllm/` package must match upstream
commit `bb823b3e06983d71485a8e1f23715ebd87d98ef8` exactly.

## Commit 0: serial generation without a KV cache

`nanovllm/` contains `LLMEngine`, `ModelRunner`, Qwen3-1.7B, its required layers,
and the weight loader. The class structure, packed projections, residual path,
RoPE, and sampling algorithm derive from nano-vLLM. Single-device linear and
embedding classes contain no distributed branches. Normalization is eager and
uses out-of-place scaling so FP32 diagnostics do not modify residual inputs.

`LLMEngine.generate` yields token IDs. `ModelRunner` recalculates the full history
at every step. Sampling uses temperature 0.6. Commit 1 will add K/V storage and
change the inputs to one prompt pass followed by single-token decode passes.

There are no scheduler, request-record class, cache fields, block manager,
execution context, compilation decorators, graph buffers, or parallel workers.
These enter only when the stage uses them. Public interfaces can grow as required;
the final source comparison is against the upstream package, not this reduced API.

`benchmarks/` contains all HTTP, workload, correctness, load generation, and plot
code. The HTTP server serializes generation with a lock. It makes no FIFO fairness
claim. All clients receive streamed token IDs. Its input is token IDs so that
server tokenization does not change between experiments.

## Environment and commands

Use Python 3.12 and an NVIDIA GPU. Install CUDA-enabled PyTorch first:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Model: `Qwen/Qwen3-1.7B`, revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
Download the snapshot outside the timed experiment. Run commands from this root.

```bash
git clone https://github.com/GeeeekExplorer/nano-vllm.git /tmp/nanovllm-reference
git -C /tmp/nanovllm-reference checkout bb823b3e06983d71485a8e1f23715ebd87d98ef8
python -m benchmarks.check --model-path /path/to/model --upstream /tmp/nanovllm-reference --output benchmarks/results/correctness.json
python -m benchmarks.run prepare --model-path /path/to/model --output benchmarks/workload.json
python -m benchmarks.server --model-path /path/to/model --port 18080
```

In another terminal on the same GPU host:

```bash
python -m benchmarks.run bench --url http://127.0.0.1:18080 --workload benchmarks/workload.json --profile short --output benchmarks/results/short.json
python -m benchmarks.run bench --url http://127.0.0.1:18080 --workload benchmarks/workload.json --profile mixed --output benchmarks/results/mixed.json
python -m benchmarks.run plot benchmarks/results/short.json --output benchmarks/results/short.svg
python -m benchmarks.run plot benchmarks/results/mixed.json --output benchmarks/results/mixed.svg
```

## Measurement contract

Each profile has 32 saved real-text inputs, repeated/trimmed to controlled lengths.
Short uses 64 input and 32 output tokens. Mixed balances all combinations of input
lengths 64/128/512/1024 and output lengths 16/32/64/128. This is a controlled
performance workload, not a quality evaluation or a representative traffic trace.
Retain the same workload JSON across commits.

The closed-loop load generator keeps 1/2/4/8/16 clients in flight. It warms every
request shape and runs three repeats with randomized level order. It does not
claim a fixed external arrival rate. Fixed output counts ignore EOS; correctness
checks test EOS separately. The seed resets to 42 before each measured run.

Reports contain client end-to-end latency, first-token time, inter-token gaps,
server lock wait, service time, failures, aggregate output TPS, request throughput,
and CUDA allocated/reserved peaks. TPS divides successful tokens by the full run
duration, including queueing and final drain. Failed responses invalidate a run.
One-token output has no inter-token gap. Network buffering can affect token gaps.
CUDA statistics exclude driver/context memory and other processes.

Plots show medians across repeats with min/max bars. Latency points are medians
of per-run p95s, not pooled p95s. Raw results retain every response. Server metadata
records source hashes, working-tree state, software, model hashes, and GPU identity.
A changed source file cannot silently masquerade as the measured baseline.

The correctness gate checks full-history generation and EOS handling, FP32 logits
and argmax against Hugging Face, BF16 numerical drift, fixed output counts, and
exclusive model execution under concurrent HTTP requests. BF16 fused residual
operations can round differently from Hugging Face; their errors are recorded
separately from the FP32 check. BF16 must also match the pinned upstream model
operators exactly under the same uncached SDPA attention. The checker loads those
operators eagerly in an isolated namespace, with rank/size fixed to one. This
checks model/loader fidelity, not the deferred FlashAttention backend.

## Commit 0 results

The GPU test used one NVIDIA GeForce RTX 5090, BF16 weights, Python 3.12.15,
PyTorch 2.9.1+cu128, and Transformers 4.57.6. All 960 measured requests completed.
They produced 44,160 output tokens. Warm-up requests are excluded from these counts.

Each table cell shows the median of three runs. Latency columns use each run's p95.

| Clients | Short tokens/s | Short latency (s) | Short first token (s) | Mixed tokens/s | Mixed latency (s) | Mixed first token (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 47.28 | 0.701 | 0.025 | 43.43 | 3.154 | 0.031 |
| 2 | 46.53 | 1.412 | 0.750 | 43.15 | 5.198 | 3.188 |
| 4 | 46.57 | 2.813 | 2.141 | 43.01 | 8.075 | 6.814 |
| 8 | 46.44 | 5.610 | 4.945 | 43.12 | 13.987 | 11.958 |
| 16 | 46.56 | 11.077 | 10.414 | 43.05 | 25.266 | 23.683 |

More clients increase the wait for the model. Throughput stays near the capacity
of one serial generation loop. Each output token repeats the full-history model
pass. The next commit can test how K/V storage changes that repeated work.
These results do not measure the benefit of any later optimization.

Peak PyTorch allocated memory was 3.240 GiB for short and 3.303 GiB for mixed.
Peak reserved memory was 3.867 GiB and 3.871 GiB, respectively.

![Short workload results](benchmarks/results/short.svg)

![Mixed workload results](benchmarks/results/mixed.svg)

The [short report](benchmarks/results/short.json) and
[mixed report](benchmarks/results/mixed.json) retain all request measurements.
The [correctness report](benchmarks/results/correctness.json) records passing
FP32 checks, 24/24 argmax matches against Hugging Face, serial HTTP execution,
and exact BF16 agreement with the pinned upstream model under shared attention.
BF16 differences from Hugging Face remain in the report.

The reports were captured before this implementation commit. Their Git metadata
therefore names the initial README commit and marks the tree as dirty. Every
recorded Python source hash matches the source saved with these results. Both
profiles use the same saved workload hash. Keep this metadata as captured.

## Files and attribution

Engine files follow nano-vLLM's module layout. `benchmarks/server.py` supplies HTTP;
`benchmarks/run.py` prepares/replays workloads and plots results;
`benchmarks/check.py` validates this stage; `benchmarks/prompts.jsonl` supplies text.
The license retains upstream attribution. No earlier prototype code or archive
is copied into this repository.
