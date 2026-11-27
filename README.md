# nano-vLLM from scratch

Build nano-vLLM one measured commit at a time. Engine code belongs in `nanovllm/`.
The final engine must match upstream commit
[`bb823b3e06983d71485a8e1f23715ebd87d98ef8`](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8).

See [PLAN.md](PLAN.md) for the implementation order and the scope of each commit.

## Commit 2

`Attention` uses upstream FlashAttention kernels: `flash_attn_varlen_func` for
prefill over packed tokens and `flash_attn_with_kvcache` for one-token decode.
`Context` and `ModelRunner` supply cumulative sequence lengths (`cu_seqlens_q`,
`cu_seqlens_k`, `max_seqlen_q`, `max_seqlen_k`) and decode `context_lens`.
Storage remains contiguous for one active request, and the server still holds
one lock per request.

`benchmarks/server.py` supplies the FastAPI completions endpoint.
`benchmarks/check.py` verifies BF16 FlashAttention logits, decode attention
visibility, `SamplingParams`, and cache reset against Hugging Face BF16 SDPA.
GuideLLM supplies all benchmark logic.

## Plain PyTorch Qwen3

[`benchmarks/models/qwen3.py`](benchmarks/models/qwen3.py) contains a separate,
readable Qwen3 implementation. It uses `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`,
`nn.SiLU`, and PyTorch's `scaled_dot_product_attention` with causal masking.
Q/K/V projections stay separate, and residual additions are explicit.
Checkpoint parameter names match the model, so loading needs no name mapping.

The model accepts token IDs with shape `[batch, tokens]` and returns logits with
shape `[batch, tokens, vocabulary]`. Supply complete token sequences without
padding. Each call calculates the full history. It supports dense Qwen3 with
full attention, SiLU, and unscaled RoPE, including the Qwen3-1.7B snapshot below.
The benchmark server continues to use the nano-vLLM engine.

To run a forward pass with a local checkpoint:

```python
import os
import torch
from transformers import AutoTokenizer
from benchmarks.models.qwen3 import Qwen3ForCausalLM

model_path = os.environ["MODEL_PATH"]
model = Qwen3ForCausalLM.from_pretrained(model_path)  # CPU, FP32.
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
input_ids = tokenizer("Hello", return_tensors="pt").input_ids
with torch.inference_mode():
    logits = model(input_ids)
    next_token = logits[:, -1].argmax(dim=-1)
print(tokenizer.decode(next_token.tolist()))
```

For a GPU, pass `device="cuda", dtype=torch.bfloat16` to `from_pretrained`
and move `input_ids` to `"cuda"`.

To check this implementation against Hugging Face, run from the repository root:

```bash
python -m benchmarks.check_qwen3 --model-path "$MODEL_PATH"
```

Both models load the same local checkpoint in FP32. The check compares all
logits with `atol=1e-4, rtol=1e-4` and requires the same next-token IDs. It tests
two sequences at input lengths 1, 7, and 32, with four generation steps per length.
It prints `PASS` after all comparisons pass. Add `--device cuda` to use a GPU;
the default is CPU. The existing `benchmarks.check` checks the nano-vLLM engine.

## Start nano-vLLM

Create a separate virtual environment once (do not overwrite the host's `/venv/main`
if it contains another vLLM/PyTorch stack):

```bash
cd /workspace/nanovllm_from_scratch
uv venv --python 3.12 /workspace/.venv-nanovllm
uv pip install --no-cache --python /workspace/.venv-nanovllm/bin/python --torch-backend=cu128 -r requirements.txt
```

Then start the server on the GPU:

```bash
cd /workspace/nanovllm_from_scratch
source /workspace/.venv-nanovllm/bin/activate
export MODEL_PATH=/workspace/.hf_home/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
python -m benchmarks.server --model-path "$MODEL_PATH" --port 18080
```

For another GPU host, use Python 3.12 and CUDA-enabled PyTorch 2.9.1. Set
`MODEL_PATH` to the same Qwen3-1.7B snapshot. The model revision is
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.

## Start vLLM

Run the servers one at a time on the same GPU. Stop nano-vLLM with Ctrl-C first.
The tested reference is vLLM 0.11.2 with PyTorch 2.9.0/CUDA 12.8. Create its
separate environment once:

```bash
uv venv --python 3.12 /workspace/.venv-vllm
uv pip install --python /workspace/.venv-vllm/bin/python --torch-backend=cu128 vllm==0.11.2
```

Then start it with the same model snapshot:

```bash
source /workspace/.venv-vllm/bin/activate
export MODEL_PATH=/workspace/.hf_home/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
vllm serve "$MODEL_PATH" --dtype bfloat16 --generation-config vllm --seed 42 --host 127.0.0.1 --port 8000
```

`--generation-config vllm` uses vLLM defaults instead of the model's generation
configuration. The benchmark sets temperature to 0.6 for both servers. See the
[vLLM server documentation](https://docs.vllm.ai/en/stable/cli/serve/).

## One benchmark for both servers

Use this same workload for every engine and commit:

| Setting | Value |
| --- | --- |
| Model | Qwen3-1.7B, the snapshot above, BF16 |
| Input / output tokens | 4,096 / 64 |
| Prompt pool | 32 synthetic prompts |
| Concurrent clients | 1, 2, 4 |
| Warmup / measured requests per client count | 4 / 32 |
| Temperature | 0.6 |
| GuideLLM version / seed | 0.8.1 / 42 |

Open a second terminal on the GPU host. The commands below target nano-vLLM:

```bash
cd /workspace/nanovllm_from_scratch
source /workspace/.venv-nanovllm/bin/activate
export MODEL_PATH=/workspace/.hf_home/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
mkdir -p benchmarks/results

python -m guidellm run \
  --backend '{
    "kind":"openai_http",
    "target":"http://127.0.0.1:18080",
    "request_format":"/v1/completions",
    "extras":{"body":{"temperature":0.6}}
  }' \
  --tokenizer "kind=huggingface_auto,model=$MODEL_PATH" \
  --data kind=synthetic_text,prompt_tokens=4096,output_tokens=64 \
  --data-loader kind=pytorch,samples=32 \
  --profile '{"kind":"concurrent","warmup":{"value":4,"mode":"requests"}}' \
  --override profile.streams 1,2,4 \
  --constraint kind=max_requests,count=32 \
  --seed kind=static,value=42 \
  --output kind=json,path=benchmarks/results/nanovllm.json \
  --output kind=html,path=benchmarks/results/nanovllm.html
```

For vLLM, change only the target URL and output filenames:

| Engine | Target URL | JSON / HTML filenames |
| --- | --- | --- |
| nano-vLLM | `http://127.0.0.1:18080` | `nanovllm.json` / `nanovllm.html` |
| vLLM | `http://127.0.0.1:8000` | `vllm.json` / `vllm.html` |

GuideLLM generates the prompts and reuses the 32-prompt pool. It sends
`ignore_eos=True` for fixed output counts. Both servers report actual token usage.
The context limit must allow the prompt and output together: at least 4,160 tokens.
The generation loop stops after at most `max_tokens` output tokens or on EOS
unless `ignore_eos=True`. Requests pass `temperature`, `max_tokens`, and
`ignore_eos` through `SamplingParams`.

Restart the selected server before a comparison run. Keep the workload, model,
GPU, and GuideLLM version fixed. Record the vLLM version with its results.
The commands follow the [GuideLLM benchmark guide](https://vllm-project.github.io/guidellm/0.8.1/getting-started/benchmark/)
and [backend guide](https://vllm-project.github.io/guidellm/0.8.1/guides/backends/).

## Read the results

Open the HTML reports. Compare output tokens/s, request latency, time to first
token (TTFT), and inter-token latency (ITL) at the same client count. TTFT includes
waiting for the server. These small runs demonstrate behavior; they do not
establish production capacity. GuideLLM defines the measurement window and metrics.

## Commit 2 results

Measured sequentially on one RTX 5090 with BF16 Qwen3-1.7B, PyTorch 2.9.1/CUDA
12.8, `flash-attn 2.8.3+cu128torch2.9`, vLLM 0.11.2 (PyTorch 2.9.0/CUDA 12.8),
and GuideLLM 0.8.1 with **4 warmup requests** + 32 measured requests per
concurrency level (zero errors, all prompts 4,096 input and 64 output tokens).

| Clients | Commit 0 tok/s | Commit 1 tok/s | Commit 2 tok/s | vLLM tok/s | Commit 1 p95 (s) | Commit 2 p95 (s) | vLLM p95 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.16 | 89.05 | 74.33 | 199.28 | 0.722 | 0.921 | 0.321 |
| 2 | 10.17 | 90.51 | 72.88 | 415.61 | 1.425 | 1.834 | 0.308 |
| 4 | 10.16 | 90.22 | 71.43 | 737.03 | 2.854 | 3.648 | 0.349 |

Adding 4 warmup requests removes vLLM's cold first-request spike (`50.10` →
`199.28` tok/s at 1 client; `3.73 ms` p95 ITL, `86.8 ms` p95 TTFT), giving a
clean steady-state reference going forward. On Commit 2, prefill latency
improved slightly (`104.4 ms` → `98.2 ms` p95 TTFT at 1 client, close to vLLM's
`86.8 ms`), while single-request eager decode regressed (`9.79 ms` → `13.05 ms`
p95 ITL, lowering throughput from `~90` to `~71–74` tok/s). At batch size 1
without CUDA graphs, `flash_attn_with_kvcache` incurs more per-layer dispatch
overhead across 28 eager layers than PyTorch's fused SDPA fast path (and Commit
2 ran on a fresh RTX 5090 host). This commit establishes the upstream
varlen/kvcache interface required for paged KV blocks (Commit 3) and packed
continuous batching (Commit 4).

Saved reports (warmed-up Commit 2 nano-vLLM and vLLM 0.11.2):
[nano-vLLM JSON](benchmarks/results/nanovllm.json),
[nano-vLLM HTML](benchmarks/results/nanovllm.html),
[vLLM JSON](benchmarks/results/vllm.json), and
[vLLM HTML](benchmarks/results/vllm.html).

## Commit 1 results

Measured on one RTX 5090 with BF16 Qwen3-1.7B, PyTorch 2.9.1/CUDA 12.8, and
GuideLLM 0.8.1 (96 requests completed, zero errors, all prompts 4,096 input and
64 output tokens).

| Clients | Commit 0 tok/s | Commit 1 tok/s | vLLM tok/s | Commit 0 p95 (s) | Commit 1 p95 (s) | vLLM p95 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10.16 | 89.05 | 50.10 | 6.305 | 0.722 | 0.367 |
| 2 | 10.17 | 90.51 | 362.80 | 12.595 | 1.425 | 0.357 |
| 4 | 10.16 | 90.22 | 643.17 | 25.222 | 2.854 | 0.403 |

Caching prompt K/V removes 63 redundant 4K full-history passes per request,
cutting single-client p95 latency by **8.7×** (`6.305 s` → `0.722 s`, with
104.4 ms p95 TTFT and 9.79 ms p95 ITL) and raising throughput by **~8.8×**
(`10.16` → `89.05–90.51` tok/s). Throughput stays flat across 1, 2, and 4
clients (and p95 TTFT grows `104 ms` → `813 ms` → `2,240 ms`) because the
engine still serves one request at a time under a single lock. (vLLM's
`50.10` tok/s at concurrency 1 includes its 29.81 s cold first request; its
steady-state 1-client latency of `0.367 s` is roughly 2× faster than Commit 1.)

Commit 1 reports are preserved at tag `01-kv-cache`.

## Commit 0 results

Measured on one RTX 5090 with BF16 Qwen3-1.7B and GuideLLM 0.8.1.
The nano-vLLM baseline used PyTorch 2.9.1/CUDA 12.8. vLLM 0.11.2 used
PyTorch 2.9.0/CUDA 12.8. The servers ran sequentially. vLLM installation
and downloads overlapped the nano-vLLM run.

Both engines completed 96 requests with zero errors. All six points used the
same 32 prompts, each with exactly 4,096 input and 64 output tokens. Each row
below is one run; throughput is GuideLLM's aggregate output tokens/s and latency
is its request p95.

| Clients | Commit 0 tokens/s | vLLM tokens/s | Commit 0 p95 (s) | vLLM p95 (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10.16 | 50.10 | 6.305 | 0.367 |
| 2 | 10.17 | 362.80 | 12.595 | 0.357 |
| 4 | 10.16 | 643.17 | 25.222 | 0.403 |

vLLM's first request took 29.81 seconds, including 29.55 seconds to first token.
That cold-request cost is included in its concurrency-1 throughput. Later points
reuse the prompt pool and can benefit from vLLM's enabled prefix cache. These
are the unmodified GuideLLM results, not a comparison with uniform warm-up.

Commit 0 reports are preserved at tag `00-baseline`.

## Profiling

Capture a standard PyTorch Profiler trace (CPU + CUDA kernels + H2D/D2H/D2D
memory copies) and a CUDA memory allocation snapshot on the GPU host:

```bash
cd /workspace/nanovllm_from_scratch
source .node_env
python -m benchmarks.profile --model-path "$MODEL_PATH" --name commit02
```

Pull the trace files back to your Mac with `./scripts/bootstrap.sh <user@host> <port> --pull-results`, then open them in your browser:
- `benchmarks/results/profiles/commit02_trace.json.gz` → [ui.perfetto.dev](https://ui.perfetto.dev)
- `benchmarks/results/profiles/commit02_memory.pickle` → [pytorch.org/memory_viz](https://pytorch.org/memory_viz)

## Optional validation

The checker compares BF16 FlashAttention prefill/decode logits (`atol=0.5, rtol=0.05`;
observed max abs diff `0.3125`) and exact argmax next-token IDs with Hugging Face
BF16 SDPA across 12 passes, and verifies decode attention visibility,
`SamplingParams` (`temperature`, `max_tokens`, `ignore_eos`), and KV cache reset
between requests:

```bash
python -m benchmarks.check --model-path "$MODEL_PATH"
```

The license retains upstream attribution. Tag `00-baseline` identifies commit 0;
tag `01-kv-cache` identifies commit 1; tag `02-flash-attn` identifies commit 2.
