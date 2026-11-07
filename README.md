# nano-vLLM from scratch

Build nano-vLLM one measured commit at a time. Keep engine code in `nanovllm/`.
Keep the server adapter and validation code in `benchmarks/`. The final engine
must match upstream commit
[`bb823b3e06983d71485a8e1f23715ebd87d98ef8`](https://github.com/GeeeekExplorer/nano-vllm/tree/bb823b3e06983d71485a8e1f23715ebd87d98ef8).

## Commit 0

`LLMEngine` and `ModelRunner` use nano-vLLM's Qwen3 classes, layers, and weight
loader. The model runs on one GPU. Each output token requires a new forward pass
through the full token history. There is no KV cache yet.

The HTTP server holds one lock for a complete request. Other requests wait.
The first experiment shows what happens to throughput and latency when more
clients use this serial server.

## Terminal 1: Start the server

Use Python 3.12 and an NVIDIA GPU. Install the dependencies once:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

On the current GPU, the dependencies and model are already installed. Run:

```bash
cd /workspace/nanovllm_from_scratch
source /venv/main/bin/activate
export MODEL_PATH=/workspace/.hf_home/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
python -m benchmarks.server --model-path "$MODEL_PATH" --port 18080
```

On another GPU host, set `MODEL_PATH` to the local Qwen3-1.7B snapshot. Use model
revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` for comparisons.

## Terminal 2: Run the short benchmark

These commands use the options in the
[GuideLLM benchmark guide](https://vllm-project.github.io/guidellm/0.8.1/getting-started/benchmark/).
GuideLLM creates synthetic prompts, sends requests, measures performance, and
writes the reports. There is no custom benchmark runner or dataset preparation.

Open a second terminal on the same GPU host. Copy this complete block:

```bash
cd /workspace/nanovllm_from_scratch
source /venv/main/bin/activate
export MODEL_PATH=/workspace/.hf_home/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e

python -m guidellm run \
  --backend kind=openai_http,target=http://127.0.0.1:18080,request_format=/v1/completions \
  --tokenizer "kind=huggingface_auto,model=$MODEL_PATH" \
  --data kind=synthetic_text,prompt_tokens=32,output_tokens=64 \
  --profile '{"kind":"concurrent","streams":[1,2,4,8,16]}' \
  --constraint kind=max_requests,count=32 \
  --seed kind=static,value=42 \
  --output kind=json,path=benchmarks/results/short.json \
  --output kind=html,path=benchmarks/results/short.html
```

| Option | Effect |
| --- | --- |
| `backend` | Send streaming text requests to our completions endpoint |
| `tokenizer` | Use the model's local tokenizer |
| `data` | Generate prompts near 32 input tokens and request 64 output tokens |
| `profile` | Test 1, 2, 4, 8, then 16 concurrent clients |
| `constraint` | Send up to 32 requests at each client count |
| `seed` | Fix GuideLLM's random seed |
| `output` | Save GuideLLM's JSON and HTML reports |

The adapter supports streaming text completions at temperature 0.6. GuideLLM
requests fixed output lengths with `ignore_eos`. The adapter reports actual input
and output token counts in the response usage field. Tokenization and text
streaming are included in the measured service.

## Run the long-prompt benchmark

Use terminal 2 after the short benchmark finishes:

```bash
python -m guidellm run \
  --backend kind=openai_http,target=http://127.0.0.1:18080,request_format=/v1/completions \
  --tokenizer "kind=huggingface_auto,model=$MODEL_PATH" \
  --data kind=synthetic_text,prompt_tokens=2048,output_tokens=16 \
  --profile '{"kind":"concurrent","streams":[1,2,4,8,16]}' \
  --constraint kind=max_requests,count=32 \
  --seed kind=static,value=42 \
  --output kind=json,path=benchmarks/results/long.json \
  --output kind=html,path=benchmarks/results/long.html
```

## Run the variable-length benchmark

Use terminal 2 after the previous benchmark finishes:

```bash
python -m guidellm run \
  --backend kind=openai_http,target=http://127.0.0.1:18080,request_format=/v1/completions \
  --tokenizer "kind=huggingface_auto,model=$MODEL_PATH" \
  --data kind=synthetic_text,prompt_tokens=1024,prompt_tokens_stdev=768,prompt_tokens_min=32,prompt_tokens_max=2048,output_tokens=32 \
  --profile '{"kind":"concurrent","streams":[1,2,4,8,16]}' \
  --constraint kind=max_requests,count=32 \
  --seed kind=static,value=42 \
  --output kind=json,path=benchmarks/results/mixed.json \
  --output kind=html,path=benchmarks/results/mixed.html
```

GuideLLM varies the prompt lengths with its built-in distribution. Each request
uses 32 output tokens.

Run one benchmark at a time. For each engine commit, keep the same GuideLLM
version, command, model snapshot, and GPU. Restart the server before each run to
reset the model's random seed. Repeat a command to check variation between runs.
GuideLLM 0.8.1 is pinned in `requirements.txt`.

## Read the results

Open the HTML report in a browser. Read these metrics from GuideLLM:

- Output tokens/s: total output throughput.
- Request latency: time from sending a request to receiving its complete output.
- Time to first token (TTFT): time until output starts, including the server wait.
- Inter-token latency (ITL): delay between streamed output updates.

Compare throughput and latency as the client count increases. This baseline
processes one request at a time. More clients should mainly increase the wait.
Use GuideLLM's reported measurement window, request counts, and errors when
reading a result. These small runs demonstrate behavior; they do not establish
production capacity. See the
[GuideLLM analysis guide](https://vllm-project.github.io/guidellm/0.8.1/getting-started/analyze/)
for metric definitions and report details.

## Optional validation

`benchmarks/check.py` checks model logits, full-history generation, EOS handling,
and the streaming HTTP adapter. Its upstream comparison uses the pinned nano-vLLM
model operators under the same uncached SDPA attention.

```bash
git clone https://github.com/GeeeekExplorer/nano-vllm.git /tmp/nanovllm-reference
git -C /tmp/nanovllm-reference checkout bb823b3e06983d71485a8e1f23715ebd87d98ef8
python -m benchmarks.check --model-path "$MODEL_PATH" --upstream /tmp/nanovllm-reference --output benchmarks/results/correctness.json
```

The license retains upstream attribution. Earlier custom benchmark results are
available in Git at tag `00-baseline`.
