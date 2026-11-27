"""Profile prefill and decode with PyTorch Profiler (Perfetto) and CUDA memory snapshots."""
import argparse
from contextlib import closing
from pathlib import Path
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from nanovllm.engine.llm_engine import LLMEngine

try:
    from nanovllm.sampling_params import SamplingParams
except ImportError:
    SamplingParams = None


def start_generation(engine, prompt_ids, max_tokens):
    # Support both Commit 0 (direct args) and Commit 1+ (SamplingParams).
    if SamplingParams is None:
        return engine.generate(prompt_ids, max_tokens=max_tokens, ignore_eos=True)
    params = SamplingParams(temperature=0.6, max_tokens=max_tokens, ignore_eos=True)
    return engine.generate(prompt_ids, params)


def run_once(engine, prompt_ids, decode_steps, record_markers=False):
    # Generate 1 first token plus decode_steps tokens and return per-phase times in ms.
    decode_ms = []
    with closing(start_generation(engine, prompt_ids, 1 + decode_steps)) as gen:
        # Time the first token (prefill in Commit 1+, or first full-history pass in Commit 0).
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if record_markers:
            with record_function("prefill"):
                next(gen)
        else:
            next(gen)
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t0) * 1000.0

        # Time each subsequent generated token.
        for _ in range(decode_steps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if record_markers:
                with record_function("decode_step"):
                    next(gen)
            else:
                next(gen)
            torch.cuda.synchronize()
            decode_ms.append((time.perf_counter() - t0) * 1000.0)
    return prefill_ms, decode_ms


def main():
    # Parse checkpoint path, workload shape, and output trace prefix.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--prompt-tokens", type=int, default=4096)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--name", default="nanovllm")
    parser.add_argument("--out-dir", default="benchmarks/results/profiles")
    args = parser.parse_args()

    # Load the engine (Commit 0 takes model_path only; Commit 1+ takes max_model_len).
    torch.manual_seed(42)
    engine = LLMEngine(args.model_path) if SamplingParams is None else LLMEngine(args.model_path, max_model_len=8192)
    prompt_tensor = torch.randint(100, 10000, (args.prompt_tokens,))  # [prompt_tokens]
    prompt_ids = prompt_tensor.tolist()

    # Warm up CUDA allocators and kernels before recording traces.
    for _ in range(args.warmup):
        run_once(engine, prompt_ids, decode_steps=4, record_markers=False)

    # Measure clean unprofiled wall-clock timing first (profiler hooks add CPU overhead).
    prefill_ms, decode_ms = run_once(engine, prompt_ids, args.decode_steps, record_markers=False)
    mean_decode_ms = sum(decode_ms) / len(decode_ms) if decode_ms else 0.0
    print(f"Unprofiled wall-clock ({args.prompt_tokens} prompt, {args.decode_steps} decode steps):")
    print(f"  Prefill:     {prefill_ms:.2f} ms")
    print(f"  Decode mean: {mean_decode_ms:.2f} ms/token ({1000.0 / mean_decode_ms:.1f} tok/s)")

    # Capture CPU+CUDA timeline (Perfetto) and CUDA allocation history (memory_viz).
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{args.name}_trace.json.gz"
    memory_path = out_dir / f"{args.name}_memory.pickle"

    torch.cuda.memory._record_memory_history(max_entries=100_000)
    try:
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
        ) as prof:
            run_once(engine, prompt_ids, args.decode_steps, record_markers=True)
        torch.cuda.memory._dump_snapshot(str(memory_path))
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)

    # Export compressed Chrome/Perfetto trace and print top GPU operators.
    prof.export_chrome_trace(str(trace_path))
    print("\nTop CUDA operators (self device time):")
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
    print(f"\nSaved Perfetto trace:  {trace_path}  (open at https://ui.perfetto.dev)")
    print(f"Saved memory snapshot: {memory_path}  (open at https://pytorch.org/memory_viz)")


if __name__ == "__main__":
    main()
