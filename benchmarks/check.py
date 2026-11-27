"""Verify Commit 2 FlashAttention prefill/decode logits, SamplingParams, and cache reset in BF16."""
import argparse
from contextlib import closing

import torch
from transformers import AutoModelForCausalLM

from nanovllm.config import Config
from nanovllm.engine.llm_engine import LLMEngine
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams
from nanovllm.utils.context import reset_context


def cached_logits(runner, seq, is_prefill):
    # Run one cached prefill or decode step and return raw next-token logits.
    ids, pos = runner.prepare_prefill([seq]) if is_prefill else runner.prepare_decode([seq])  # [q_len], [q_len]
    try:
        return runner.run_model(ids, pos)  # [1, vocab_size]
    finally:
        reset_context()


def cache_lens(model):
    # Return the cached token count stored on every attention layer.
    return [m.k_cache.shape[0] if m.k_cache.numel() else 0
            for m in model.modules() if hasattr(m, 'k_cache')]


def main():
    # Read the local checkpoint path and load both models in BF16 (FlashAttention requires FP16/BF16).
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    args = parser.parse_args()
    torch.manual_seed(42)

    config = Config(args.model_path, max_model_len=8192)
    runner = ModelRunner(config, dtype=torch.bfloat16)
    reference = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation='sdpa',
        local_files_only=True).cuda().eval()

    # 1. Compare BF16 FlashAttention prefill + decode logits with Hugging Face BF16 SDPA.
    max_abs_diff = 0.0
    for length in [1, 7, 32]:
        runner.reset_kv_cache()
        prompt = torch.randint(config.hf_config.vocab_size, (length,))  # [length]
        seq = Sequence(prompt.tolist())
        for step in range(4):
            actual = cached_logits(runner, seq, is_prefill=(step == 0))  # [1, vocab_size]
            assert all(n == len(seq) for n in cache_lens(runner.model))
            with torch.inference_mode():
                ids = torch.tensor([seq.token_ids], dtype=torch.int64, device='cuda')  # [1, cur_len]
                expected = reference(ids, use_cache=False).logits[:, -1]               # [1, vocab_size]
            step_diff = (actual.float() - expected.float()).abs().max().item()
            max_abs_diff = max(max_abs_diff, step_diff)
            # BF16 accumulation across 28 layers differs slightly between FlashAttention and SDPA.
            torch.testing.assert_close(actual.float(), expected.float(), atol=5e-1, rtol=5e-2)
            assert torch.equal(actual.argmax(-1), expected.argmax(-1))
            seq.num_cached_tokens = len(seq)
            seq.append_token(expected.argmax(-1).item())
    runner.reset_kv_cache()
    assert all(n == 0 for n in cache_lens(runner.model))

    # 2. Confirm decode attends to later cached prompt tokens (not just index 0).
    decode_out = []
    for prompt in ([10, 20, 30, 40, 50], [10, 20, 30, 40, 99]):
        runner.reset_kv_cache()
        seq = Sequence(prompt)
        cached_logits(runner, seq, is_prefill=True)                      # [1, vocab_size]
        seq.num_cached_tokens = len(seq)
        seq.append_token(77)
        decode_out.append(cached_logits(runner, seq, is_prefill=False))  # [1, vocab_size]
    assert not torch.allclose(decode_out[0], decode_out[1], atol=1e-2, rtol=1e-2)
    runner.reset_kv_cache()

    # 3. Check SamplingParams (temperature, max_tokens, ignore_eos) and cache reset on close.
    engine = LLMEngine.__new__(LLMEngine)
    engine.config, engine.model_runner = config, runner
    eos = config.hf_config.eos_token_id
    engine.config.eos = eos[0] if isinstance(eos, list) else eos

    # Reject non-positive temperatures.
    for bad in (0.0, -0.5):
        try:
            SamplingParams(temperature=bad)
        except AssertionError:
            pass
        else:
            raise AssertionError(f'Accepted invalid temperature={bad}')

    # Check max_tokens=1 (prefill only), max_tokens=5, and EOS stopping vs ignore_eos.
    assert len(list(engine.generate([1, 2, 3], SamplingParams(temperature=0.6, max_tokens=1, ignore_eos=True)))) == 1
    assert len(list(engine.generate([1, 2, 3], SamplingParams(temperature=0.6, max_tokens=5, ignore_eos=True)))) == 5
    first = list(engine.generate([1, 2, 3], SamplingParams(temperature=1e-4, max_tokens=1, ignore_eos=True)))[0]
    saved_eos = engine.config.eos
    try:
        engine.config.eos = first
        assert list(engine.generate([1, 2, 3], SamplingParams(temperature=1e-4, max_tokens=4, ignore_eos=False))) == [first]
        assert len(list(engine.generate([1, 2, 3], SamplingParams(temperature=1e-4, max_tokens=4, ignore_eos=True)))) == 4
    finally:
        engine.config.eos = saved_eos

    # Check temperature controls randomness and early generator close resets the KV cache.
    torch.manual_seed(123)
    cold = {list(engine.generate([11, 22, 33], SamplingParams(temperature=1e-4, max_tokens=1, ignore_eos=True)))[0] for _ in range(8)}
    torch.manual_seed(123)
    hot = {list(engine.generate([11, 22, 33], SamplingParams(temperature=5.0, max_tokens=1, ignore_eos=True)))[0] for _ in range(8)}
    assert len(cold) == 1 and len(hot) > 1

    with closing(engine.generate([5, 6, 7, 8], SamplingParams(temperature=0.6, max_tokens=10, ignore_eos=True))) as gen:
        next(gen)
        assert all(n == 4 for n in cache_lens(runner.model))
    assert all(n == 0 for n in cache_lens(runner.model))

    print(f'PASS: BF16 FlashAttention logits (max abs diff {max_abs_diff:.4f}), next-token IDs, visibility, SamplingParams, and cache reset all passed.')


if __name__ == '__main__':
    main()
