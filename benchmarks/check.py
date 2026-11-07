"""Compare our full-history model logits with Hugging Face in FP32."""
import argparse

import torch
from transformers import AutoModelForCausalLM
from nanovllm.engine.model_runner import ModelRunner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    runner = ModelRunner(args.model_path, dtype=torch.float32)
    reference = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.float32, attn_implementation='sdpa',
        local_files_only=True).cuda().eval()

    for length in [1, 7, 32]:
        ids = torch.randint(runner.config.vocab_size, (length,), device='cuda')
        for _ in range(4):
            with torch.inference_mode():
                actual = runner.run_model(ids, torch.arange(len(ids), device='cuda'))
                expected = reference(ids.unsqueeze(0), use_cache=False).logits[:, -1]
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            assert torch.equal(actual.argmax(-1), expected.argmax(-1))
            ids = torch.cat((ids, expected.argmax(-1)))

    print('PASS: logits and next-token IDs match Hugging Face for 12 full-history passes.')


if __name__ == '__main__':
    main()
