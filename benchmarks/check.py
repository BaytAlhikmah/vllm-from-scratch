"""Compare our full-history model logits with Hugging Face in FP32."""
import argparse

import torch
from transformers import AutoModelForCausalLM
from nanovllm.engine.model_runner import ModelRunner


def main():
    # Read the local model path.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    args = parser.parse_args()
    # Use a fixed seed for the test inputs.
    torch.manual_seed(42)
    # Load both models with the same weights in FP32.
    runner = ModelRunner(args.model_path, dtype=torch.float32)
    reference = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.float32, attn_implementation='sdpa',
        local_files_only=True).cuda().eval()

    # Check three prompt lengths and four passes for each prompt.
    for length in [1, 7, 32]:
        ids = torch.randint(runner.config.vocab_size, (length,), device='cuda')  # [cur_len]
        for _ in range(4):
            with torch.inference_mode():
                # Compare vocabulary scores for the complete token history.
                positions = torch.arange(len(ids), device='cuda')                # [cur_len]
                actual = runner.run_model(ids, positions)                        # [1, vocab_size]
                expected = reference(ids.unsqueeze(0), use_cache=False).logits[:, -1]  # [1, vocab_size]
            # Require close scores and the same best token.
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            assert torch.equal(actual.argmax(-1), expected.argmax(-1))
            # Add the reference token to the next input.
            ids = torch.cat((ids, expected.argmax(-1)))                          # [cur_len + 1]

    # Report success after all comparisons pass.
    print('PASS: logits and next-token IDs match Hugging Face for 12 full-history passes.')


if __name__ == '__main__':
    main()
