"""Compare the plain PyTorch Qwen3 with Hugging Face in FP32."""
import argparse

import torch
from transformers import AutoModelForCausalLM

from benchmarks.models.qwen3 import Qwen3ForCausalLM


def main():
    # Read the checkpoint path and compute device.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    args = parser.parse_args()

    # Use repeatable inputs and full FP32 matrix multiplication.
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('highest')

    # Load the same checkpoint into both models. Disable training behavior.
    model = Qwen3ForCausalLM.from_pretrained(args.model_path, device=args.device)
    reference = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.float32, attn_implementation='sdpa',
        local_files_only=True).to(args.device).eval()

    # Test two sequences at three lengths. Add four tokens to each sequence.
    with torch.inference_mode():
        for length in [1, 7, 32]:
            ids = torch.randint(model.config.vocab_size, (2, length), device=args.device)  # [2, cur_len]
            for _ in range(4):
                # Compare vocabulary scores at every input position.
                actual = model(ids)                                       # [2, cur_len, vocab_size]
                expected = reference(ids, use_cache=False).logits         # [2, cur_len, vocab_size]
                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

                # Require the same next token. Add it to both input histories.
                actual_token = actual[:, -1].argmax(dim=-1, keepdim=True)      # [2, 1]
                expected_token = expected[:, -1].argmax(dim=-1, keepdim=True)  # [2, 1]
                torch.testing.assert_close(actual_token, expected_token, atol=0, rtol=0)
                ids = torch.cat((ids, expected_token), dim=1)                  # [2, cur_len + 1]

    # Report success only after all comparisons pass.
    print('PASS: FP32 logits and next-token IDs match Hugging Face for 12 full-history passes.')


if __name__ == '__main__':
    main()
