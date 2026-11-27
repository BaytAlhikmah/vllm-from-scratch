"""Commit 0 generation loop. Request scheduling enters in later commits."""
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:
    def __init__(self, model_path):
        # Load the model on one GPU.
        self.model_runner = ModelRunner(model_path)

    def generate(self, token_ids, max_tokens, ignore_eos=False):
        # Keep a private copy of the token history.
        tokens = list(token_ids)
        # Read the end-of-sequence (EOS) token IDs.
        eos = self.model_runner.config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        # Generate at most max_tokens output tokens.
        for _ in range(max_tokens):
            # Run the model on the complete token history.
            next_id = self.model_runner.run(tokens)
            # Add the sampled token. Return it to the caller.
            tokens.append(next_id)
            yield next_id
            # Stop at EOS unless ignore_eos is true.
            if not ignore_eos and next_id in eos:
                break
