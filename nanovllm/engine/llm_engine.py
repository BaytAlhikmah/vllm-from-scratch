"""Commit 0 generation loop. Request scheduling enters in later commits."""
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:
    def __init__(self, model_path):
        self.model_runner = ModelRunner(model_path)

    def generate(self, token_ids, max_tokens, ignore_eos=False):
        tokens = list(token_ids)
        eos = self.model_runner.config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        for _ in range(max_tokens):
            next_id = self.model_runner.run(tokens)
            tokens.append(next_id)
            yield next_id
            if not ignore_eos and next_id in eos:
                break
