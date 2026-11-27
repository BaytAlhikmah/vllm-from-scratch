"""Commit 1 generation loop with single-request prefill and decode KV caching."""
from nanovllm.config import Config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.sequence import Sequence
from nanovllm.sampling_params import SamplingParams


class LLMEngine:
    def __init__(self, model: str, **kwargs):
        # Build the engine configuration and read the default EOS token ID.
        self.config = Config(model, **kwargs)
        if self.config.eos == -1:
            eos = self.config.hf_config.eos_token_id
            self.config.eos = eos[0] if isinstance(eos, list) else eos
        # Load the model on one GPU.
        self.model_runner = ModelRunner(self.config)

    def generate(self, token_ids: list[int], sampling_params: SamplingParams):
        # Reject requests that would exceed the configured context limit.
        if len(token_ids) + sampling_params.max_tokens > self.config.max_model_len:
            raise ValueError("Prompt and output exceed max_model_len")
        # Track this request's token history, cached positions, and limits.
        seq = Sequence(token_ids, sampling_params)
        try:
            # Prefill the prompt once and emit the first output token.
            next_id = self.model_runner.run([seq], is_prefill=True)[0]
            seq.num_cached_tokens = len(seq)
            seq.append_token(next_id)
            yield next_id
            # Decode one token at a time until EOS or the output token limit.
            while seq.num_completion_tokens < seq.max_tokens and (seq.ignore_eos or next_id != self.config.eos):
                next_id = self.model_runner.run([seq], is_prefill=False)[0]
                seq.num_cached_tokens = len(seq)
                seq.append_token(next_id)
                yield next_id
        finally:
            # Release this request's KV cache on normal exit, error, or client disconnect.
            self.model_runner.reset_kv_cache()
