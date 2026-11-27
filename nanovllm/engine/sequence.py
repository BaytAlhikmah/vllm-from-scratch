"""Per-request token history, cache progress, and sampling settings."""
from copy import copy

from nanovllm.sampling_params import SamplingParams


class Sequence:
    def __init__(self, token_ids: list[int], sampling_params: SamplingParams = SamplingParams()):
        # Require at least one prompt token.
        assert len(token_ids) > 0, "prompt must contain at least one token"
        # Keep a private copy of the token history and track its latest token.
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(token_ids)
        # Count how many tokens already have K/V tensors stored in the cache.
        self.num_cached_tokens = 0
        # Copy the per-request generation limits and sampling controls.
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        # Return the total count of prompt and generated tokens.
        return self.num_tokens

    def __getitem__(self, key):
        # Index or slice the sequence token history directly.
        return self.token_ids[key]

    @property
    def num_completion_tokens(self):
        # Return how many output tokens this request has generated so far.
        return self.num_tokens - self.num_prompt_tokens

    def append_token(self, token_id: int):
        # Add one sampled token to the history and update the sequence length.
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
