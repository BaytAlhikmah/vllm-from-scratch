"""Sampling settings for one generation request."""
from dataclasses import dataclass


@dataclass(slots=True)
class SamplingParams:
    # Set the sampling temperature, token limit, and EOS behavior.
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False

    def __post_init__(self):
        # Reject zero or negative temperatures to prevent division by zero.
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
