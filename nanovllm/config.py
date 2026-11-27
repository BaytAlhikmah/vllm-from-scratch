"""Engine configuration for single-request cached inference."""
import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    # Store the checkpoint path, context limit, model config, and EOS token ID.
    model: str
    max_model_len: int = 4096
    hf_config: AutoConfig | None = None
    eos: int = -1

    def __post_init__(self):
        # Require a local model directory before loading configuration.
        assert os.path.isdir(self.model)
        # Load the model configuration and clamp the context limit to the model maximum.
        self.hf_config = AutoConfig.from_pretrained(self.model, local_files_only=True)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
