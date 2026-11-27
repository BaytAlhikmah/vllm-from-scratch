"""Commit 0: one GPU, full-history execution, and upstream token sampling."""
import torch
from transformers import Qwen3Config
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.loader import load_model


class ModelRunner:
    def __init__(self, model_path, dtype=torch.bfloat16):
        # Read the model configuration. Select the GPU.
        self.config = Qwen3Config.from_pretrained(model_path, local_files_only=True)
        self.device = torch.device('cuda')
        # Create the model with the specified data type.
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            with torch.device(self.device):
                self.model = Qwen3ForCausalLM(self.config)
            # Load the weights. Set the model to evaluation mode.
            load_model(self.model, model_path)
            self.model.eval()
        finally:
            # Restore the default data type for other code.
            torch.set_default_dtype(previous)
        # Create the token sampler.
        self.sampler = Sampler()

    @torch.inference_mode()
    def run_model(self, input_ids, positions):
        # Calculate vocabulary scores for the next token.
        # input_ids: [num_tokens], positions: [num_tokens]
        hidden = self.model(input_ids, positions)  # [num_tokens, hidden_size]
        return self.model.compute_logits(hidden)   # [1, vocab_size]

    @torch.inference_mode()
    def run(self, token_ids):
        # Send the complete token history and positions to the GPU.
        ids = torch.tensor(token_ids, device=self.device, dtype=torch.long)  # [num_tokens]
        positions = torch.arange(len(token_ids), device=self.device)         # [num_tokens]
        # Calculate scores for the next token.
        logits = self.run_model(ids, positions)                              # [1, vocab_size]
        # Sample one token at temperature 0.6.
        temperatures = torch.tensor([0.6], device=self.device)               # [1]
        return self.sampler(logits, temperatures).item()
