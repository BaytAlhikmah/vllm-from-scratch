"""Commit 1: one GPU, single-request prefill/decode KV caching, and temperature sampling."""
import torch

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence
from nanovllm.layers.sampler import Sampler
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.utils.context import reset_context, set_context
from nanovllm.utils.loader import load_model


class ModelRunner:
    def __init__(self, config: Config, dtype: torch.dtype | None = None):
        # Keep the engine configuration and select the GPU device.
        self.config = config
        hf_config = config.hf_config
        self.device = torch.device("cuda")
        # Create the model using the checkpoint dtype unless overridden.
        model_dtype = hf_config.dtype if dtype is None else dtype
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(model_dtype)
            with torch.device(self.device):
                self.model = Qwen3ForCausalLM(hf_config)
            # Load weights and switch to inference mode.
            load_model(self.model, config.model)
            self.model.eval()
        finally:
            # Restore the global default dtype for other code.
            torch.set_default_dtype(previous)
        # Create the token sampler.
        self.sampler = Sampler()

    def reset_kv_cache(self):
        # Release cached K/V tensors on every attention layer between requests.
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = module.v_cache = torch.tensor([])  # [0]

    def prepare_prefill(self, seqs: list[Sequence]):
        # Send uncached prompt tokens and their positions to the GPU.
        seq, = seqs
        input_ids = torch.tensor(seq[seq.num_cached_tokens:], dtype=torch.int64, device=self.device)  # [prompt_len]
        positions = torch.arange(seq.num_cached_tokens, len(seq), dtype=torch.int64, device=self.device)  # [prompt_len]
        set_context(is_prefill=True)
        return input_ids, positions

    def prepare_decode(self, seqs: list[Sequence]):
        # Send only the newest token and its exact sequence position to the GPU.
        seq, = seqs
        input_ids = torch.tensor([seq.last_token], dtype=torch.int64, device=self.device)  # [1]
        positions = torch.tensor([len(seq) - 1], dtype=torch.int64, device=self.device)    # [1]
        set_context(is_prefill=False)
        return input_ids, positions

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor):
        # Calculate next-token vocabulary logits for the active step.
        hidden = self.model(input_ids, positions)  # [q_len, hidden_size]
        return self.model.compute_logits(hidden)   # [1, vocab_size]

    @torch.inference_mode()
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # Prepare step inputs, context, and per-sequence temperatures.
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        temperatures = torch.tensor([seq.temperature for seq in seqs], dtype=torch.float32, device=self.device)  # [1]
        try:
            # Run the model and sample one next token.
            logits = self.run_model(input_ids, positions)        # [1, vocab_size]
            return self.sampler(logits, temperatures).tolist()   # [1]
        finally:
            # Always clear per-step context even if an exception occurs.
            reset_context()
