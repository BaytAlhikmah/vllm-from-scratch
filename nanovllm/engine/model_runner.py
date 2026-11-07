"""Commit 0: one GPU, full-history execution, and upstream token sampling."""
import hashlib
from pathlib import Path
import torch
from transformers import Qwen3Config
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.sampler import Sampler
from nanovllm.utils.loader import load_model


class ModelRunner:
    def __init__(self, model_path, dtype=torch.bfloat16):
        self.config = Qwen3Config.from_pretrained(model_path, local_files_only=True)
        self.device = torch.device('cuda')
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            with torch.device(self.device):
                self.model = Qwen3ForCausalLM(self.config)
            load_model(self.model, model_path)
            self.model.eval()
        finally:
            torch.set_default_dtype(previous)
        self.sampler = Sampler()
        self.metadata = dict(model_path=str(model_path), config=self.config.to_dict(),
                             torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(), dtype=str(dtype),
                             sampling='nano-vLLM Sampler, temperature 0.6, seed 42', files={})
        for file in [Path(model_path)/'config.json', *sorted(Path(model_path).glob('*.safetensors'))]:
            with file.open('rb') as stream:
                self.metadata['files'][file.name] = hashlib.file_digest(stream, 'sha256').hexdigest()

    @torch.inference_mode()
    def run_model(self, input_ids, positions):
        return self.model.compute_logits(self.model(input_ids, positions))

    @torch.inference_mode()
    def run(self, token_ids):
        ids = torch.tensor(token_ids, device=self.device, dtype=torch.long)
        positions = torch.arange(len(token_ids), device=self.device)
        logits = self.run_model(ids, positions)
        return self.sampler(logits, torch.tensor([0.6], device=self.device)).item()
