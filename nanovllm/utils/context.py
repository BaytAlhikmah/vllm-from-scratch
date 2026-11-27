"""Per-step execution metadata shared with FlashAttention layers."""
from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    # Tell attention whether this pass is prefill or decode, plus kernel sequence boundaries.
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None   # [num_seqs + 1], int32
    cu_seqlens_k: torch.Tensor | None = None   # [num_seqs + 1], int32
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    context_lens: torch.Tensor | None = None   # [num_seqs], int32


# Keep the active step's metadata in a module-level slot.
_CONTEXT = Context()


def get_context() -> Context:
    # Return the active forward-pass metadata.
    return _CONTEXT


def set_context(
    is_prefill: bool,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int = 0,
    max_seqlen_k: int = 0,
    context_lens: torch.Tensor | None = None,
):
    # Set metadata before a model forward pass starts.
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, context_lens)


def reset_context():
    # Clear step metadata after a forward pass ends.
    global _CONTEXT
    _CONTEXT = Context()
