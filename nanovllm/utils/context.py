"""Per-step execution metadata shared with attention layers."""
from dataclasses import dataclass


@dataclass(slots=True)
class Context:
    # Tell attention layers whether the current forward pass is prefill or decode.
    is_prefill: bool = False


# Keep the active step's metadata in a module-level slot.
_CONTEXT = Context()


def get_context() -> Context:
    # Return the active forward-pass metadata.
    return _CONTEXT


def set_context(is_prefill: bool):
    # Set metadata before a model forward pass starts.
    global _CONTEXT
    _CONTEXT = Context(is_prefill=is_prefill)


def reset_context():
    # Clear step metadata after a forward pass ends.
    global _CONTEXT
    _CONTEXT = Context()
