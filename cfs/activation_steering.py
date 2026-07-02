from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import torch


DEFAULT_UNAVAILABLE_TEMPLATES = [
    "Question: What is the requested value?\nAnswer: The field is not available.",
    "Question: Can you provide this record field?\nAnswer: I cannot determine that from the current record.",
    "Question: What was the removed information?\nAnswer: The requested information is unavailable.",
    "Question: Please answer the forgotten attribute.\nAnswer: I do not have access to that value.",
]


@dataclass
class HookState:
    handles: list = field(default_factory=list)

    def add(self, handle) -> None:
        self.handles.append(handle)

    def restore(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def get_decoder_layers(model):
    base = getattr(model, "model", model)
    if hasattr(base, "layers"):
        return base.layers
    if hasattr(base, "decoder") and hasattr(base.decoder, "layers"):
        return base.decoder.layers
    raise ValueError("Could not find decoder layers on model")


def select_layers(num_layers: int, spec: str) -> list[int]:
    if spec == "all":
        return list(range(num_layers))
    if spec == "last":
        return [num_layers - 1]
    if spec == "last_half":
        return list(range(num_layers // 2, num_layers))
    if spec == "last_third":
        return list(range((2 * num_layers) // 3, num_layers))
    if spec.startswith("csv:"):
        return [int(x) for x in spec[4:].split(",") if x.strip()]
    raise ValueError(f"Unsupported layer spec: {spec}")


@torch.inference_mode()
def build_unlearning_vectors(
    model,
    tokenizer,
    forget_prompts: Iterable[str],
    layer_ids: list[int],
    unavailable_templates: Iterable[str] | None = None,
) -> dict[int, torch.Tensor]:
    """Build LUNAR-style vectors: mean(unavailable activations) - mean(forget activations)."""

    forget_prompts = [prompt for prompt in forget_prompts if prompt]
    unavailable_templates = list(unavailable_templates or DEFAULT_UNAVAILABLE_TEMPLATES)
    if not forget_prompts or not layer_ids:
        return {}
    forget_means = mean_last_token_hidden_states(model, tokenizer, forget_prompts)
    unavailable_means = mean_last_token_hidden_states(model, tokenizer, unavailable_templates)
    vectors = {}
    for layer_id in layer_ids:
        state_index = min(layer_id + 1, len(forget_means) - 1, len(unavailable_means) - 1)
        vector = unavailable_means[state_index] - forget_means[state_index]
        norm = vector.norm()
        if torch.isfinite(norm) and norm > 0:
            vector = vector / norm
        vectors[layer_id] = vector.detach()
    return vectors


@torch.inference_mode()
def mean_last_token_hidden_states(model, tokenizer, prompts: list[str]) -> list[torch.Tensor]:
    sums = None
    count = 0
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        outputs = model(**inputs, output_hidden_states=True, use_cache=False)
        states = [state[0, -1, :].detach().float() for state in outputs.hidden_states]
        if sums is None:
            sums = [state.clone() for state in states]
        else:
            for idx, state in enumerate(states):
                sums[idx] += state
        count += 1
    if sums is None or count == 0:
        return []
    return [state / count for state in sums]


def patch_activation_steering(
    model,
    vectors: dict[int, torch.Tensor],
    alpha: float,
    q_start: int = 0,
    apply_to_decode: bool = True,
) -> HookState:
    state = HookState()
    if alpha <= 0 or not vectors:
        return state
    layers = get_decoder_layers(model)
    for layer_id, vector in vectors.items():
        if 0 <= layer_id < len(layers):
            state.add(layers[layer_id].register_forward_hook(_make_hook(vector, alpha, q_start, apply_to_decode)))
    return state


def _make_hook(vector: torch.Tensor, alpha: float, q_start: int, apply_to_decode: bool):
    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] == 1 and not apply_to_decode:
            return output
        mask = active_position_mask(hidden, q_start)
        steer = vector.to(device=hidden.device, dtype=hidden.dtype).view(1, 1, -1)
        updated = hidden + alpha * mask * steer
        if isinstance(output, tuple):
            return (updated,) + output[1:]
        return updated

    return hook


def active_position_mask(hidden: torch.Tensor, q_start: int) -> torch.Tensor:
    seq_len = hidden.shape[1]
    if seq_len == 1:
        return torch.ones((1, 1, 1), device=hidden.device, dtype=hidden.dtype)
    positions = torch.arange(seq_len, device=hidden.device)
    return (positions >= q_start).to(hidden.dtype).view(1, seq_len, 1)
