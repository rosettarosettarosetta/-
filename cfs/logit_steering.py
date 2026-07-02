from __future__ import annotations

import torch


@torch.inference_mode()
def divergence_logits(base_logits, retain_logits, forget_logits, alpha: float):
    """Divergence-Decoding style linear logit steering."""

    return base_logits + alpha * (retain_logits - forget_logits)


class AuxiliaryLogitSteerer:
    """Optional DD-style steerer for future p/q auxiliary-model experiments."""

    def __init__(self, retain_model, forget_model, alpha: float = 1.0) -> None:
        self.retain_model = retain_model
        self.forget_model = forget_model
        self.alpha = alpha

    @torch.inference_mode()
    def adjusted_next_logits(self, base_logits, input_ids, attention_mask=None):
        retain = self.retain_model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :]
        forget = self.forget_model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1, :]
        return divergence_logits(base_logits, retain, forget, self.alpha)
