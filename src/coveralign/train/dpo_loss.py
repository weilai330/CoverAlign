"""Small, testable DPO loss helpers used by the SDXL-LoRA trainer."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def diffusion_dpo_loss(
    model_losses_w: torch.Tensor,
    model_losses_l: torch.Tensor,
    ref_losses_w: torch.Tensor,
    ref_losses_l: torch.Tensor,
    beta: float = 5000.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Diffusion-DPO loss on denoising MSE differences.

    Winners should have lower denoising loss than losers.  This follows the
    common Diffusion-DPO implementation:
        loss = -log sigmoid(-0.5 * beta * ((Lw-Ll)_model - (Lw-Ll)_ref))
    """
    model_diff = model_losses_w - model_losses_l
    ref_diff = ref_losses_w - ref_losses_l
    inside_term = -0.5 * beta * (model_diff - ref_diff)
    loss = -F.logsigmoid(inside_term).mean()
    implicit_acc = (inside_term > 0).float().mean()
    stats = {
        "model_diff": model_diff.detach().mean(),
        "ref_diff": ref_diff.detach().mean(),
        "implicit_acc": implicit_acc.detach(),
    }
    return loss, stats
