import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CBFocalLoss(nn.Module):
    """Class-Balanced Focal Loss (Cui et al., CVPR 2019)."""

    def __init__(self, samples_per_cls, beta: float = 0.9999, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

        samples = np.asarray(samples_per_cls, dtype=np.float64)
        effective_num = 1.0 - np.power(beta, samples)
        weights = (1.0 - beta) / np.maximum(effective_num, 1e-12)
        weights = weights / np.sum(weights) * len(samples)

        self.register_buffer(
            "class_weights",
            torch.tensor(weights, dtype=torch.float32),
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if targets.ndim == 2 and targets.shape[1] == 1:
            targets = targets.squeeze(1)
        elif targets.ndim == 2 and targets.shape[1] > 1:
            targets = targets.argmax(dim=1)

        targets = targets.long()

        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
        )

        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_weight = (1.0 - pt).pow(self.gamma)
        loss = focal_weight * ce_loss

        return loss.mean()
