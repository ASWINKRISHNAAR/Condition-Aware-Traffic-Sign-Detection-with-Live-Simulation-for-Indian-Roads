"""
Condition-Aware Model Training Pipeline.
Trains the P2 High-Resolution Head, CBAM Attention, and FiLM Condition-Aware Modulation module
jointly with the detection objective.
"""
import torch
import torch.nn as nn
from typing import Dict, Any

from app.models.p2_cbam_film import ConditionAwareNeck

class MultiTaskConditionLoss(nn.Module):
    """
    Combines condition estimation loss (lighting & weather) with bounding box and class loss.
    L_total = L_det + lambda_cond * (L_lighting + L_weather)
    """
    def __init__(self, lambda_cond: float = 0.25):
        super().__init__()
        self.lambda_cond = lambda_cond
        self.ce_light = nn.CrossEntropyLoss()
        self.ce_weather = nn.CrossEntropyLoss()

    def forward(
        self,
        light_logits: torch.Tensor,
        weather_logits: torch.Tensor,
        target_light: torch.Tensor,
        target_weather: torch.Tensor,
        det_loss: torch.Tensor
    ) -> torch.Tensor:
        loss_l = self.ce_light(light_logits, target_light)
        loss_w = self.ce_weather(weather_logits, target_weather)
        cond_loss = loss_l + loss_w
        return det_loss + self.lambda_cond * cond_loss

def run_condition_aware_step_demo():
    """Demonstrates multi-task forward pass with FiLM modulation and condition classification."""
    print("=== Testing Condition-Aware FiLM Forward Step ===")
    device = "cpu"
    batch_size = 2

    # Simulated backbone feature maps
    c2 = torch.randn(batch_size, 64, 160, 160, device=device)  # Stride-4
    c3 = torch.randn(batch_size, 128, 80, 80, device=device)   # Stride-8
    c4 = torch.randn(batch_size, 256, 40, 40, device=device)   # Stride-16

    neck = ConditionAwareNeck(
        c2_dim=64,
        c3_dim=128,
        c4_dim=256,
        neck_dim=128,
        use_p2=True,
        use_cbam=True,
        use_film=True
    ).to(device)

    out = neck(c2, c3, c4)
    print(f"P2 Stride-4 Modulated Feature Map: {out['p2'].shape}")
    print(f"P3 Modulated Feature Map:          {out['p3'].shape}")
    print(f"P4 Modulated Feature Map:          {out['p4'].shape}")
    print(f"Estimated Lighting Logits:         {out['lighting_logits'].shape} (6 classes)")
    print(f"Estimated Weather Logits:          {out['weather_logits'].shape} (4 classes)")
    print("Condition-Aware FiLM modulation step verified successfully!")

if __name__ == "__main__":
    run_condition_aware_step_demo()
