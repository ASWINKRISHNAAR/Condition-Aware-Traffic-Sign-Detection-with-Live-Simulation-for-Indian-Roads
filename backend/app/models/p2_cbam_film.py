"""
Condition-Aware Architecture Extensions for YOLOv8n.
Implements:
1. P2 High-Resolution Head (stride-4 feature fusion for small and distant signs)
2. CBAM (Convolutional Block Attention Module: Channel & Spatial Attention)
3. Condition-Aware FiLM (Feature-wise Linear Modulation) Module
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple

class ChannelAttention(nn.Module):
    """CBAM Channel Attention: Global AvgPool + MaxPool -> Shared MLP -> Sigmoid."""
    def __init__(self, in_planes: int, ratio: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        hidden_planes = max(8, in_planes // ratio)
        self.fc1 = nn.Conv2d(in_planes, hidden_planes, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden_planes, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    """CBAM Spatial Attention: Channel AvgPool & MaxPool -> 7x7 Conv -> Sigmoid."""
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        out = self.conv(concat)
        return self.sigmoid(out)

class CBAM(nn.Module):
    """Convolutional Block Attention Module combining Channel and Spatial Attention."""
    def __init__(self, channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.ca = ChannelAttention(channels, ratio=reduction_ratio)
        self.sa = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

class ConditionEstimatorHead(nn.Module):
    """
    Tiny multi-task scene condition estimator head.
    Predicts lighting (6 classes: daylight, cloudy, evening, night, headlight_glare, backlighting)
    and weather (4 classes: clear, rain, fog, wet_road) directly from global features.
    """
    def __init__(self, in_channels: int = 256, condition_dim: int = 64):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels, condition_dim),
            nn.BatchNorm1d(condition_dim),
            nn.SiLU(),
            nn.Dropout(0.2)
        )
        self.lighting_head = nn.Linear(condition_dim, 6)
        self.weather_head = nn.Linear(condition_dim, 4)

    def forward(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (lighting_logits, weather_logits, condition_embedding)."""
        pooled = self.pool(feat)
        cond_emb = self.shared_mlp(pooled)
        lighting_logits = self.lighting_head(cond_emb)
        weather_logits = self.weather_head(cond_emb)
        return lighting_logits, weather_logits, cond_emb

class FiLMModulation(nn.Module):
    """
    Feature-wise Linear Modulation (FiLM).
    Generates per-channel scale (gamma) and shift (beta) conditioned on scene environment
    to dynamically adapt neck feature representations under adverse visibility.
    F_mod = gamma * F + beta
    """
    def __init__(self, condition_dim: int = 64, num_features: int = 128):
        super().__init__()
        self.film_gen = nn.Sequential(
            nn.Linear(condition_dim, num_features * 2),
            nn.SiLU()
        )
        # Initialize gamma to 1.0 and beta to 0.0 for identity pass-through at init
        with torch.no_grad():
            self.film_gen[0].weight.zero_()
            self.film_gen[0].bias.data[:num_features].fill_(1.0)
            self.film_gen[0].bias.data[num_features:].zero_()

    def forward(self, feat: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        params = self.film_gen(cond_emb)  # [B, 2 * num_features]
        gamma, beta = torch.chunk(params, 2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        beta = beta.unsqueeze(-1).unsqueeze(-1)    # [B, C, 1, 1]
        return gamma * feat + beta

class P2FeatureFusion(nn.Module):
    """
    High-resolution P2 stride-4 lateral fusion block.
    Extracts 160x160 stride-4 features from C2 and fuses with upsampled P3 neck features.
    """
    def __init__(self, c2_channels: int = 64, p3_channels: int = 128, out_channels: int = 64):
        super().__init__()
        self.c2_conv = nn.Sequential(
            nn.Conv2d(c2_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )
        self.p3_upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(out_channels + p3_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU()
        )

    def forward(self, c2: torch.Tensor, p3: torch.Tensor) -> torch.Tensor:
        c2_proj = self.c2_conv(c2)
        p3_up = self.p3_upsample(p3)
        cat = torch.cat([c2_proj, p3_up], dim=1)
        return self.fuse_conv(cat)

class ConditionAwareNeck(nn.Module):
    """
    Complete Condition-Aware Neck integrating P2, CBAM Attention, and FiLM Modulation.
    Modulates features dynamically based on estimated road conditions.
    """
    def __init__(
        self,
        c2_dim: int = 64,
        c3_dim: int = 128,
        c4_dim: int = 256,
        neck_dim: int = 128,
        use_p2: bool = True,
        use_cbam: bool = True,
        use_film: bool = True
    ):
        super().__init__()
        self.use_p2 = use_p2
        self.use_cbam = use_cbam
        self.use_film = use_film

        # Condition estimator
        self.condition_head = ConditionEstimatorHead(in_channels=c4_dim, condition_dim=64)

        # FiLM generators for each neck level
        if use_film:
            self.film_p2 = FiLMModulation(condition_dim=64, num_features=neck_dim // 2) if use_p2 else None
            self.film_p3 = FiLMModulation(condition_dim=64, num_features=c3_dim)
            self.film_p4 = FiLMModulation(condition_dim=64, num_features=c4_dim)

        # CBAM Attention blocks
        if use_cbam:
            self.cbam_p2 = CBAM(neck_dim // 2) if use_p2 else None
            self.cbam_p3 = CBAM(c3_dim)
            self.cbam_p4 = CBAM(c4_dim)

        # P2 fusion
        if use_p2:
            self.p2_fusion = P2FeatureFusion(c2_channels=c2_dim, p3_channels=neck_dim, out_channels=neck_dim // 2)

    def forward(self, c2: torch.Tensor, c3: torch.Tensor, c4: torch.Tensor) -> Dict[str, Any]:
        # 1. Estimate scene conditions
        lighting_logits, weather_logits, cond_emb = self.condition_head(c4)

        # 2. Modulate features with FiLM
        f_p4 = c4
        f_p3 = c3

        if self.use_film:
            f_p4 = self.film_p4(f_p4, cond_emb)
            f_p3 = self.film_p3(f_p3, cond_emb)

        # 3. Apply CBAM attention
        if self.use_cbam:
            f_p4 = self.cbam_p4(f_p4)
            f_p3 = self.cbam_p3(f_p3)

        # 4. P2 stride-4 fusion
        f_p2 = None
        if self.use_p2:
            f_p2 = self.p2_fusion(c2, f_p3)
            if self.use_film:
                f_p2 = self.film_p2(f_p2, cond_emb)
            if self.use_cbam:
                f_p2 = self.cbam_p2(f_p2)

        return {
            "p2": f_p2,
            "p3": f_p3,
            "p4": f_p4,
            "lighting_logits": lighting_logits,
            "weather_logits": weather_logits,
            "condition_embedding": cond_emb
        }
