"""
Dual-stream HGNetv2 backbone for paired RGB-T object detection in DEIM.
Supports:
  - 'concat_conv': baseline mid-level 1x1 concat + BN fusion
  - 'add': element-wise average 0.5 * (f_rgb + f_ir)
  - 'brgf': Bidirectional Reliability-Guided Complementary Fusion (B-RGF)
"""

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..core import register
from .hgnetv2 import HGNetv2

__all__ = ["DualHGNetv2", "BRGFFusion", "BRGFv2Fusion", "CBAMCrossFusion", "CFTFusion"]


class BRGFFusion(nn.Module):
    """Bidirectional Reliability-Guided Complementary Fusion with boundary-preserving residual."""

    def __init__(self, channels: int, reduction: int = 4, num_groups: int = 8) -> None:
        super().__init__()
        c_mid = max(channels // reduction, 64)
        self.channels = channels
        self.c_mid = c_mid

        self.norm_rgb = nn.GroupNorm(num_groups, channels)
        self.norm_ir = nn.GroupNorm(num_groups, channels)

        self.rgb_proj = nn.Sequential(
            nn.Conv2d(channels * 2, c_mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
        )
        self.ir_proj = nn.Sequential(
            nn.Conv2d(channels * 2, c_mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
        )

        self.gate_trunk = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1, groups=c_mid, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
        )
        self.gate_out = nn.Conv2d(c_mid, 2, kernel_size=1, bias=True)

        self.comp_branch = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid * 2, kernel_size=3, padding=1, groups=c_mid * 2, bias=False),
            nn.GroupNorm(num_groups, c_mid * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid * 2, channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, channels),
        )
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

        self._last_alpha_rgb = None
        self._last_alpha_ir = None
        self._init_weights()

    def _init_weights(self) -> None:
        # Exact 0.5 / 0.5 normalized competition + zero residual at step 0
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)
        nn.init.zeros_(self.gamma)

    @staticmethod
    def _local_high_freq(x: torch.Tensor) -> torch.Tensor:
        return x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

    def get_last_gate_means(self):
        if self._last_alpha_rgb is None or self._last_alpha_ir is None:
            return None
        return (
            float(self._last_alpha_rgb.mean().item()),
            float(self._last_alpha_ir.mean().item()),
        )

    def _forward_impl(self, f_rgb: torch.Tensor, f_ir: torch.Tensor, record_gate: bool = False) -> torch.Tensor:
        rgb_n = self.norm_rgb(f_rgb)
        ir_n = self.norm_ir(f_ir)

        hf_rgb = self._local_high_freq(rgb_n)
        hf_ir = self._local_high_freq(ir_n)

        z_rgb = self.rgb_proj(torch.cat([rgb_n, hf_rgb], dim=1))
        z_ir = self.ir_proj(torch.cat([ir_n, hf_ir], dim=1))

        gate_in = torch.cat([z_rgb, z_ir, torch.abs(z_rgb - z_ir)], dim=1)
        logits = self.gate_out(self.gate_trunk(gate_in))
        weights = torch.softmax(logits.float(), dim=1).to(f_rgb.dtype)
        alpha_rgb = weights[:, 0:1]
        alpha_ir = weights[:, 1:2]

        if record_gate:
            self._last_alpha_rgb = alpha_rgb.detach()
            self._last_alpha_ir = alpha_ir.detach()

        f_base = alpha_rgb * f_rgb + alpha_ir * f_ir
        comp_in = torch.cat([alpha_rgb * z_rgb, alpha_ir * z_ir], dim=1)
        f_comp = self.comp_branch(comp_in)
        return f_base + self.gamma * f_comp

    def forward(self, f_rgb: torch.Tensor, f_ir: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._forward_impl, f_rgb, f_ir, False, use_reentrant=False)
        return self._forward_impl(f_rgb, f_ir, record_gate=True)


class BRGFv2Fusion(nn.Module):
    """
    Bidirectional Reliability-Guided Fusion v2 (B-RGFv2):
      1) Global-Local cooperative reliability gating (GAP/GMP context + local high-freq + DWConv)
      2) Learnable logit temperature scaling for decisive single-modality shutoff at S3/S4/S5
      3) Co-reliability uncertainty factor u = 4 * alpha_rgb * alpha_ir modulating a signed
         cross-channel complementary branch (active when both modalities are reliable, smoothly
         suppressed when one modality fails).
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        num_groups: int = 8,
        use_global_gate: bool = True,
        use_u_comp: bool = True,
        use_u_mod: bool = True,
        use_hf: bool = True,
    ) -> None:
        super().__init__()
        c_mid = max(channels // reduction, 64)
        c_glob = max(c_mid // 2, 32)
        self.channels = channels
        self.c_mid = c_mid
        self.use_global_gate = use_global_gate
        self.use_u_comp = use_u_comp
        self.use_u_mod = use_u_mod
        self.use_hf = use_hf

        self.norm_rgb = nn.GroupNorm(num_groups, channels)
        self.norm_ir = nn.GroupNorm(num_groups, channels)

        proj_in_ch = channels * 2 if self.use_hf else channels
        self.rgb_proj = nn.Sequential(
            nn.Conv2d(proj_in_ch, c_mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
        )
        self.ir_proj = nn.Sequential(
            nn.Conv2d(proj_in_ch, c_mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
        )

        # Local reliability gate
        self.gate_trunk = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, kernel_size=3, padding=1, groups=c_mid, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
        )
        self.gate_out = nn.Conv2d(c_mid, 2, kernel_size=1, bias=True)

        # Global reliability context gate (GAP + GMP)
        if self.use_global_gate:
            self.global_gate = nn.Sequential(
                nn.Conv2d(c_mid * 5, c_glob, kernel_size=1, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(c_glob, 2, kernel_size=1, bias=True),
            )
            self.logit_scale = nn.Parameter(torch.zeros(1))

        # Uncertainty-modulated signed cross-channel complementary branch
        if self.use_u_comp:
            self.comp_branch = nn.Sequential(
                nn.Conv2d(c_mid * 3, c_mid * 2, kernel_size=1, bias=False),
                nn.GroupNorm(num_groups, c_mid * 2),
                nn.SiLU(inplace=True),
                nn.Conv2d(c_mid * 2, c_mid * 2, kernel_size=3, padding=1, groups=c_mid * 2, bias=False),
                nn.GroupNorm(num_groups, c_mid * 2),
                nn.SiLU(inplace=True),
                nn.Conv2d(c_mid * 2, channels, kernel_size=1, bias=True),
            )
            # Non-zero gamma + zero-init last conv => exact identity at step 0 with immediate grad flow
            self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), 0.2))

        self._last_alpha_rgb = None
        self._last_alpha_ir = None
        self._last_u = None
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)
        if self.use_global_gate:
            nn.init.zeros_(self.global_gate[-1].weight)
            nn.init.zeros_(self.global_gate[-1].bias)
            nn.init.zeros_(self.logit_scale)
        if self.use_u_comp:
            nn.init.zeros_(self.comp_branch[-1].weight)
            nn.init.zeros_(self.comp_branch[-1].bias)
            nn.init.constant_(self.gamma, 0.2)

    @staticmethod
    def _local_high_freq(x: torch.Tensor) -> torch.Tensor:
        return x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

    def get_last_gate_means(self):
        if self._last_alpha_rgb is None or self._last_alpha_ir is None:
            return None
        return (
            float(self._last_alpha_rgb.mean().item()),
            float(self._last_alpha_ir.mean().item()),
        )

    def _forward_impl(self, f_rgb: torch.Tensor, f_ir: torch.Tensor, record_gate: bool = False) -> torch.Tensor:
        rgb_n = self.norm_rgb(f_rgb)
        ir_n = self.norm_ir(f_ir)

        if self.use_hf:
            hf_rgb = self._local_high_freq(rgb_n)
            hf_ir = self._local_high_freq(ir_n)
            z_rgb = self.rgb_proj(torch.cat([rgb_n, hf_rgb], dim=1))
            z_ir = self.ir_proj(torch.cat([ir_n, hf_ir], dim=1))
        else:
            z_rgb = self.rgb_proj(rgb_n)
            z_ir = self.ir_proj(ir_n)

        z_diff = z_rgb - z_ir
        z_abs = torch.abs(z_diff)

        loc_logits = self.gate_out(self.gate_trunk(torch.cat([z_rgb, z_ir, z_abs], dim=1)))

        if self.use_global_gate:
            gap_rgb = F.adaptive_avg_pool2d(z_rgb, 1)
            gap_ir = F.adaptive_avg_pool2d(z_ir, 1)
            gap_abs = F.adaptive_avg_pool2d(z_abs, 1)
            gmp_rgb = F.adaptive_max_pool2d(z_rgb, 1)
            gmp_ir = F.adaptive_max_pool2d(z_ir, 1)
            glob_logits = self.global_gate(torch.cat([gap_rgb, gap_ir, gap_abs, gmp_rgb, gmp_ir], dim=1))
            scale = torch.exp(self.logit_scale.clamp(-0.7, 1.4)).to(loc_logits.dtype)
            logits = (loc_logits + glob_logits) * scale
        else:
            logits = loc_logits

        weights = torch.softmax(logits.float(), dim=1).to(f_rgb.dtype)
        alpha_rgb = weights[:, 0:1]
        alpha_ir = weights[:, 1:2]
        u = (4.0 * alpha_rgb * alpha_ir).clamp(0.0, 1.0)

        if record_gate:
            self._last_alpha_rgb = alpha_rgb.detach()
            self._last_alpha_ir = alpha_ir.detach()
            self._last_u = u.detach()

        f_base = alpha_rgb * f_rgb + alpha_ir * f_ir
        if not self.use_u_comp:
            return f_base
        f_comp = self.comp_branch(torch.cat([z_rgb, z_ir, z_diff], dim=1))
        if self.use_u_mod:
            return f_base + (u * self.gamma) * f_comp
        return f_base + self.gamma * f_comp

    def forward(self, f_rgb: torch.Tensor, f_ir: torch.Tensor) -> torch.Tensor:
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._forward_impl, f_rgb, f_ir, False, use_reentrant=False)
        return self._forward_impl(f_rgb, f_ir, record_gate=True)


class CBAMCrossFusion(nn.Module):
    """
    Lightweight CBAM-style channel + spatial attention cross-modal fusion baseline.
    Uses balanced 0.5*(f_rgb + f_ir) base path + zero-init residual for fair step-0 alignment.
    """

    def __init__(self, channels: int, reduction: int = 4, num_groups: int = 8) -> None:
        super().__init__()
        c_mid = max(channels // reduction, 64)
        c_se = max(c_mid // 4, 16)
        self.channels = channels
        self.c_mid = c_mid

        self.in_proj = nn.Sequential(
            nn.Conv2d(channels * 2, c_mid, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, c_mid),
            nn.SiLU(inplace=True),
        )
        # Channel attention (shared MLP on GAP + GMP)
        self.ch_mlp = nn.Sequential(
            nn.Conv2d(c_mid, c_se, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_se, c_mid, kernel_size=1, bias=True),
        )
        # Spatial attention (7x7 conv on channel avg + max)
        self.sp_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)
        # Zero-init output projection residual
        self.out_proj = nn.Conv2d(c_mid, channels, kernel_size=1, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, f_rgb: torch.Tensor, f_ir: torch.Tensor) -> torch.Tensor:
        f_base = 0.5 * (f_rgb + f_ir)
        z = self.in_proj(torch.cat([f_rgb, f_ir], dim=1))
        ch_w = torch.sigmoid(
            self.ch_mlp(F.adaptive_avg_pool2d(z, 1)) + self.ch_mlp(F.adaptive_max_pool2d(z, 1))
        )
        z = z * ch_w
        sp_in = torch.cat([z.mean(dim=1, keepdim=True), z.amax(dim=1, keepdim=True)], dim=1)
        sp_w = torch.sigmoid(self.sp_conv(sp_in))
        z = z * sp_w
        return f_base + self.out_proj(z)


class CFTFusion(nn.Module):
    """
    8x8 pooled Cross-Modality Fusion Transformer (adapted from Fang et al., CFT, arXiv:2111.00273).
    Uses balanced 0.5*(f_rgb + f_ir) base path + zero-init residual projection for stable training.
    """

    def __init__(
        self,
        channels: int,
        anchor_size: int = 8,
        max_dim: int = 256,
        nhead: int = 8,
        mlp_ratio: int = 4,
    ) -> None:
        super().__init__()
        c_t = min(channels, max_dim)
        # Ensure divisibility by nhead
        c_t = (c_t // nhead) * nhead
        self.channels = channels
        self.anchor_size = anchor_size
        self.c_t = c_t
        n_tokens = anchor_size * anchor_size * 2

        self.rgb_in = nn.Conv2d(channels, c_t, kernel_size=1, bias=False)
        self.ir_in = nn.Conv2d(channels, c_t, kernel_size=1, bias=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, c_t))

        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=c_t,
            nhead=nhead,
            dim_feedforward=c_t * mlp_ratio,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.out_proj = nn.Conv2d(c_t * 2, channels, kernel_size=1, bias=True)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, f_rgb: torch.Tensor, f_ir: torch.Tensor) -> torch.Tensor:
        b, _, h, w = f_rgb.shape
        a = self.anchor_size
        f_base = 0.5 * (f_rgb + f_ir)

        r_p = self.rgb_in(F.adaptive_avg_pool2d(f_rgb, (a, a)))
        i_p = self.ir_in(F.adaptive_avg_pool2d(f_ir, (a, a)))

        r_tok = r_p.flatten(2).transpose(1, 2)  # [B, a*a, c_t]
        i_tok = i_p.flatten(2).transpose(1, 2)  # [B, a*a, c_t]
        tokens = torch.cat([r_tok, i_tok], dim=1) + self.pos_embed  # [B, 2*a*a, c_t]

        tokens = self.encoder_layer(tokens)
        n = a * a
        r_out = tokens[:, :n, :].transpose(1, 2).reshape(b, self.c_t, a, a)
        i_out = tokens[:, n:, :].transpose(1, 2).reshape(b, self.c_t, a, a)

        r_up = F.interpolate(r_out, size=(h, w), mode="bilinear", align_corners=False)
        i_up = F.interpolate(i_out, size=(h, w), mode="bilinear", align_corners=False)
        return f_base + self.out_proj(torch.cat([r_up, i_up], dim=1))


@register()
class DualHGNetv2(nn.Module):
    """Two-branch HGNetv2 backbone with mid-level multi-scale feature fusion."""

    def __init__(
        self,
        name: str = "B0",
        use_lab: bool = True,
        return_idx: List[int] = (1, 2, 3),
        freeze_stem_only: bool = True,
        freeze_at: int = -1,
        freeze_norm: bool = False,
        pretrained: bool = False,
        local_model_dir: str = "weight/hgnetv2/",
        fusion_type: str = "concat_conv",
        brgf_reduction: int = 4,
        brgf_use_global_gate: bool = True,
        brgf_use_u_comp: bool = True,
        brgf_use_u_mod: bool = True,
        brgf_use_hf: bool = True,
    ):
        super().__init__()
        self.input_channels = 6
        self.return_idx = list(return_idx)
        self.fusion_type = fusion_type

        backbone_kwargs = dict(
            name=name,
            use_lab=use_lab,
            return_idx=self.return_idx,
            freeze_stem_only=freeze_stem_only,
            freeze_at=freeze_at,
            freeze_norm=freeze_norm,
            pretrained=pretrained,
            local_model_dir=local_model_dir,
        )
        self.rgb_backbone = HGNetv2(**backbone_kwargs)
        self.ir_backbone = HGNetv2(**backbone_kwargs)

        stage_config = HGNetv2.arch_configs[name]["stage_config"]
        all_out_channels = [stage_config[k][2] for k in stage_config]
        self.out_channels = [all_out_channels[idx] for idx in self.return_idx]

        self.fusion_convs = None
        self.fusion_blocks = None

        if self.fusion_type == "concat_conv":
            self.fusion_convs = nn.ModuleList()
            for ch in self.out_channels:
                conv = nn.Conv2d(ch * 2, ch, kernel_size=1, bias=False)
                bn = nn.BatchNorm2d(ch)
                self._init_balanced_conv_bn(conv, bn, ch)
                self.fusion_convs.append(nn.Sequential(conv, bn))
        elif self.fusion_type == "brgf":
            self.fusion_blocks = nn.ModuleList(
                [BRGFFusion(ch, reduction=brgf_reduction) for ch in self.out_channels]
            )
        elif self.fusion_type == "brgf_v2":
            self.fusion_blocks = nn.ModuleList(
                [
                    BRGFv2Fusion(
                        ch,
                        reduction=brgf_reduction,
                        use_global_gate=brgf_use_global_gate,
                        use_u_comp=brgf_use_u_comp,
                        use_u_mod=brgf_use_u_mod,
                        use_hf=brgf_use_hf,
                    )
                    for ch in self.out_channels
                ]
            )
        elif self.fusion_type == "cbam_gate":
            self.fusion_blocks = nn.ModuleList(
                [CBAMCrossFusion(ch, reduction=brgf_reduction) for ch in self.out_channels]
            )
        elif self.fusion_type == "cft":
            self.fusion_blocks = nn.ModuleList(
                [CFTFusion(ch, anchor_size=8, max_dim=256, nhead=8) for ch in self.out_channels]
            )
        elif self.fusion_type == "add":
            pass
        else:
            raise ValueError(f"Unsupported fusion_type: {self.fusion_type}")

    @staticmethod
    def _init_balanced_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d, ch: int) -> None:
        """Initialize 1x1 conv+BN so step 0 equals 0.5 * (f_rgb + f_ir)."""
        with torch.no_grad():
            conv.weight.zero_()
            eye = torch.eye(ch, dtype=conv.weight.dtype, device=conv.weight.device)
            conv.weight[:, :ch, 0, 0] = 0.5 * eye
            conv.weight[:, ch:, 0, 0] = 0.5 * eye
            nn.init.ones_(bn.weight)
            nn.init.zeros_(bn.bias)

    def forward(self, x: torch.Tensor):
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(f"DualHGNetv2 expects [B, 6, H, W], got shape={tuple(x.shape)}")

        x_rgb = x[:, :3]
        x_ir = x[:, 3:6]

        feats_rgb = self.rgb_backbone(x_rgb)
        feats_ir = self.ir_backbone(x_ir)

        fused = []
        for idx, (f_rgb, f_ir) in enumerate(zip(feats_rgb, feats_ir)):
            if self.fusion_type == "concat_conv":
                fused.append(self.fusion_convs[idx](torch.cat([f_rgb, f_ir], dim=1)))
            elif self.fusion_type in ("brgf", "brgf_v2", "cbam_gate", "cft"):
                fused.append(self.fusion_blocks[idx](f_rgb, f_ir))
            else:
                fused.append(0.5 * (f_rgb + f_ir))
        return fused
