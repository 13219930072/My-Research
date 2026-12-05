import numbers
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def to_3d(x):
    return rearrange(x, "b c h w -> b (h w) c")


def to_4d(x, h, w):
    return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)


class BiasFreeLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = BiasFreeLayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class SimpleGate(nn.Module):
    """Parameter-free element-wise multiplicative gate: quadratic attenuation for weak zero-mean noise."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFDetailBlock(nn.Module):
    """Activation-free anti-noise high-frequency detail block with Simplified Channel Attention (SCA)."""
    def __init__(self, dim=64):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.conv1 = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(dim * 2, dim * 2, kernel_size=3, padding=1, groups=dim * 2, bias=True)
        self.sg = SimpleGate()
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
        )
        self.conv3 = nn.Conv2d(dim, dim, kernel_size=1, bias=True)

    def forward(self, x):
        y = self.norm(x)
        y = self.conv2(self.conv1(y))
        y = self.sg(y)
        y = y * self.sca(y)
        y = self.conv3(y)
        return x + y


class AxialIllumBlock(nn.Module):
    """O(N) multi-scale anisotropic depthwise illumination & global context block (zero Mamba VRAM bloat)."""
    def __init__(self, dim=64):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.proj_in = nn.Conv2d(dim, dim * 2, kernel_size=1, bias=False)
        self.dw_h = nn.Conv2d(dim, dim, kernel_size=(1, 7), padding=(0, 3), groups=dim, bias=False)
        self.dw_v = nn.Conv2d(dim, dim, kernel_size=(7, 1), padding=(3, 0), groups=dim, bias=False)
        self.dw_d = nn.Conv2d(dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim, bias=False)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim, kernel_size=1, bias=True),
        )
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x):
        y = self.norm(x)
        y1, y2 = self.proj_in(y).chunk(2, dim=1)
        ctx = self.dw_h(y1) + self.dw_v(y1) + self.dw_d(y1)
        out = ctx * y2  # SimpleGate modulation
        out = out * self.ca(out)
        return x + self.proj_out(out)


class MLPMixerBlock(nn.Module):
    def __init__(self, num_patches=16, embed_dim=128, patch_exp=0.5, chan_exp=2.0):
        super().__init__()
        pm = max(4, int(num_patches * patch_exp))
        cm = max(16, int(embed_dim * chan_exp))
        self.norm1 = nn.LayerNorm(embed_dim)
        self.patch_mix = nn.Sequential(
            nn.Linear(num_patches, pm),
            nn.GELU(),
            nn.Linear(pm, num_patches),
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.chan_mix = nn.Sequential(
            nn.Linear(embed_dim, cm),
            nn.GELU(),
            nn.Linear(cm, embed_dim),
        )

    def forward(self, x):
        x = x + self.patch_mix(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.chan_mix(self.norm2(x))
        return x


class SpatialFreqDegradationEncoder(nn.Module):
    """Extracts 4x4 spatially-resolved degradation grid + global type embedding using image + high-pass residual."""
    def __init__(self, in_chans=3, embed_dim=32, num_classes=5, group=4):
        super().__init__()
        self.group = group
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans * 2, embed_dim, kernel_size=5, stride=4, padding=2),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim),
                nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            )
            for _ in range(3)
        ])
        self.pool = nn.AdaptiveAvgPool2d((group, group))
        self.mixer = MLPMixerBlock(num_patches=group * group, embed_dim=embed_dim, patch_exp=0.5, chan_exp=2.0)
        self.head = nn.Linear(embed_dim, embed_dim)
        self.cls_head = nn.Linear(embed_dim, num_classes)

    def forward(self, img):
        low = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        hf = img - low
        x = torch.cat([img, hf], dim=1)
        x = self.stem(x)
        for blk in self.blocks:
            x = x + blk(x)
        grid = self.pool(x)
        tok = rearrange(grid, "b c h w -> b (h w) c")
        tok = self.head(self.mixer(tok))
        vec = tok.mean(dim=1)
        logits = self.cls_head(vec)
        grid_out = rearrange(tok, "b (h w) c -> b c h w", h=self.group, w=self.group)
        return grid_out, tok, vec, logits


class SemanticPriorEncoder(nn.Module):
    """Compact semantic prior extractor for paired IR+VIS."""
    def __init__(self, in_chans=6, embed_dim=128, group=4, use_norm=False):
        super().__init__()
        self.group = group
        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, 64, kernel_size=7, stride=4, padding=3),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim),
                nn.Conv2d(embed_dim, embed_dim, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            )
            for _ in range(3)
        ])
        self.pool = nn.AdaptiveAvgPool2d((group, group))
        self.mixer = MLPMixerBlock(num_patches=group * group, embed_dim=embed_dim, patch_exp=0.5, chan_exp=2.0)
        self.out_norm = nn.LayerNorm(embed_dim) if use_norm else nn.Identity()

    def forward(self, ir, vi):
        x = torch.cat([ir, vi], dim=1)
        x = self.stem(x)
        for blk in self.blocks:
            x = x + blk(x)
        x = self.pool(x)
        tok = rearrange(x, "b c h w -> b (h w) c")
        tok = self.out_norm(self.mixer(tok))
        return tok


class OneStepSemanticRectifier(nn.Module):
    """Single-pass degradation-conditioned semantic rectifier replacing 10-step DDPM."""
    def __init__(self, sem_dim=128, dp_dim=32, num_patches=16):
        super().__init__()
        self.in_proj = nn.Linear(sem_dim + dp_dim * 2, sem_dim)
        self.blocks = nn.Sequential(
            MLPMixerBlock(num_patches=num_patches, embed_dim=sem_dim, patch_exp=0.5, chan_exp=2.0),
            MLPMixerBlock(num_patches=num_patches, embed_dim=sem_dim, patch_exp=0.5, chan_exp=2.0),
        )
        self.out_proj = nn.Linear(sem_dim, sem_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, sp_lq, dp_ir_tok, dp_vi_tok):
        x = torch.cat([sp_lq, dp_ir_tok, dp_vi_tok], dim=-1)
        h = self.blocks(F.gelu(self.in_proj(x)))
        return sp_lq + self.out_proj(h)


class SFDPM(nn.Module):
    """Spatially-Adaptive Frequency-Aware Degradation Prior Modulation (replaces global-pooled DPMM)."""
    def __init__(self, dim, dp_dim=32):
        super().__init__()
        self.dp_proj = nn.Conv2d(dp_dim, dim, kernel_size=1, bias=True)
        self.local_ctx = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim, bias=False),
        )
        self.param_gen = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(dim, dim * 2, kernel_size=1, bias=True),
        )
        self.refine = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)

    def forward(self, x, dp_grid):
        dp_up = F.interpolate(self.dp_proj(dp_grid), size=x.shape[-2:], mode="bilinear", align_corners=False)
        loc = self.local_ctx(x)
        ab = self.param_gen(torch.cat([loc, dp_up], dim=1))
        alpha, beta = ab.chunk(2, dim=1)
        x_mod = x * (1.0 + torch.tanh(alpha)) + beta
        return x + self.refine(x_mod)


class MDTA(nn.Module):
    """Linear-complexity O(N) Multi-DConv Head Transposed Attention."""
    def __init__(self, dim, num_heads, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, padding=1, groups=dim * 3, bias=bias)
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        out = rearrange(attn @ v, "b head c (h w) -> b (head c) h w", head=self.num_heads, h=h, w=w)
        return self.proj_out(out)


class GDFN(nn.Module):
    def __init__(self, dim, ffn_exp=2.0, bias=False):
        super().__init__()
        hid = int(dim * ffn_exp)
        self.proj_in = nn.Conv2d(dim, hid * 2, kernel_size=1, bias=bias)
        self.dw = nn.Conv2d(hid * 2, hid * 2, kernel_size=3, padding=1, groups=hid * 2, bias=bias)
        self.proj_out = nn.Conv2d(hid, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dw(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.gelu(x1) * x2)


class RestormerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_exp=2.0):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, num_heads)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim, ffn_exp)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class SemanticMod(nn.Module):
    """Lightweight semantic prior cross-channel FiLM modulation."""
    def __init__(self, dim, sem_dim=128):
        super().__init__()
        self.fc = nn.Linear(sem_dim, dim * 2)

    def forward(self, x, sp_tok):
        sp_vec = sp_tok.mean(dim=1)
        gamma, beta = self.fc(sp_vec).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        return x * (1.0 + torch.tanh(gamma)) + beta


class DCGF(nn.Module):
    """Degradation-Confidence Gated Cross-Modal Fusion."""
    def __init__(self, dim, dp_dim=32, sem_dim=128, use_deggate=True, use_semmod=True):
        super().__init__()
        self.use_deggate = use_deggate
        self.use_semmod = use_semmod
        if use_deggate:
            self.dp_a = nn.Conv2d(dp_dim, dim, kernel_size=1)
            self.dp_b = nn.Conv2d(dp_dim, dim, kernel_size=1)
            self.gate_conv = nn.Sequential(
                nn.Conv2d(dim * 4, dim, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(dim, dim * 2, kernel_size=3, padding=1, groups=dim),
                nn.Conv2d(dim * 2, 2, kernel_size=1),
            )
        else:
            self.concat_fuse = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)
        self.sp_mod = SemanticMod(dim, sem_dim) if use_semmod else None
        self.proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

    def forward(self, x_ir, x_vi, dp_ir_grid, dp_vi_grid, sp_tok):
        if self.use_deggate:
            h, w = x_ir.shape[-2:]
            da = F.interpolate(self.dp_a(dp_ir_grid), size=(h, w), mode="bilinear", align_corners=False)
            db = F.interpolate(self.dp_b(dp_vi_grid), size=(h, w), mode="bilinear", align_corners=False)
            logits = self.gate_conv(torch.cat([x_ir, x_vi, da, db], dim=1))
            weights = F.softmax(logits, dim=1)
            w_ir = weights[:, 0:1]
            w_vi = weights[:, 1:2]
            fused = w_ir * x_ir + w_vi * x_vi
        else:
            fused = self.concat_fuse(torch.cat([x_ir, x_vi], dim=1))
        if self.sp_mod is not None:
            fused = self.sp_mod(fused, sp_tok)
        return self.proj(fused)


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1, bias=False),
            nn.PixelUnshuffle(2),
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim // 2, kernel_size=3, padding=1, bias=False),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(dim // 2, dim // 2, kernel_size=3, padding=1, bias=True),
        )

    def forward(self, x):
        return self.body(x)


class DSPFDFNet(nn.Module):
    """
    DSPF-DF: Degradation- & Frequency-Decoupled Dual-Prior Fusion Network.
    Explicitly outputs:
      - 'fusion': calibrated fused image (B, 3, H, W) in [0, 1]
      - 'detail_feat': noise-suppressed high-frequency detail feature F_D (B, 64, H, W) for Stage-2 detection
      - 'base_feat': illumination/structure base feature F_B (B, 64, H, W)
      - 'w_vis': spatial modality blending map (B, 1, H, W)
    """
    def __init__(self, dim=24, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4),
                 dp_dim=32, sem_dim=128, detail_dim=64):
        super().__init__()
        self.deg_enc = SpatialFreqDegradationEncoder(in_chans=3, embed_dim=dp_dim, num_classes=5, group=4)
        self.sem_enc = SemanticPriorEncoder(in_chans=6, embed_dim=sem_dim, group=4)
        self.rectifier = OneStepSemanticRectifier(sem_dim=sem_dim, dp_dim=dp_dim, num_patches=16)

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=3, padding=1, bias=False)

        self.enc1_dpm = SFDPM(dim, dp_dim)
        self.enc1 = nn.Sequential(*[RestormerBlock(dim, heads[0]) for _ in range(num_blocks[0])])
        self.fuse1 = DCGF(dim, dp_dim, sem_dim)

        self.down12 = Downsample(dim)
        self.enc2_dpm = SFDPM(dim * 2, dp_dim)
        self.enc2 = nn.Sequential(*[RestormerBlock(dim * 2, heads[1]) for _ in range(num_blocks[1])])
        self.fuse2 = DCGF(dim * 2, dp_dim, sem_dim)

        self.down23 = Downsample(dim * 2)
        self.enc3_dpm = SFDPM(dim * 4, dp_dim)
        self.enc3 = nn.Sequential(*[RestormerBlock(dim * 4, heads[2]) for _ in range(num_blocks[2])])
        self.fuse3 = DCGF(dim * 4, dp_dim, sem_dim)

        self.down34 = Downsample(dim * 4)
        self.lat_dpm = SFDPM(dim * 8, dp_dim)
        self.latent = nn.Sequential(*[RestormerBlock(dim * 8, heads[3]) for _ in range(num_blocks[3])])
        self.fuse_lat = DCGF(dim * 8, dp_dim, sem_dim)

        self.up43 = Upsample(dim * 8)
        self.red3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=False)
        self.dec3 = nn.Sequential(*[RestormerBlock(dim * 4, heads[2]) for _ in range(num_blocks[2])])

        self.up32 = Upsample(dim * 4)
        self.red2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.Sequential(*[RestormerBlock(dim * 2, heads[1]) for _ in range(num_blocks[1])])

        self.up21 = Upsample(dim * 2)
        self.dec1 = nn.Sequential(*[RestormerBlock(dim * 2, heads[0]) for _ in range(num_blocks[0])])

        self.to_hires = nn.Conv2d(dim * 2, detail_dim, kernel_size=1, bias=False)
        self.shallow_hf_proj = nn.Conv2d(6, detail_dim, kernel_size=3, padding=1, bias=False)

        self.base_branch = nn.Sequential(
            AxialIllumBlock(detail_dim),
            AxialIllumBlock(detail_dim),
        )
        self.detail_branch = nn.Sequential(
            NAFDetailBlock(detail_dim),
            NAFDetailBlock(detail_dim),
        )

        self.weight_head = nn.Conv2d(detail_dim, 1, kernel_size=3, padding=1, bias=True)
        self.base_res = nn.Sequential(
            nn.Conv2d(detail_dim, 32, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1, bias=True),
        )
        self.detail_res = nn.Conv2d(detail_dim, 3, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.weight_head.weight)
        nn.init.zeros_(self.weight_head.bias)

    def _encode_branch(self, x, dp_grid):
        f1 = self.enc1(self.enc1_dpm(self.patch_embed(x), dp_grid))
        f2 = self.enc2(self.enc2_dpm(self.down12(f1), dp_grid))
        f3 = self.enc3(self.enc3_dpm(self.down23(f2), dp_grid))
        f4 = self.latent(self.lat_dpm(self.down34(f3), dp_grid))
        return f1, f2, f3, f4

    def forward(self, lq_ir, lq_vi, gt_ir=None, gt_vi=None):
        dp_ir_grid, dp_ir_tok, dp_ir_vec, deg_logits_ir = self.deg_enc(lq_ir)
        dp_vi_grid, dp_vi_tok, dp_vi_vec, deg_logits_vi = self.deg_enc(lq_vi)

        sp_lq = self.sem_enc(lq_ir, lq_vi)
        sp_hat = self.rectifier(sp_lq, dp_ir_tok, dp_vi_tok)

        sp_gt = None
        if gt_ir is not None and gt_vi is not None:
            with torch.no_grad():
                sp_gt = self.sem_enc(gt_ir, gt_vi)

        ir1, ir2, ir3, ir4 = self._encode_branch(lq_ir, dp_ir_grid)
        vi1, vi2, vi3, vi4 = self._encode_branch(lq_vi, dp_vi_grid)

        fus1 = self.fuse1(ir1, vi1, dp_ir_grid, dp_vi_grid, sp_hat)
        fus2 = self.fuse2(ir2, vi2, dp_ir_grid, dp_vi_grid, sp_hat)
        fus3 = self.fuse3(ir3, vi3, dp_ir_grid, dp_vi_grid, sp_hat)
        fus4 = self.fuse_lat(ir4, vi4, dp_ir_grid, dp_vi_grid, sp_hat)

        d3 = self.dec3(self.red3(torch.cat([self.up43(fus4), fus3], dim=1)))
        d2 = self.dec2(self.red2(torch.cat([self.up32(d3), fus2], dim=1)))
        d1 = self.dec1(torch.cat([self.up21(d2), fus1], dim=1))

        hires = self.to_hires(d1)
        low_part = F.avg_pool2d(F.pad(hires, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        hf_part = hires - low_part

        raw_cat = torch.cat([lq_ir, lq_vi], dim=1)
        raw_hf = raw_cat - F.avg_pool2d(F.pad(raw_cat, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        hf_in = hf_part + self.shallow_hf_proj(raw_hf)

        F_B = self.base_branch(low_part)
        F_D = self.detail_branch(hf_in)  # Explicit Stage-2 interface: (B, 64, H, W)

        w_vis = torch.sigmoid(self.weight_head(F_B))
        base_mix = w_vis * lq_vi + (1.0 - w_vis) * lq_ir
        delta_B = self.base_res(F_B)
        delta_D = self.detail_res(F_D)

        fused = torch.clamp(base_mix + delta_B + delta_D, 0.0, 1.0)
        return {
            "fusion": fused,
            "detail_feat": F_D,
            "base_feat": F_B,
            "w_vis": w_vis,
            "sp_hat": sp_hat,
            "sp_gt": sp_gt,
            "dp_ir_vec": dp_ir_vec,
            "dp_vi_vec": dp_vi_vec,
            "deg_logits_ir": deg_logits_ir,
            "deg_logits_vi": deg_logits_vi,
        }


class DegradationGatedHFInjection(nn.Module):
    """Multi-scale IR/VIS high-frequency extractor gated by spatial degradation priors."""
    def __init__(self, detail_dim=64, dp_dim=32):
        super().__init__()
        self.ir_hf_proj = nn.Sequential(
            nn.Conv2d(6, detail_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
        )
        self.vi_hf_proj = nn.Sequential(
            nn.Conv2d(6, detail_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
        )
        self.dp_proj = nn.Conv2d(dp_dim * 2, detail_dim, kernel_size=1, bias=True)
        self.gate_conv = nn.Sequential(
            nn.Conv2d(detail_dim * 2, detail_dim // 2, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(detail_dim // 2, 2, kernel_size=3, padding=1, bias=True),
        )

    @staticmethod
    def _ms_hf(x):
        l3 = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        l5 = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        return torch.cat([x - l3, l3 - l5], dim=1)

    def forward(self, hf_part, lq_ir, lq_vi, dp_ir_grid, dp_vi_grid):
        h, w = hf_part.shape[-2:]
        dp_up = F.interpolate(
            self.dp_proj(torch.cat([dp_ir_grid, dp_vi_grid], dim=1)),
            size=(h, w), mode="bilinear", align_corners=False,
        )
        gates = torch.sigmoid(self.gate_conv(torch.cat([hf_part, dp_up], dim=1)))
        g_ir, g_vi = gates[:, 0:1], gates[:, 1:2]
        f_ir = self.ir_hf_proj(self._ms_hf(lq_ir))
        f_vi = self.vi_hf_proj(self._ms_hf(lq_vi))
        return hf_part + g_ir * f_ir + g_vi * f_vi


class DSPFDFNetV2(nn.Module):
    """
    DSPF-DF v2: Adds LayerNorm-stabilized semantic rectification, Degradation-Gated Multi-Scale
    High-Frequency Injection (DG-HFI), and Retinex illumination gain in the base reconstruction head.
    Explicit Stage-2 interface: out['detail_feat'] = F_D (B, 64, H, W).
    """
    def __init__(self, dim=32, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4),
                 dp_dim=32, sem_dim=128, detail_dim=64):
        super().__init__()
        self.deg_enc = SpatialFreqDegradationEncoder(in_chans=3, embed_dim=dp_dim, num_classes=5, group=4)
        self.sem_enc = SemanticPriorEncoder(in_chans=6, embed_dim=sem_dim, group=4, use_norm=True)
        self.rectifier = OneStepSemanticRectifier(sem_dim=sem_dim, dp_dim=dp_dim, num_patches=16)

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=3, padding=1, bias=False)

        self.enc1_dpm = SFDPM(dim, dp_dim)
        self.enc1 = nn.Sequential(*[RestormerBlock(dim, heads[0]) for _ in range(num_blocks[0])])
        self.fuse1 = DCGF(dim, dp_dim, sem_dim)

        self.down12 = Downsample(dim)
        self.enc2_dpm = SFDPM(dim * 2, dp_dim)
        self.enc2 = nn.Sequential(*[RestormerBlock(dim * 2, heads[1]) for _ in range(num_blocks[1])])
        self.fuse2 = DCGF(dim * 2, dp_dim, sem_dim)

        self.down23 = Downsample(dim * 2)
        self.enc3_dpm = SFDPM(dim * 4, dp_dim)
        self.enc3 = nn.Sequential(*[RestormerBlock(dim * 4, heads[2]) for _ in range(num_blocks[2])])
        self.fuse3 = DCGF(dim * 4, dp_dim, sem_dim)

        self.down34 = Downsample(dim * 4)
        self.lat_dpm = SFDPM(dim * 8, dp_dim)
        self.latent = nn.Sequential(*[RestormerBlock(dim * 8, heads[3]) for _ in range(num_blocks[3])])
        self.fuse_lat = DCGF(dim * 8, dp_dim, sem_dim)

        self.up43 = Upsample(dim * 8)
        self.red3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=False)
        self.dec3 = nn.Sequential(*[RestormerBlock(dim * 4, heads[2]) for _ in range(num_blocks[2])])

        self.up32 = Upsample(dim * 4)
        self.red2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.Sequential(*[RestormerBlock(dim * 2, heads[1]) for _ in range(num_blocks[1])])

        self.up21 = Upsample(dim * 2)
        self.dec1 = nn.Sequential(*[RestormerBlock(dim * 2, heads[0]) for _ in range(num_blocks[0])])

        self.to_hires = nn.Conv2d(dim * 2, detail_dim, kernel_size=1, bias=False)
        self.dg_hfi = DegradationGatedHFInjection(detail_dim=detail_dim, dp_dim=dp_dim)

        self.base_branch = nn.Sequential(
            AxialIllumBlock(detail_dim),
            AxialIllumBlock(detail_dim),
        )
        self.detail_branch = nn.Sequential(
            NAFDetailBlock(detail_dim),
            NAFDetailBlock(detail_dim),
        )

        self.weight_head = nn.Conv2d(detail_dim, 1, kernel_size=3, padding=1, bias=True)
        self.illum_head = nn.Conv2d(detail_dim, 1, kernel_size=3, padding=1, bias=True)
        self.base_res = nn.Sequential(
            nn.Conv2d(detail_dim, 32, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1, bias=True),
        )
        self.detail_res = nn.Conv2d(detail_dim, 3, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.weight_head.weight)
        nn.init.zeros_(self.weight_head.bias)
        nn.init.zeros_(self.illum_head.weight)
        nn.init.zeros_(self.illum_head.bias)

    def _encode_branch(self, x, dp_grid):
        f1 = self.enc1(self.enc1_dpm(self.patch_embed(x), dp_grid))
        f2 = self.enc2(self.enc2_dpm(self.down12(f1), dp_grid))
        f3 = self.enc3(self.enc3_dpm(self.down23(f2), dp_grid))
        f4 = self.latent(self.lat_dpm(self.down34(f3), dp_grid))
        return f1, f2, f3, f4

    def forward(self, lq_ir, lq_vi, gt_ir=None, gt_vi=None):
        dp_ir_grid, dp_ir_tok, dp_ir_vec, deg_logits_ir = self.deg_enc(lq_ir)
        dp_vi_grid, dp_vi_tok, dp_vi_vec, deg_logits_vi = self.deg_enc(lq_vi)

        sp_lq = self.sem_enc(lq_ir, lq_vi)
        sp_hat = self.rectifier(sp_lq, dp_ir_tok, dp_vi_tok)

        sp_gt = None
        if gt_ir is not None and gt_vi is not None:
            with torch.no_grad():
                sp_gt = self.sem_enc(gt_ir, gt_vi)

        ir1, ir2, ir3, ir4 = self._encode_branch(lq_ir, dp_ir_grid)
        vi1, vi2, vi3, vi4 = self._encode_branch(lq_vi, dp_vi_grid)

        fus1 = self.fuse1(ir1, vi1, dp_ir_grid, dp_vi_grid, sp_hat)
        fus2 = self.fuse2(ir2, vi2, dp_ir_grid, dp_vi_grid, sp_hat)
        fus3 = self.fuse3(ir3, vi3, dp_ir_grid, dp_vi_grid, sp_hat)
        fus4 = self.fuse_lat(ir4, vi4, dp_ir_grid, dp_vi_grid, sp_hat)

        d3 = self.dec3(self.red3(torch.cat([self.up43(fus4), fus3], dim=1)))
        d2 = self.dec2(self.red2(torch.cat([self.up32(d3), fus2], dim=1)))
        d1 = self.dec1(torch.cat([self.up21(d2), fus1], dim=1))

        hires = self.to_hires(d1)
        low_part = F.avg_pool2d(F.pad(hires, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        hf_part = hires - low_part

        hf_in = self.dg_hfi(hf_part, lq_ir, lq_vi, dp_ir_grid, dp_vi_grid)
        F_B = self.base_branch(low_part)
        F_D = self.detail_branch(hf_in)  # Explicit Stage-2 interface: (B, 64, H, W)

        w_vis = torch.sigmoid(self.weight_head(F_B))
        illum_gain = 1.0 + 0.5 * torch.tanh(self.illum_head(F_B))
        base_mix = w_vis * lq_vi + (1.0 - w_vis) * lq_ir
        delta_B = self.base_res(F_B)
        delta_D = self.detail_res(F_D)

        fused = torch.clamp(illum_gain * base_mix + delta_B + delta_D, 0.0, 1.0)
        return {
            "fusion": fused,
            "detail_feat": F_D,
            "base_feat": F_B,
            "delta_d": delta_D,
            "w_vis": w_vis,
            "sp_hat": sp_hat,
            "sp_gt": sp_gt,
            "dp_ir_vec": dp_ir_vec,
            "dp_vi_vec": dp_vi_vec,
            "deg_logits_ir": deg_logits_ir,
            "deg_logits_vi": deg_logits_vi,
        }


class DegradationGatedHFInjectionV4(nn.Module):
    """Bipolar linear high-frequency projection (zero GELU clipping) gated by spatial degradation priors."""
    def __init__(self, detail_dim=64, dp_dim=32):
        super().__init__()
        self.ir_hf_proj = nn.Conv2d(6, detail_dim, kernel_size=3, padding=1, bias=False)
        self.vi_hf_proj = nn.Conv2d(6, detail_dim, kernel_size=3, padding=1, bias=False)
        self.dp_proj = nn.Conv2d(dp_dim * 2, detail_dim, kernel_size=1, bias=True)
        self.gate_conv = nn.Sequential(
            nn.Conv2d(detail_dim * 2, detail_dim // 2, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(detail_dim // 2, 2, kernel_size=3, padding=1, bias=True),
        )

    @staticmethod
    def _ms_hf(x):
        l3 = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
        l5 = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        return torch.cat([x - l3, l3 - l5], dim=1)

    def forward(self, hf_part, lq_ir, lq_vi, dp_ir_grid, dp_vi_grid):
        h, w = hf_part.shape[-2:]
        dp_up = F.interpolate(
            self.dp_proj(torch.cat([dp_ir_grid, dp_vi_grid], dim=1)),
            size=(h, w), mode="bilinear", align_corners=False,
        )
        gates = torch.sigmoid(self.gate_conv(torch.cat([hf_part, dp_up], dim=1)))
        g_ir, g_vi = gates[:, 0:1], gates[:, 1:2]
        f_ir = self.ir_hf_proj(self._ms_hf(lq_ir))
        f_vi = self.vi_hf_proj(self._ms_hf(lq_vi))
        return hf_part + g_ir * f_ir + g_vi * f_vi


class AnisotropicStripeGate(nn.Module):
    """Degradation-gated anisotropic column/row fixed-pattern IR stripe rectifier (resolution-invariant)."""
    def __init__(self, dp_dim=32):
        super().__init__()
        self.global_gate = nn.Sequential(
            nn.Linear(dp_dim + 9, dp_dim),
            nn.GELU(),
            nn.Linear(dp_dim, 2),
        )
        nn.init.zeros_(self.global_gate[-1].weight)
        nn.init.constant_(self.global_gate[-1].bias, -2.5)

        self.col_est = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=(7, 1), padding=(3, 0), bias=True),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=(1, 5), padding=(0, 2), bias=True),
            nn.GELU(),
            nn.Conv2d(16, 3, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.col_est[-1].weight)
        nn.init.zeros_(self.col_est[-1].bias)

        self.row_est = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=(1, 7), padding=(0, 3), bias=True),
            nn.GELU(),
            nn.Conv2d(16, 16, kernel_size=(5, 1), padding=(2, 0), bias=True),
            nn.GELU(),
            nn.Conv2d(16, 3, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.row_est[-1].weight)
        nn.init.zeros_(self.row_est[-1].bias)

    @staticmethod
    def _col_hp(x, k=9):
        pad = (k - 1) // 2
        cm = x.mean(dim=2, keepdim=True)
        cm_sm = F.avg_pool2d(F.pad(cm, (pad, pad, 0, 0), mode="reflect"), kernel_size=(1, k), stride=1)
        return (cm - cm_sm).expand_as(x)

    @staticmethod
    def _row_hp(x, k=9):
        pad = (k - 1) // 2
        rm = x.mean(dim=3, keepdim=True)
        rm_sm = F.avg_pool2d(F.pad(rm, (0, 0, pad, pad), mode="reflect"), kernel_size=(k, 1), stride=1)
        return (rm - rm_sm).expand_as(x)

    def forward(self, lq_ir, dp_ir_vec, deg_logits_ir):
        c_hp = self._col_hp(lq_ir, k=9)
        r_hp = self._row_hp(lq_ir, k=9)
        c_e = c_hp.abs().mean(dim=(1, 2, 3)).unsqueeze(-1)
        r_e = r_hp.abs().mean(dim=(1, 2, 3)).unsqueeze(-1)
        dx_e = (lq_ir[:, :, :, 1:] - lq_ir[:, :, :, :-1]).abs().mean(dim=(1, 2, 3)).unsqueeze(-1) + 1e-4
        dy_e = (lq_ir[:, :, 1:, :] - lq_ir[:, :, :-1, :]).abs().mean(dim=(1, 2, 3)).unsqueeze(-1) + 1e-4
        c_ratio = c_e / dx_e
        r_ratio = r_e / dy_e

        cue = torch.cat([dp_ir_vec, deg_logits_ir, c_e, r_e, c_ratio, r_ratio], dim=-1)
        g = torch.sigmoid(self.global_gate(cue))
        s_col = g[:, 0].view(-1, 1, 1, 1) * (c_hp + self.col_est(torch.cat([lq_ir, c_hp], dim=1)))
        s_row = g[:, 1].view(-1, 1, 1, 1) * (r_hp + self.row_est(torch.cat([lq_ir, r_hp], dim=1)))
        stripe_res = s_col + s_row
        ir_rect = torch.clamp(lq_ir - stripe_res, 0.0, 1.0)
        return ir_rect, stripe_res


class PlainConcatFuse(nn.Module):
    """Ablation replacement for DCGF: plain 1x1 conv fusion without degradation/semantic modulation."""
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=False)

    def forward(self, x_ir, x_vi, dp_ir_grid, dp_vi_grid, sp_tok):
        return self.proj(torch.cat([x_ir, x_vi], dim=1))


class DSPFDFNetV4(nn.Module):
    """
    DSPF-DF v4 / v5:
      - Optional AnisotropicStripeGate (use_stripe_gate=True for v5) to suppress column/row IR fixed-pattern stripes.
      - Bipolar linear DG-HFI v4 (no GELU truncation of negative edge lobes) & Retinex illumination anchoring.
      - 3-block NAFDetailBlock detail branch exporting explicit Stage-2 F_D (B, 64, H, W).
      - Zero-mean orthogonal high-pass projection on delta_D (zero DC gray wash).
      - Backward-compatible single-variable ablation flags: use_sfdpm, use_rectifier, use_dghfi_retinex, use_dghfi, use_retinex, use_dcgf, use_stripe_gate.
    """
    def __init__(self, dim=32, num_blocks=(1, 2, 2, 2), heads=(1, 2, 4, 4),
                 dp_dim=32, sem_dim=128, detail_dim=64,
                 use_sfdpm=True, use_rectifier=True, use_dghfi_retinex=True,
                 use_stripe_gate=False, use_dghfi=None, use_retinex=None, use_dcgf=True,
                 use_deggate=True, use_semmod=True, use_freq_decouple=True):
        super().__init__()
        self.use_sfdpm = use_sfdpm
        self.use_rectifier = use_rectifier
        self.use_dghfi = use_dghfi_retinex if use_dghfi is None else use_dghfi
        self.use_retinex = use_dghfi_retinex if use_retinex is None else use_retinex
        self.use_dghfi_retinex = self.use_dghfi or self.use_retinex
        self.use_dcgf = use_dcgf
        self.use_deggate = use_deggate
        self.use_semmod = use_semmod
        self.use_freq_decouple = use_freq_decouple
        self.use_stripe_gate = use_stripe_gate

        self.deg_enc = SpatialFreqDegradationEncoder(in_chans=3, embed_dim=dp_dim, num_classes=5, group=4)
        self.sem_enc = SemanticPriorEncoder(in_chans=6, embed_dim=sem_dim, group=4, use_norm=True)
        self.rectifier = OneStepSemanticRectifier(sem_dim=sem_dim, dp_dim=dp_dim, num_patches=16) if use_rectifier else None
        if use_stripe_gate:
            self.stripe_gate = AnisotropicStripeGate(dp_dim=dp_dim)
        else:
            self.stripe_gate = None

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=3, padding=1, bias=False)

        self.enc1_dpm = SFDPM(dim, dp_dim) if use_sfdpm else None
        self.enc1 = nn.Sequential(*[RestormerBlock(dim, heads[0]) for _ in range(num_blocks[0])])
        self.fuse1 = DCGF(dim, dp_dim, sem_dim, use_deggate=use_deggate, use_semmod=use_semmod) if use_dcgf else PlainConcatFuse(dim)

        self.down12 = Downsample(dim)
        self.enc2_dpm = SFDPM(dim * 2, dp_dim) if use_sfdpm else None
        self.enc2 = nn.Sequential(*[RestormerBlock(dim * 2, heads[1]) for _ in range(num_blocks[1])])
        self.fuse2 = DCGF(dim * 2, dp_dim, sem_dim, use_deggate=use_deggate, use_semmod=use_semmod) if use_dcgf else PlainConcatFuse(dim * 2)

        self.down23 = Downsample(dim * 2)
        self.enc3_dpm = SFDPM(dim * 4, dp_dim) if use_sfdpm else None
        self.enc3 = nn.Sequential(*[RestormerBlock(dim * 4, heads[2]) for _ in range(num_blocks[2])])
        self.fuse3 = DCGF(dim * 4, dp_dim, sem_dim, use_deggate=use_deggate, use_semmod=use_semmod) if use_dcgf else PlainConcatFuse(dim * 4)

        self.down34 = Downsample(dim * 4)
        self.lat_dpm = SFDPM(dim * 8, dp_dim) if use_sfdpm else None
        self.latent = nn.Sequential(*[RestormerBlock(dim * 8, heads[3]) for _ in range(num_blocks[3])])
        self.fuse_lat = DCGF(dim * 8, dp_dim, sem_dim, use_deggate=use_deggate, use_semmod=use_semmod) if use_dcgf else PlainConcatFuse(dim * 8)

        self.up43 = Upsample(dim * 8)
        self.red3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=False)
        self.dec3 = nn.Sequential(*[RestormerBlock(dim * 4, heads[2]) for _ in range(num_blocks[2])])

        self.up32 = Upsample(dim * 4)
        self.red2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=False)
        self.dec2 = nn.Sequential(*[RestormerBlock(dim * 2, heads[1]) for _ in range(num_blocks[1])])

        self.up21 = Upsample(dim * 2)
        self.dec1 = nn.Sequential(*[RestormerBlock(dim * 2, heads[0]) for _ in range(num_blocks[0])])

        self.to_hires = nn.Conv2d(dim * 2, detail_dim, kernel_size=1, bias=False)
        if self.use_dghfi:
            self.dg_hfi = DegradationGatedHFInjectionV4(detail_dim=detail_dim, dp_dim=dp_dim)
            self.shallow_hf_proj = None
        else:
            self.dg_hfi = None
            self.shallow_hf_proj = nn.Conv2d(6, detail_dim, kernel_size=3, padding=1, bias=False)

        self.base_branch = nn.Sequential(
            AxialIllumBlock(detail_dim),
            AxialIllumBlock(detail_dim),
        )
        self.detail_branch = nn.Sequential(
            NAFDetailBlock(detail_dim),
            NAFDetailBlock(detail_dim),
            NAFDetailBlock(detail_dim),
        )

        self.weight_head = nn.Conv2d(detail_dim, 1, kernel_size=3, padding=1, bias=True)
        if self.use_retinex:
            self.illum_head = nn.Conv2d(detail_dim, 1, kernel_size=3, padding=1, bias=True)
            nn.init.zeros_(self.illum_head.weight)
            nn.init.zeros_(self.illum_head.bias)
        else:
            self.illum_head = None
        self.base_res = nn.Sequential(
            nn.Conv2d(detail_dim, 32, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1, bias=True),
        )
        self.detail_res = nn.Conv2d(detail_dim, 3, kernel_size=3, padding=1, bias=True)
        nn.init.zeros_(self.weight_head.weight)
        nn.init.zeros_(self.weight_head.bias)
        nn.init.zeros_(self.base_res[-1].weight)
        nn.init.zeros_(self.base_res[-1].bias)

    def _encode_branch(self, x, dp_grid):
        x1 = self.patch_embed(x)
        f1 = self.enc1(self.enc1_dpm(x1, dp_grid) if self.use_sfdpm else x1)
        d12 = self.down12(f1)
        f2 = self.enc2(self.enc2_dpm(d12, dp_grid) if self.use_sfdpm else d12)
        d23 = self.down23(f2)
        f3 = self.enc3(self.enc3_dpm(d23, dp_grid) if self.use_sfdpm else d23)
        d34 = self.down34(f3)
        f4 = self.latent(self.lat_dpm(d34, dp_grid) if self.use_sfdpm else d34)
        return f1, f2, f3, f4

    def forward(self, lq_ir, lq_vi, gt_ir=None, gt_vi=None):
        dp_ir_grid, dp_ir_tok, dp_ir_vec, deg_logits_ir = self.deg_enc(lq_ir)
        dp_vi_grid, dp_vi_tok, dp_vi_vec, deg_logits_vi = self.deg_enc(lq_vi)

        if self.use_stripe_gate:
            ir_in, stripe_res = self.stripe_gate(lq_ir, dp_ir_vec, deg_logits_ir)
        else:
            ir_in, stripe_res = lq_ir, None

        sp_lq = self.sem_enc(ir_in, lq_vi)
        if self.use_rectifier:
            sp_hat = self.rectifier(sp_lq, dp_ir_tok, dp_vi_tok)
            sp_gt = None
            if gt_ir is not None and gt_vi is not None:
                with torch.no_grad():
                    sp_gt = self.sem_enc(gt_ir, gt_vi)
        else:
            sp_hat = sp_lq
            sp_gt = None

        ir1, ir2, ir3, ir4 = self._encode_branch(ir_in, dp_ir_grid)
        vi1, vi2, vi3, vi4 = self._encode_branch(lq_vi, dp_vi_grid)

        fus1 = self.fuse1(ir1, vi1, dp_ir_grid, dp_vi_grid, sp_hat)
        fus2 = self.fuse2(ir2, vi2, dp_ir_grid, dp_vi_grid, sp_hat)
        fus3 = self.fuse3(ir3, vi3, dp_ir_grid, dp_vi_grid, sp_hat)
        fus4 = self.fuse_lat(ir4, vi4, dp_ir_grid, dp_vi_grid, sp_hat)

        d3 = self.dec3(self.red3(torch.cat([self.up43(fus4), fus3], dim=1)))
        d2 = self.dec2(self.red2(torch.cat([self.up32(d3), fus2], dim=1)))
        d1 = self.dec1(torch.cat([self.up21(d2), fus1], dim=1))

        hires = self.to_hires(d1)
        if self.use_freq_decouple:
            low_part = F.avg_pool2d(F.pad(hires, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
            hf_part = hires - low_part

            if self.use_dghfi:
                hf_in = self.dg_hfi(hf_part, ir_in, lq_vi, dp_ir_grid, dp_vi_grid)
            else:
                raw_cat = torch.cat([ir_in, lq_vi], dim=1)
                raw_hf = raw_cat - F.avg_pool2d(F.pad(raw_cat, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1)
                hf_in = hf_part + self.shallow_hf_proj(raw_hf)

            F_B = self.base_branch(low_part)
            F_D = self.detail_branch(hf_in)  # Explicit Stage-2 interface: (B, 64, H, W)

            w_vis = torch.sigmoid(self.weight_head(F_B))
            illum_gain = torch.exp(0.8 * torch.tanh(self.illum_head(F_B))) if self.use_retinex else 1.0
            base_mix = w_vis * lq_vi + (1.0 - w_vis) * ir_in
            delta_B = 0.35 * torch.tanh(self.base_res(F_B))
            raw_d = self.detail_res(F_D)
            delta_D = raw_d - F.avg_pool2d(F.pad(raw_d, (2, 2, 2, 2), mode="reflect"), kernel_size=5, stride=1)
        else:
            if self.use_dghfi:
                feat_in = self.dg_hfi(hires, ir_in, lq_vi, dp_ir_grid, dp_vi_grid)
            else:
                raw_cat = torch.cat([ir_in, lq_vi], dim=1)
                feat_in = hires + self.shallow_hf_proj(raw_cat)

            F_coupled = self.detail_branch(self.base_branch(feat_in))
            F_B = F_coupled
            F_D = F_coupled

            w_vis = torch.sigmoid(self.weight_head(F_coupled))
            illum_gain = torch.exp(0.8 * torch.tanh(self.illum_head(F_coupled))) if self.use_retinex else 1.0
            base_mix = w_vis * lq_vi + (1.0 - w_vis) * ir_in
            delta_B = 0.35 * torch.tanh(self.base_res(F_coupled))
            delta_D = self.detail_res(F_coupled)

        fused = torch.clamp(illum_gain * base_mix + delta_B + delta_D, 0.0, 1.0)
        return {
            "fusion": fused,
            "detail_feat": F_D,
            "base_feat": F_B,
            "delta_d": delta_D,
            "w_vis": w_vis,
            "ir_rect": ir_in if self.use_stripe_gate else None,
            "stripe_res": stripe_res,
            "sp_hat": sp_hat,
            "sp_gt": sp_gt,
            "dp_ir_vec": dp_ir_vec,
            "dp_vi_vec": dp_vi_vec,
            "deg_logits_ir": deg_logits_ir,
            "deg_logits_vi": deg_logits_vi,
        }
