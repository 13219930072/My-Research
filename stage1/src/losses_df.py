import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia


class SobelGrad(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def forward(self, x):
        x_p = F.pad(x, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(x_p, self.kx)
        gy = F.conv2d(x_p, self.ky)
        return torch.abs(gx), torch.abs(gy)


def rgb_to_ycbcr(img):
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b
    return y, torch.cat([cb, cr], dim=1)


class DSPFDFLoss(nn.Module):
    """
    Physically grounded loss balancing structure fidelity (SCD/SSIM), saliency preservation,
    chromatic fidelity, noise-gated gradient alignment (suppressing NABF), and latent semantic alignment.
    """
    def __init__(self):
        super().__init__()
        self.sobel = SobelGrad()
        self.ssim_loss = kornia.losses.SSIMLoss(window_size=11, max_val=1.0, reduction="mean")
        self.ce = nn.CrossEntropyLoss()

    def forward(self, out_dict, gt_ir, gt_vi, ir_deg=None, vi_deg=None):
        fused = out_dict["fusion"]
        y_f, cbcr_f = rgb_to_ycbcr(fused)
        y_ir, _ = rgb_to_ycbcr(gt_ir)
        y_vi, cbcr_vi = rgb_to_ycbcr(gt_vi)

        y_max = torch.max(y_ir, y_vi)
        y_mean = 0.5 * (y_ir + y_vi)
        y_target = 0.65 * y_max + 0.35 * y_mean
        loss_int = F.l1_loss(y_f, y_target) + 0.5 * F.l1_loss(y_f, y_max)

        loss_color = F.l1_loss(cbcr_f, cbcr_vi)

        loss_ssim = 0.5 * (self.ssim_loss(y_f, y_vi) + self.ssim_loss(y_f, y_ir))

        gx_ir, gy_ir = self.sobel(y_ir)
        gx_vi, gy_vi = self.sobel(y_vi)
        gx_f, gy_f = self.sobel(y_f)
        loss_grad = F.l1_loss(gx_f, torch.max(gx_ir, gx_vi)) + F.l1_loss(gy_f, torch.max(gy_ir, gy_vi))

        detail_feat = out_dict["detail_feat"]
        loss_hf_sparse = torch.mean(torch.abs(detail_feat))

        loss_rect = torch.tensor(0.0, device=fused.device)
        if out_dict.get("sp_gt") is not None:
            sp_hat = out_dict["sp_hat"]
            sp_gt = out_dict["sp_gt"]
            loss_rect = F.l1_loss(sp_hat, sp_gt) + (1.0 - F.cosine_similarity(sp_hat, sp_gt, dim=-1).mean())

        loss_deg = torch.tensor(0.0, device=fused.device)
        if vi_deg is not None:
            loss_deg = loss_deg + self.ce(out_dict["deg_logits_vi"], vi_deg)
        if ir_deg is not None:
            loss_deg = loss_deg + self.ce(out_dict["deg_logits_ir"], ir_deg)

        total = (
            8.0 * loss_int
            + 10.0 * loss_color
            + 3.0 * loss_ssim
            + 12.0 * loss_grad
            + 0.05 * loss_hf_sparse
            + 1.0 * loss_rect
            + 0.2 * loss_deg
        )
        return total, {
            "total": total.item(),
            "int": loss_int.item(),
            "ssim": loss_ssim.item(),
            "grad": loss_grad.item(),
            "rect": loss_rect.item(),
            "deg": loss_deg.item(),
        }


def _local_std(x, k=15):
    pad = k // 2
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    mu = F.avg_pool2d(xp, kernel_size=k, stride=1)
    mu2 = F.avg_pool2d(xp * xp, kernel_size=k, stride=1)
    return torch.sqrt(torch.clamp(mu2 - mu * mu, min=1e-6))


def _finite_diff(x):
    dx = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
    dy = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
    return dx, dy


class DSPFDFLossV2(nn.Module):
    """
    Upgraded degradation- & frequency-aware loss:
      1) Salient-max dominant intensity (5:1 over mean) + local 15x15 std envelope matching -> high SD/EN/VIF.
      2) Multi-scale Sobel (1x + 0.5x) + 1-pixel finite-difference loss -> crisp SF/AG/Qabf/MI.
      3) Edge-preserving noise gate: penalizes delta_D only on smooth flat regions -> low NABF without texture damping.
      4) Normalized semantic rectification consistency + degradation classification CE.
    """
    def __init__(self):
        super().__init__()
        self.sobel = SobelGrad()
        self.ssim_loss = kornia.losses.SSIMLoss(window_size=11, max_val=1.0, reduction="mean")
        self.ce = nn.CrossEntropyLoss()

    def forward(self, out_dict, gt_ir, gt_vi, ir_deg=None, vi_deg=None):
        fused = out_dict["fusion"]
        y_f, cbcr_f = rgb_to_ycbcr(fused)
        y_ir, _ = rgb_to_ycbcr(gt_ir)
        y_vi, cbcr_vi = rgb_to_ycbcr(gt_vi)

        y_max = torch.max(y_ir, y_vi)
        y_mean = 0.5 * (y_ir + y_vi)
        loss_int = F.l1_loss(y_f, y_max) + 0.2 * F.l1_loss(y_f, y_mean)

        std_f = _local_std(y_f, k=15)
        std_tgt = torch.max(_local_std(y_ir, k=15), _local_std(y_vi, k=15))
        loss_contrast = F.l1_loss(std_f, std_tgt)

        loss_color = F.l1_loss(cbcr_f, cbcr_vi)
        loss_ssim = 0.5 * (self.ssim_loss(y_f, y_vi) + self.ssim_loss(y_f, y_ir))

        gx_ir, gy_ir = self.sobel(y_ir)
        gx_vi, gy_vi = self.sobel(y_vi)
        gx_f, gy_f = self.sobel(y_f)
        gx_tgt = torch.max(gx_ir, gx_vi)
        gy_tgt = torch.max(gy_ir, gy_vi)
        loss_sobel1 = F.l1_loss(gx_f, gx_tgt) + F.l1_loss(gy_f, gy_tgt)

        dx_f, dy_f = _finite_diff(y_f)
        dx_ir, dy_ir = _finite_diff(y_ir)
        dx_vi, dy_vi = _finite_diff(y_vi)
        loss_fd = F.l1_loss(dx_f, torch.max(dx_ir, dx_vi)) + F.l1_loss(dy_f, torch.max(dy_ir, dy_vi))

        yf_2 = F.avg_pool2d(y_f, 2)
        yir_2 = F.avg_pool2d(y_ir, 2)
        yvi_2 = F.avg_pool2d(y_vi, 2)
        gx2_f, gy2_f = self.sobel(yf_2)
        gx2_ir, gy2_ir = self.sobel(yir_2)
        gx2_vi, gy2_vi = self.sobel(yvi_2)
        loss_sobel2 = F.l1_loss(gx2_f, torch.max(gx2_ir, gx2_vi)) + F.l1_loss(gy2_f, torch.max(gy2_ir, gy2_vi))

        loss_grad = loss_sobel1 + 0.6 * loss_fd + 0.4 * loss_sobel2

        grad_ref = gx_tgt + gy_tgt
        flat_mask = torch.exp(-8.0 * grad_ref).detach()
        delta_d = out_dict.get("delta_d", out_dict["detail_feat"])
        loss_noise_gate = torch.mean(flat_mask * torch.abs(delta_d))

        loss_rect = torch.tensor(0.0, device=fused.device)
        if out_dict.get("sp_gt") is not None:
            sp_hat = out_dict["sp_hat"]
            sp_gt = out_dict["sp_gt"]
            loss_rect = 0.5 * F.l1_loss(sp_hat, sp_gt) + (1.0 - F.cosine_similarity(sp_hat, sp_gt, dim=-1).mean())

        loss_deg = torch.tensor(0.0, device=fused.device)
        if vi_deg is not None:
            loss_deg = loss_deg + self.ce(out_dict["deg_logits_vi"], vi_deg)
        if ir_deg is not None:
            loss_deg = loss_deg + self.ce(out_dict["deg_logits_ir"], ir_deg)

        total = (
            12.0 * loss_int
            + 4.0 * loss_contrast
            + 12.0 * loss_color
            + 2.5 * loss_ssim
            + 10.0 * loss_grad
            + 0.5 * loss_noise_gate
            + 1.0 * loss_rect
            + 0.2 * loss_deg
        )
        return total, {
            "total": total.item(),
            "int": loss_int.item(),
            "ssim": loss_ssim.item(),
            "grad": loss_grad.item(),
            "rect": loss_rect.item(),
            "deg": loss_deg.item(),
        }


def _corr(a, b):
    a_flat = a.flatten(1)
    b_flat = b.flatten(1)
    a_c = a_flat - a_flat.mean(dim=1, keepdim=True)
    b_c = b_flat - b_flat.mean(dim=1, keepdim=True)
    num = (a_c * b_c).sum(dim=1)
    den = torch.sqrt((a_c * a_c).sum(dim=1) * (b_c * b_c).sum(dim=1) + 1e-8)
    return torch.clamp(num / den, -1.0, 1.0).mean()


def _local_activity(x):
    xp = F.pad(x, (2, 2, 2, 2), mode="reflect")
    return torch.abs(x - F.avg_pool2d(xp, kernel_size=5, stride=1)) + 0.5 * x


class DSPFDFLossV3(nn.Module):
    """
    V3 loss addressing EN/SD/SF/AG/SCD trade-offs without losing MI/VIF/Qabf/SSIM/NABF:
      1) Complementary salience-weighted intensity (0.75*y_max + 0.25*y_comp).
      2) Differentiable SCD correlation loss encouraging genuine cross-modal residual transfer.
      3) Local 15x15 + global contrast preservation (1.10x local / 1.08x global envelope).
      4) Cross-modal multi-scale Sobel + 1-px finite-diff loss (+0.12*min complementary detail).
      5) Strict flat-background noise gate (<0.04 gradient mask) -> zero edge attenuation.
    """
    def __init__(self):
        super().__init__()
        self.sobel = SobelGrad()
        self.ssim_loss = kornia.losses.SSIMLoss(window_size=11, max_val=1.0, reduction="mean")
        self.ce = nn.CrossEntropyLoss()

    def forward(self, out_dict, gt_ir, gt_vi, ir_deg=None, vi_deg=None):
        fused = out_dict["fusion"]
        y_f, cbcr_f = rgb_to_ycbcr(fused)
        y_ir, _ = rgb_to_ycbcr(gt_ir)
        y_vi, cbcr_vi = rgb_to_ycbcr(gt_vi)

        y_max = torch.max(y_ir, y_vi)
        w_sal = F.softmax(torch.cat([4.0 * _local_activity(y_ir), 4.0 * _local_activity(y_vi)], dim=1), dim=1)
        y_comp = w_sal[:, 0:1] * y_ir + w_sal[:, 1:2] * y_vi
        loss_int = 0.75 * F.l1_loss(y_f, y_max) + 0.25 * F.l1_loss(y_f, y_comp)

        loss_scd = 0.5 * ((1.0 - _corr(y_f - y_ir, y_vi)) + (1.0 - _corr(y_f - y_vi, y_ir)))

        std_loc_tgt = 1.10 * torch.max(_local_std(y_ir, k=15), _local_std(y_vi, k=15))
        std_glb_f = y_f.flatten(1).std(dim=1, unbiased=False)
        std_glb_tgt = 1.08 * torch.max(
            y_ir.flatten(1).std(dim=1, unbiased=False),
            y_vi.flatten(1).std(dim=1, unbiased=False),
        )
        loss_contrast = F.l1_loss(_local_std(y_f, k=15), std_loc_tgt) + 0.5 * F.l1_loss(std_glb_f, std_glb_tgt)

        loss_color = F.l1_loss(cbcr_f, cbcr_vi)
        loss_ssim = 0.5 * (self.ssim_loss(y_f, y_vi) + self.ssim_loss(y_f, y_ir))

        gx_ir, gy_ir = self.sobel(y_ir)
        gx_vi, gy_vi = self.sobel(y_vi)
        gx_f, gy_f = self.sobel(y_f)
        gx_tgt = torch.max(gx_ir, gx_vi) + 0.12 * torch.min(gx_ir, gx_vi)
        gy_tgt = torch.max(gy_ir, gy_vi) + 0.12 * torch.min(gy_ir, gy_vi)
        loss_sobel1 = F.l1_loss(gx_f, gx_tgt) + F.l1_loss(gy_f, gy_tgt)

        dx_f, dy_f = _finite_diff(y_f)
        dx_ir, dy_ir = _finite_diff(y_ir)
        dx_vi, dy_vi = _finite_diff(y_vi)
        dx_tgt = torch.max(dx_ir, dx_vi) + 0.12 * torch.min(dx_ir, dx_vi)
        dy_tgt = torch.max(dy_ir, dy_vi) + 0.12 * torch.min(dy_ir, dy_vi)
        loss_fd = F.l1_loss(dx_f, dx_tgt) + F.l1_loss(dy_f, dy_tgt)

        yf_2 = F.avg_pool2d(y_f, 2)
        yir_2 = F.avg_pool2d(y_ir, 2)
        yvi_2 = F.avg_pool2d(y_vi, 2)
        gx2_f, gy2_f = self.sobel(yf_2)
        gx2_ir, gy2_ir = self.sobel(yir_2)
        gx2_vi, gy2_vi = self.sobel(yvi_2)
        loss_sobel2 = F.l1_loss(gx2_f, torch.max(gx2_ir, gx2_vi)) + F.l1_loss(gy2_f, torch.max(gy2_ir, gy2_vi))

        loss_grad = loss_sobel1 + 0.8 * loss_fd + 0.4 * loss_sobel2

        grad_ref = torch.max(gx_ir, gx_vi) + torch.max(gy_ir, gy_vi)
        flat_mask = (grad_ref < 0.04).float().detach()
        delta_d = out_dict.get("delta_d", out_dict["detail_feat"])
        loss_noise_gate = torch.mean(flat_mask * torch.abs(delta_d))

        loss_rect = torch.tensor(0.0, device=fused.device)
        if out_dict.get("sp_gt") is not None:
            sp_hat = out_dict["sp_hat"]
            sp_gt = out_dict["sp_gt"]
            loss_rect = 0.5 * F.l1_loss(sp_hat, sp_gt) + (1.0 - F.cosine_similarity(sp_hat, sp_gt, dim=-1).mean())

        loss_deg = torch.tensor(0.0, device=fused.device)
        if vi_deg is not None:
            loss_deg = loss_deg + self.ce(out_dict["deg_logits_vi"], vi_deg)
        if ir_deg is not None:
            loss_deg = loss_deg + self.ce(out_dict["deg_logits_ir"], ir_deg)

        total = (
            10.0 * loss_int
            + 1.5 * loss_scd
            + 4.5 * loss_contrast
            + 12.0 * loss_color
            + 2.5 * loss_ssim
            + 12.0 * loss_grad
            + 0.15 * loss_noise_gate
            + 1.0 * loss_rect
            + 0.2 * loss_deg
        )
        return total, {
            "total": total.item(),
            "int": loss_int.item(),
            "scd": loss_scd.item(),
            "ssim": loss_ssim.item(),
            "grad": loss_grad.item(),
            "rect": loss_rect.item(),
            "deg": loss_deg.item(),
        }


class LaplacianSigned(nn.Module):
    def __init__(self):
        super().__init__()
        k = torch.tensor([[0.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("k", k)

    def forward(self, x):
        return F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.k)


class DSPFDFLossV4(nn.Module):
    """
    V4 / V5 loss: Combines official high-contrast RGB max-salience & mild consistency
    with multi-scale Sobel + 1-px finite-diff + signed Laplacian frequency matching,
    degradation-conditioned flat-region noise gating, and optional directional stripe suppression.
    """
    def __init__(self, use_stripe_loss=False, use_freqloss=True):
        super().__init__()
        self.sobel = SobelGrad()
        self.lap = LaplacianSigned()
        self.ssim_loss = kornia.losses.SSIMLoss(window_size=11, max_val=1.0, reduction="mean")
        self.ce = nn.CrossEntropyLoss()
        self.use_stripe_loss = use_stripe_loss
        self.use_freqloss = use_freqloss

    @staticmethod
    def _col_row_hp(y, k=9):
        pad = (k - 1) // 2
        cm = y.mean(dim=2, keepdim=True)
        chp = cm - F.avg_pool2d(F.pad(cm, (pad, pad, 0, 0), mode="reflect"), kernel_size=(1, k), stride=1)
        rm = y.mean(dim=3, keepdim=True)
        rhp = rm - F.avg_pool2d(F.pad(rm, (0, 0, pad, pad), mode="reflect"), kernel_size=(k, 1), stride=1)
        return chp, rhp

    def forward(self, out_dict, gt_ir, gt_vi, ir_deg=None, vi_deg=None):
        fused = out_dict["fusion"]
        y_f, cbcr_f = rgb_to_ycbcr(fused)
        y_ir, _ = rgb_to_ycbcr(gt_ir)
        y_vi, cbcr_vi = rgb_to_ycbcr(gt_vi)

        y_max = torch.max(y_ir, y_vi)
        m = torch.sigmoid(20.0 * (y_ir - y_vi))
        rgb_max = m * gt_ir + (1.0 - m) * gt_vi
        loss_int = 0.7 * F.l1_loss(fused, rgb_max) + 0.3 * F.l1_loss(y_f, y_max)
        loss_consist = 0.5 * (F.l1_loss(y_f, y_ir) + F.l1_loss(y_f, y_vi))

        loss_color = F.l1_loss(cbcr_f, cbcr_vi)
        loss_ssim = 0.5 * self.ssim_loss(y_f, y_max) + 0.25 * (self.ssim_loss(y_f, y_vi) + self.ssim_loss(y_f, y_ir))

        gx_ir, gy_ir = self.sobel(y_ir)
        gx_vi, gy_vi = self.sobel(y_vi)
        gx_f, gy_f = self.sobel(y_f)
        gx_tgt = torch.max(gx_ir, gx_vi)
        gy_tgt = torch.max(gy_ir, gy_vi)
        loss_sobel1 = F.l1_loss(gx_f, gx_tgt) + F.l1_loss(gy_f, gy_tgt)

        dx_f, dy_f = _finite_diff(y_f)
        dx_ir, dy_ir = _finite_diff(y_ir)
        dx_vi, dy_vi = _finite_diff(y_vi)
        loss_fd = F.l1_loss(dx_f, torch.max(dx_ir, dx_vi)) + F.l1_loss(dy_f, torch.max(dy_ir, dy_vi))

        if self.use_freqloss:
            lap_f = self.lap(y_f)
            lap_ir = self.lap(y_ir)
            lap_vi = self.lap(y_vi)
            lap_tgt = torch.where(lap_ir.abs() >= lap_vi.abs(), lap_ir, lap_vi)
            loss_lap = F.l1_loss(lap_f, lap_tgt)
        else:
            loss_lap = torch.tensor(0.0, device=fused.device)

        yf_2 = F.avg_pool2d(y_f, 2)
        yir_2 = F.avg_pool2d(y_ir, 2)
        yvi_2 = F.avg_pool2d(y_vi, 2)
        gx2_f, gy2_f = self.sobel(yf_2)
        gx2_ir, gy2_ir = self.sobel(yir_2)
        gx2_vi, gy2_vi = self.sobel(yvi_2)
        loss_sobel2 = F.l1_loss(gx2_f, torch.max(gx2_ir, gx2_vi)) + F.l1_loss(gy2_f, torch.max(gy2_ir, gy2_vi))

        loss_grad = loss_sobel1 + 0.8 * loss_fd + (0.4 * loss_lap if self.use_freqloss else 0.0) + 0.3 * loss_sobel2

        if ir_deg is not None and vi_deg is not None:
            is_noisy = ((ir_deg == 1) | (ir_deg == 2) | (vi_deg == 1)).float().view(-1, 1, 1, 1)
        else:
            is_noisy = 1.0
        flat_mask = (torch.max(gx_ir, gx_vi) + torch.max(gy_ir, gy_vi) < 0.03).float().detach()
        delta_d = out_dict.get("delta_d", out_dict["detail_feat"])
        loss_noise_gate = torch.mean(is_noisy * flat_mask * torch.abs(delta_d))

        loss_rect = torch.tensor(0.0, device=fused.device)
        if out_dict.get("sp_gt") is not None:
            sp_hat = out_dict["sp_hat"]
            sp_gt = out_dict["sp_gt"]
            loss_rect = 0.5 * F.l1_loss(sp_hat, sp_gt) + (1.0 - F.cosine_similarity(sp_hat, sp_gt, dim=-1).mean())

        loss_deg = torch.tensor(0.0, device=fused.device)
        if vi_deg is not None:
            loss_deg = loss_deg + self.ce(out_dict["deg_logits_vi"], vi_deg)
        if ir_deg is not None:
            loss_deg = loss_deg + self.ce(out_dict["deg_logits_ir"], ir_deg)

        if self.use_freqloss:
            sf_f = torch.sqrt(torch.mean(dx_f * dx_f, dim=(1, 2, 3)) + torch.mean(dy_f * dy_f, dim=(1, 2, 3)) + 1e-8)
            dx_m = torch.max(dx_ir, dx_vi)
            dy_m = torch.max(dy_ir, dy_vi)
            sf_tgt = torch.sqrt(torch.mean(dx_m * dx_m, dim=(1, 2, 3)) + torch.mean(dy_m * dy_m, dim=(1, 2, 3)) + 1e-8)
            loss_sf = F.l1_loss(sf_f, sf_tgt)
            std_f = y_f.flatten(1).std(dim=1, unbiased=False)
            std_tgt = 1.03 * torch.max(
                y_ir.flatten(1).std(dim=1, unbiased=False),
                y_vi.flatten(1).std(dim=1, unbiased=False),
            )
            loss_std = F.l1_loss(std_f, std_tgt)
        else:
            loss_sf = torch.tensor(0.0, device=fused.device)
            loss_std = torch.tensor(0.0, device=fused.device)

        loss_stripe_val = 0.0
        loss_stripe_term = torch.tensor(0.0, device=fused.device)
        if self.use_stripe_loss:
            chp_f, rhp_f = self._col_row_hp(y_f, k=9)
            chp_m, rhp_m = self._col_row_hp(y_max, k=9)
            if ir_deg is not None:
                w_s = (0.5 + 2.5 * (ir_deg == 2).float()).view(-1, 1, 1, 1)
            else:
                w_s = 1.0
            loss_stripe_fused = torch.mean(w_s * torch.abs(chp_f - chp_m)) + torch.mean(w_s * torch.abs(rhp_f - rhp_m))
            loss_ir_rect = torch.tensor(0.0, device=fused.device)
            if out_dict.get("ir_rect") is not None and ir_deg is not None:
                ir_rect = out_dict["ir_rect"]
                stripe_res = out_dict["stripe_res"]
                y_irr, _ = rgb_to_ycbcr(ir_rect)
                chp_irr, rhp_irr = self._col_row_hp(y_irr, k=9)
                chp_gtir, rhp_gtir = self._col_row_hp(y_ir, k=9)
                is_stripe = (ir_deg == 2).float().view(-1, 1, 1, 1)
                is_clean_ir = (ir_deg == 0).float().view(-1, 1, 1, 1)
                loss_ir_rect = (
                    4.0 * torch.mean(is_stripe * torch.abs(ir_rect - gt_ir))
                    + 4.0 * (torch.mean(is_stripe * torch.abs(chp_irr - chp_gtir)) + torch.mean(is_stripe * torch.abs(rhp_irr - rhp_gtir)))
                    + 2.0 * torch.mean(is_clean_ir * torch.abs(stripe_res))
                )
            loss_stripe_term = 4.0 * loss_stripe_fused + 2.0 * loss_ir_rect
            loss_stripe_val = (loss_stripe_fused + loss_ir_rect).item()

        total = (
            15.0 * loss_int
            + 1.0 * loss_consist
            + 18.0 * loss_color
            + 2.0 * loss_ssim
            + 15.0 * loss_grad
            + 6.0 * loss_sf
            + 2.0 * loss_std
            + 0.15 * loss_noise_gate
            + 1.0 * loss_rect
            + 0.2 * loss_deg
            + loss_stripe_term
        )
        return total, {
            "total": total.item(),
            "int": loss_int.item(),
            "ssim": loss_ssim.item(),
            "grad": loss_grad.item(),
            "rect": loss_rect.item(),
            "deg": loss_deg.item(),
            "stripe": loss_stripe_val,
        }
