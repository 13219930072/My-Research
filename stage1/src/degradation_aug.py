import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class OnlineDegradationMSRS(Dataset):
    """
    MSRS-train (1083 pairs) dataset with on-the-fly physics-based degradation synthesis:
      Visible degradations:
        0: Norm (clean identity)
        1: Low-light (Retinex gamma/gain drop + read/shot noise; gentler on already-dark *N images)
        2: Local Strong Glare (spatially localized anisotropic headlight bloom + local over-exposure)
        3: Atmospheric Haze / Rain Scattering (I * t + A * (1 - t) + optional directional rain streaks)
        4: Optical Blur + Noise
      Infrared degradations:
        0: Norm (clean identity)
        1: Thermal Random Noise (Gaussian + Poisson + sparse hot pixels)
        2: Fixed-Pattern Stripe Noise (column/row non-uniformity)
        3: Low Thermal Contrast (linear compression)
    """

    def __init__(self, root="/home/hyhz/HT/test_img/MSRS-train", patch_size=128, seed=42, return_contrastive=False, balanced=False, clean_only=False):
        super().__init__()
        self.root = root
        self.ir_dir = os.path.join(root, "ir")
        self.vi_dir = os.path.join(root, "vi")
        self.patch_size = patch_size
        self.return_contrastive = return_contrastive
        self.balanced = balanced
        self.clean_only = clean_only
        self.names = sorted([
            f for f in os.listdir(self.ir_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg")) and os.path.exists(os.path.join(self.vi_dir, f))
        ])
        assert len(self.names) == 1083, f"Expected 1083 MSRS-train pairs, got {len(self.names)}"
        self.rng = np.random.RandomState(seed)
        self.contra_rng = np.random.RandomState(seed + 9999)
        self.contra_pool = []
        if self.return_contrastive:
            for name in self.names[::17]:
                ir_bgr = cv2.imread(os.path.join(self.ir_dir, name), cv2.IMREAD_COLOR)
                vi_bgr = cv2.imread(os.path.join(self.vi_dir, name), cv2.IMREAD_COLOR)
                is_night = ("N." in name) or ("n." in name)
                self.contra_pool.append((
                    cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2RGB),
                    cv2.cvtColor(vi_bgr, cv2.COLOR_BGR2RGB),
                    is_night,
                ))

    def __len__(self):
        return len(self.names)

    def _random_crop_flip(self, ir, vi):
        h, w = ir.shape[:2]
        ps = self.patch_size
        if h < ps or w < ps:
            ir = cv2.resize(ir, (max(w, ps), max(h, ps)), interpolation=cv2.INTER_LINEAR)
            vi = cv2.resize(vi, (max(w, ps), max(h, ps)), interpolation=cv2.INTER_LINEAR)
            h, w = ir.shape[:2]
        top = np.random.randint(0, h - ps + 1)
        left = np.random.randint(0, w - ps + 1)
        ir_c = ir[top:top + ps, left:left + ps].copy()
        vi_c = vi[top:top + ps, left:left + ps].copy()
        if np.random.rand() < 0.5:
            ir_c = np.fliplr(ir_c).copy()
            vi_c = np.fliplr(vi_c).copy()
        if np.random.rand() < 0.5:
            ir_c = np.flipud(ir_c).copy()
            vi_c = np.flipud(vi_c).copy()
        k = np.random.randint(0, 4)
        if k > 0:
            ir_c = np.rot90(ir_c, k).copy()
            vi_c = np.rot90(vi_c, k).copy()
        return ir_c, vi_c

    def _degrade_vi(self, vi, is_night, rng=np.random, forced_deg=None):
        if forced_deg is None:
            p = rng.rand()
            if p < 0.20:
                deg = 0
            elif p < 0.45:
                deg = 1
            elif p < 0.65:
                deg = 2
            elif p < 0.85:
                deg = 3
            else:
                deg = 4
        else:
            deg = forced_deg

        if deg == 0:
            return vi.copy(), 0
        elif deg == 1:
            if is_night:
                gamma = rng.uniform(1.15, 1.55)
                gain = rng.uniform(0.60, 0.88)
            else:
                gamma = rng.uniform(1.8, 3.2)
                gain = rng.uniform(0.28, 0.55)
            out = gain * np.power(np.clip(vi, 1e-4, 1.0), gamma)
            noise_std = rng.uniform(0.008, 0.025)
            out = out + rng.normal(0.0, noise_std, out.shape).astype(np.float32)
            return np.clip(out, 0.0, 1.0), 1
        elif deg == 2:
            h, w, _ = vi.shape
            n_spots = int(rng.randint(1, 3))
            halo = np.zeros((h, w, 1), dtype=np.float32)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            for _ in range(n_spots):
                cx = rng.uniform(0.15 * w, 0.85 * w)
                cy = rng.uniform(0.15 * h, 0.85 * h)
                sx = rng.uniform(0.12 * w, 0.30 * w)
                sy = rng.uniform(0.10 * h, 0.25 * h)
                amp = rng.uniform(0.55, 1.05)
                dist2 = ((xx - cx) ** 2) / (2 * sx ** 2) + ((yy - cy) ** 2) / (2 * sy ** 2)
                spot = amp * np.exp(-dist2)
                halo[:, :, 0] += spot
            tint = np.array([1.0, 0.96, 0.88], dtype=np.float32).reshape(1, 1, 3)
            out = vi + halo * tint
            return np.clip(out, 0.0, 1.0), 2
        elif deg == 3:
            h, w, _ = vi.shape
            low_res = rng.uniform(0.35, 0.78, (8, 8)).astype(np.float32)
            t_map = cv2.resize(low_res, (w, h), interpolation=cv2.INTER_CUBIC)[..., None]
            t_map = np.clip(t_map, 0.30, 0.85)
            A = rng.uniform(0.55, 0.85)
            out = vi * t_map + A * (1.0 - t_map)
            if rng.rand() < 0.5:
                noise = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
                streaks = np.where(noise > 0.985, rng.uniform(0.5, 1.0), 0.0).astype(np.float32)
                length = int(rng.choice([9, 13, 17]))
                angle = rng.uniform(-25, 25)
                M = cv2.getRotationMatrix2D((length / 2.0, length / 2.0), angle - 45, 1.0)
                k = cv2.warpAffine(np.eye(length, dtype=np.float32), M, (length, length))
                k = k / (k.sum() + 1e-6)
                rain = cv2.filter2D(streaks, -1, k)[..., None] * rng.uniform(0.35, 0.65)
                out = out * (1.0 - rain) + rain
            return np.clip(out, 0.0, 1.0), 3
        else:
            k = int(rng.choice([3, 5, 7]))
            sigma = rng.uniform(0.8, 2.0)
            out = cv2.GaussianBlur(vi, (k, k), sigma)
            out = out + rng.normal(0.0, rng.uniform(0.005, 0.02), out.shape).astype(np.float32)
            return np.clip(out, 0.0, 1.0), 4

    def _degrade_ir(self, ir, rng=np.random, forced_deg=None):
        if forced_deg is None:
            p = rng.rand()
            if p < 0.20:
                deg = 0
            elif p < 0.50:
                deg = 1
            elif p < 0.75:
                deg = 2
            else:
                deg = 3
        else:
            deg = forced_deg

        if deg == 0:
            return ir.copy(), 0
        elif deg == 1:
            std = rng.uniform(0.02, 0.055)
            out = ir + rng.normal(0.0, std, ir.shape).astype(np.float32)
            sp = rng.rand(*ir.shape[:2])
            out[sp < 0.0005] = 1.0
            out[sp > 0.9995] = 0.0
            return np.clip(out, 0.0, 1.0), 1
        elif deg == 2:
            h, w, _ = ir.shape
            beta = rng.uniform(0.02, 0.055)
            if rng.rand() < 0.8:
                col_n = rng.normal(0.0, beta, (1, w, 1)).astype(np.float32)
                stripe = np.repeat(col_n, h, axis=0)
            else:
                row_n = rng.normal(0.0, beta, (h, 1, 1)).astype(np.float32)
                stripe = np.repeat(row_n, w, axis=1)
            out = ir + stripe + rng.normal(0.0, 0.01, ir.shape).astype(np.float32)
            return np.clip(out, 0.0, 1.0), 2
        else:
            alpha = rng.uniform(0.40, 0.72)
            beta = rng.uniform(0.10, 0.28)
            out = ir * alpha + beta
            return np.clip(out, 0.0, 1.0), 3

    def _sample_patch(self, rng):
        ir_u8, vi_u8, is_night = self.contra_pool[int(rng.randint(0, len(self.contra_pool)))]
        ir_rgb = ir_u8.astype(np.float32) / 255.0
        vi_rgb = vi_u8.astype(np.float32) / 255.0
        h, w = ir_rgb.shape[:2]
        ps = self.patch_size
        if h < ps or w < ps:
            ir_rgb = cv2.resize(ir_rgb, (max(w, ps), max(h, ps)), interpolation=cv2.INTER_LINEAR)
            vi_rgb = cv2.resize(vi_rgb, (max(w, ps), max(h, ps)), interpolation=cv2.INTER_LINEAR)
            h, w = ir_rgb.shape[:2]
        top = int(rng.randint(0, h - ps + 1))
        left = int(rng.randint(0, w - ps + 1))
        return ir_rgb[top:top + ps, left:left + ps].copy(), vi_rgb[top:top + ps, left:left + ps].copy(), is_night

    def __getitem__(self, idx):
        name = self.names[idx]
        is_night = ("N." in name) or ("n." in name)
        ir_bgr = cv2.imread(os.path.join(self.ir_dir, name), cv2.IMREAD_COLOR).astype(np.float32) / 255.0
        vi_bgr = cv2.imread(os.path.join(self.vi_dir, name), cv2.IMREAD_COLOR).astype(np.float32) / 255.0
        ir_rgb = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2RGB)
        vi_rgb = cv2.cvtColor(vi_bgr, cv2.COLOR_BGR2RGB)

        gt_ir, gt_vi = self._random_crop_flip(ir_rgb, vi_rgb)
        if self.clean_only:
            lq_vi, vi_deg = gt_vi.copy(), 0
            lq_ir, ir_deg = gt_ir.copy(), 0
        elif self.balanced:
            u = np.random.rand()
            if u < 0.35:
                vi_id, ir_id = 0, 0
            elif u < 0.70:
                vi_id, ir_id = int(np.random.randint(1, 5)), 0
            elif u < 0.85:
                vi_id, ir_id = 0, int(np.random.randint(1, 4))
            else:
                vi_id, ir_id = int(np.random.randint(1, 5)), int(np.random.randint(1, 4))
            lq_vi, vi_deg = self._degrade_vi(gt_vi, is_night=is_night, rng=np.random, forced_deg=vi_id)
            lq_ir, ir_deg = self._degrade_ir(gt_ir, rng=np.random, forced_deg=ir_id)
        else:
            lq_vi, vi_deg = self._degrade_vi(gt_vi, is_night=is_night)
            lq_ir, ir_deg = self._degrade_ir(gt_ir)

        to_t = lambda x: torch.from_numpy(x.transpose(2, 0, 1).copy()).float()
        item = {
            "gt_ir": to_t(gt_ir),
            "gt_vi": to_t(gt_vi),
            "lq_ir": to_t(lq_ir),
            "lq_vi": to_t(lq_vi),
            "ir_deg": torch.tensor(ir_deg, dtype=torch.long),
            "vi_deg": torch.tensor(vi_deg, dtype=torch.long),
            "name": name,
        }
        if self.return_contrastive:
            pos_ir_list, pos_vi_list, neg_list = [], [], []
            for _ in range(3):
                p_ir, _, _ = self._sample_patch(self.contra_rng)
                pos_ir_deg, _ = self._degrade_ir(p_ir, rng=self.contra_rng, forced_deg=ir_deg)
                pos_ir_list.append(to_t(pos_ir_deg))
                _, p_vi, p_night = self._sample_patch(self.contra_rng)
                pos_vi_deg, _ = self._degrade_vi(p_vi, is_night=p_night, rng=self.contra_rng, forced_deg=vi_deg)
                pos_vi_list.append(to_t(pos_vi_deg))
            ir_neg_choices = [d for d in range(4) if d != ir_deg]
            vi_neg_choices = [d for d in range(5) if d != vi_deg]
            for j in range(6):
                n_ir, n_vi, n_night = self._sample_patch(self.contra_rng)
                if j % 2 == 0:
                    d_neg = int(self.contra_rng.choice(ir_neg_choices))
                    n_img, _ = self._degrade_ir(n_ir, rng=self.contra_rng, forced_deg=d_neg)
                else:
                    d_neg = int(self.contra_rng.choice(vi_neg_choices))
                    n_img, _ = self._degrade_vi(n_vi, is_night=n_night, rng=self.contra_rng, forced_deg=d_neg)
                neg_list.append(to_t(n_img))
            item["pos_ir"] = torch.cat(pos_ir_list, dim=0)
            item["pos_vi"] = torch.cat(pos_vi_list, dim=0)
            item["neg"] = torch.cat(neg_list, dim=0)
        return item
