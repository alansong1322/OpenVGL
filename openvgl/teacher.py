"""Pseudo ground-truth flow from a frozen UFM model (https://github.com/UniFlowMatch/UFM), computed
online for random pairs of views of every training sample."""
import random

import torch

from .flow_utils import flow_to_ndc


class UFMTeacher:
    def __init__(self, device, name="infinity1096/UFM-Refine", min_covis_ratio=0.05):
        from uniflowmatch.models.ufm import UniFlowMatchClassificationRefinement

        self.model = UniFlowMatchClassificationRefinement.from_pretrained(name)
        self.model = self.model.to(torch.bfloat16).to(device).eval().requires_grad_(False)
        self.min_covis_ratio = min_covis_ratio

    @torch.no_grad()
    def __call__(self, imgs, num_pairs, rng=random):
        """imgs: (B, N, 3, H, W) in [0, 1].

        Draws min(num_pairs, N) ordered pairs (i, j), i != j, of views per sample and returns
            coords (B, S, H, W, 2): for every pixel of view i, its location in view j (NDC),
            covis  (B, S, H, W) bool: pixels of view i that are visible in view j,
            pairs  (B, S, 2) view indices.
        A pair in which less than `min_covis_ratio` of the pixels are covisible gets an empty mask.
        """
        B, N = imgs.shape[:2]
        all_pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
        coords, covis, pairs = [], [], []
        for b in range(B):
            sampled = torch.tensor(rng.sample(all_pairs, min(num_pairs, N)), device=imgs.device)
            out = self.model.predict_correspondences_batched(
                source_image=imgs[b, sampled[:, 0]].float(),
                target_image=imgs[b, sampled[:, 1]].float(),
                data_norm_type="identity",
            )
            mask = out.covisibility.mask > 0.5  # (S, H, W)
            mask &= mask.float().mean(dim=(1, 2), keepdim=True) >= self.min_covis_ratio
            coords.append(flow_to_ndc(out.flow.flow_output.permute(0, 2, 3, 1)))
            covis.append(mask)
            pairs.append(sampled)
        coords = torch.nan_to_num(torch.stack(coords), nan=0.0, posinf=0.0, neginf=0.0)
        return coords, torch.stack(covis), torch.stack(pairs)
