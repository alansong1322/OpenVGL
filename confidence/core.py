from copy import deepcopy
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from openvgl.utils.alignment import align_points_scale

MODES = ("depth_intrinsics",)


def backproject(depth, intrinsics):
    h, w = depth.shape[-2:]
    v, u = torch.meshgrid(
        torch.arange(h, device=depth.device, dtype=depth.dtype),
        torch.arange(w, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    pixels = torch.stack((u, v, torch.ones_like(u)), -1)
    rays = torch.einsum(
        "...ij,hwj->...hwi", torch.linalg.inv(intrinsics.float()), pixels.float()
    )
    return depth.float()[..., None] * rays


class ConfidenceHead(nn.Module):

    def __init__(self, geometry_head, chunk=4):
        super().__init__()
        head = deepcopy(geometry_head)
        old = head.scratch.output_conv2[-1]
        head.scratch.output_conv2[-1] = nn.Conv2d(old.in_channels, 1, 1)
        self.heads = nn.ModuleDict({MODES[0]: head})
        self.requires_grad_(True)
        self.chunk = chunk

    def forward(self, features, shape):
        b, n = features[0][0].shape[:2]
        h, w = shape
        result = {}
        for mode, head in self.heads.items():
            chunks = []
            for start in range(0, n, self.chunk):
                end = min(n, start + self.chunk)
                sliced = [
                    (p[:, start:end].float(), c[:, start:end].float())
                    for p, c in features
                ]

                def decode(feats, head=head, count=end - start):
                    return head._forward_impl(feats, shape, b, count)

                with torch.autocast(
                    device_type=features[0][0].device.type, enabled=False
                ):
                    out = (
                        checkpoint(decode, sliced, use_reentrant=False)
                        if self.training
                        else decode(sliced)
                    )
                chunks.append(out.reshape(b, end - start, h, w))
            result[mode] = torch.cat(chunks, dim=1)
        return result


class FrozenFeatures:

    def __init__(self, model):
        self.model = model.requires_grad_(False).eval()
        self.features = None
        self.handle = model.backbone.register_forward_hook(self.capture)

    def capture(self, _module, _args, output):
        self.features = [(p.detach(), c.detach()) for p, c in output[0]]

    @torch.no_grad()
    def __call__(self, images):
        self.model.eval()
        self.features = None
        pred = self.model(images)
        if self.features is None:
            raise RuntimeError("Backbone feature capture failed")
        features, self.features = (self.features, None)
        return (pred, features)


@torch.no_grad()
def confidence_target(points, gt, valid, threshold=0.02, align_samples=4096):
    gt, points = (gt.float(), points.float())
    if not torch.isfinite(points).all():
        raise ValueError("Nonfinite frozen geometry prediction")
    valid = valid.bool() & torch.isfinite(gt).all(-1) & (gt[..., 2] > 0)
    count = valid.sum((-2, -1), keepdim=True).clamp_min(1)
    z = torch.where(valid, gt[..., 2], 0.0)
    floor = (0.1 * z.sum((-2, -1), keepdim=True) / count).clamp_min(1e-06)
    weights = torch.where(valid, 1 / (z.clamp_min(floor) + 1e-06), 0.0)
    scales = []
    for p, g, mask, weight in zip(points, gt, valid, weights):
        if mask.sum() < 16:
            raise ValueError("Too few valid points for confidence supervision")

        def sample(x):
            return F.interpolate(
                x.T[None], size=align_samples, mode="nearest"
            ).transpose(1, 2)

        scale = align_points_scale(
            sample(p[mask]), sample(g[mask]), sample(weight[mask][:, None])[..., 0]
        )
        if not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid positive scale for confidence target")
        scales.append(scale[0])
    scale = torch.stack(scales)
    error = (scale[:, None, None, None, None] * points - gt).abs().mean(-1) * weights
    return dict(
        target=(error < threshold).float(), valid=valid, error=error, scale=scale
    )


def confidence_loss(logits, target, sky):
    valid = target["valid"]
    sky = sky.bool() & ~valid
    local = F.binary_cross_entropy_with_logits(logits[valid], target["target"][valid])
    sky_loss = (
        F.binary_cross_entropy_with_logits(logits[sky], torch.zeros_like(logits[sky]))
        if sky.any()
        else logits.sum() * 0.0
    )
    return (
        0.05 * (local + sky_loss),
        dict(
            bce=float(local.detach()),
            sky_bce=float(sky_loss.detach()),
            positive=float(target["target"][valid].mean()),
            sky_fraction=float(sky.float().mean()),
        ),
    )


class SkyMask(nn.Module):

    def __init__(self, directory):
        super().__init__()
        from transformers import SegformerForSemanticSegmentation

        self.model = (
            SegformerForSemanticSegmentation.from_pretrained(
                directory, local_files_only=True, use_safetensors=True
            )
            .eval()
            .requires_grad_(False)
        )
        if self.model.config.id2label[2].lower() != "sky":
            raise ValueError("Wrong segmentation label mapping")
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )

    @torch.no_grad()
    def forward(self, rgb):
        self.model.eval()
        if rgb.min() < 0 or rgb.max() > 1:
            raise ValueError("Sky input must be unnormalized RGB in [0,1]")
        b, n, _, h, w = rgb.shape
        chunks = []
        for part in rgb.flatten(0, 1).split(2):
            part = F.interpolate(
                part.float(), (512, 512), mode="bilinear", align_corners=False
            )
            with torch.autocast(device_type=rgb.device.type, enabled=False):
                out = self.model(pixel_values=(part - self.mean) / self.std).logits
            out = F.interpolate(out, (h, w), mode="bilinear", align_corners=False)
            chunks.append(out.argmax(1) == 2)
        return torch.cat(chunks).reshape(b, n, h, w)
