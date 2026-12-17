"""OpenVGL backbone (openvgl/encoder.py) with the 2D flow / covisibility head of UFM.

    (B, 2, 3, H, W) image pair
        | OpenVGL backbone: both views encoded jointly; patch tokens of the last layer, camera token dropped
        v
    (B, 2, hw, 3072) -> (source, target) feature maps; symmetrized to (a, b) and (b, a)
        | info sharing: 12-layer global-attention transformer over both views (dim 768)
        v
    DPT hooks = [backbone features, info-sharing layers 5 and 8, info-sharing output] of the source view
        |-- DPT head -> FlowAdaptor -> flow (B, 2, H, W), in pixels
        |-- DPT head -> MaskAdaptor -> covisibility logits (B, 1, H, W)

Info sharing, DPT heads and adaptors are UFM's (vendored from UniCeption in uniception/).
"""
import torch
import torch.nn as nn

from openvgl.encoder import IMAGENET_MEAN, IMAGENET_STD, PATCH_SIZE, Backbone, load_weights

from .uniception.heads import (AdaptorMap, DPTFeature, DPTRegressionProcessor, FlowAdaptor, MaskAdaptor,
                               PredictionHeadLayeredInput)
from .uniception.transformer import MultiViewGlobalAttentionTransformerIFR, MultiViewTransformerInput


def interleave(a, b):
    """(B, ...), (B, ...) -> (2B, ...) ordered [a0, b0, a1, b1, ...]."""
    return torch.stack((a, b), dim=1).flatten(0, 1)


def dpt_head(input_dims, output_dim, layer_dims=(96, 192, 384, 768), feature_dim=256, hidden_dims=(128, 128)):
    return nn.Sequential(
        DPTFeature(patch_size=PATCH_SIZE, hooks=[0, 1, 2, 3], input_feature_dims=list(input_dims),
                   layer_dims=list(layer_dims), feature_dim=feature_dim, use_bn=False, output_width_ratio=1),
        DPTRegressionProcessor(input_feature_dim=feature_dim, output_dim=output_dim, hidden_dims=list(hidden_dims)),
    )


class Flow2DModel(nn.Module):
    def __init__(
        self,
        name="vitg",
        out_layers=(19, 27, 33, 39),   # only the last layer feeds the head
        alt_start=13,
        qknorm_start=13,
        rope_start=13,
        cat_token=True,
        use_checkpoint=True,           # gradient checkpointing of the backbone blocks
        info_sharing_dim=768,
        info_sharing_depth=12,
        info_sharing_heads=12,
        info_sharing_indices=(5, 8),   # intermediate info-sharing layers used as DPT hooks 1 and 2
        flow_std=25.0,                 # flow normalization of UFM's FlowAdaptor (pixels)
        symmetrize=True,               # predict a->b and b->a for every pair
        backbone_ckpt=None,            # pretrained OpenVGL backbone (only `backbone.*` keys are loaded)
        ckpt=None,                     # full model (backbone + head), e.g. a trained 2D flow model
    ):
        super().__init__()
        self.symmetrize = symmetrize
        self.backbone = Backbone(name, out_layers, alt_start, qknorm_start, rope_start, cat_token, use_checkpoint)
        dim = self.backbone.out_dim

        self.info_sharing = MultiViewGlobalAttentionTransformerIFR(
            name="flow2d_info_sharing", input_embed_dim=dim, max_num_views=2,
            use_rand_idx_pe_for_non_reference_views=False, size="base", depth=info_sharing_depth,
            dim=info_sharing_dim, num_heads=info_sharing_heads, mlp_ratio=4.0, qkv_bias=True, qk_norm=False,
            indices=list(info_sharing_indices), norm_intermediate=True, intermediates_only=False)
        hook_dims = [dim] + [info_sharing_dim] * 3
        self.flow_head = dpt_head(hook_dims, output_dim=2)
        self.covisibility_head = dpt_head(hook_dims, output_dim=1)
        self.flow_adaptor = AdaptorMap(FlowAdaptor(
            name="flow", flow_mean=[0.0, 0.0], flow_std=[flow_std, flow_std], base_shape=[224, 224],
            scale_strategy="scale_both", output_normalized_coordinate=False))
        self.covisibility_adaptor = AdaptorMap(MaskAdaptor(name="non_occluded_mask"))

        self.register_buffer("image_mean", torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("image_std", torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1), persistent=False)

        if ckpt is not None:
            load_model_weights(self, ckpt)
        elif backbone_ckpt is not None:
            load_weights(self, backbone_ckpt, prefix="backbone.", tag="Flow2DModel")

    def encoder_parameters(self):
        """Parameters trained with the (smaller) backbone learning rate."""
        return self.backbone.parameters()

    def forward(self, imgs, symmetrize=None):
        """imgs: (B, 2, 3, H, W) in [0, 1] (view 0 = source, view 1 = target), H and W multiples of 14.

        Returns a dict with flow (B', 2, H, W) in pixels of the source image, covis_logits and covis
        (B', 1, H, W). With symmetrization B' = 2B, ordered [a->b, b->a, a'->b', ...].
        """
        symmetrize = self.symmetrize if symmetrize is None else symmetrize
        B, _, _, H, W = imgs.shape
        imgs = (imgs - self.image_mean) / self.image_std

        # the views are encoded jointly, so the features serve a->b and b->a alike
        tokens = self.backbone(imgs)[-1][0]                                        # (B, 2, hw, C)
        maps = tokens.permute(0, 1, 3, 2).reshape(B, 2, -1, H // PATCH_SIZE, W // PATCH_SIZE)
        src, tgt = maps[:, 0], maps[:, 1]
        view1, view2 = (interleave(src, tgt), interleave(tgt, src)) if symmetrize else (src, tgt)

        final, inter = self.info_sharing(MultiViewTransformerInput(features=[view1, view2]))
        hooks = [view1, inter[0].features[0], inter[1].features[0], final.features[0]]
        hooks = [h.float().contiguous() for h in hooks]

        # the heads run in fp32, as in UFM
        with torch.autocast(device_type=imgs.device.type, enabled=False):
            flow = self.flow_adaptor(self.flow_head(PredictionHeadLayeredInput(hooks, (H, W))))["flow"].value
            covis = self.covisibility_adaptor(
                self.covisibility_head(PredictionHeadLayeredInput(hooks, (H, W))))["non_occluded_mask"]
        return dict(flow=flow, covis_logits=covis.logits, covis=covis.mask)


def load_model_weights(model, path):
    """Load a full Flow2DModel checkpoint (.bin / .pt / .safetensors, or an accelerate checkpoint dir).

    UniCeption's DPT registers some convolutions under several names; safetensors stores a shared tensor
    once, so the aliases come back as missing although the tensor was loaded. They are resolved by
    tensor identity, and anything genuinely missing raises."""
    import os
    if os.path.isdir(path):
        for f in ("pytorch_model.bin", "model.safetensors"):
            if os.path.isfile(os.path.join(path, f)):
                path = os.path.join(path, f)
                break
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("model", state)
    res = model.load_state_dict(state, strict=False)
    named = dict(model.named_parameters(remove_duplicate=False)) | dict(model.named_buffers(remove_duplicate=False))
    loaded = {id(t) for k, t in named.items() if k in state}
    missing = [k for k in res.missing_keys if k not in named or id(named[k]) not in loaded]
    print(f"[Flow2DModel] loaded {len(state)} tensors from {path}; missing {len(missing)} "
          f"(+{len(res.missing_keys) - len(missing)} shared aliases), unexpected {len(res.unexpected_keys)}")
    assert not missing, f"missing keys: {missing[:10]}"
    return res
