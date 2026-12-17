# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np
import torch
import tree
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError
from transformers import AutoConfig, AutoModel, PretrainedConfig, PreTrainedModel
from transformers.feature_extraction_utils import BatchFeature

from .action_head.flow_matching_action_head import (
    FlowmatchingActionHead,
    FlowmatchingActionHeadConfig,
)
from .backbone import EagleBackbone
from .scene_tokens import (
    SceneTokenProjector,
    extract_patch_scene_tokens,
    load_scene_backbone,
    scene_checkpoint_path,
    scene_token_dim,
)

BACKBONE_FEATURE_KEY = "backbone_features"
BACKBONE_ATTENTION_MASK_KEY = "backbone_attention_mask"
SCENE_TOKEN_IMAGE_KEY = "scene_images"
ACTION_KEY = "action_pred"
LOSS_KEY = "loss"
ERROR_MSG = "Error: unexpected input/output"
N_COLOR_CHANNELS = 3


# config
@dataclass
class GR00T_N1_5_Config(PretrainedConfig):
    model_type = "gr00t_n1_5"
    backbone_cfg: dict = field(init=False, metadata={"help": "Backbone configuration."})

    action_head_cfg: dict = field(init=False, metadata={"help": "Action head configuration."})

    action_horizon: int = field(init=False, metadata={"help": "Action horizon."})

    action_dim: int = field(init=False, metadata={"help": "Action dimension."})
    compute_dtype: str = field(default="float32", metadata={"help": "Compute dtype."})

    # Optional frozen OpenVGL scene tokens (see scene_tokens.py). None (the default) reproduces
    # stock GR00T N1.5 exactly. Keys: backbone, checkpoint_path, model_name, patch_pool_size,
    # image_size.
    scene_cfg: dict = field(default=None, metadata={"help": "Frozen scene-token backbone config."})

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


# real model
class GR00T_N1_5(PreTrainedModel):
    supports_gradient_checkpointing = True
    config_class = GR00T_N1_5_Config
    """
    we expect the backbone output to have a key 'backbone_features' with shape (batch_size, n, hidden_size)
    here n is variable and can be e.g. time, 1 or user specified
    we expect the action head output to have a key 'action_pred' with shape (batch_size, time, action_dim) during inference time
    we expect these to have type BatchFeature, and they can of course have many other user specified keys too
    """

    def __init__(
        self,
        config: GR00T_N1_5_Config,
        local_model_path: str,
    ):
        assert isinstance(config.backbone_cfg, dict)
        assert isinstance(config.action_head_cfg, dict)

        super().__init__(config)
        self.local_model_path = local_model_path

        self.backbone = EagleBackbone(**config.backbone_cfg)
        action_head_cfg = FlowmatchingActionHeadConfig(**config.action_head_cfg)
        self.action_head = FlowmatchingActionHead(action_head_cfg)

        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.compute_dtype = config.compute_dtype

        # Optional frozen scene-token backbone. The projector is a real submodule (it trains and
        # must be checkpointed); OpenVGL itself is deliberately hidden inside a plain list so
        # nn.Module never registers it -- otherwise its ~1.1B frozen parameters would be written
        # into every checkpoint. The flip side is that `.to(device)` does not reach it, so
        # `add_scene_tokens` moves it on first use.
        scene_cfg = getattr(config, "scene_cfg", None)
        self._scene_holder: list = []
        self.scene_cfg = dict(scene_cfg) if scene_cfg else None
        self.scene_token_projector = None
        if scene_cfg:
            self.scene_pool_size = scene_cfg.get("patch_pool_size", 4)
            # $OPENVGL_CKPT, when set, overrides the path stored in the checkpoint's config.
            checkpoint_path = scene_checkpoint_path(scene_cfg)
            # Fail here rather than mid-training, but do NOT build the model yet: this
            # constructor runs inside HuggingFace's meta-device init context, which would
            # leave the frozen backbone's weights as meta tensors that cannot even be moved to
            # a GPU. `scene_model` builds it on first use instead, outside that context.
            if not os.path.isfile(checkpoint_path):
                raise FileNotFoundError(
                    f"OpenVGL backbone weights not found: {checkpoint_path!r}. Pass "
                    "--scene-checkpoint (training) or set $OPENVGL_CKPT (evaluation)."
                )
            self.scene_token_projector = SceneTokenProjector(
                in_dim=scene_token_dim(scene_cfg),
                embed_dim=action_head_cfg.backbone_embedding_dim,
            )
            print(
                f"Scene tokens: ON (backbone {scene_cfg['backbone']}, pool "
                f"{self.scene_pool_size}x{self.scene_pool_size} per view)"
            )

    def validate_inputs(self, inputs):
        # NOTE -- this should be handled internally by the model
        # however, doing that will likely be breaking changes -- so we'll need to do it after the deadline

        detected_error = False
        error_msg = ERROR_MSG
        if "action" in inputs:
            action = inputs["action"]
            type_ok = isinstance(action, torch.Tensor)
            shape_ok = (
                len(action.shape) == 3
                and action.shape[1] == self.action_horizon
                and action.shape[2] == self.action_dim
            )
            if not type_ok:
                error_msg += f"\n{action.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{action.shape=}"
                detected_error = True

        if "video" in inputs:
            video = inputs["video"]
            type_ok = isinstance(video, np.ndarray)
            dtype_ok = video.dtype == np.uint8
            shape_ok = len(video.shape) == 6 and video.shape[3] == N_COLOR_CHANNELS
            if not type_ok:
                error_msg += f"\n{type(video)=}"
                detected_error = True
            if not dtype_ok:
                error_msg += f"\n{video.dtype=}"
                detected_error = True
            if not shape_ok:
                error_msg += f"\n{video.shape=}"
                detected_error = True

        if detected_error:
            raise ValueError(error_msg)

    def validate_data(self, action_head_outputs, backbone_outputs, is_training):
        fail_backbone = (
            not isinstance(backbone_outputs, BatchFeature)
            or BACKBONE_FEATURE_KEY not in backbone_outputs
        )

        if fail_backbone:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(backbone_outputs, BatchFeature)=}"
            error_msg += f"\n{BACKBONE_FEATURE_KEY in backbone_outputs=}"
            error_msg += f"\n{backbone_outputs[BACKBONE_FEATURE_KEY].shape=}"
            raise ValueError(error_msg)

        fail_action_head = (not isinstance(action_head_outputs, BatchFeature)) or not (
            (
                LOSS_KEY in action_head_outputs and is_training
            )  # there might not be an action prediction during training
            or (
                ACTION_KEY in action_head_outputs
                and action_head_outputs[ACTION_KEY].shape[1] == self.action_horizon
                and action_head_outputs[ACTION_KEY].shape[2] == self.action_dim
            )
        )

        if fail_action_head:
            error_msg = ERROR_MSG
            error_msg += f"\n{isinstance(action_head_outputs, BatchFeature)=}"
            error_msg += f"\n{LOSS_KEY in action_head_outputs=}"
            error_msg += f"\n{action_head_outputs[ACTION_KEY].shape=}"
            error_msg += f"\n{self.action_horizon=}"
            error_msg += f"\n{self.action_dim=}"
            raise ValueError(error_msg)

    @property
    def scene_model(self):
        """The frozen scene-token backbone, or None when scene tokens are disabled.

        Built on first access, not in `__init__`: `from_pretrained` constructs the model under
        a meta-device context, and a backbone built there would hold meta tensors that cannot
        be materialized afterwards ("Cannot copy out of meta tensor").
        """
        if self.scene_cfg is None:
            return None
        if not self._scene_holder:
            self._scene_holder.append(load_scene_backbone(self.scene_cfg))
        return self._scene_holder[0]

    def add_scene_tokens(self, backbone_outputs: BatchFeature, vl_input: BatchFeature) -> BatchFeature:
        """Append projected frozen scene-backbone patch tokens to the backbone's output sequence.

        The action head normalizes this sequence (`vlln`), mixes it in a trainable 4-layer
        self-attention block, and the DiT cross-attends to the result -- so the scene tokens
        reach the policy through modules that are already being trained, without touching the
        frozen VLM. See gr00t/model/scene_tokens.py for why this injection point and not the
        LLM's token stream.
        """
        if self.scene_token_projector is None:
            return backbone_outputs

        if SCENE_TOKEN_IMAGE_KEY not in vl_input:
            raise ValueError(
                f"This checkpoint was trained with scene tokens but '{SCENE_TOKEN_IMAGE_KEY}' is "
                "missing from the batch. Use a data config that emits it (e.g. "
                "--data-config panda_omron_scene); running without it would silently evaluate a "
                "different model than the one that was trained."
            )

        images = vl_input[SCENE_TOKEN_IMAGE_KEY]  # (B, S, 3, H, W) in [0, 1]
        scene_model = self.scene_model
        if next(scene_model.parameters()).device != images.device:
            # Hidden from nn.Module, so `.to(device)` on the policy never reached it.
            scene_model = scene_model.to(images.device)
            self._scene_holder[0] = scene_model
        scene_model.eval()  # frozen: never let train() flip its norm/dropout behaviour

        scene_tokens = extract_patch_scene_tokens(scene_model, images, self.scene_pool_size)
        scene_embs = self.scene_token_projector(scene_tokens)

        features = backbone_outputs[BACKBONE_FEATURE_KEY]
        scene_embs = scene_embs.to(features.dtype)
        mask = backbone_outputs[BACKBONE_ATTENTION_MASK_KEY]
        # Append on the right, never prepend: the Eagle tokenizer pads on the *left*
        # (gr00t/model/transforms.py::build_eagle_processor), so the head of the sequence is
        # padding and prepending real tokens there would misalign the mask.
        backbone_outputs[BACKBONE_FEATURE_KEY] = torch.cat([features, scene_embs], dim=1)
        backbone_outputs[BACKBONE_ATTENTION_MASK_KEY] = torch.cat(
            [
                mask,
                torch.ones(
                    mask.shape[0], scene_embs.shape[1], dtype=mask.dtype, device=mask.device
                ),
            ],
            dim=1,
        )
        return backbone_outputs

    def forward(
        self,
        inputs: dict,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        backbone_outputs = self.backbone(backbone_inputs)
        backbone_outputs = self.add_scene_tokens(backbone_outputs, backbone_inputs)
        action_head_outputs = self.action_head(backbone_outputs, action_inputs)
        self.validate_data(action_head_outputs, backbone_outputs, is_training=True)
        return action_head_outputs

    def get_action(
        self,
        inputs: dict,
    ) -> BatchFeature:
        backbone_inputs, action_inputs = self.prepare_input(inputs)
        # Because the behavior of backbones remains the same for training and inference, we can use `forward` for backbones.
        backbone_outputs = self.backbone(backbone_inputs)
        backbone_outputs = self.add_scene_tokens(backbone_outputs, backbone_inputs)
        action_head_outputs = self.action_head.get_action(backbone_outputs, action_inputs)
        self.validate_data(action_head_outputs, backbone_outputs, is_training=False)
        return action_head_outputs

    def prepare_input(self, inputs) -> Tuple[BatchFeature, BatchFeature]:
        self.validate_inputs(inputs)
        backbone_inputs = self.backbone.prepare_input(inputs)
        action_inputs = self.action_head.prepare_input(inputs)

        def to_device_with_maybe_dtype(x):
            # Only cast to self.compute_dtype if the tensor is floating
            if torch.is_floating_point(x):
                return x.to(self.device, dtype=self.action_head.dtype)
            else:
                # Keep original dtype
                return x.to(self.device)

        # Scene-token images stay float32. OpenVGL is a geometry model run under its own
        # autocast; casting the pixel values to the action head's bfloat16 on the way in would
        # quantize them to roughly the same granularity as the 8-bit source and is pure loss.
        # Filtered into new dicts rather than popped: BatchFeature wraps the caller's dict, so
        # popping here would delete the key from the batch the caller still holds.
        scene_images = backbone_inputs.get(SCENE_TOKEN_IMAGE_KEY, None)
        if scene_images is not None:
            # Rewrapped as BatchFeature, not a bare dict: the action head reads its fields as
            # attributes (`action_input.embodiment_id`), and tree.map_structure below preserves
            # whatever mapping type it is given.
            backbone_inputs = BatchFeature(
                data={k: v for k, v in backbone_inputs.items() if k != SCENE_TOKEN_IMAGE_KEY}
            )
            action_inputs = BatchFeature(
                data={k: v for k, v in action_inputs.items() if k != SCENE_TOKEN_IMAGE_KEY}
            )

        backbone_inputs = tree.map_structure(to_device_with_maybe_dtype, backbone_inputs)
        action_inputs = tree.map_structure(to_device_with_maybe_dtype, action_inputs)

        if scene_images is not None:
            backbone_inputs[SCENE_TOKEN_IMAGE_KEY] = scene_images.to(
                self.device, dtype=torch.float32
            )
        return backbone_inputs, action_inputs

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs):
        tune_visual = kwargs.pop("tune_visual", True)
        tune_llm = kwargs.pop("tune_llm", False)
        tune_projector = kwargs.pop("tune_projector", True)
        tune_diffusion_model = kwargs.pop("tune_diffusion_model", True)

        print(f"Loading pretrained dual brain from {pretrained_model_name_or_path}")
        print(f"Tune backbone vision tower: {tune_visual}")
        print(f"Tune backbone LLM: {tune_llm}")
        print(f"Tune action head projector: {tune_projector}")
        print(f"Tune action head DiT: {tune_diffusion_model}")

        # get the current model path being downloaded
        try:
            # NOTE(YL) This downloads the model to the local cache and returns the local path to the model
            # saved in ~/.cache/huggingface/hub/
            local_model_path = snapshot_download(pretrained_model_name_or_path, repo_type="model")
            # HFValidationError, RepositoryNotFoundError
        except (HFValidationError, RepositoryNotFoundError):
            print(
                f"Model not found or avail in the huggingface hub. Loading from local path: {pretrained_model_name_or_path}"
            )
            local_model_path = pretrained_model_name_or_path

        pretrained_model, loading_info = super().from_pretrained(
            local_model_path,
            local_model_path=local_model_path,
            output_loading_info=True,
            **kwargs,
        )

        if pretrained_model.scene_token_projector is not None:
            # Tensors absent from the checkpoint are materialized off the meta device but never
            # initialized (GR00T defines no `_init_weights`), so a fresh projector starts as
            # uninitialized memory and emits NaN. Initialize it here -- but only when it really
            # was missing, so resuming or evaluating keeps its trained weights.
            missing = {k for k in loading_info.get("missing_keys", [])}
            if any(k.startswith("scene_token_projector.") for k in missing):
                pretrained_model.scene_token_projector.reset_parameters()
                print("Scene token projector: freshly initialized")
            else:
                print("Scene token projector: loaded from checkpoint")

        pretrained_model.backbone.set_trainable_parameters(
            tune_visual=tune_visual, tune_llm=tune_llm
        )
        pretrained_model.action_head.set_trainable_parameters(
            tune_projector=tune_projector, tune_diffusion_model=tune_diffusion_model
        )
        if pretrained_model.scene_token_projector is not None:
            # The scene token projector is the input-side counterpart of the action head's
            # projector, so it follows the same flag. OpenVGL itself stays frozen always.
            for p in pretrained_model.scene_token_projector.parameters():
                p.requires_grad_(tune_projector)
            print(f"Tune scene token projector: {tune_projector}")
        return pretrained_model


# register
AutoConfig.register("gr00t_n1_5", GR00T_N1_5_Config)
AutoModel.register(GR00T_N1_5_Config, GR00T_N1_5)
