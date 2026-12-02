# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.config import ConfigDict
from torch import Tensor

from mmdet.models.task_modules.samplers import SamplingResult
from mmdet.registry import MODELS
from .convfc_bbox_head import Shared2FCBBoxHead


def _group_count(channels: int, preferred: int = 32) -> int:
    """Choose a valid GroupNorm group count."""
    return math.gcd(channels, preferred)


@MODELS.register_module()
class ReefTextureShared2FCBBoxHead(Shared2FCBBoxHead):
    """Cascade bbox head with morphology-texture RoI decomposition.

    Coral genera are distinguished by both colony-scale morphology and
    fine-scale surface texture. A standard two-FC head flattens the RoI before
    explicitly separating those signals. This head decomposes every RoI into
    a low-pass morphology component and a high-pass texture component, models
    texture at several dilation rates, and injects both residuals before the
    original two-FC predictor.

    The two residual gates are initialized to zero. Consequently, a baseline
    Shared2FCBBoxHead checkpoint has exactly the same initial forward path and
    can be fine-tuned without a random architectural shock.
    """

    def __init__(
            self,
            texture_dilations: Sequence[int] = (1, 2, 3),
            context_kernel_size: int = 5,
            *args,
            **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not texture_dilations:
            raise ValueError('texture_dilations must not be empty.')
        if any(int(value) < 1 for value in texture_dilations):
            raise ValueError('All texture dilations must be positive.')
        if context_kernel_size % 2 == 0:
            raise ValueError('context_kernel_size must be odd.')

        channels = self.in_channels
        groups = _group_count(channels)
        self.texture_dilations = tuple(int(x) for x in texture_dilations)

        self.context_branch = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                context_kernel_size,
                padding=context_kernel_size // 2,
                groups=channels,
                bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.texture_branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    3,
                    padding=dilation,
                    dilation=dilation,
                    groups=channels,
                    bias=False),
                nn.GroupNorm(groups, channels),
                nn.GELU(),
            ) for dilation in self.texture_dilations
        ])
        self.texture_fusion = nn.Sequential(
            nn.Conv2d(
                channels * len(self.texture_dilations),
                channels,
                1,
                bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )

        # The descriptor lets the low-frequency colony shape condition which
        # high-frequency surface responses are useful.
        hidden_channels = max(channels // 8, 16)
        self.texture_conditioner = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden_channels, 1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, channels, 1),
            nn.Sigmoid(),
        )
        self.context_gate = nn.Parameter(torch.zeros(1))
        self.texture_gate = nn.Parameter(torch.zeros(1))

    def enhance_reef_features(self, x: Tensor) -> Tensor:
        """Inject the morphology and texture residuals used by ReefStruct."""
        low_frequency = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high_frequency = x - low_frequency

        context = self.context_branch(low_frequency)
        texture = torch.cat(
            [branch(high_frequency) for branch in self.texture_branches],
            dim=1)
        texture = self.texture_fusion(texture)
        texture = texture * self.texture_conditioner(low_frequency)

        x = (
            x
            + torch.tanh(self.context_gate) * context
            + torch.tanh(self.texture_gate) * texture)
        return x

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        x = self.enhance_reef_features(x)
        return super().forward(x)


@MODELS.register_module()
class CoralDiscoveryReefBBoxHead(ReefTextureShared2FCBBoxHead):
    """Decouple category-agnostic coral discovery from genus recognition.

    The ordinary softmax head must learn seven highly imbalanced coral genera
    and background in one decision. Rare genera can therefore be rejected as
    background before their morphology is classified. This head adds a binary
    coralness path shared by every foreground class. Its evidence changes only
    the foreground/background decision, leaving relative genus probabilities
    to the original classifier and the mask-guided taxonomy branch.

    The branch is trained with every sampled RoI. A near-zero positive gate
    keeps initialization close to the ReefStruct checkpoint while avoiding the
    dead-gradient problem of an exactly zero residual gate.
    """

    def __init__(
            self,
            coralness_loss_weight: float = 0.5,
            coralness_gate_init: float = -5.0,
            coralness_max_weight: float = 1.0,
            target_cls_adapter_channels: int = 0,
            target_cls_adapter_scale: float = 0.20,
            *args,
            **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if coralness_loss_weight < 0:
            raise ValueError('coralness_loss_weight must be non-negative.')
        if coralness_max_weight < 0:
            raise ValueError('coralness_max_weight must be non-negative.')
        if target_cls_adapter_channels < 0:
            raise ValueError(
                'target_cls_adapter_channels must be non-negative.')
        if target_cls_adapter_scale < 0:
            raise ValueError(
                'target_cls_adapter_scale must be non-negative.')
        self.coralness_loss_weight = float(coralness_loss_weight)
        self.coralness_max_weight = float(coralness_max_weight)
        self.target_cls_adapter_scale = float(target_cls_adapter_scale)
        self.target_adapter_enabled = True
        self.coralness_head = nn.Sequential(
            nn.Linear(self.fc_out_channels, self.fc_out_channels // 4),
            nn.LayerNorm(self.fc_out_channels // 4),
            nn.GELU(),
            nn.Linear(self.fc_out_channels // 4, 1))
        if target_cls_adapter_channels > 0:
            self.target_cls_adapter = nn.Sequential(
                nn.Linear(
                    self.fc_out_channels, target_cls_adapter_channels),
                nn.LayerNorm(target_cls_adapter_channels),
                nn.GELU(),
                nn.Linear(
                    target_cls_adapter_channels, self.fc_out_channels))
            nn.init.zeros_(self.target_cls_adapter[-1].weight)
            nn.init.zeros_(self.target_cls_adapter[-1].bias)
        else:
            self.target_cls_adapter = None
        self.coralness_fusion_logit = nn.Parameter(
            torch.tensor(float(coralness_gate_init)))
        self._last_coralness_logits = None

    def set_target_adapter_enabled(self, enabled: bool) -> None:
        """Enable the target classification residual without touching boxes."""
        self.target_adapter_enabled = bool(enabled)

    def _adapt_classification_embedding(self, embedding: Tensor) -> Tensor:
        if self.target_cls_adapter is None or not self.target_adapter_enabled:
            return embedding
        residual = torch.tanh(self.target_cls_adapter(embedding))
        return embedding + self.target_cls_adapter_scale * residual

    def coralness_fusion_weight(self) -> Tensor:
        return (
            torch.sigmoid(self.coralness_fusion_logit)
            * self.coralness_max_weight)

    def _shared_embedding(self, x: Tensor) -> Tensor:
        if self.num_shared_convs > 0:
            for conv in self.shared_convs:
                x = conv(x)
        if self.num_shared_fcs > 0:
            if self.with_avg_pool:
                x = self.avg_pool(x)
            x = x.flatten(1)
            for fc in self.shared_fcs:
                x = self.relu(fc(x))
        return x

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        x = self.enhance_reef_features(x)
        embedding = self._shared_embedding(x)
        classification_embedding = self._adapt_classification_embedding(
            embedding)

        if self.with_cls:
            source_cls_score = self.fc_cls(embedding)
            adapted_cls_score = self.fc_cls(classification_embedding)
            genus_residual = (
                adapted_cls_score[:, :self.num_classes]
                - source_cls_score[:, :self.num_classes])
            # Adapt only relative genus evidence. The zero-mean residual and
            # unchanged background logit preserve coral discovery confidence.
            genus_residual = genus_residual - genus_residual.mean(
                dim=-1, keepdim=True)
            cls_score = torch.cat(
                (
                    source_cls_score[:, :self.num_classes] + genus_residual,
                    source_cls_score[:, self.num_classes:],
                ),
                dim=-1)
        else:
            cls_score = None
        # Regression deliberately stays on the frozen source embedding.
        bbox_pred = self.fc_reg(embedding) if self.with_reg else None
        coralness_logits = self.coralness_head(embedding).squeeze(-1)
        self._last_coralness_logits = coralness_logits

        if cls_score is not None:
            evidence = (
                self.coralness_fusion_weight() * coralness_logits
            ).unsqueeze(-1)
            cls_score = torch.cat(
                (
                    cls_score[:, :self.num_classes] + evidence,
                    cls_score[:, self.num_classes:] - evidence,
                ),
                dim=-1)
        return cls_score, bbox_pred

    def loss_and_target(
            self,
            cls_score: Tensor,
            bbox_pred: Tensor,
            rois: Tensor,
            sampling_results: List[SamplingResult],
            rcnn_train_cfg: ConfigDict,
            concat: bool = True,
            reduction_override: Optional[str] = None) -> dict:
        result = super().loss_and_target(
            cls_score=cls_score,
            bbox_pred=bbox_pred,
            rois=rois,
            sampling_results=sampling_results,
            rcnn_train_cfg=rcnn_train_cfg,
            concat=concat,
            reduction_override=reduction_override)
        if not concat:
            raise ValueError(
                'CoralDiscoveryReefBBoxHead requires concat=True.')

        labels, label_weights, _, _ = result['bbox_targets']
        coralness_logits = self._last_coralness_logits
        if coralness_logits is None or len(coralness_logits) != len(labels):
            raise RuntimeError(
                'Coralness predictions are not aligned with bbox targets.')

        valid = label_weights > 0
        target = (labels < self.num_classes).float()
        positive = (target * valid).sum()
        negative = ((1.0 - target) * valid).sum()
        positive_weight = (
            negative / positive.clamp_min(1.0)).clamp_(1.0, 10.0)
        loss = F.binary_cross_entropy_with_logits(
            coralness_logits,
            target,
            pos_weight=positive_weight.detach(),
            reduction='none')
        loss = (
            (loss * label_weights).sum()
            / label_weights.sum().clamp_min(1.0))
        result['loss_bbox']['loss_coralness'] = (
            loss * self.coralness_loss_weight)

        with torch.no_grad():
            predicted = coralness_logits >= 0
            target_bool = target.bool()
            result['loss_bbox']['coralness_acc'] = (
                (predicted == target_bool)[valid].float().mean()
                if valid.any() else coralness_logits.new_tensor(0.0))
            result['loss_bbox']['coralness_weight'] = (
                self.coralness_fusion_weight().detach())
        return result
