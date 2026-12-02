# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.config import ConfigDict
from torch import Tensor

from mmdet.models.task_modules.samplers import SamplingResult
from mmdet.registry import MODELS
from mmdet.structures.mask import mask_target
from mmdet.utils import InstanceList
from .fcn_mask_head import FCNMaskHead


@MODELS.register_module()
class CoralBoundaryDistanceMaskHead(FCNMaskHead):
    """Mask head with explicit coral boundary and distance-field decoding.

    The standard FCN path is retained for checkpoint compatibility. Parallel
    interior and high-frequency boundary paths communicate through learned
    cross gates, while auxiliary class-agnostic boundary and signed-distance
    heads supervise shape independently of coral colour.
    """

    def __init__(
            self,
            boundary_loss_weight: float = 0.5,
            boundary_dice_weight: float = 0.5,
            distance_loss_weight: float = 0.2,
            distance_steps: int = 4,
            target_structure_adapter_channels: int = 0,
            target_structure_adapter_scale: float = 0.20,
            *args,
            **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if distance_steps < 1:
            raise ValueError('distance_steps must be positive.')
        if target_structure_adapter_channels < 0:
            raise ValueError(
                'target_structure_adapter_channels must be non-negative.')
        if target_structure_adapter_scale < 0:
            raise ValueError(
                'target_structure_adapter_scale must be non-negative.')
        self.boundary_loss_weight = float(boundary_loss_weight)
        self.boundary_dice_weight = float(boundary_dice_weight)
        self.distance_loss_weight = float(distance_loss_weight)
        self.distance_steps = int(distance_steps)
        self.target_structure_adapter_scale = float(
            target_structure_adapter_scale)
        self.target_adapter_enabled = True

        channels = self.conv_out_channels
        self.interior_branch = nn.Sequential(
            nn.Conv2d(
                channels, channels, 5, padding=2, groups=channels, bias=False),
            nn.GroupNorm(32, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.boundary_branch = nn.Sequential(
            nn.Conv2d(
                channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(32, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.interior_to_boundary = nn.Conv2d(channels, channels, 1)
        self.boundary_to_interior = nn.Conv2d(channels, channels, 1)
        self.fusion = nn.Conv2d(channels * 2, channels, 1, bias=False)

        self.interior_gate = nn.Parameter(torch.zeros(1))
        self.boundary_gate = nn.Parameter(torch.zeros(1))
        self.fusion_gate = nn.Parameter(torch.zeros(1))

        self.boundary_logits = nn.Conv2d(channels, 1, 1)
        self.distance_logits = nn.Conv2d(channels, 1, 1)
        if target_structure_adapter_channels > 0:
            adapter_channels = int(target_structure_adapter_channels)
            groups = math.gcd(adapter_channels, 32)
            self.target_structure_adapter = nn.Sequential(
                nn.Conv2d(channels * 3, adapter_channels, 1, bias=False),
                nn.GroupNorm(groups, adapter_channels),
                nn.GELU(),
                nn.Conv2d(
                    adapter_channels,
                    adapter_channels,
                    3,
                    padding=1,
                    groups=adapter_channels,
                    bias=False),
                nn.GroupNorm(groups, adapter_channels),
                nn.GELU(),
                nn.Conv2d(adapter_channels, channels, 1))
            nn.init.zeros_(self.target_structure_adapter[-1].weight)
            nn.init.zeros_(self.target_structure_adapter[-1].bias)
        else:
            self.target_structure_adapter = None

    def set_target_adapter_enabled(self, enabled: bool) -> None:
        """Toggle the target-only residual used by dual-teacher adaptation."""
        self.target_adapter_enabled = bool(enabled)

    @staticmethod
    def _high_frequency(x: Tensor) -> Tensor:
        return x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

    def _decode_features(self, x: Tensor) -> Tensor:
        for conv in self.convs:
            x = conv(x)

        interior = self.interior_branch(x)
        boundary = self.boundary_branch(self._high_frequency(x))
        interior = interior * torch.sigmoid(
            self.boundary_to_interior(boundary))
        boundary = boundary * torch.sigmoid(
            self.interior_to_boundary(interior))

        fused = self.fusion(torch.cat([interior, boundary], dim=1))
        x = (
            x
            + torch.tanh(self.interior_gate) * interior
            + torch.tanh(self.boundary_gate) * boundary
            + torch.tanh(self.fusion_gate) * fused)

        if (self.target_structure_adapter is not None
                and self.target_adapter_enabled):
            adapter_input = torch.cat((x, interior, boundary), dim=1)
            adapter_residual = torch.tanh(
                self.target_structure_adapter(adapter_input))
            x = (
                x
                + self.target_structure_adapter_scale * adapter_residual)

        if self.upsample is not None:
            x = self.upsample(x)
            if self.upsample_method == 'deconv':
                x = self.relu(x)
        return x

    def forward_with_aux(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        x = self._decode_features(x)
        return (
            self.conv_logits(x),
            self.boundary_logits(x),
            self.distance_logits(x))

    def forward(self, x: Tensor) -> Tensor:
        mask_preds, _, _ = self.forward_with_aux(x)
        return mask_preds

    @staticmethod
    def _erode(mask: Tensor) -> Tensor:
        return 1.0 - F.max_pool2d(
            1.0 - mask, kernel_size=3, stride=1, padding=1)

    @classmethod
    def _boundary_target(cls, mask: Tensor) -> Tensor:
        mask = mask.unsqueeze(1).float()
        dilation = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        erosion = cls._erode(mask)
        return (dilation - erosion).clamp_(0.0, 1.0).squeeze(1)

    def _signed_distance_target(self, mask: Tensor) -> Tensor:
        inside = mask.unsqueeze(1).float()
        outside = 1.0 - inside
        inside_distance = torch.zeros_like(inside)
        outside_distance = torch.zeros_like(outside)
        inside_level = inside
        outside_level = outside
        for _ in range(self.distance_steps):
            inside_level = self._erode(inside_level)
            outside_level = self._erode(outside_level)
            inside_distance = inside_distance + inside_level
            outside_distance = outside_distance + outside_level
        return (
            (inside_distance - outside_distance) / self.distance_steps
        ).squeeze(1)

    @staticmethod
    def _dice_loss(
            logits: Tensor,
            target: Tensor,
            valid: Tensor = None) -> Tensor:
        probability = logits.sigmoid()
        if valid is not None:
            probability = probability * valid
            target = target * valid
        numerator = 2.0 * (probability * target).sum(dim=(1, 2)) + 1.0
        denominator = (
            probability.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1.0)
        return (1.0 - numerator / denominator).mean()

    @staticmethod
    def _auxiliary_mask_targets(
            field: str,
            sampling_results: List[SamplingResult],
            batch_gt_instances: InstanceList,
            rcnn_train_cfg: ConfigDict) -> Tensor:
        pos_proposals = [res.pos_priors for res in sampling_results]
        pos_assigned_gt_inds = [
            res.pos_assigned_gt_inds for res in sampling_results
        ]
        masks = [getattr(instance, field) for instance in batch_gt_instances]
        return mask_target(
            pos_proposals,
            pos_assigned_gt_inds,
            masks,
            rcnn_train_cfg)

    @staticmethod
    def _masked_mean(loss: Tensor, valid: Tensor) -> Tensor:
        return (loss * valid).sum() / valid.sum().clamp_min(1.0)

    def loss_and_target(
            self,
            mask_preds: Tensor,
            sampling_results: List[SamplingResult],
            batch_gt_instances: InstanceList,
            rcnn_train_cfg: ConfigDict,
            boundary_preds: Tensor = None,
            distance_preds: Tensor = None) -> dict:
        mask_targets = self.get_targets(
            sampling_results=sampling_results,
            batch_gt_instances=batch_gt_instances,
            rcnn_train_cfg=rcnn_train_cfg)
        pos_labels = torch.cat([
            result.pos_gt_labels for result in sampling_results
        ])

        use_valid_regions = all(
            hasattr(instance, 'mask_valid_masks')
            for instance in batch_gt_instances)
        if use_valid_regions:
            valid_targets = self._auxiliary_mask_targets(
                'mask_valid_masks',
                sampling_results,
                batch_gt_instances,
                rcnn_train_cfg).float()
        else:
            valid_targets = None

        losses = {}
        if mask_preds.size(0) == 0:
            zero = mask_preds.sum()
            losses['loss_mask'] = zero
            losses['loss_boundary'] = zero
            losses['loss_boundary_dice'] = zero
            losses['loss_distance'] = zero
            return dict(loss_mask=losses, mask_targets=mask_targets)

        mask_targets = mask_targets.float()
        if use_valid_regions:
            if self.class_agnostic:
                selected_mask_preds = mask_preds[:, 0]
            else:
                selected_mask_preds = mask_preds[
                    torch.arange(mask_preds.size(0), device=mask_preds.device),
                    pos_labels]
            mask_bce = F.binary_cross_entropy_with_logits(
                selected_mask_preds, mask_targets, reduction='none')
            losses['loss_mask'] = self._masked_mean(
                mask_bce, valid_targets)
        elif self.class_agnostic:
            losses['loss_mask'] = self.loss_mask(
                mask_preds, mask_targets, torch.zeros_like(pos_labels))
        else:
            losses['loss_mask'] = self.loss_mask(
                mask_preds, mask_targets, pos_labels)

        boundary_target = self._boundary_target(mask_targets)
        distance_target = self._signed_distance_target(mask_targets)
        boundary_pred = boundary_preds[:, 0]
        distance_pred = distance_preds[:, 0]

        if use_valid_regions and all(
                hasattr(instance, 'boundary_valid_masks')
                for instance in batch_gt_instances):
            boundary_valid = self._auxiliary_mask_targets(
                'boundary_valid_masks',
                sampling_results,
                batch_gt_instances,
                rcnn_train_cfg).float()
        else:
            boundary_valid = valid_targets

        if boundary_valid is None:
            positive = boundary_target.sum()
            total = boundary_target.numel()
        else:
            positive = (boundary_target * boundary_valid).sum()
            total = boundary_valid.sum()
        negative = total - positive
        positive_weight = (negative / positive.clamp_min(1.0)).clamp(1.0, 20.0)
        boundary_bce_map = F.binary_cross_entropy_with_logits(
            boundary_pred,
            boundary_target,
            pos_weight=positive_weight.detach(),
            reduction='none')
        if boundary_valid is None:
            boundary_bce = boundary_bce_map.mean()
        else:
            boundary_bce = self._masked_mean(
                boundary_bce_map, boundary_valid)
        boundary_dice = self._dice_loss(
            boundary_pred, boundary_target, boundary_valid)

        distance_loss_map = F.smooth_l1_loss(
            torch.tanh(distance_pred),
            distance_target,
            beta=0.2,
            reduction='none')
        if valid_targets is None:
            distance_loss = distance_loss_map.mean()
        else:
            distance_loss = self._masked_mean(
                distance_loss_map, valid_targets)

        losses['loss_boundary'] = (
            boundary_bce * self.boundary_loss_weight)
        losses['loss_boundary_dice'] = (
            boundary_dice * self.boundary_dice_weight)
        losses['loss_distance'] = (
            distance_loss * self.distance_loss_weight)
        return dict(loss_mask=losses, mask_targets=mask_targets)


@MODELS.register_module()
class CoralTaxonomyMaskHead(CoralBoundaryDistanceMaskHead):
    """Recognize coral genera from silhouette-conditioned morphology.

    A class-agnostic silhouette separates the domain-stable question "is this
    a coral instance?" from the long-tailed genus decision. The silhouette,
    learned boundary, and a surrounding ring pool interior, contour, context,
    and global descriptors from the decoded mask feature. A cosine taxonomy
    classifier then focuses on shape and surface organization instead of raw
    underwater colour.

    Balanced Softmax is used only for the auxiliary taxonomy objective. At
    inference the raw taxonomy evidence is fused with the source classifier
    before NMS by :class:`CoralDiscoveryTaxonomyRoIHead`.
    """

    def __init__(
            self,
            taxonomy_embed_channels: int = 256,
            taxonomy_scale: float = 10.0,
            taxonomy_loss_weight: float = 1.0,
            taxonomy_consensus_weight: float = 0.5,
            taxonomy_gate_init: float = -5.0,
            taxonomy_max_weight: float = 0.75,
            taxonomy_adapter_scale: float = 0.25,
            silhouette_loss_weight: float = 0.5,
            silhouette_dice_weight: float = 0.5,
            class_frequencies: Tuple[int, ...] = (),
            use_balanced_softmax: bool = True,
            use_cosine_classifier: bool = True,
            *args,
            **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if taxonomy_embed_channels < 1:
            raise ValueError('taxonomy_embed_channels must be positive.')
        if taxonomy_scale <= 0:
            raise ValueError('taxonomy_scale must be positive.')
        if taxonomy_max_weight < 0:
            raise ValueError('taxonomy_max_weight must be non-negative.')
        if taxonomy_adapter_scale < 0:
            raise ValueError(
                'taxonomy_adapter_scale must be non-negative.')
        if class_frequencies and len(class_frequencies) != self.num_classes:
            raise ValueError(
                'class_frequencies must have one value per class.')

        channels = self.conv_out_channels
        self.taxonomy_scale = float(taxonomy_scale)
        self.taxonomy_loss_weight = float(taxonomy_loss_weight)
        self.taxonomy_consensus_weight = float(
            taxonomy_consensus_weight)
        self.taxonomy_max_weight = float(taxonomy_max_weight)
        self.taxonomy_adapter_scale = float(taxonomy_adapter_scale)
        self.taxonomy_target_adapter_enabled = True
        self.silhouette_loss_weight = float(silhouette_loss_weight)
        self.silhouette_dice_weight = float(silhouette_dice_weight)
        self.use_balanced_softmax = bool(use_balanced_softmax)
        self.use_cosine_classifier = bool(use_cosine_classifier)

        self.silhouette_logits = nn.Conv2d(channels, 1, 1)
        self.taxonomy_projection = nn.Sequential(
            nn.Linear(channels * 4, taxonomy_embed_channels),
            nn.LayerNorm(taxonomy_embed_channels),
            nn.GELU(),
            nn.Linear(taxonomy_embed_channels, taxonomy_embed_channels))
        self.taxonomy_classifier = nn.Linear(
            taxonomy_embed_channels,
            self.num_classes,
            bias=not self.use_cosine_classifier)
        self.taxonomy_target_adapter = nn.Sequential(
            nn.Linear(taxonomy_embed_channels, taxonomy_embed_channels),
            nn.LayerNorm(taxonomy_embed_channels),
            nn.GELU(),
            nn.Linear(taxonomy_embed_channels, taxonomy_embed_channels))
        nn.init.zeros_(self.taxonomy_target_adapter[-1].weight)
        nn.init.zeros_(self.taxonomy_target_adapter[-1].bias)
        self.taxonomy_fusion_logit = nn.Parameter(
            torch.tensor(float(taxonomy_gate_init)))

        frequencies = (
            torch.tensor(class_frequencies, dtype=torch.float32)
            if class_frequencies else torch.ones(self.num_classes))
        if torch.any(frequencies <= 0):
            raise ValueError('class_frequencies must be positive.')
        self.register_buffer(
            'taxonomy_log_frequencies', frequencies.log())

    def set_target_adapter_enabled(self, enabled: bool) -> None:
        """Toggle both structural and taxonomy target residuals."""
        super().set_target_adapter_enabled(enabled)
        self.taxonomy_target_adapter_enabled = bool(enabled)

    def taxonomy_fusion_weight(self) -> Tensor:
        return (
            torch.sigmoid(self.taxonomy_fusion_logit)
            * self.taxonomy_max_weight)

    @staticmethod
    def _weighted_pool(features: Tensor, weights: Tensor) -> Tensor:
        numerator = (features * weights).sum(dim=(-1, -2))
        denominator = weights.sum(dim=(-1, -2)).clamp_min(1e-4)
        return numerator / denominator

    def _taxonomy_outputs(
            self,
            features: Tensor,
            silhouette_logits: Tensor,
            boundary_logits: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        interior = silhouette_logits.sigmoid()
        boundary = boundary_logits.sigmoid()
        dilated = F.max_pool2d(
            interior, kernel_size=7, stride=1, padding=3)
        context_ring = (dilated - interior).clamp_min(0.0)

        descriptor = torch.cat(
            (
                F.adaptive_avg_pool2d(features, 1).flatten(1),
                self._weighted_pool(features, interior),
                self._weighted_pool(features, boundary),
                self._weighted_pool(features, context_ring),
            ),
            dim=1)
        base_embedding = F.normalize(
            self.taxonomy_projection(descriptor), dim=-1)
        if self.taxonomy_target_adapter_enabled:
            adapter_residual = (
                torch.tanh(self.taxonomy_target_adapter(base_embedding))
                * self.taxonomy_adapter_scale)
        else:
            adapter_residual = torch.zeros_like(base_embedding)
        embedding = F.normalize(base_embedding + adapter_residual, dim=-1)
        if self.use_cosine_classifier:
            prototypes = F.normalize(self.taxonomy_classifier.weight, dim=-1)
            logits = self.taxonomy_scale * F.linear(embedding, prototypes)
        else:
            logits = self.taxonomy_classifier(embedding)
        return logits, embedding, base_embedding

    def _taxonomy_logits(
            self,
            features: Tensor,
            silhouette_logits: Tensor,
            boundary_logits: Tensor) -> Tensor:
        logits, _, _ = self._taxonomy_outputs(
            features, silhouette_logits, boundary_logits)
        return logits

    def forward_with_aux(self, x: Tensor) -> dict:
        features = self._decode_features(x)
        mask_preds = self.conv_logits(features)
        boundary_preds = self.boundary_logits(features)
        distance_preds = self.distance_logits(features)
        silhouette_preds = self.silhouette_logits(features)
        taxonomy_preds, taxonomy_embeddings, taxonomy_base_embeddings = (
            self._taxonomy_outputs(
                features, silhouette_preds, boundary_preds))
        return dict(
            mask_preds=mask_preds,
            boundary_preds=boundary_preds,
            distance_preds=distance_preds,
            silhouette_preds=silhouette_preds,
            taxonomy_preds=taxonomy_preds,
            taxonomy_embeddings=taxonomy_embeddings,
            taxonomy_base_embeddings=taxonomy_base_embeddings)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_with_aux(x)['mask_preds']

    def loss_and_target(
            self,
            mask_preds: Tensor,
            sampling_results: List[SamplingResult],
            batch_gt_instances: InstanceList,
            rcnn_train_cfg: ConfigDict,
            boundary_preds: Tensor = None,
            distance_preds: Tensor = None,
            silhouette_preds: Tensor = None,
            taxonomy_preds: Tensor = None,
            anchor_cls_preds: Tensor = None) -> dict:
        result = super().loss_and_target(
            mask_preds=mask_preds,
            sampling_results=sampling_results,
            batch_gt_instances=batch_gt_instances,
            rcnn_train_cfg=rcnn_train_cfg,
            boundary_preds=boundary_preds,
            distance_preds=distance_preds)
        losses = result['loss_mask']
        if mask_preds.size(0) == 0:
            zero = mask_preds.sum()
            losses['loss_silhouette'] = zero
            losses['loss_silhouette_dice'] = zero
            losses['loss_taxonomy'] = zero
            losses['loss_taxonomy_consensus'] = zero
            return result

        labels = torch.cat([
            sample.pos_gt_labels for sample in sampling_results
        ])
        targets = result['mask_targets'].float()
        silhouette = silhouette_preds[:, 0]
        silhouette_bce = F.binary_cross_entropy_with_logits(
            silhouette, targets)
        silhouette_dice = self._dice_loss(silhouette, targets)
        losses['loss_silhouette'] = (
            silhouette_bce * self.silhouette_loss_weight)
        losses['loss_silhouette_dice'] = (
            silhouette_dice * self.silhouette_dice_weight)

        balanced_logits = taxonomy_preds
        if self.use_balanced_softmax:
            balanced_logits = (
                balanced_logits
                + self.taxonomy_log_frequencies.unsqueeze(0))
        losses['loss_taxonomy'] = (
            F.cross_entropy(balanced_logits, labels)
            * self.taxonomy_loss_weight)

        if anchor_cls_preds is None:
            losses['loss_taxonomy_consensus'] = taxonomy_preds.sum() * 0.0
        else:
            if len(anchor_cls_preds) != len(taxonomy_preds):
                raise RuntimeError(
                    'Taxonomy logits are not aligned with positive RoIs.')
            taxonomy_residual = (
                taxonomy_preds - taxonomy_preds.mean(dim=-1, keepdim=True))
            fused_logits = (
                anchor_cls_preds[:, :self.num_classes].detach()
                + self.taxonomy_fusion_weight() * taxonomy_residual)
            losses['loss_taxonomy_consensus'] = (
                F.cross_entropy(fused_logits, labels)
                * self.taxonomy_consensus_weight)

        with torch.no_grad():
            losses['taxonomy_acc'] = (
                taxonomy_preds.argmax(dim=-1) == labels).float().mean()
            losses['taxonomy_weight'] = (
                self.taxonomy_fusion_weight().detach())
        return result


@MODELS.register_module()
class CoralStructuralQualityMaskHead(CoralBoundaryDistanceMaskHead):
    """Close the loop between coral structure cues and mask inference.

    ``CoralBoundaryDistanceMaskHead`` learns foreground, boundary, and signed
    distance predictions, but only foreground logits are consumed at test
    time. This head feeds the signed distance field back into uncertain
    boundary bands and estimates mask quality from agreement among all three
    structural predictions. The quality score is kept separate from the bbox
    score so mask calibration cannot change detection AP.
    """

    def __init__(
            self,
            quality_hidden_channels: int = 16,
            quality_loss_weight: float = 0.5,
            quality_beta: float = 0.999,
            class_frequencies: Tuple[int, ...] = (),
            *args,
            **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if quality_hidden_channels < 1:
            raise ValueError('quality_hidden_channels must be positive.')
        if not 0.0 <= quality_beta < 1.0:
            raise ValueError('quality_beta must be in [0, 1).')
        if class_frequencies and len(class_frequencies) != self.num_classes:
            raise ValueError(
                'class_frequencies must have one value per class.')

        self.quality_loss_weight = float(quality_loss_weight)
        self.distance_refine_gate = nn.Parameter(torch.zeros(1))
        self.quality_mlp = nn.Sequential(
            nn.Linear(5, quality_hidden_channels),
            nn.GELU(),
            nn.Linear(quality_hidden_channels, 1))

        if class_frequencies:
            frequencies = torch.tensor(class_frequencies, dtype=torch.float32)
            if torch.any(frequencies <= 0):
                raise ValueError('class_frequencies must be positive.')
            if quality_beta == 0:
                weights = torch.ones_like(frequencies)
            else:
                effective = 1.0 - quality_beta**frequencies
                weights = (1.0 - quality_beta) / effective.clamp_min(1e-8)
            weights = weights / weights.mean()
        else:
            weights = torch.ones(self.num_classes)
        self.register_buffer('quality_class_weights', weights)

    @staticmethod
    def _soft_boundary(probability: Tensor) -> Tensor:
        dilation = F.max_pool2d(
            probability.flatten(0, 1).unsqueeze(1),
            kernel_size=3,
            stride=1,
            padding=1)
        erosion = -F.max_pool2d(
            -probability.flatten(0, 1).unsqueeze(1),
            kernel_size=3,
            stride=1,
            padding=1)
        return (dilation - erosion).reshape_as(probability)

    def _quality_features(
            self,
            mask_logits: Tensor,
            boundary_logits: Tensor,
            distance_logits: Tensor) -> Tensor:
        mask_probability = mask_logits.sigmoid()
        boundary_probability = boundary_logits.sigmoid()
        distance_probability = torch.sigmoid(2.0 * distance_logits)
        soft_boundary = self._soft_boundary(mask_probability)

        confidence = (
            (mask_probability - 0.5).abs() * 2.0).mean(dim=(-1, -2))
        occupancy = mask_probability.mean(dim=(-1, -2))
        boundary_alignment = 1.0 - (
            soft_boundary
            - boundary_probability).abs().mean(dim=(-1, -2))
        distance_alignment = 1.0 - (
            mask_probability
            - distance_probability).abs().mean(dim=(-1, -2))
        boundary_confidence = (
            (boundary_probability - 0.5).abs() * 2.0
        ).mean(dim=(-1, -2)).expand_as(confidence)
        return torch.stack(
            (
                confidence,
                occupancy,
                boundary_alignment,
                distance_alignment,
                boundary_confidence,
            ),
            dim=-1).clamp_(0.0, 1.0)

    def forward_with_aux(
            self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        x = self._decode_features(x)
        raw_mask_logits = self.conv_logits(x)
        boundary_logits = self.boundary_logits(x)
        distance_logits = self.distance_logits(x)

        boundary_band = boundary_logits.sigmoid()
        refinement = (
            torch.tanh(self.distance_refine_gate)
            * boundary_band
            * distance_logits)
        mask_logits = raw_mask_logits + refinement
        quality_features = self._quality_features(
            mask_logits, boundary_logits, distance_logits)
        quality_logits = self.quality_mlp(
            quality_features.detach()).squeeze(-1)
        return (
            mask_logits,
            boundary_logits,
            distance_logits,
            quality_logits)

    def loss_and_target(
            self,
            mask_preds: Tensor,
            sampling_results: List[SamplingResult],
            batch_gt_instances: InstanceList,
            rcnn_train_cfg: ConfigDict,
            boundary_preds: Tensor = None,
            distance_preds: Tensor = None,
            quality_preds: Tensor = None) -> dict:
        result = super().loss_and_target(
            mask_preds=mask_preds,
            sampling_results=sampling_results,
            batch_gt_instances=batch_gt_instances,
            rcnn_train_cfg=rcnn_train_cfg,
            boundary_preds=boundary_preds,
            distance_preds=distance_preds)
        if mask_preds.size(0) == 0:
            result['loss_mask']['loss_structure_quality'] = (
                mask_preds.sum())
            return result

        pos_labels = torch.cat([
            sample.pos_gt_labels for sample in sampling_results
        ])
        indices = torch.arange(
            mask_preds.size(0), device=mask_preds.device)
        selected_masks = mask_preds[indices, pos_labels]
        selected_quality = quality_preds[indices, pos_labels].sigmoid()
        target_masks = result['mask_targets'].float()

        with torch.no_grad():
            binary_masks = (selected_masks.sigmoid() >= 0.5).float()
            intersection = (
                binary_masks * target_masks).sum(dim=(-1, -2))
            union = (
                binary_masks + target_masks
                - binary_masks * target_masks).sum(dim=(-1, -2))
            quality_targets = intersection / union.clamp_min(1.0)

        quality_loss = F.smooth_l1_loss(
            selected_quality,
            quality_targets,
            beta=0.1,
            reduction='none')
        sample_weights = self.quality_class_weights[pos_labels]
        quality_loss = (
            (quality_loss * sample_weights).sum()
            / sample_weights.sum().clamp_min(1.0))
        result['loss_mask']['loss_structure_quality'] = (
            quality_loss * self.quality_loss_weight)
        result['loss_mask']['structure_quality_target'] = (
            quality_targets.mean().detach())
        result['loss_mask']['structure_refine_gate'] = (
            torch.tanh(self.distance_refine_gate).detach())
        return result
