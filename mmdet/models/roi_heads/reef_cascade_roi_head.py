# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from mmdet.models.task_modules.samplers import SamplingResult
from mmdet.models.test_time_augs import merge_aug_masks
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox2roi
from mmdet.utils import ConfigType, InstanceList
from ..utils.misc import empty_instances
from .cascade_roi_head import CascadeRoIHead


@MODELS.register_module()
class ReefCascadeRoIHead(CascadeRoIHead):
    """Cascade RoI head that propagates auxiliary coral mask predictions."""

    def _mask_forward(self, stage: int, x: Tuple[Tensor],
                      rois: Tensor) -> dict:
        mask_roi_extractor = self.mask_roi_extractor[stage]
        mask_head = self.mask_head[stage]
        mask_feats = mask_roi_extractor(
            x[:mask_roi_extractor.num_inputs], rois)
        if hasattr(mask_head, 'forward_with_aux'):
            predictions = mask_head.forward_with_aux(mask_feats)
            if isinstance(predictions, dict):
                if 'mask_preds' not in predictions:
                    raise KeyError(
                        'forward_with_aux dictionary needs mask_preds.')
                return predictions
            elif len(predictions) == 3:
                mask_preds, boundary_preds, distance_preds = predictions
                result = {}
            elif len(predictions) == 4:
                (mask_preds, boundary_preds, distance_preds,
                 quality_preds) = predictions
                result = dict(quality_preds=quality_preds)
            else:
                raise ValueError(
                    'forward_with_aux must return 3 or 4 tensors.')
            result.update(
                mask_preds=mask_preds,
                boundary_preds=boundary_preds,
                distance_preds=distance_preds)
            return result
        return dict(mask_preds=mask_head(mask_feats))

    def mask_loss(
            self,
            stage: int,
            x: Tuple[Tensor],
            sampling_results: List[SamplingResult],
            batch_gt_instances: InstanceList) -> dict:
        pos_rois = bbox2roi([res.pos_priors for res in sampling_results])
        mask_results = self._mask_forward(stage, x, pos_rois)
        mask_head = self.mask_head[stage]
        extra_predictions = {
            key: mask_results[key]
            for key in (
                'boundary_preds',
                'distance_preds',
                'quality_preds',
                'silhouette_preds',
                'taxonomy_preds',
            )
            if key in mask_results
        }
        mask_loss_and_target = mask_head.loss_and_target(
            mask_preds=mask_results['mask_preds'],
            sampling_results=sampling_results,
            batch_gt_instances=batch_gt_instances,
            rcnn_train_cfg=self.train_cfg[stage],
            **extra_predictions)
        mask_results.update(mask_loss_and_target)
        return mask_results

    def predict_mask(
            self,
            x: Tuple[Tensor],
            batch_img_metas: List[dict],
            results_list: InstanceList,
            rescale: bool = False) -> InstanceList:
        """Predict masks and optional structure-derived mask quality."""
        bboxes = [result.bboxes for result in results_list]
        mask_rois = bbox2roi(bboxes)
        if mask_rois.shape[0] == 0:
            return empty_instances(
                batch_img_metas,
                mask_rois.device,
                task_type='mask',
                instance_results=results_list,
                mask_thr_binary=self.test_cfg.mask_thr_binary)

        counts = [len(result) for result in results_list]
        stage_masks = []
        stage_qualities = []
        for stage in range(self.num_stages):
            mask_results = self._mask_forward(stage, x, mask_rois)
            split_masks = mask_results['mask_preds'].split(counts, 0)
            stage_masks.append([
                prediction.sigmoid().detach()
                for prediction in split_masks
            ])
            if 'quality_preds' in mask_results:
                split_quality = mask_results['quality_preds'].split(counts, 0)
                per_image_quality = []
                for quality, result in zip(split_quality, results_list):
                    indices = torch.arange(
                        len(result), device=quality.device)
                    per_image_quality.append(
                        quality.sigmoid()[indices, result.labels])
                stage_qualities.append(per_image_quality)

        merged_masks = []
        for image_index in range(len(batch_img_metas)):
            masks = [
                predictions[image_index]
                for predictions in stage_masks
            ]
            merged_masks.append(
                merge_aug_masks(masks, batch_img_metas[image_index]))

        results_list = self.mask_head[-1].predict_by_feat(
            mask_preds=merged_masks,
            results_list=results_list,
            batch_img_metas=batch_img_metas,
            rcnn_test_cfg=self.test_cfg,
            rescale=rescale,
            activate_map=True)

        if stage_qualities:
            for image_index, result in enumerate(results_list):
                quality = torch.stack([
                    predictions[image_index]
                    for predictions in stage_qualities
                ]).mean(dim=0)
                result.mask_scores = result.scores * quality
        return results_list


@MODELS.register_module()
class CoralnessOnlyRoIHead(ReefCascadeRoIHead):
    """RoI head for the coralness-only CDMT ablation.

    The parent CDMT config supplies taxonomy pre-NMS options.  This dedicated
    ablation head consumes those inherited options but intentionally keeps
    the standard ReefCascade prediction path, so no taxonomy evidence is
    evaluated or fused.
    """

    def __init__(
            self,
            taxonomy_pre_nms_topk: int = 300,
            taxonomy_min_score: float = 0.01,
            *args,
            **kwargs) -> None:
        super().__init__(*args, **kwargs)


@MODELS.register_module()
class CoralDiscoveryTaxonomyRoIHead(ReefCascadeRoIHead):
    """Fuse mask-guided taxonomy evidence before class-wise NMS.

    Only the most plausible pre-NMS RoIs are sent through the final mask
    decoder. This keeps the additional morphology reasoning affordable while
    allowing genus evidence to correct labels before class-wise suppression.
    """

    def __init__(
            self,
            taxonomy_pre_nms_topk: int = 300,
            taxonomy_min_score: float = 0.01,
            *args,
            **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if taxonomy_pre_nms_topk < 1:
            raise ValueError('taxonomy_pre_nms_topk must be positive.')
        if not 0.0 <= taxonomy_min_score <= 1.0:
            raise ValueError('taxonomy_min_score must be in [0, 1].')
        self.taxonomy_pre_nms_topk = int(taxonomy_pre_nms_topk)
        self.taxonomy_min_score = float(taxonomy_min_score)
        self._positive_anchor_logits = {}

    def bbox_loss(self, stage: int, x: Tuple[Tensor],
                  sampling_results: List[SamplingResult]) -> dict:
        result = super().bbox_loss(stage, x, sampling_results)
        labels = result['bbox_targets'][0]
        positive = (labels >= 0) & (
            labels < self.bbox_head[stage].num_classes)
        self._positive_anchor_logits[stage] = (
            result['cls_score'][positive])
        return result

    def mask_loss(
            self,
            stage: int,
            x: Tuple[Tensor],
            sampling_results: List[SamplingResult],
            batch_gt_instances: InstanceList) -> dict:
        pos_rois = bbox2roi([res.pos_priors for res in sampling_results])
        mask_results = self._mask_forward(stage, x, pos_rois)
        mask_head = self.mask_head[stage]
        extra_predictions = {
            key: mask_results[key]
            for key in (
                'boundary_preds',
                'distance_preds',
                'quality_preds',
                'silhouette_preds',
                'taxonomy_preds',
            )
            if key in mask_results
        }
        if 'taxonomy_preds' in mask_results:
            extra_predictions['anchor_cls_preds'] = (
                self._positive_anchor_logits.pop(stage, None))
        mask_loss_and_target = mask_head.loss_and_target(
            mask_preds=mask_results['mask_preds'],
            sampling_results=sampling_results,
            batch_gt_instances=batch_gt_instances,
            rcnn_train_cfg=self.train_cfg[stage],
            **extra_predictions)
        mask_results.update(mask_loss_and_target)
        return mask_results

    def _fuse_taxonomy(
            self,
            x: Tuple[Tensor],
            rois: Tuple[Tensor],
            cls_scores: List[Tensor]) -> List[Tensor]:
        num_classes = self.bbox_head[-1].num_classes
        selected_indices = []
        selected_rois = []
        for image_rois, image_scores in zip(rois, cls_scores):
            foreground_scores = F.softmax(
                image_scores, dim=-1)[:, :num_classes].amax(dim=-1)
            valid = torch.nonzero(
                foreground_scores >= self.taxonomy_min_score,
                as_tuple=False).squeeze(1)
            if len(valid) > self.taxonomy_pre_nms_topk:
                _, order = foreground_scores[valid].topk(
                    self.taxonomy_pre_nms_topk)
                valid = valid[order]
            selected_indices.append(valid)
            selected_rois.append(image_rois[valid])

        counts = [len(indices) for indices in selected_indices]
        if sum(counts) == 0:
            return cls_scores

        taxonomy_results = self._mask_forward(
            self.num_stages - 1, x, torch.cat(selected_rois, dim=0))
        if 'taxonomy_preds' not in taxonomy_results:
            raise RuntimeError(
                'CoralDiscoveryTaxonomyRoIHead requires taxonomy_preds.')
        taxonomy_per_image = taxonomy_results['taxonomy_preds'].split(
            counts, dim=0)
        mask_head = self.mask_head[-1]
        fusion_weight = mask_head.taxonomy_fusion_weight()

        fused_scores = []
        for image_scores, indices, taxonomy in zip(
                cls_scores, selected_indices, taxonomy_per_image):
            image_scores = image_scores.clone()
            if len(indices) > 0:
                taxonomy = taxonomy - taxonomy.mean(dim=-1, keepdim=True)
                image_scores[indices, :num_classes] = (
                    image_scores[indices, :num_classes]
                    + fusion_weight * taxonomy)
            fused_scores.append(image_scores)
        return fused_scores

    def predict_bbox(
            self,
            x: Tuple[Tensor],
            batch_img_metas: List[dict],
            rpn_results_list: InstanceList,
            rcnn_test_cfg: ConfigType,
            rescale: bool = False,
            **kwargs) -> InstanceList:
        proposals = [result.bboxes for result in rpn_results_list]
        counts = tuple(len(proposal) for proposal in proposals)
        rois = bbox2roi(proposals)
        if rois.shape[0] == 0:
            return empty_instances(
                batch_img_metas,
                rois.device,
                task_type='bbox',
                box_type=self.bbox_head[-1].predict_box_type,
                num_classes=self.bbox_head[-1].num_classes,
                score_per_cls=rcnn_test_cfg is None)

        rois, cls_scores, bbox_preds = self._refine_roi(
            x=x,
            rois=rois,
            batch_img_metas=batch_img_metas,
            num_proposals_per_img=counts,
            **kwargs)
        cls_scores = self._fuse_taxonomy(x, rois, cls_scores)
        return self.bbox_head[-1].predict_by_feat(
            rois=rois,
            cls_scores=cls_scores,
            bbox_preds=bbox_preds,
            batch_img_metas=batch_img_metas,
            rescale=rescale,
            rcnn_test_cfg=rcnn_test_cfg)
