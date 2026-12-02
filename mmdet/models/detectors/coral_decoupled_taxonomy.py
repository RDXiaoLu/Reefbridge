# Copyright (c) OpenMMLab. All rights reserved.
import json
from collections import Counter
from pathlib import Path
from typing import Sequence

import torch
from mmdet.registry import MODELS
from .cascade_rcnn import CascadeRCNN


@MODELS.register_module()
class CoralDecoupledTaxonomyCascadeRCNN(CascadeRCNN):
    """Train only coral discovery and mask-guided taxonomy paths.

    ReefStruct remains a frozen source anchor. This makes the A -> A+B
    comparison strict: localization and mask decoding cannot drift while B
    learns to rescue foreground instances and correct long-tailed genus
    labels.
    """

    def __init__(
            self,
            *args,
            trainable_patterns: Sequence[str] = (
                'coralness_head',
                'coralness_fusion_logit',
                'silhouette_logits',
                'taxonomy_projection',
                'taxonomy_classifier',
                'taxonomy_fusion_logit',
            ),
            class_frequency_ann_file: str = None,
            class_names: Sequence[str] = (),
            **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if class_frequency_ann_file is not None:
            self._load_class_frequencies(
                class_frequency_ann_file, class_names)
        self.trainable_patterns = tuple(trainable_patterns)
        trainable = []
        for name, parameter in self.named_parameters():
            enabled = any(
                pattern in name for pattern in self.trainable_patterns)
            parameter.requires_grad_(enabled)
            if enabled:
                trainable.append(name)
        if not trainable:
            raise ValueError(
                'trainable_patterns did not match any model parameters.')

    def _load_class_frequencies(
            self,
            annotation_file: str,
            class_names: Sequence[str]) -> None:
        """Load the source-island prior used by Balanced Softmax."""
        path = Path(annotation_file)
        if not path.is_file():
            raise FileNotFoundError(
                f'Class-frequency annotation file not found: {path}')
        with path.open('r', encoding='utf-8') as file:
            dataset = json.load(file)
        category_names = {
            int(category['id']): str(category['name'])
            for category in dataset['categories']
        }
        counts = Counter(
            category_names[int(annotation['category_id'])]
            for annotation in dataset['annotations'])
        if not class_names:
            class_names = tuple(
                category_names[key] for key in sorted(category_names))
        frequencies = torch.tensor(
            [counts[name] for name in class_names], dtype=torch.float32)
        if len(frequencies) != self.roi_head.mask_head[-1].num_classes:
            raise ValueError(
                'class_names must match the taxonomy class count.')
        if torch.any(frequencies <= 0):
            raise ValueError(
                'Every source taxonomy class needs at least one instance.')
        for mask_head in self.roi_head.mask_head:
            mask_head.taxonomy_log_frequencies.copy_(frequencies.log())

    def train(self, mode: bool = True):
        """Keep the frozen ReefStruct anchor deterministic."""
        super().train(mode)
        if mode:
            self.backbone.eval()
            if self.with_neck:
                self.neck.eval()
            if self.with_rpn:
                self.rpn_head.eval()
            for bbox_head in self.roi_head.bbox_head:
                bbox_head.eval()
                bbox_head.coralness_head.train()
            for mask_head in self.roi_head.mask_head:
                mask_head.eval()
                for module_name in (
                        'silhouette_logits',
                        'taxonomy_projection',
                        'taxonomy_classifier',
                        'taxonomy_target_adapter'):
                    module = getattr(mask_head, module_name, None)
                    if module is not None and any(
                            parameter.requires_grad
                            for parameter in module.parameters()):
                        module.train()
        return self
