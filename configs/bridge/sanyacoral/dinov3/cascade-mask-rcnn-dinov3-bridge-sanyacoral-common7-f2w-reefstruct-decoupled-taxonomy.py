_base_ = (
    './cascade-mask-rcnn-dinov3-bridge-sanyacoral-common7-'
    'f2w-reefstruct.py')

# Core B: Coral Discovery and Mask-guided Taxonomy Decoupling (CDMT).
#
# Motivation:
# - a seven-way long-tailed classifier can reject rare coral genera as
#   background before their morphology is recognized;
# - underwater colour is island-specific, while colony silhouette, boundary,
#   interior texture organization, and local context are more transferable.
#
# CDMT therefore separates:
# 1. category-agnostic coral discovery, trained on every positive/negative RoI;
# 2. genus recognition from mask interior/boundary/context descriptors;
# 3. pre-NMS consensus with the frozen source classifier.
#
# Only these new paths are trainable. No Wuzhizhou image, annotation, or pseudo
# label is used during training, so this remains a strict source-only DG run.

# Exact Fenjiezhou training counts in the released common-seven split.
common7_frequencies = (1414, 596, 1134, 328, 23, 216, 103)

model = dict(
    type='CoralDecoupledTaxonomyCascadeRCNN',
    trainable_patterns=(
        'coralness_head',
        'coralness_fusion_logit',
        'silhouette_logits',
        'taxonomy_projection',
        'taxonomy_classifier',
        'taxonomy_fusion_logit',
    ),
    roi_head=dict(
        type='CoralDiscoveryTaxonomyRoIHead',
        taxonomy_pre_nms_topk=300,
        taxonomy_min_score=0.01,
        bbox_head=[
            dict(
                type='CoralDiscoveryReefBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=7,
                texture_dilations=(1, 2, 3),
                context_kernel_size=5,
                coralness_loss_weight=0.5,
                coralness_gate_init=-2.0,
                coralness_max_weight=0.75,
                # Kept frozen and exactly zero throughout source training.
                target_cls_adapter_channels=256,
                target_cls_adapter_scale=0.20,
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.1, 0.1, 0.2, 0.2]),
                reg_class_agnostic=False,
                loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=1.0),
                loss_bbox=dict(type='L1Loss', loss_weight=1.0)),
            dict(
                type='CoralDiscoveryReefBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=7,
                texture_dilations=(1, 2, 3),
                context_kernel_size=5,
                coralness_loss_weight=0.5,
                coralness_gate_init=-2.0,
                coralness_max_weight=0.75,
                target_cls_adapter_channels=256,
                target_cls_adapter_scale=0.20,
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.05, 0.05, 0.1, 0.1]),
                reg_class_agnostic=False,
                loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=1.0),
                loss_bbox=dict(type='L1Loss', loss_weight=1.0)),
            dict(
                type='CoralDiscoveryReefBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=7,
                texture_dilations=(1, 2, 3),
                context_kernel_size=5,
                coralness_loss_weight=0.5,
                coralness_gate_init=-2.0,
                coralness_max_weight=0.75,
                target_cls_adapter_channels=256,
                target_cls_adapter_scale=0.20,
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.033, 0.033, 0.067, 0.067]),
                reg_class_agnostic=False,
                loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=1.0),
                loss_bbox=dict(type='L1Loss', loss_weight=1.0)),
        ],
        mask_head=dict(
            type='CoralTaxonomyMaskHead',
            num_convs=4,
            in_channels=256,
            conv_out_channels=256,
            num_classes=7,
            boundary_loss_weight=0.35,
            boundary_dice_weight=0.35,
            distance_loss_weight=0.15,
            distance_steps=4,
            target_structure_adapter_channels=64,
            target_structure_adapter_scale=0.20,
            taxonomy_embed_channels=256,
            taxonomy_scale=10.0,
            taxonomy_loss_weight=1.0,
            taxonomy_consensus_weight=0.5,
            taxonomy_gate_init=-2.0,
            taxonomy_max_weight=0.75,
            # Zero at initialization; ASPT later learns this bounded residual.
            taxonomy_adapter_scale=0.35,
            silhouette_loss_weight=0.35,
            silhouette_dice_weight=0.35,
            class_frequencies=common7_frequencies,
            loss_mask=dict(
                type='CrossEntropyLoss',
                use_mask=True,
                loss_weight=1.0))))

# This is a strict continuation from the source-selected A checkpoint.
# Pass A through --cfg-options load_from=...; do not resume its optimizer.
load_from = None
resume = False

train_cfg = dict(
    _delete_=True,
    type='IterBasedTrainLoop',
    max_iters=2500,
    val_interval=500)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=100),
    dict(
        type='MultiStepLR',
        begin=0,
        end=2500,
        by_epoch=False,
        milestones=[1800, 2300],
        gamma=0.1),
]

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=0.001,
        weight_decay=0.0001),
    clip_grad=dict(max_norm=5, norm_type=2))

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=20),
    checkpoint=dict(
        type='CheckpointHook',
        interval=500,
        by_epoch=False,
        max_keep_ckpts=4,
        save_best='coco/segm_mAP',
        rule='greater'))

randomness = dict(seed=42, diff_rank_seed=True)
auto_scale_lr = dict(enable=False)
find_unused_parameters = False

work_dir = (
    'work_dirs/sanyacoral/strict_ablation/'
    'baseline_ab_decoupled_taxonomy_f2w')
