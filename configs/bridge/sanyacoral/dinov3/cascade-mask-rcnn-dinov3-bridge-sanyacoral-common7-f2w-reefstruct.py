_base_ = (
    './cascade-mask-rcnn-dinov3-bridge-sanyacoral-common7-'
    'fenjiezhou-to-wuzhizhou.py')

# Core A: Reef Structural Decoder (RSD).
#
# 1. Every Cascade box stage explicitly separates colony-scale morphology
#    from multi-dilation surface texture before classification/regression.
# 2. The mask decoder exchanges interior and boundary information and learns
#    auxiliary class-agnostic boundaries and signed distance fields.
# 3. New residual gates start at zero, so the source baseline checkpoint is a
#    stable initialization rather than a randomly perturbed detector.

model = dict(
    roi_head=dict(
        type='ReefCascadeRoIHead',
        bbox_head=[
            dict(
                type='ReefTextureShared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=7,
                texture_dilations=(1, 2, 3),
                context_kernel_size=5,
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
                type='ReefTextureShared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=7,
                texture_dilations=(1, 2, 3),
                context_kernel_size=5,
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
                type='ReefTextureShared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=7,
                texture_dilations=(1, 2, 3),
                context_kernel_size=5,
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
            type='CoralBoundaryDistanceMaskHead',
            num_convs=4,
            in_channels=256,
            conv_out_channels=256,
            num_classes=7,
            boundary_loss_weight=0.35,
            boundary_dice_weight=0.35,
            distance_loss_weight=0.15,
            distance_steps=4,
            loss_mask=dict(
                type='CrossEntropyLoss',
                use_mask=True,
                loss_weight=1.0))))

# This is a continuation experiment, not a second source pretraining run.
# Pass the existing F->W baseline checkpoint through --cfg-options load_from=.
load_from = None
resume = False

train_cfg = dict(
    _delete_=True,
    type='IterBasedTrainLoop',
    max_iters=6000,
    val_interval=1000)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=200),
    dict(
        type='MultiStepLR',
        begin=0,
        end=6000,
        by_epoch=False,
        milestones=[4500, 5500],
        gamma=0.1),
]

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='SGD', lr=0.0005, momentum=0.9, weight_decay=0.0001),
    paramwise_cfg=dict(
        custom_keys={
            'backbone': dict(lr_mult=0.1),
            'context_branch': dict(lr_mult=2.0),
            'texture_branch': dict(lr_mult=2.0),
            'texture_fusion': dict(lr_mult=2.0),
            'texture_conditioner': dict(lr_mult=2.0),
            'interior_branch': dict(lr_mult=2.0),
            'boundary_branch': dict(lr_mult=2.0),
            'boundary_logits': dict(lr_mult=2.0),
            'distance_logits': dict(lr_mult=2.0),
        }),
    clip_grad=dict(max_norm=10, norm_type=2))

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

work_dir = 'work_dirs/sanyacoral/strict_ablation/baseline_a_reefstruct_f2w'
