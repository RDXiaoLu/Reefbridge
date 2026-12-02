_base_ = (
    './cascade-mask-rcnn-dinov3-bridge-sanyacoral-common7-'
    'f2w-reefstruct-decoupled-taxonomy.py')

import os

# Every comparison method starts from this exact source-only CDMT anchor.
source_detector = {{_base_.model}}
common7_classes = {{_base_.common7_classes}}
common7_frequencies = {{_base_.common7_frequencies}}
sanyacoral_img_root = {{_base_.sanyacoral_img_root}}
target_unlabeled_ann_file = {{_base_.target_unlabeled_ann_file}}

sfda_source_checkpoint = os.environ.get(
    'SANYACORAL_SFDA_SOURCE_CKPT',
    'work_dirs/sanyacoral/strict_ablation/'
    'baseline_ab_decoupled_taxonomy_f2w/'
    'best_coco_segm_mAP_iter_500.pth')
sfda_max_iters = int(os.environ.get('SANYACORAL_SFDA_MAX_ITERS', '3000'))
sfda_checkpoint_interval = int(os.environ.get(
    'SANYACORAL_SFDA_CHECKPOINT_INTERVAL', str(sfda_max_iters)))

sfda_data_preprocessor = dict(
    type='MultiBranchDataPreprocessor',
    data_preprocessor=dict(
        type='DetDataPreprocessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_mask=True,
        pad_size_divisor=32))

sfda_head_patterns = (
    'neck',
    'rpn_head',
    'roi_head',
)

branch_meta_keys = (
    'img_id',
    'img_path',
    'ori_shape',
    'img_shape',
    'scale_factor',
    'homography_matrix',
)

weak_pipeline = [
    dict(type='PackDetInputs', meta_keys=branch_meta_keys),
]

strong_pipeline = [
    dict(
        type='RandomUnderwaterDegradation',
        prob=0.8,
        severity_range=(0.03, 0.35),
        beta_bgr_ranges=(
            (0.12, 0.42),
            (0.18, 0.55),
            (0.35, 0.90),
        ),
        ambient_bgr_ranges=(
            (0.28, 0.62),
            (0.22, 0.52),
            (0.08, 0.28),
        ),
        exposure_range=(0.88, 1.12),
        spatial_slope_range=(-0.12, 0.12),
        radial_depth_range=(0.0, 0.15),
        blur_prob=0.30,
        blur_sigma_range=(0.10, 0.65),
        noise_std_range=(0.0, 0.007)),
    dict(
        type='PhotoMetricDistortion',
        brightness_delta=14,
        contrast_range=(0.88, 1.12),
        saturation_range=(0.88, 1.12),
        hue_delta=4),
    dict(type='PackDetInputs', meta_keys=branch_meta_keys),
]

target_train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadEmptyAnnotations'),
    # All compared methods use photometric-only strong views, so teacher
    # boxes and masks stay geometrically aligned with the student view.
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(
        type='MultiBranch',
        branch_field=['unsup_teacher', 'unsup_student'],
        unsup_teacher=weak_pipeline,
        unsup_student=strong_pipeline),
]

train_dataloader = dict(
    _delete_=True,
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='CocoDataset',
        data_root='',
        metainfo=dict(classes=common7_classes),
        ann_file=target_unlabeled_ann_file,
        data_prefix=dict(img=sanyacoral_img_root),
        filter_cfg=dict(filter_empty_gt=False),
        pipeline=target_train_pipeline,
        backend_args=None))

# Strict source-free protocol: source validation is not constructed or read
# during adaptation. The predeclared final iteration is always evaluated.
train_cfg = dict(
    _delete_=True,
    type='IterBasedTrainLoop',
    max_iters=sfda_max_iters)
val_cfg = None
val_dataloader = None
val_evaluator = None
test_cfg = dict(_delete_=True, type='TestLoop')

load_from = sfda_source_checkpoint
resume = False

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=0.1,
        by_epoch=False,
        begin=0,
        end=max(10, min(100, sfda_max_iters // 10))),
    dict(
        type='MultiStepLR',
        begin=0,
        end=sfda_max_iters,
        by_epoch=False,
        milestones=[
            max(1, int(sfda_max_iters * 0.70)),
            max(2, int(sfda_max_iters * 0.90)),
        ],
        gamma=0.1),
]

optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    clip_grad=dict(max_norm=2, norm_type=2))

default_hooks = dict(
    logger=dict(type='LoggerHook', interval=20),
    checkpoint=dict(
        type='CheckpointHook',
        interval=sfda_checkpoint_interval,
        by_epoch=False,
        max_keep_ckpts=2,
        save_best=None))

custom_hooks = []
randomness = dict(seed=42, diff_rank_seed=True)
auto_scale_lr = dict(enable=False)
find_unused_parameters = True
