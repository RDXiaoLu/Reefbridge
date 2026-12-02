_base_ = '../../cityscapes/dinov3/faster-rcnn-dinov3-bridge-cityscape.py'

# SanyaCoral clean supervised baseline.
#
# This intentionally disables the Cityscapes-specific domain adaptation
# augmentation inherited by the old config and only changes the dataset and
# class count. Keep this as the stable baseline before adding cross-island DG/DA
# modules.

model = dict(
    roi_head=dict(
        bbox_head=dict(num_classes=19)))

dataset_type = 'CocoDataset'
sanyacoral_classes = (
    'Acropora',
    'Acroporidae',
    'Porites',
    'Favites',
    'Turbinaria',
    'Montipora',
    'Lobophyllia',
    'Platygyra',
    'Pocillopora',
    'Alcyonacea',
    'Astreopora',
    'Dipsastraea',
    'Goniopora',
    'Lobophytum',
    'Pavona',
    'Sarcophyton',
    'Sinularia',
    'Stichodactyla',
    'Tubipora',
)
sanyacoral_img_root = 'data/SanyaCoral/images/'
sanyacoral_ann_root = 'data/SanyaCoral/annotations/'

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='RandomResize',
        scale=(1333, 800),
        ratio_range=(0.8, 1.5),
        keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction'))
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root='',
        metainfo=dict(classes=sanyacoral_classes),
        ann_file=sanyacoral_ann_root + 'sanyacoral_train.json',
        data_prefix=dict(img=sanyacoral_img_root),
        filter_cfg=dict(filter_empty_gt=True),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        _delete_=True,
        type=dataset_type,
        data_root='',
        metainfo=dict(classes=sanyacoral_classes),
        ann_file=sanyacoral_ann_root + 'sanyacoral_val.json',
        data_prefix=dict(img=sanyacoral_img_root),
        test_mode=True,
        pipeline=test_pipeline))

test_dataloader = val_dataloader

val_evaluator = dict(
    _delete_=True,
    type='CocoMetric',
    ann_file=sanyacoral_ann_root + 'sanyacoral_val.json',
    metric='bbox',
    classwise=True,
    format_only=False)
test_evaluator = val_evaluator

train_cfg = dict(type='IterBasedTrainLoop', max_iters=12000, val_interval=2000)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(
        type='MultiStepLR',
        begin=0,
        end=12000,
        by_epoch=False,
        milestones=[9000, 11000],
        gamma=0.1)
]

default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', interval=2000, max_keep_ckpts=3,
                    save_best='coco/bbox_mAP', rule='greater'))

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.005, momentum=0.9, weight_decay=0.0001),
    clip_grad=dict(max_norm=35, norm_type=2))

auto_scale_lr = dict(enable=True, base_batch_size=2)

work_dir = 'work_dirs/sanyacoral/faster_rcnn_dinov3_bridge'
