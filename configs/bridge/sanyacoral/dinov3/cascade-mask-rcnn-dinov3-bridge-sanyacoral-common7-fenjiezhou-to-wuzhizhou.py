_base_ = './cascade-mask-rcnn-dinov3-bridge-sanyacoral-common7.py'

import os

# Closed-set cross-island protocol. Target train labels are never read.

# Keep the original repository layout as the default while allowing server
# deployments to point at, for example, data/images and data/annotations.
sanyacoral_img_root = os.path.join(os.environ.get(
    'SANYACORAL_IMAGE_ROOT', 'data/SanyaCoral/images'), '')
sanyacoral_ann_root = os.path.join(os.environ.get(
    'SANYACORAL_ANN_ROOT', 'data/SanyaCoral/annotations_instance'), '')
dinov3_pretrain = os.environ.get(
    'DINOV3_PRETRAIN',
    'pretrain/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')

model = dict(
    backbone=dict(
        init_cfg=dict(type='Pretrained', checkpoint=dinov3_pretrain)))

train_dataloader = dict(
    dataset=dict(
        metainfo=dict(classes={{_base_.common7_classes}}),
        ann_file=(sanyacoral_ann_root +
                  'sanyacoral_common7_fenjiezhou_train.json'),
        data_prefix=dict(img=sanyacoral_img_root)))

val_dataloader = dict(
    dataset=dict(
        metainfo=dict(classes={{_base_.common7_classes}}),
        ann_file=(sanyacoral_ann_root +
                  'sanyacoral_common7_fenjiezhou_val.json'),
        data_prefix=dict(img=sanyacoral_img_root)))

test_dataloader = dict(
    dataset=dict(
        metainfo=dict(classes={{_base_.common7_classes}}),
        ann_file=(sanyacoral_ann_root +
                  'sanyacoral_common7_wuzhizhou_val.json'),
        data_prefix=dict(img=sanyacoral_img_root)))

val_evaluator = dict(
    ann_file=(sanyacoral_ann_root +
              'sanyacoral_common7_fenjiezhou_val.json'))

test_evaluator = dict(
    ann_file=(sanyacoral_ann_root +
              'sanyacoral_common7_wuzhizhou_val.json'))

target_unlabeled_ann_file = (
    sanyacoral_ann_root +
    'sanyacoral_common7_wuzhizhou_train_unlabeled.json')

work_dir = 'work_dirs/sanyacoral/common7_fenjiezhou_to_wuzhizhou'
