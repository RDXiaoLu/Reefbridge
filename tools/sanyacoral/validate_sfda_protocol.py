"""Check the annotation-free F2W adaptation protocol without building a model."""

import argparse
import json
from pathlib import Path

from mmengine.config import Config


TRAIN = 'sanyacoral_common7_wuzhizhou_train_unlabeled.json'
HELD_OUT = 'sanyacoral_common7_wuzhizhou_val.json'


def pipeline_types(node):
    if isinstance(node, dict):
        if isinstance(node.get('type'), str):
            yield node['type']
        for value in node.values():
            yield from pipeline_types(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from pipeline_types(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--require-inputs', action='store_true')
    args = parser.parse_args()
    cfg = Config.fromfile(args.config, import_custom_modules=False)
    train, test = cfg.train_dataloader.dataset, cfg.test_dataloader.dataset
    train_ann, test_ann = Path(train.ann_file), Path(test.ann_file)
    errors = []
    if train_ann.name != TRAIN:
        errors.append(f'Unexpected adaptation annotation: {train_ann}')
    if test_ann.name != HELD_OUT or Path(cfg.test_evaluator.ann_file) != test_ann:
        errors.append(f'Unexpected held-out annotation: {test_ann}')
    if any(cfg.get(key) is not None for key in
           ('val_cfg', 'val_dataloader', 'val_evaluator')):
        errors.append('Validation is enabled during adaptation.')
    transforms = set(pipeline_types(train.pipeline))
    if 'LoadAnnotations' in transforms or 'LoadEmptyAnnotations' not in transforms:
        errors.append('Expected empty annotations in the training pipeline.')
    if cfg.default_hooks.checkpoint.get('save_best') is not None:
        errors.append('Best-checkpoint selection is enabled.')
    for path, labeled in ((train_ann, False), (test_ann, True)):
        if path.is_file():
            instances = json.loads(path.read_text(encoding='utf-8')).get('annotations')
            if not isinstance(instances, list) or bool(instances) != labeled:
                errors.append(f'Unexpected annotation content: {path}')
        elif args.require_inputs:
            errors.append(f'Missing inputs: {path}')
    if args.require_inputs:
        for path in (Path(train.data_prefix.img), Path(cfg.load_from)):
            if not path.exists():
                errors.append(f'Missing inputs: {path}')
    print(json.dumps(dict(pass_=not errors, train_ann=str(train_ann),
                          held_out_ann=str(test_ann), errors=errors), indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
