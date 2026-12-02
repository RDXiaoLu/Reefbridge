"""Rebuild strict Common-7 splits from existing SanyaCoral COCO files."""

import argparse
import json
import os
from pathlib import Path

from convert_sanyacoral_to_coco import (COMMON7_CATEGORY_NAMES,
                                        select_categories, summarize_coco,
                                        unlabeled)


PAPER_COUNTS = {
    'sanyacoral_common7_fenjiezhou_all.json': (1765, 5062),
    'sanyacoral_common7_fenjiezhou_train.json': (1406, 3814),
    'sanyacoral_common7_fenjiezhou_val.json': (359, 1248),
    'sanyacoral_common7_fenjiezhou_train_unlabeled.json': (1406, 0),
    'sanyacoral_common7_wuzhizhou_all.json': (1397, 5390),
    'sanyacoral_common7_wuzhizhou_train.json': (1185, 4154),
    'sanyacoral_common7_wuzhizhou_val.json': (212, 1236),
    'sanyacoral_common7_wuzhizhou_train_unlabeled.json': (1185, 0),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--ann-dir',
        required=True,
        help='Directory containing sanyacoral_<island>_<split>.json files.')
    parser.add_argument(
        '--out-dir',
        help='Output directory. Defaults to --ann-dir.')
    parser.add_argument(
        '--expect-paper-counts',
        action='store_true',
        help='Fail unless all generated split counts match the paper protocol.')
    parser.add_argument(
        '--require-segmentation',
        action='store_true',
        help='Fail when a labeled instance lacks valid COCO polygon/RLE masks.')
    return parser.parse_args()


def load_json(path):
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def atomic_write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    with tmp_path.open('w', encoding='utf-8') as handle:
        json.dump(data, handle, ensure_ascii=False, separators=(',', ':'))
    os.replace(tmp_path, path)


def valid_segmentation(segmentation):
    if isinstance(segmentation, dict):
        return ('counts' in segmentation and 'size' in segmentation
                and len(segmentation['size']) == 2)
    if not isinstance(segmentation, list) or not segmentation:
        return False
    return all(
        isinstance(polygon, list) and len(polygon) >= 6
        and len(polygon) % 2 == 0
        for polygon in segmentation)


def validate_selected(name, data, expect_unlabeled=False,
                      require_segmentation=False):
    category_names = [
        category['name']
        for category in sorted(data['categories'], key=lambda item: item['id'])
    ]
    if category_names != list(COMMON7_CATEGORY_NAMES):
        raise ValueError(
            f'{name}: category order {category_names} does not match '
            f'{list(COMMON7_CATEGORY_NAMES)}')

    image_ids = {int(image['id']) for image in data['images']}
    annotation_ids = set()
    for annotation in data['annotations']:
        annotation_id = int(annotation['id'])
        if annotation_id in annotation_ids:
            raise ValueError(f'{name}: duplicate annotation id {annotation_id}')
        annotation_ids.add(annotation_id)
        if int(annotation['image_id']) not in image_ids:
            raise ValueError(
                f"{name}: annotation {annotation_id} refers to a missing image")
        if int(annotation['category_id']) not in range(len(COMMON7_CATEGORY_NAMES)):
            raise ValueError(
                f"{name}: annotation {annotation_id} has an invalid category")
        if require_segmentation and not valid_segmentation(
                annotation.get('segmentation')):
            raise ValueError(
                f'{name}: annotation {annotation_id} lacks valid segmentation')

    if expect_unlabeled and data['annotations']:
        raise ValueError(f'{name}: target-unlabeled split contains annotations')


def validate_partition(island, selected_by_split):
    all_ids = {int(item['id']) for item in selected_by_split['all']['images']}
    train_ids = {
        int(item['id']) for item in selected_by_split['train']['images']
    }
    val_ids = {int(item['id']) for item in selected_by_split['val']['images']}
    overlap = train_ids & val_ids
    if overlap:
        raise ValueError(
            f'{island}: train/validation image leakage ({len(overlap)} images)')
    if all_ids != train_ids | val_ids:
        raise ValueError(
            f'{island}: strict all split is not the union of train and validation')


def main():
    args = parse_args()
    ann_dir = Path(args.ann_dir)
    out_dir = Path(args.out_dir) if args.out_dir else ann_dir
    report = {}
    outputs = {}

    for island in ('fenjiezhou', 'wuzhizhou'):
        selected_by_split = {}
        for split in ('all', 'train', 'val'):
            source = ann_dir / f'sanyacoral_{island}_{split}.json'
            if not source.is_file():
                raise FileNotFoundError(source)
            selected = select_categories(
                load_json(source),
                COMMON7_CATEGORY_NAMES,
                strict_images=True)
            target = out_dir / f'sanyacoral_common7_{island}_{split}.json'
            validate_selected(
                target.name,
                selected,
                require_segmentation=args.require_segmentation)
            outputs[target] = selected
            selected_by_split[split] = selected
            report[target.name] = summarize_coco(selected)

        validate_partition(island, selected_by_split)

        target = out_dir / (
            f'sanyacoral_common7_{island}_train_unlabeled.json')
        train_unlabeled = unlabeled(selected_by_split['train'])
        validate_selected(target.name, train_unlabeled, expect_unlabeled=True)
        outputs[target] = train_unlabeled
        report[target.name] = summarize_coco(train_unlabeled)

    if args.expect_paper_counts:
        errors = []
        for name, expected in PAPER_COUNTS.items():
            counts = report.get(name, {})
            actual = (counts.get('images'), counts.get('annotations'))
            if actual != expected:
                errors.append(f'{name}: got {actual}, expected {expected}')
        if errors:
            raise ValueError(
                'Generated splits do not match the paper protocol:\n- ' +
                '\n- '.join(errors))

    for path, data in outputs.items():
        atomic_write_json(path, data)
    report_path = out_dir / 'strict_common7_report.json'
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2))
    print(f'Saved strict Common-7 files to {out_dir}')


if __name__ == '__main__':
    main()
