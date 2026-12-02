#!/usr/bin/env python
"""Audit exact, perceptual, and filename-sequence leakage in SanyaCoral."""

import argparse
import hashlib
import json
import re
import warnings
from collections import defaultdict
from itertools import product
from pathlib import Path

from PIL import Image, ImageOps


SPLITS = (
    ('fenjiezhou_train', 'sanyacoral_common7_fenjiezhou_train.json'),
    ('fenjiezhou_val', 'sanyacoral_common7_fenjiezhou_val.json'),
    ('wuzhizhou_train', 'sanyacoral_common7_wuzhizhou_train.json'),
    ('wuzhizhou_val', 'sanyacoral_common7_wuzhizhou_val.json'),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ann-root', required=True)
    parser.add_argument('--image-root', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--phash-threshold', type=int, default=5)
    parser.add_argument('--max-examples', type=int, default=100)
    return parser.parse_args()


def resolve_image(root, file_name):
    candidate = root / file_name
    if candidate.is_file():
        return candidate
    matches = list(root.rglob(Path(file_name).name))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f'Cannot uniquely resolve {file_name!r}; matches={len(matches)}')


def dhash(image, size=8):
    gray = ImageOps.exif_transpose(image).convert('L').resize(
        (size + 1, size), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    value = 0
    width = size + 1
    for y in range(size):
        for x in range(size):
            value = (value << 1) | int(
                pixels[y * width + x] > pixels[y * width + x + 1])
    return value


def sequence_key(file_name):
    path = Path(file_name)
    stem = path.stem.lower()
    # Strip a trailing frame/index token while retaining date/site context.
    stripped = re.sub(r'([_-]?\d{3,})(?:[_-][a-z])?$', '', stem)
    if not stripped:
        stripped = '<numeric-sequence>'
    return (path.parent.as_posix().lower(), stripped)


def load_records(ann_root, image_root):
    records = []
    failures = []
    image_warnings = []
    for split, filename in SPLITS:
        with (ann_root / filename).open('r', encoding='utf-8') as handle:
            dataset = json.load(handle)
        for item in dataset['images']:
            try:
                path = resolve_image(image_root, item['file_name'])
                raw = path.read_bytes()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    with Image.open(path) as image:
                        perceptual = dhash(image)
                        image.load()
                for warning in caught:
                    image_warnings.append({
                        'split': split,
                        'file_name': item['file_name'],
                        'warning': str(warning.message),
                    })
                records.append({
                    'split': split,
                    'image_id': int(item['id']),
                    'file_name': item['file_name'],
                    'path': str(path),
                    'sha256': hashlib.sha256(raw).hexdigest(),
                    'dhash': perceptual,
                    'sequence_key': sequence_key(item['file_name']),
                })
            except Exception as error:
                failures.append({
                    'split': split,
                    'file_name': item.get('file_name'),
                    'error': repr(error),
                })
    return records, failures, image_warnings


def split_pairs(records, left, right):
    return (
        [record for record in records if record['split'] in left],
        [record for record in records if record['split'] in right],
    )


def compare(records, left, right, threshold, max_examples):
    left_records, right_records = split_pairs(records, left, right)
    exact = []
    near = []
    exact_count = 0
    near_count = 0
    for a, b in product(left_records, right_records):
        if a['sha256'] == b['sha256']:
            exact_count += 1
            if len(exact) < max_examples:
                exact.append((a['file_name'], b['file_name']))
            continue
        distance = (a['dhash'] ^ b['dhash']).bit_count()
        if distance <= threshold:
            near_count += 1
            if len(near) < max_examples:
                near.append((a['file_name'], b['file_name'], distance))

    left_sequences = defaultdict(list)
    right_sequences = defaultdict(list)
    for record in left_records:
        left_sequences[record['sequence_key']].append(record['file_name'])
    for record in right_records:
        right_sequences[record['sequence_key']].append(record['file_name'])
    shared = []
    for key in sorted(set(left_sequences) & set(right_sequences)):
        shared.append({
            'key': '/'.join(key),
            'left': left_sequences[key][:10],
            'right': right_sequences[key][:10],
        })
    return {
        'left_images': len(left_records),
        'right_images': len(right_records),
        'exact_duplicate_examples': exact,
        'exact_duplicate_count': exact_count,
        'near_duplicate_examples': near,
        'near_duplicate_count': near_count,
        'shared_sequence_groups': shared[:max_examples],
        'shared_sequence_group_count': len(shared),
    }


def write_markdown(report, path):
    lines = [
        '# SanyaCoral Leakage Audit', '',
        f"Perceptual-hash Hamming threshold: {report['phash_threshold']}", '',
        '| Comparison | Exact examples | Near examples | Shared sequences |',
        '| --- | ---: | ---: | ---: |',
    ]
    for name, result in report['comparisons'].items():
        lines.append(
            f"| {name} | {result['exact_duplicate_count']} | "
            f"{result['near_duplicate_count']} | "
            f"{result['shared_sequence_group_count']} |")
    lines.extend([
        '',
        f"Unreadable or unresolved images: {len(report['failures'])}",
        '',
        f"Decoder warnings: {len(report['image_warnings'])}",
        '',
        'Example lists are capped by `--max-examples`; total counts are not.',
    ])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    args = parse_args()
    ann_root = Path(args.ann_root)
    image_root = Path(args.image_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, failures, image_warnings = load_records(ann_root, image_root)
    comparisons = {
        'Fenjiezhou train-vs-val': compare(
            records, {'fenjiezhou_train'}, {'fenjiezhou_val'},
            args.phash_threshold, args.max_examples),
        'Wuzhizhou train-vs-val': compare(
            records, {'wuzhizhou_train'}, {'wuzhizhou_val'},
            args.phash_threshold, args.max_examples),
        'Cross-island all': compare(
            records,
            {'fenjiezhou_train', 'fenjiezhou_val'},
            {'wuzhizhou_train', 'wuzhizhou_val'},
            args.phash_threshold,
            args.max_examples),
    }
    report = {
        'images_hashed': len(records),
        'phash_threshold': args.phash_threshold,
        'comparisons': comparisons,
        'failures': failures,
        'image_warnings': image_warnings,
    }
    json_path = out_dir / 'leakage_audit.json'
    json_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    write_markdown(report, out_dir / 'leakage_audit.md')
    print(json.dumps({
        'images_hashed': len(records),
        'failures': len(failures),
        'image_warnings': len(image_warnings),
        'report': str(json_path),
    }, indent=2))


if __name__ == '__main__':
    main()
