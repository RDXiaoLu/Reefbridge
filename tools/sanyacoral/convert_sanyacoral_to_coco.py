"""Convert the SanyaCoral island annotations into MMDetection-ready COCO.

The raw dataset contains one COCO-style JSON per dive/sequence.  The two
islands use different category id orders, so this converter merges by category
name, rewrites image paths relative to the raw dataset root, and emits several
standard splits for supervised, domain-generalization, and source-free DA
experiments.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


CANONICAL_CATEGORY_NAMES = [
    'Dead Coral',
    'Acropora',
    'Bleached Acropora',
    'Acroporidae',
    'Bleached Acroporidae',
    'Porites',
    'Bleached Porites',
    'Favites',
    'Bleached Favites',
    'Turbinaria',
    'Bleached Turbinaria',
    'Paragoniastrea',
    'Bleached Paragoniastrea',
    'Montipora',
    'Bleached Montipora',
    'Lobophyllia',
    'Bleached Lobophyllia',
    'Platygyra',
    'Bleached Platygyra',
    'Pocillopora',
    'Bleached Pocillopora',
    'Alcyonacea',
    'Bleached Alcyonacea',
    'Astreopora',
    'Bleached Astreopora',
    'Dipsastraea',
    'Bleached Dipsastraea',
    'Goniopora',
    'Bleached Goniopora',
    'Lobophytum',
    'Bleached Lobophytum',
    'Pavona',
    'Bleached Pavona',
    'Sarcophyton',
    'Bleached Sarcophyton',
    'Sinularia',
    'Bleached Sinularia',
    'Stichodactyla',
    'Bleached Stichodactyla',
    'Tubipora',
    'Bleached Tubipora',
]


def norm_name(name: str) -> str:
    return ' '.join(str(name).strip().lower().split())


CANONICAL_BY_NORM = {norm_name(n): n for n in CANONICAL_CATEGORY_NAMES}
ALIASES_BY_NORM = {
    norm_name('Bleached porites'): 'Bleached Porites',
    norm_name('Povites'): 'Porites',
    norm_name('Bleached Povites'): 'Bleached Porites',
    norm_name('Favties'): 'Favites',
    norm_name('Bleached Favties'): 'Bleached Favites',
    norm_name('Lobbophyllia'): 'Lobophyllia',
    norm_name('Bleached Lobbophyllia'): 'Bleached Lobophyllia',
    norm_name('Platgyra'): 'Platygyra',
    norm_name('Platygura'): 'Platygyra',
    norm_name('Bleached Platgyra'): 'Bleached Platygyra',
    norm_name('Bleached Platygura'): 'Bleached Platygyra',
    norm_name('Pocollopora'): 'Pocillopora',
    norm_name('Bleached Pocollopora'): 'Bleached Pocillopora',
    norm_name('Acropordae'): 'Acroporidae',
    norm_name('Bleached Acropordae'): 'Bleached Acroporidae',
    norm_name('Sticgodactyla'): 'Stichodactyla',
    norm_name('Bleached Sticgodactyla'): 'Bleached Stichodactyla',
}
CANONICAL_ID_BY_NAME = {
    name: idx
    for idx, name in enumerate(CANONICAL_CATEGORY_NAMES)
}

# Classes with train and validation support on both islands. Cross-island
# closed-set DG/SFDA experiments use this protocol so that target-only species
# are not incorrectly counted as ordinary domain-shift errors.
COMMON7_CATEGORY_NAMES = [
    'Acropora',
    'Porites',
    'Favites',
    'Montipora',
    'Lobophyllia',
    'Platygyra',
    'Pocillopora',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input-root',
        required=True,
        help='Raw dataset root containing fenjiezhou and wuzhizhou.')
    parser.add_argument(
        '--out-dir',
        default='data/SanyaCoral/annotations',
        help='Directory where converted COCO json files and reports are saved.')
    parser.add_argument(
        '--image-output-dir',
        help='Optional upload-ready image directory. Images are staged as '
        'fenjiezhou/<sequence>/<file> and wuzhizhou/<sequence>/<file>.')
    parser.add_argument(
        '--image-mode',
        choices=('hardlink', 'copy'),
        default='hardlink',
        help='How to stage images when --image-output-dir is set. Hard links '
        'avoid a second local copy but still upload as normal files.')
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=20260720)
    parser.add_argument(
        '--include-undefined',
        action='store_true',
        help='Include Undefined Coral as a trainable class. Disabled by default.')
    parser.add_argument(
        '--keep-all-categories',
        action='store_true',
        help='Keep canonical categories that have no annotations. By default '
        'only observed categories are emitted.')
    parser.add_argument(
        '--keep-segmentation',
        action='store_true',
        help='Keep polygon segmentations in the converted json. Disabled by '
        'default because the current detection code only needs bboxes and the '
        'raw polygons make the annotation files very large.')
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def find_json_files(root: Path) -> List[Path]:
    files = []
    files.extend((root / 'wuzhizhou').glob('*.json'))
    files.extend(
        (root / 'fenjiezhou' / 'fenjiezhou_annotation').glob('*.json'))
    return sorted(files)


def island_and_sequence(root: Path, json_path: Path) -> Tuple[str, str, Path]:
    rel_parts = json_path.relative_to(root).parts
    seq = json_path.stem
    if rel_parts[0].lower() == 'wuzhizhou':
        return 'wuzhizhou', seq, root / 'wuzhizhou' / seq
    if (rel_parts[0].lower() == 'fenjiezhou' and len(rel_parts) >= 2
            and rel_parts[1].lower() == 'fenjiezhou_annotation'):
        return ('fenjiezhou', seq,
                root / 'fenjiezhou' / 'fenjiezhou_image' / seq)
    raise ValueError(f'Cannot infer island for {json_path}')


def canonical_image_path(island: str, sequence: str,
                         image_path: Path) -> str:
    return (Path(island) / sequence / image_path.name).as_posix()


def stage_image(source: Path, destination: Path, mode: str) -> bool:
    """Stage one image and return True when a new file was created."""
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size:
            raise RuntimeError(
                f'Existing staged image differs from source: {destination}')
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'hardlink':
        try:
            os.link(str(source), str(destination))
        except OSError as exc:
            raise RuntimeError(
                'Failed to create a hard link. Use --image-mode copy when the '
                'source and output directories are on different drives: '
                f'{source} -> {destination}') from exc
    else:
        shutil.copy2(str(source), str(destination))
    return True


def categories(include_undefined: bool) -> List[dict]:
    names = list(CANONICAL_CATEGORY_NAMES)
    if include_undefined:
        names.append('Undefined Coral')
    return [{'id': idx, 'name': name} for idx, name in enumerate(names)]


def build_category_map(raw_categories: Iterable[dict],
                       include_undefined: bool) -> Dict[int, int]:
    mapping = {}
    for cat in raw_categories:
        raw_id = int(cat['id'])
        name = str(cat.get('name', '')).strip()
        key = norm_name(name)
        if key == 'undefined coral':
            if include_undefined:
                mapping[raw_id] = len(CANONICAL_CATEGORY_NAMES)
            continue
        canonical = CANONICAL_BY_NORM.get(key) or ALIASES_BY_NORM.get(key)
        if canonical is None:
            raise ValueError(f'Unknown coral category: {name!r}')
        mapping[raw_id] = CANONICAL_ID_BY_NAME[canonical]
    return mapping


def valid_bbox(bbox) -> bool:
    return (isinstance(bbox, list) and len(bbox) == 4 and bbox[2] > 0
            and bbox[3] > 0)


def convert_records(root: Path, include_undefined: bool,
                    keep_segmentation: bool,
                    image_output_dir: Path = None,
                    image_mode: str = 'hardlink') -> Tuple[List[dict], dict]:
    images = []
    annotations = []
    stats = {
        'json_files': 0,
        'images': 0,
        'annotations': 0,
        'skipped_missing_images': 0,
        'skipped_bad_bbox': 0,
        'skipped_unknown_or_undefined_category': 0,
        'staged_images': 0,
        'by_island': defaultdict(Counter),
        'by_category': Counter(),
        'missing_examples': [],
    }

    next_image_id = 1
    next_ann_id = 1
    seen_files = {}
    for json_path in find_json_files(root):
        island, seq, image_dir = island_and_sequence(root, json_path)
        raw = load_json(json_path)
        cat_map = build_category_map(raw.get('categories', []),
                                     include_undefined)
        old_to_new_image = {}
        stats['json_files'] += 1
        stats['by_island'][island].update(json_files=1)

        for img in raw.get('images', []):
            image_path = image_dir / img['file_name']
            if not image_path.exists():
                stats['skipped_missing_images'] += 1
                if len(stats['missing_examples']) < 20:
                    stats['missing_examples'].append(str(image_path))
                continue
            file_name = canonical_image_path(island, seq, image_path)
            if file_name in seen_files:
                old_to_new_image[img['id']] = seen_files[file_name]
                continue
            if image_output_dir is not None:
                destination = image_output_dir / Path(file_name)
                if stage_image(image_path, destination, image_mode):
                    stats['staged_images'] += 1
            image_id = next_image_id
            next_image_id += 1
            seen_files[file_name] = image_id
            old_to_new_image[img['id']] = image_id
            images.append({
                'id': image_id,
                'file_name': file_name,
                'width': int(img['width']),
                'height': int(img['height']),
                'island': island,
                'sequence': seq,
            })
            stats['images'] += 1
            stats['by_island'][island].update(images=1)

        for ann in raw.get('annotations', []):
            old_image_id = ann.get('image_id')
            if old_image_id not in old_to_new_image:
                continue
            raw_cat = int(ann.get('category_id'))
            if raw_cat not in cat_map:
                stats['skipped_unknown_or_undefined_category'] += 1
                continue
            bbox = ann.get('bbox')
            if not valid_bbox(bbox):
                stats['skipped_bad_bbox'] += 1
                continue
            new_ann = {
                'id': next_ann_id,
                'image_id': old_to_new_image[old_image_id],
                'category_id': cat_map[raw_cat],
                'bbox': [float(x) for x in bbox],
                'area': float(ann.get('area', bbox[2] * bbox[3])),
                'iscrowd': int(ann.get('iscrowd', 0)),
            }
            if keep_segmentation and ann.get('segmentation') is not None:
                new_ann['segmentation'] = ann.get('segmentation')
            if ann.get('predicted_iou') is not None:
                new_ann['predicted_iou'] = ann.get('predicted_iou')
            annotations.append(new_ann)
            next_ann_id += 1
            stats['annotations'] += 1
            stats['by_island'][island].update(annotations=1)
            stats['by_category'][new_ann['category_id']] += 1

    return images, annotations, stats


def make_coco(images: List[dict], annotations: List[dict],
              cats: List[dict]) -> dict:
    image_ids = {img['id'] for img in images}
    anns = [ann for ann in annotations if ann['image_id'] in image_ids]
    return {
        'info': {
            'description': 'Converted SanyaCoral dataset',
            'version': '1.0',
        },
        'licenses': [],
        'images': images,
        'annotations': anns,
        'categories': cats,
    }


def compact_observed_categories(annotations: List[dict],
                                cats: List[dict]) -> Tuple[List[dict],
                                                           List[dict]]:
    used = sorted({ann['category_id'] for ann in annotations})
    remap = {old_id: new_id for new_id, old_id in enumerate(used)}
    old_name = {cat['id']: cat['name'] for cat in cats}
    compact_cats = [{
        'id': remap[old_id],
        'name': old_name[old_id],
    } for old_id in used]
    compact_anns = []
    for ann in annotations:
        new_ann = dict(ann)
        new_ann['category_id'] = remap[ann['category_id']]
        compact_anns.append(new_ann)
    return compact_anns, compact_cats


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)


def split_by_sequence(images: List[dict], val_ratio: float,
                      seed: int) -> Tuple[set, set]:
    by_domain = defaultdict(list)
    for img in images:
        by_domain[img['island']].append(img['sequence'])
    train_seq = set()
    val_seq = set()
    rng = random.Random(seed)
    for island, seqs in by_domain.items():
        unique = sorted(set(seqs), key=lambda x: (len(x), x))
        rng.shuffle(unique)
        n_val = max(1, round(len(unique) * val_ratio)) if len(unique) > 1 else 0
        island_val = set(unique[:n_val])
        island_train = set(unique[n_val:])
        train_seq.update((island, seq) for seq in island_train)
        val_seq.update((island, seq) for seq in island_val)
    return train_seq, val_seq


def filter_images(images: List[dict], island: str = None,
                  seq_keys: set = None) -> List[dict]:
    out = []
    for img in images:
        if island is not None and img['island'] != island:
            continue
        if seq_keys is not None and (img['island'], img['sequence']) not in seq_keys:
            continue
        out.append(dict(img))
    return out


def unlabeled(coco: dict) -> dict:
    copied = dict(coco)
    copied['annotations'] = []
    return copied


def select_categories(coco: dict,
                      category_names: List[str],
                      strict_images: bool = False) -> dict:
    """Filter and compact a COCO dictionary to a named closed set.

    When ``strict_images`` is enabled, images containing annotations outside
    the closed set are removed. Dropping only their annotations would turn
    valid unknown coral instances into background during detector training.
    """
    name_to_old_id = {cat['name']: int(cat['id'])
                      for cat in coco['categories']}
    missing = [name for name in category_names if name not in name_to_old_id]
    if missing:
        raise ValueError(f'Closed-set categories are missing: {missing}')
    old_to_new = {
        name_to_old_id[name]: new_id
        for new_id, name in enumerate(category_names)
    }
    selected_old_ids = set(old_to_new)
    selected_image_ids = {int(img['id']) for img in coco['images']}
    if strict_images:
        image_category_ids = defaultdict(set)
        for ann in coco['annotations']:
            image_category_ids[int(ann['image_id'])].add(
                int(ann['category_id']))
        selected_image_ids = {
            int(img['id'])
            for img in coco['images']
            if image_category_ids[int(img['id'])]
            and image_category_ids[int(img['id'])] <= selected_old_ids
        }
    selected_annotations = []
    for ann in coco['annotations']:
        if int(ann['image_id']) not in selected_image_ids:
            continue
        old_id = int(ann['category_id'])
        if old_id not in old_to_new:
            continue
        new_ann = dict(ann)
        new_ann['category_id'] = old_to_new[old_id]
        selected_annotations.append(new_ann)
    return {
        'info': dict(coco.get('info', {})),
        'licenses': list(coco.get('licenses', [])),
        'images': [
            dict(img) for img in coco['images']
            if int(img['id']) in selected_image_ids
        ],
        'annotations': selected_annotations,
        'categories': [
            {'id': idx, 'name': name}
            for idx, name in enumerate(category_names)
        ],
    }


def summarize_coco(coco: dict) -> dict:
    ann_by_img = Counter(ann['image_id'] for ann in coco['annotations'])
    return {
        'images': len(coco['images']),
        'annotations': len(coco['annotations']),
        'empty_images': sum(1 for img in coco['images']
                            if ann_by_img.get(img['id'], 0) == 0),
    }


def main() -> None:
    args = parse_args()
    root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    image_output_dir = (Path(args.image_output_dir)
                        if args.image_output_dir else None)
    if not root.is_dir():
        raise FileNotFoundError(f'Input root does not exist: {root}')
    expected_dirs = [
        root / 'wuzhizhou',
        root / 'fenjiezhou' / 'fenjiezhou_annotation',
        root / 'fenjiezhou' / 'fenjiezhou_image',
    ]
    missing_dirs = [str(path) for path in expected_dirs if not path.is_dir()]
    if missing_dirs:
        raise FileNotFoundError(
            'Required English dataset directories are missing: ' +
            ', '.join(missing_dirs))
    cats = categories(args.include_undefined)
    images, annotations, stats = convert_records(root, args.include_undefined,
                                                 args.keep_segmentation,
                                                 image_output_dir,
                                                 args.image_mode)
    if not args.keep_all_categories:
        annotations, cats = compact_observed_categories(annotations, cats)
        stats['by_category'] = Counter(ann['category_id'] for ann in annotations)

    train_seq, val_seq = split_by_sequence(images, args.val_ratio, args.seed)

    outputs = {}
    all_coco = make_coco(images, annotations, cats)
    outputs['sanyacoral_all.json'] = all_coco
    for island in ['fenjiezhou', 'wuzhizhou']:
        island_coco = make_coco(filter_images(images, island=island),
                                annotations, cats)
        outputs[f'sanyacoral_{island}_all.json'] = island_coco
        outputs[f'sanyacoral_{island}_unlabeled.json'] = unlabeled(island_coco)
        outputs[f'sanyacoral_{island}_train.json'] = make_coco(
            filter_images(images, island=island, seq_keys=train_seq),
            annotations, cats)
        outputs[f'sanyacoral_{island}_val.json'] = make_coco(
            filter_images(images, island=island, seq_keys=val_seq),
            annotations, cats)
        outputs[f'sanyacoral_{island}_train_unlabeled.json'] = unlabeled(
            outputs[f'sanyacoral_{island}_train.json'])

    outputs['sanyacoral_train.json'] = make_coco(
        filter_images(images, seq_keys=train_seq), annotations, cats)
    outputs['sanyacoral_val.json'] = make_coco(
        filter_images(images, seq_keys=val_seq), annotations, cats)
    outputs['sanyacoral_train_unlabeled.json'] = unlabeled(
        outputs['sanyacoral_train.json'])

    # A fixed closed-set protocol for fair cross-island DG and SFDA. Full
    # 19-class files remain the primary supervised/open-set benchmark.
    for island in ['fenjiezhou', 'wuzhizhou']:
        for split in ['all', 'train', 'val']:
            source_name = f'sanyacoral_{island}_{split}.json'
            target_name = f'sanyacoral_common7_{island}_{split}.json'
            outputs[target_name] = select_categories(
                outputs[source_name],
                COMMON7_CATEGORY_NAMES,
                strict_images=True)
        outputs[f'sanyacoral_common7_{island}_train_unlabeled.json'] = (
            unlabeled(outputs[f'sanyacoral_common7_{island}_train.json']))

    for name, coco in outputs.items():
        write_json(out_dir / name, coco)

    report = {
        'input_root': str(root),
        'out_dir': str(out_dir),
        'image_output_dir': (str(image_output_dir)
                             if image_output_dir else None),
        'image_mode': args.image_mode if image_output_dir else None,
        'categories': cats,
        'raw_stats': {
            k: (dict(v) if isinstance(v, Counter) else v)
            for k, v in stats.items()
            if k not in {'by_island', 'by_category'}
        },
        'by_island': {k: dict(v) for k, v in stats['by_island'].items()},
        'by_category': {
            cats[idx]['name']: count
            for idx, count in sorted(stats['by_category'].items())
        },
        'outputs': {name: summarize_coco(coco) for name, coco in outputs.items()},
    }
    write_json(out_dir / 'conversion_report.json', report)
    write_markdown_report(out_dir / 'conversion_report.md', report)
    print(json.dumps(report['outputs'], ensure_ascii=False, indent=2))
    print(f'Saved SanyaCoral COCO annotations to {out_dir}')


def write_markdown_report(path: Path, report: dict) -> None:
    lines = [
        '# SanyaCoral COCO Conversion Report',
        '',
        f"- **input_root**: {report['input_root']}",
        f"- **out_dir**: {report['out_dir']}",
        f"- **image_output_dir**: {report['image_output_dir']}",
        f"- **image_mode**: {report['image_mode']}",
        '',
        '## Categories',
        '',
    ]
    for cat in report['categories']:
        lines.append(f"- {cat['id']}: {cat['name']}")
    lines.extend(['', '## Raw Stats', ''])
    for key, value in report['raw_stats'].items():
        lines.append(f"- **{key}**: {value}")
    lines.extend(['', '## By Island', ''])
    for island, stats in report['by_island'].items():
        lines.append(f"- **{island}**: {stats}")
    lines.extend(['', '## By Category', ''])
    for name, count in report['by_category'].items():
        lines.append(f"- **{name}**: {count}")
    lines.extend(['', '## Outputs', ''])
    lines.append('| file | images | annotations | empty_images |')
    lines.append('| --- | ---: | ---: | ---: |')
    for name, stats in report['outputs'].items():
        lines.append(
            f"| {name} | {stats['images']} | {stats['annotations']} | {stats['empty_images']} |"
        )
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
