"""Validate converted SanyaCoral COCO jsons before launching MMDetection."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ann', required=True, help='Converted COCO json.')
    parser.add_argument(
        '--image-root',
        required=True,
        help='Upload-ready SanyaCoral images directory used as data_prefix/img.')
    parser.add_argument('--max-missing-examples', type=int, default=20)
    parser.add_argument(
        '--require-segmentation',
        action='store_true',
        help='Require a valid polygon or RLE segmentation for every instance.')
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def valid_bbox(bbox) -> bool:
    return (isinstance(bbox, list) and len(bbox) == 4 and bbox[2] > 0
            and bbox[3] > 0)


def polygon_lists(segmentation):
    if not isinstance(segmentation, list):
        return []
    return [poly for poly in segmentation if isinstance(poly, list)]


def valid_segmentation(segmentation) -> bool:
    if isinstance(segmentation, dict):
        return ('counts' in segmentation and 'size' in segmentation
                and len(segmentation['size']) == 2)
    polygons = polygon_lists(segmentation)
    return (bool(polygons)
            and all(len(poly) >= 6 and len(poly) % 2 == 0
                    and all(isinstance(value, (int, float))
                            and math.isfinite(value) for value in poly)
                    for poly in polygons))


def main() -> None:
    args = parse_args()
    ann_path = Path(args.ann)
    image_root = Path(args.image_root)
    data = load_json(ann_path)

    missing = []
    missing_count = 0
    image_by_id = {}
    for img in data.get('images', []):
        image_by_id[int(img['id'])] = img
        image_path = image_root / str(img.get('file_name', ''))
        if not image_path.exists():
            missing_count += 1
            if len(missing) < args.max_missing_examples:
                missing.append(str(image_path))

    cat_ids = {int(cat['id']) for cat in data.get('categories', [])}
    bad_bbox = 0
    bad_category = 0
    bad_image_ref = 0
    bad_segmentation = 0
    out_of_bounds_polygon = 0
    bbox_segmentation_mismatch = 0
    ann_by_cat = Counter()
    ann_by_img = Counter()
    for ann in data.get('annotations', []):
        if not valid_bbox(ann.get('bbox')):
            bad_bbox += 1
        cat_id = int(ann.get('category_id', -999999))
        if cat_id not in cat_ids:
            bad_category += 1
        image_id = int(ann.get('image_id', -1))
        image = image_by_id.get(image_id)
        if image is None:
            bad_image_ref += 1
        segmentation = ann.get('segmentation')
        if args.require_segmentation and not valid_segmentation(segmentation):
            bad_segmentation += 1
        elif args.require_segmentation and isinstance(segmentation, list):
            bbox = ann.get('bbox')
            if valid_bbox(bbox) and image is not None:
                x0, y0, width, height = [float(value) for value in bbox]
                x1, y1 = x0 + width, y0 + height
                polygon_x = []
                polygon_y = []
                for polygon in polygon_lists(segmentation):
                    polygon_x.extend(float(value) for value in polygon[0::2])
                    polygon_y.extend(float(value) for value in polygon[1::2])
                if polygon_x and polygon_y:
                    tolerance = 2.0
                    if (min(polygon_x) < -tolerance
                            or max(polygon_x) > float(image['width']) + tolerance
                            or min(polygon_y) < -tolerance
                            or max(polygon_y) > float(image['height']) + tolerance):
                        out_of_bounds_polygon += 1
                    if (min(polygon_x) < x0 - tolerance
                            or max(polygon_x) > x1 + tolerance
                            or min(polygon_y) < y0 - tolerance
                            or max(polygon_y) > y1 + tolerance):
                        bbox_segmentation_mismatch += 1
        ann_by_cat[cat_id] += 1
        ann_by_img[image_id] += 1

    report = {
        'ann': str(ann_path),
        'image_root': str(image_root),
        'images': len(data.get('images', [])),
        'annotations': len(data.get('annotations', [])),
        'categories': len(data.get('categories', [])),
        'empty_images': sum(1 for img in data.get('images', [])
                            if ann_by_img.get(int(img['id']), 0) == 0),
        'missing_images': missing_count,
        'missing_examples': missing,
        'bad_bbox': bad_bbox,
        'bad_category': bad_category,
        'bad_image_ref': bad_image_ref,
        'bad_segmentation': bad_segmentation,
        'out_of_bounds_polygon': out_of_bounds_polygon,
        'bbox_segmentation_mismatch': bbox_segmentation_mismatch,
        'annotations_by_category_id': dict(sorted(ann_by_cat.items())),
        'pass': (missing_count == 0 and bad_bbox == 0 and bad_category == 0
                 and bad_image_ref == 0 and bad_segmentation == 0
                 and out_of_bounds_polygon == 0
                 and bbox_segmentation_mismatch == 0),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report['pass']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
