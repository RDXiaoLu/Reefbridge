"""Install the source-side ReefBridge overlay into a clean MMDetection checkout."""

import argparse
import shutil
import subprocess
from pathlib import Path


RELEASE = Path(__file__).resolve().parents[2]
MMDET_REV = '44ebd17b145c2372c4b700bfb9cb20dbd28ab64a'
BRIDGE_REV = '88946a9793e61016f65f4f99ee30e326ae992c54'
BRIDGE_FILES = (
    'configs/bridge/cityscapes/dinov3/faster-rcnn-dinov3-bridge-cityscape.py',
    'configs/bridge/cityscapes/dataset/cityscapes_aug.py',
    'configs/bridge/cityscapes/eval/bdd100k.py',
    'configs/bridge/cityscapes/eval/cityscapes_clear.py',
    'configs/bridge/cityscapes/eval/cityscapes_foggy.py',
    'configs/bridge/cityscapes/schedule/dg_20k.py',
    'mmdet/models/backbones/cim_utils.py',
    'mmdet/models/backbones/dinov3.py',
)
REGISTRATIONS = {
    'mmdet/models/backbones': 'from .dinov3 import DinoVisionTransformerV3',
    'mmdet/models/detectors': 'from . import coral_decoupled_taxonomy',
    'mmdet/models/roi_heads': 'from . import reef_cascade_roi_head',
    'mmdet/models/roi_heads/bbox_heads': 'from . import reef_texture_bbox_head',
    'mmdet/models/roi_heads/mask_heads': 'from . import coral_boundary_mask_head',
    'mmdet/datasets/transforms': 'from . import underwater',
}


def git(checkout, *args):
    return subprocess.check_output(
        ['git', '-C', str(checkout), *args], text=True).strip()


def install(files, origin, destination):
    for name in files:
        source, target = origin / name, destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            if target.read_bytes().splitlines() == source.read_bytes().splitlines():
                continue
            raise FileExistsError(f'Refusing to overwrite {target}')
        shutil.copy2(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mmdetection', type=Path, required=True)
    parser.add_argument('--bridge', type=Path, required=True)
    args = parser.parse_args()
    destination, bridge = args.mmdetection.resolve(), args.bridge.resolve()
    for path, rev in ((destination, MMDET_REV), (bridge, BRIDGE_REV)):
        if Path(git(path, 'rev-parse', '--show-toplevel')).resolve() != path:
            parser.error(f'Expected a standalone Git checkout: {path}')
        if git(path, 'rev-parse', 'HEAD') != rev:
            parser.error(f'{path} must be checked out at {rev}')
        if git(path, 'status', '--porcelain'):
            parser.error(f'Expected a clean checkout: {path}')

    layers = git(bridge, 'ls-files', '--',
                 'mmdet/models/backbones/dinov3_layers').splitlines()
    own_files = tuple(
        path.relative_to(RELEASE)
        for directory in ('configs', 'mmdet', 'tools/sanyacoral')
        for path in sorted((RELEASE / directory).rglob('*.py'))
        if path.resolve() != Path(__file__).resolve())
    install((*BRIDGE_FILES, *layers), bridge, destination)
    install((*own_files, 'tools/train.py', 'tools/test.py'), RELEASE, destination)
    # The training environment used MMCV 2.2.0. Match the research fork's
    # inclusive upper bound without changing the rest of MMDetection.
    package_init = destination / 'mmdet/__init__.py'
    guard = 'and mmcv_version < digit_version(mmcv_maximum_version)'
    package_source = package_init.read_text(encoding='utf-8')
    if package_source.count(guard) != 1:
        raise ValueError(f'Unexpected version guard in {package_init}')
    package_init.write_text(
        package_source.replace(guard, guard.replace(' < ', ' <= ')),
        encoding='utf-8')
    for directory, statement in REGISTRATIONS.items():
        registry = destination / directory / '__init__.py'
        with registry.open('a', encoding='utf-8') as stream:
            stream.write(f'\n{statement}\n')
    print(f'ReefBridge overlay prepared in {destination}')


if __name__ == '__main__':
    main()
