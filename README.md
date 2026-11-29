# ReefBridge and SanyaCoral-CI

**SanyaCoral-CI** is a benchmark for cross-island coral colony detection and
genus-level instance segmentation. It contains underwater imagery from
Fenjiezhou and Wuzhizhou in southern Hainan, China, with a shared closed-set
taxonomy. **ReefBridge** is the associated research project on source-free
domain adaptation.

## Data access

This repository currently documents the benchmark. **The image and annotation
archives are not yet publicly downloadable from this repository.** Do not
interpret this README or the public repository as a data license. If data
are released, the versioned archive, permitted uses, and SHA-256 checksums
will be linked here. Until then, use the repository's
[issue tracker](https://github.com/RDXiaoLu/Reefbridge/issues) for availability
questions; do not post raw imagery or other restricted material.

## Benchmark at a glance

| Island | Split | Image records | Colony instances |
| --- | --- | ---: | ---: |
| Fenjiezhou | Train | 1,406 | 3,814 |
| Fenjiezhou | Validation | 359 | 1,248 |
| Wuzhizhou | Train | 1,185 | 4,154 |
| Wuzhizhou | Validation | 212 | 1,236 |
| **Total** | | **3,162** | **10,452** |

The seven categories are *Acropora*, *Porites*, *Favites*, *Montipora*,
*Lobophyllia*, *Platygyra*, and *Pocillopora*. Ground truth is encoded as
COCO instance annotations: each colony has a genus label, a bounding box
in [x, y, width, height] format, and a segmentation. Use category IDs
from the supplied JSON rather than assigning new IDs from this list.

### Evaluation protocol

The primary direction is **Fenjiezhou to Wuzhizhou (F2W)**:

1. Train the source model on labeled Fenjiezhou train and select the source
   checkpoint on Fenjiezhou validation.
2. Adapt that checkpoint using Wuzhizhou train with its **unlabeled** JSON.
   Do not use source images or source annotations during adaptation. Do not
   use target labels to select checkpoints, tune thresholds, or choose
   hyperparameters.
3. Evaluate on labeled Wuzhizhou validation. Report COCO box and mask
   AP over IoU thresholds 0.50:0.95, as well as AP50 and AP75 when available.

For reverse transfer (W2F), swap island roles and use the unlabeled
Fenjiezhou train view during adaptation. The benchmark is a two-island
closed-set comparison, not a test of generalization to unseen genera.

### Known data limitations

The preserved Wuzhizhou validation split contains five byte-identical
image pairs within validation (212 records, 207 distinct file hashes).
These records are kept to preserve the existing evaluation split. Treat
each duplicate pair as one group in any resampling that assumes independent
image content, and distinguish such an analysis from the original COCO
evaluation over all validation records. Sequence directory IDs should not
be treated as confirmed independent dives. Some taxa have very few
validation instances.

## Expected dataset layout

Extract image parts and the annotation archive into the same dataset
directory. COCO `file_name` values are relative to `images/`.

```text
SanyaCoral-CI/
  images/
    fenjiezhou/<sequence>/<image>
    wuzhizhou/<sequence>/<image>
  annotations/
    sanyacoral_common7_fenjiezhou_train.json
    sanyacoral_common7_fenjiezhou_val.json
    sanyacoral_common7_fenjiezhou_train_unlabeled.json
    sanyacoral_common7_wuzhizhou_train.json
    sanyacoral_common7_wuzhizhou_val.json
    sanyacoral_common7_wuzhizhou_train_unlabeled.json
```

For a versioned release, verify the downloaded archive parts before
extracting them (Linux: `sha256sum -c SHA256SUMS.txt`). The unlabeled
files are views of the same training images with an empty `annotations`
array, not extra imagery. Check the terms distributed with the release
before reuse or redistribution.

## Citation

Please refer to the benchmark as **SanyaCoral-CI**. The associated manuscript
is *Cross-Island Coral Instance Segmentation under Domain Shift: The
SanyaCoral-CI Benchmark and ReefBridge*. A finalized citation will be listed
here when available.
