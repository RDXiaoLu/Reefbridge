# ReefBridge and SanyaCoral-CI

**SanyaCoral-CI** is a benchmark for cross-island coral colony detection and
genus-level instance segmentation. It contains underwater imagery from
Fenjiezhou and Wuzhizhou in southern Hainan, China, with a shared closed-set
taxonomy. **ReefBridge** is the associated research project on source-free
domain adaptation.

## Training code

This repository provides the Fenjiezhou-to-Wuzhizhou (F2W)
**source-side training code**: the baseline detector, Reef Structural
Decoder (RSD), and Coral Discovery and Mask-guided Taxonomy Decoupling
(CDMT). It also includes the training and evaluation entry points, COCO
conversion, Common-7 split reconstruction, and leakage and annotation-free
protocol checks.

See the [installation and training guide](TRAINING.md) for the dependencies,
three training stages, and evaluation commands. **No model weights or
additional dataset files are included in this code release.** The
annotation-free protocol checker is included, but this release does not
include the ASPT/GSM-DTA adaptation algorithms or SFDA baselines.

## Data access

Download [SanyaCoral-CI Compact v1 on Google Drive](https://drive.google.com/drive/folders/15aSMz_sHWyau0o2XiXuhWYcNSaQ_YcKh).
The compact release contains every image in the paper's four Common-7 splits:
3,162 images and 10,452 annotated colony instances. The images and
annotations are stored in Drive, not in this Git repository.

**Educational and research use only.** The terms apply to the images and
annotations and are included in `README_DATA.md` and the annotation archive.

Download all six `SanyaCoral-CI-compact-*.zip` archives (5.83 GB total)
and `SHA256SUMS.txt` from Drive. The annotation archive contains the four original labeled COCO
JSONs and two unlabeled training views. The image archives cover both train
and validation splits for each island. Each ZIP is an independent archive.

The release preserves split assignment, image paths, resolution, orientation,
and annotation coordinates. The primary JPEG scan data in the validation
images is unchanged. Training images were re-encoded as JPEG at quality 78
when the resulting file was smaller, to reduce storage.
Ancillary JPEG metadata, including GPS tags, is omitted. This is not a
byte-identical mirror of the original training data; cite the compact version
when reporting new experiments.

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

### How the annotations were made

1. A model-assisted interface based on
   [CoralSCOP](https://openaccess.thecvf.com/content/CVPR2024/html/Zheng_CoralSCOP_Segment_any_COral_Image_on_this_Planet_CVPR_2024_paper.html)
   supplied initial masks.
2. Graduate annotators trained in marine science inspected the images,
   corrected polygon boundaries, and reviewed genus labels. Polygons mark
   individual colonies rather than merging all pixels of the same genus.
3. The reviewed polygons were exported as COCO instance masks with
   enclosing boxes and harmonized genus IDs. Automated checks screened
   for missing image references, invalid categories, and invalid
   box or polygon geometry. These checks do not establish annotation
   completeness, and the dataset was not independently double-annotated.

![Three Fenjiezhou images with reviewed coral colony polygons and bounding boxes](annotation-examples.jpg)

*Left: underwater training images. Right: the same images
with their COCO polygon masks, bounding boxes, and genus colors. These
overlays show dataset annotations, not model predictions.*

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

Verify the downloaded archive parts against `SHA256SUMS.txt` in Drive
before extracting them. The unlabeled
files are views of the same training images with an empty `annotations`
array, not extra imagery. Check the terms distributed with the release
before reuse or redistribution.

## Citation

Please refer to the benchmark as **SanyaCoral-CI**. The associated manuscript
is *Cross-Island Coral Instance Segmentation under Domain Shift: The
SanyaCoral-CI Benchmark and ReefBridge*. A finalized citation will be listed
here when available.
