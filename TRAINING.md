# ReefBridge source-stage training

The release covers source training on labeled Fenjiezhou images, then RSD
fine-tuning and CDMT preparation. All three stages select checkpoints using
Fenjiezhou validation. The separate F2W evaluation runs on Wuzhizhou
validation and reports COCO box and mask AP. The public image preview
described in [README.md](README.md) is not enough to run the full benchmark.

## Installation

Use a clean Linux environment with Python 3.10 or 3.11 and a CUDA-capable
PyTorch build. Install the **full** MMCV build with operators such as
RoIAlign (not `mmcv-lite`), matching your Python, PyTorch and CUDA versions.
The tested environment used MMCV 2.2.0. The overlay adjusts the upper-bound
version check in [MMDetection v3.3.0](https://github.com/open-mmlab/mmdetection/tree/v3.3.0)
to permit that exact release, as in the research checkout.
The ReefBridge extension is installed into an independent MMDetection
checkout; do not install this repository as a replacement for MMDetection.

Run from the cloned Reefbridge repository:

```bash
git clone --branch v3.3.0 https://github.com/open-mmlab/mmdetection.git ../reefbridge-mmdetection
git clone https://github.com/MingboHong/Domain-Generlization-Bridge.git ../reefbridge-bridge
git -C ../reefbridge-bridge checkout 88946a9793e61016f65f4f99ee30e326ae992c54

python -m pip install -r requirements-reefbridge.txt
python tools/sanyacoral/prepare_training_checkout.py \
  --mmdetection ../reefbridge-mmdetection --bridge ../reefbridge-bridge
cd ../reefbridge-mmdetection
python -m pip install -e .
```

Use the [official DINOv3 distribution](https://github.com/facebookresearch/dinov3)
to obtain the ViT-L/16 LVD-1689M pretrained weights separately. MMDetection
entry points are from v3.3.0, with the
[upstream license](third_party/MMDetection-LICENSE) included. The Bridge
backbone and DINOv3 layers are obtained from your external Bridge checkout;
review upstream terms separately, including the
[DINOv3 License Agreement](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).

## Source training and F2W evaluation

Run from the prepared MMDetection checkout. Quote dataset paths and do not
use Wuzhizhou labels to select any source checkpoint.

```bash
export SANYACORAL_IMAGE_ROOT=/path/to/SanyaCoral-CI/images
export SANYACORAL_ANN_ROOT=/path/to/SanyaCoral-CI/annotations
export DINOV3_PRETRAIN=/path/to/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth

C=configs/bridge/sanyacoral/dinov3
P=cascade-mask-rcnn-dinov3-bridge-sanyacoral-common7
python tools/train.py "$C/$P-fenjiezhou-to-wuzhizhou.py" --work-dir work_dirs/f2w_source

# Set each variable to the checkpoint selected using source validation.
SOURCE_CKPT=/path/to/source-best.pth
python tools/train.py "$C/$P-f2w-reefstruct.py" --work-dir work_dirs/f2w_rsd \
  --cfg-options "load_from=$SOURCE_CKPT"

RSD_CKPT=/path/to/rsd-best.pth
python tools/train.py "$C/$P-f2w-reefstruct-decoupled-taxonomy.py" \
  --work-dir work_dirs/f2w_cdmt --cfg-options "load_from=$RSD_CKPT"

CDMT_CKPT=/path/to/cdmt-best.pth
python tools/test.py "$C/$P-f2w-reefstruct-decoupled-taxonomy.py" "$CDMT_CKPT" \
  --work-dir work_dirs/f2w_cdmt_target_eval
```

The F2W dataset and evaluator paths are shared across the three stages.
Run `tools/test.py` with the corresponding stage config to evaluate an
earlier checkpoint. The source implementation includes Bridge/CIM; a stock
DINOv3 backbone substituted into the configuration is not the same model.

## Data preparation and checks

Use the released COCO files as-is for the original benchmark split. The
conversion and rebuilding tools are for users with the matching raw
dataset or labeled pre-harmonization COCO inputs. Do not regenerate
or overwrite the published split for a paper comparison.

```bash
python tools/sanyacoral/convert_sanyacoral_to_coco.py --help
python tools/sanyacoral/rebuild_strict_common7.py --help
python tools/sanyacoral/validate_sanyacoral_coco.py \
  --ann "$SANYACORAL_ANN_ROOT/sanyacoral_common7_fenjiezhou_train.json" \
  --image-root "$SANYACORAL_IMAGE_ROOT" --require-segmentation
python tools/sanyacoral/audit_dataset_leakage.py \
  --ann-root "$SANYACORAL_ANN_ROOT" --image-root "$SANYACORAL_IMAGE_ROOT" \
  --out-dir work_dirs/data_audit

python tools/sanyacoral/validate_sfda_protocol.py \
  "$C/_base_sanyacoral_common7_f2w_sfda.py"
```

The last command checks the target protocol only. It verifies that the
configured adaptation split uses empty annotations, that source validation
is disabled during adaptation, and that held-out Wuzhizhou labels belong
to the evaluation configuration. It does not train an adaptation model.
