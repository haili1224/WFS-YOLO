# WFS-YOLO

Research code for **WFS-YOLO: A wavelet and spectrum-guided enhanced network for small object detection in UAV imagery**.

This source distribution includes the detector, baselines, module controls, data conversion and analysis tools. Obtain source datasets separately from their providers. Train a model or supply trusted local checkpoints for evaluation. This source package excludes model weights, datasets, logs and experimental results.

## Installation

Use a clean Linux environment with Python 3.12. Run the examples from this directory. The study used PyTorch 2.8 and CUDA 12.8. The stock Ultralytics wheel is an external dependency. All WFS registration is local to the running Python process.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python test_models.py
python run.py profile --device cpu --model wfs --imgsz 640
python run.py profile --device cpu --model wfs --imgsz 1024
```

For CPU-only checks use the CPU PyTorch wheels instead. The reference scan in PyTorch supports CPU model construction, inference and gradient tests. The ten-class WFS model has 18,164,806 unfused parameters. Fused THOP profiling gives 64.12 and 164.31 GFLOPs at the two sizes. The check script verifies the count and output shapes of all 18 variants, odd-size wavelet synthesis, the two additional class counts and gradient flow.

For GPU training and timing, install the matching CUDA development toolkit (including nvcc and headers), a C++17 compiler and Python development headers. Set CUDA_HOME if the toolkit is outside the default search path. Build for the visible GPU. On a build machine without a visible GPU, set TORCH_CUDA_ARCH_LIST for the target, for example 12.0 for the RTX PRO 4000 Blackwell.

```bash
MAX_JOBS=2 python -m pip install --no-build-isolation ./scan
python -c "import torch, selective_scan_cuda_core; print(torch.cuda.is_available())"
```

Use trusted local data, configuration files and weights. Ultralytics 8.2.29 serializes full Python models. With PyTorch 2.8, enable legacy loading **only for processes using checkpoints you trust**. The examples below assume a dedicated shell for your own training runs. Unset the variable afterwards. The upstream package may fetch a font or a model for its AMP self-check on first use.

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export YOLO_CONFIG_DIR="$PWD/.venv/yolo-config"
```

## Datasets

Use one YOLO detection YAML per benchmark with an absolute dataset root, train and val image directories and class names in label order. Each label row contains a zero-based class and normalized center x, center y, width and height. Existing YOLO splits can be used directly. To convert raw annotations, run the corresponding command for each split in a fresh output directory. Image symlinks point to the local source files. Keep them in place.

- [VisDrone2019-DET](https://github.com/VisDrone/VisDrone-Dataset) — Task 1, 10 classes. Ignore score-zero annotations and category IDs 0 and 11. Clip to image bounds.
- [Original AI-TOD](https://github.com/jwwangchn/AI-TOD) — assemble the images with the provider’s xView instructions and use the original eight-class COCO-format annotations. Use the original release for Table 2.
- [DOTA-v1.0](https://captain-whu.github.io/DOTA/dataset.html) — 15 classes. Convert each quadrilateral to its axis-aligned enclosing box and retain full images. The converter keeps all annotated difficulty flags, clips coordinates and skips invalid boxes. Verify label order against any supplied checkpoint.

```bash
for split in train val; do
  base="raw/VisDrone2019-DET-$split"
  python prepare.py visdrone "$split" --images "$base/images" --annotations "$base/annotations" --output datasets/visdrone
  python prepare.py aitod "$split" --images "raw/aitod/$split" --annotations "raw/aitod/$split.json" --output datasets/aitod
  python prepare.py dota "$split" --images "raw/dota/$split/images" --annotations "raw/dota/$split/labelTxt" --output datasets/dota
done
```

The paths above illustrate local layouts. Use only the commands for the datasets you have. The converter preserves the provided train and validation membership. DOTA uses one text file per image, including an empty file for images with no objects.

## Training, evaluation and prediction

Use a single GPU per process. The default is device 0. The command-line entry point applies the paper-specific layer configuration after constructing each base YAML. Use it instead of passing these YAMLs directly to the stock YOLO CLI.

```bash
DATA=datasets/visdrone/data.yaml
python run.py train --data "$DATA" --model wfs --seed 0
python run.py train --data "$DATA" --model p2
python run.py train --dataset aitod --data datasets/aitod/data.yaml
python run.py train --dataset dota --data datasets/dota/data.yaml
W=runs/visdrone_wfs_0_train/weights/best.pt
python run.py val --data "$DATA" --weights "$W" --labels
python run.py predict --weights "$W" --source datasets/visdrone/images/val
```

Each dataset has a separate training run. The default input/batch pairs are 640/8, 640/4 and 1024/2 for VisDrone, AI-TOD and DOTA. The training budget is 300 epochs with patience 100. The default initialization is random. Use --weights for a trusted initialization checkpoint. The new experiments used random initialization. Historical initial weights are not bundled. VisDrone WFS and ablations use FP32 and SGD. The P2 baseline uses automatic optimizer selection and AMP on GPU. AI-TOD and DOTA WFS use SGD and AMP. See wfs/protocol.py for augmentation, assignment and validation settings. Use --project to change the output root. For evaluation and prediction the checkpoint defines the architecture. Set --dataset and --model to match it.

| Model names | Configuration |
| --- | --- |
| v5s, p2, wfs | Three-scale baseline, four-scale baseline and full model |
| s, w, f, sw, sf, wf | WD-XSS (S), WAttBlock (W) and FSFE (F) at S5 with the WFS neck |
| se, eca | Replace FSFE after SPPF with SE or ECA |
| no_ssm, hf_only | Pass LL directly to synthesis or synthesize from the three detail bands |
| w4, w8, w8_16, f16 | Additional modules at the indicated feature strides |
| spatial | Train a matched non-FFT spatial descriptor |

The VisDrone FSFE attention bottleneck uses batch normalization and SiLU. The available eight- and fifteen-class checkpoints and the f16 placement variant use a ReLU bottleneck. The builder preserves those variants. The single-module YAMLs specify the fixed-neck configurations used for parameter counting. The original single-module accuracy values are historical measurements. New runs produce fresh estimates.

## Analyses by manuscript table

- Tables 1–3 use the training and validation commands above. Literature comparisons refer to the cited papers.
- Table 4 uses scale_ap.py with saved YOLO predictions including confidence. The historical evaluation maps normalized boxes to a 640 × 640 coordinate frame and extracts COCO AP at IoU 0.50 by area with maxDets 100. The script preserves the original averaging over the precision tensor. Use the same prediction set to compare values.
- Table 5 uses profile and the named ablations. scores.py selects one logged epoch using 0.1 × mAP50 + 0.9 × mAP50–95. Pass equal-length lists ordered by seed to calculate paired changes and sample SD.
- Tables 6 and 7 use controls.py with a ten-class WFS checkpoint and the 548-image VisDrone validation set. This script measures the filter responses, compares three scaling paths and records per-image errors. summarize.py computes the three density groups. figures.py requires Liberation Sans and writes five TIFFs.
- Table 8 uses benchmark.py for each model and size. It times the fused model including decoding and NMS with batch size 1, 50 warm-ups and 200 iterations. THOP reports two FLOPs per registered multiply–accumulate. Use the same GPU and images for comparisons.

```bash
python scale_ap.py --images datasets/visdrone/images/val --labels datasets/visdrone/labels/val --pred runs/visdrone_wfs_0_val/labels
python run.py profile --model wf --imgsz 640
python run.py train --model se --data "$DATA" --seed 0
python scores.py runs/visdrone_se_0_train/results.csv
python controls.py --data "$DATA" --weights "$W" --output outputs/controls
python summarize.py outputs/controls
python figures.py outputs/controls
for variant in v5s wfs p2; do
  for side in 640 1024; do
    python benchmark.py --weights "runs/visdrone_${variant}_0_train/weights/best.pt" --images datasets/visdrone/images/val --imgsz "$side" --output "outputs/${variant}_${side}.json"
  done
done
unset TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD
```

### Summarize two seeds

Run `python paired.py path/to/scores.csv` with a local CSV containing model, seed, AP50_pct and AP50_95_pct columns. Use one row per model and seed (0 and 1), with both metrics in percent. The output shows the mean and sample standard deviation.

## Attribution

This project builds on [Mamba-YOLO](https://github.com/HZAI-ZJNU/Mamba-YOLO) and [Ultralytics](https://github.com/ultralytics/ultralytics). See LICENSE for the project’s AGPL-3.0 terms. The selective scan implementation derives from the [Mamba](https://github.com/state-spaces/mamba) and [VMamba](https://github.com/MzeroMiko/VMamba) implementations used in Mamba-YOLO. Included source notices apply to their respective files. The release trims unused model families, registers the WFS layers with the stock framework and adds a portable reference scan and command-line tools.

## License

This repository is released under the GNU Affero General Public License v3.0. See `LICENSE` for the full terms. Third-party files retain their original notices.
