# High-Resolution Rooftop Segmentation using UNet++ and EfficientNet-B5

This repository presents an M.Tech thesis project on binary rooftop segmentation from high-resolution aerial imagery using the AIRS dataset. The work focuses on training a practical segmentation pipeline for very large Christchurch image tiles and evaluating it with full-image reconstruction at test time.

## Overview

AIRS images are extremely large, around 10000 x 10000 pixels per tile. Direct full-image training was impractical in the available Kaggle GPU setup, so the training pipeline uses cached 512 x 512 patches with positive and negative sampling. During validation and inference, the model reconstructs full-resolution masks with overlapping sliding-window prediction instead of relying only on patch-level outputs.

## Key Results

| Metric    |  Value |
| --------- | -----: |
| IoU       | 0.9018 |
| F1-score  | 0.9484 |
| Precision | 0.9301 |
| Recall    | 0.9674 |
| Accuracy  | 0.9924 |

- 95 labeled AIRS test images
- Validation IoU = 0.9037540974037328
- Selected threshold = 0.70

## Pipeline

AIRS images/masks -> patch extraction/cache -> positive-negative sampling -> UNet++ EfficientNet-B5 -> full-image sliding-window inference -> overlap averaging -> four-way TTA -> thresholding -> evaluation

![Pipeline](assets/methodology/pipeline.png)

## Implementation Highlights

- PyTorch-based segmentation pipeline using `segmentation_models_pytorch`
- UNet++ with an EfficientNet-B5 ImageNet-pretrained encoder
- Cached 512 x 512 training patches
- Up to 8 positive + 2 negative patches per source image
- Minimum positive roof ratio = 0.01
- Focal Tversky + Focal Loss
- AdamW optimization
- Mixed precision training
- EMA weights for robust inference
- Checkpoint/resume support for interrupted Kaggle sessions
- Stride 384 full-image inference
- Overlapping sliding-window reconstruction
- Four-way TTA
- Threshold 0.70

## Qualitative Results

Strong result:

![Strong qualitative result](assets/qualitative/christchurch_227_panel.png)

Typical result:

![Typical qualitative result](assets/qualitative/christchurch_424_panel.png)

Challenging sparse-roof scene:

![Challenging qualitative result](assets/qualitative/christchurch_614_overview.png)

Additional examples:

![Additional qualitative result](assets/qualitative/christchurch_327_panel.png)

![Additional qualitative result](assets/qualitative/christchurch_856_panel.png)

## Repository Structure

```text
airs-rooftop-segmentation/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── training.ipynb
│   └── inference_evaluation.ipynb
├── results/
│   ├── final_metrics.txt
│   ├── final_metrics.json
│   ├── per_image_metrics.csv
│   ├── baseline_comparison_table.csv
│   ├── tables/
│   └── plots/
├── assets/
│   ├── methodology/
│   └── qualitative/
├── logs/
│   ├── training.log
│   └── inference.log
└── docs/
    └── thesis.pdf
```

## Dataset

The AIRS dataset is not distributed with this repository because of its size and dataset licensing/distribution considerations. Users must obtain AIRS separately from its official source. This repository also does not redistribute the AIRS paper PDF.

## Running the Project

- `notebooks/training.ipynb` contains the training pipeline.
- `notebooks/inference_evaluation.ipynb` contains the final evaluation pipeline.
- Update the dataset and checkpoint paths near the beginning of each notebook before running them in a local setup or Kaggle environment.
- The AIRS dataset is not included in this repository.
- The trained `.pth` checkpoint is not included in this repository.

## Project Artifacts

- [Final metrics](results/final_metrics.txt)
- [Structured metrics JSON](results/final_metrics.json)
- [Per-image metrics](results/per_image_metrics.csv)
- [Plots](results/plots)
- [Logs](logs)
- [Thesis PDF](docs/thesis.pdf)

## Limitations

- Evaluation is AIRS/Christchurch-specific.
- Cross-dataset generalization and domain adaptation remain future work.
- The BEST inference setup prioritizes accuracy and takes 164.0 minutes for 95 images.

## Future Work

- Multi-dataset evaluation
- Domain adaptation
- Roof material/type/category classification if suitable labels become available
- Faster inference with reduced overlap or more efficient deployment strategies

## Tech Stack

Python · PyTorch · segmentation_models_pytorch · Albumentations · OpenCV · NumPy · Pandas · Kaggle GPU
