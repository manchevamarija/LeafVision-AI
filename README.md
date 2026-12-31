# 🌿 LeafVision AI

**Intelligent Plant Recognition & Leaf Health Analysis**

A computer vision application for identifying agricultural crops, recognizing leaf conditions, highlighting potential visual symptoms, and explaining deep learning predictions.

**14 crops · 38 classes · CPU inference · PyTorch · OpenCV · Streamlit**

Machine Vision — Faculty of Computer Science and Engineering (FINKI), Ss. Cyril and Methodius University in Skopje  
**Author:** Marija Mancheva · 231286

---

## Overview

LeafVision AI combines classical image processing with deep learning to analyze photographs of plant leaves. The project investigates a practical machine vision challenge: a classifier trained on controlled laboratory photographs may perform poorly on photographs taken in natural environments.

To address this domain shift, the system compares an ImageNet-based EfficientNet-B0 baseline, a domain-adapted classifier, and a partially fine-tuned network. A separate MobileNetV2 U-Net estimates candidate symptom regions, while Grad-CAM provides visual explanations for classification predictions.

The repository includes the application, trained weights, training and evaluation code, and recorded experimental evidence.

## Application demo

Upload a leaf photograph and inspect the predicted class, top five alternatives, aggregated crop scores, and visual analysis.

### Healthy and symptomatic leaf examples

| Bell pepper — healthy | Squash — powdery mildew |
| :---: | :---: |
| ![Bell pepper prediction](docs/screenshots/pepper-healthy.webp) | ![Squash prediction](docs/screenshots/squash-powdery-mildew.webp) |
| Top class: Pepper, bell · healthy — **99.7%** | Top class: Squash · Powdery mildew — **99.8%** |

### Uncertainty and failure analysis

| Blueberry example | Peach example |
| :---: | :---: |
| ![Blueberry uncertain prediction](docs/screenshots/blueberry-uncertain.webp) | ![Peach classified as cherry](docs/screenshots/peach-misclassification.webp) |
| Blueberry · healthy — **53.0%**; uncertainty warning displayed. | Cherry · healthy — **76.2%** on a photo identified as peach in the manual demonstration. |

These are authentic screenshots from the application's manual demonstrations with the advanced model. They show its behavior, including an apparent misclassification. The example labels are not independently verified ground truth, and the screenshots are not part of the quantitative test set. Scores are softmax outputs, not calibrated probabilities of a correct diagnosis.

## Features

| Capability | Implementation |
|---|---|
| Crop and condition recognition | EfficientNet-B0, 38 joint crop–condition classes |
| Top-5 predictions | Ranked classes and aggregated crop scores |
| Classical image processing | OpenCV LAB/HSV masks and leaf-region analysis |
| Symptom segmentation | MobileNetV2 U-Net and visual overlay |
| Explainable AI | Grad-CAM activation and heatmap overlay |
| Domain adaptation | PlantDoc-based feature-head adaptation and partial backbone fine-tuning |
| Robustness evaluation | Brightness, blur, rotation, compression and noise experiments |
| Interactive analysis | Streamlit interface, uncertainty warning and CSV export |
| Reproducibility | Trained checkpoints, data manifests, evaluation scripts and recorded metrics |

## Supported crops

Apple · Blueberry · Cherry (including sour) · Corn (maize) · Grape · Orange · Peach · Bell pepper · Potato · Raspberry · Soybean · Squash · Strawberry · Tomato.

The 38 classes represent the supported combinations of crop and condition in the training taxonomy. Not every crop has a healthy class or every possible disease represented.

## System architecture

```mermaid
flowchart TD
    A[Leaf photograph] --> B[Image validation and preprocessing]
    B --> C[EfficientNet-B0 classifier]
    C --> D[38-class scores]
    D --> E[Top-5 classes and crop scores]
    C --> F[Grad-CAM activation]
    B --> G[OpenCV LAB and HSV analysis]
    B --> H[MobileNetV2 U-Net]
    G --> I[Leaf mask and visual overlay]
    H --> I
    E --> J[Streamlit results and CSV export]
    F --> J
    I --> J
```

The classification, segmentation, and explanation modules produce complementary outputs. The segmentation mask is not used as a prerequisite for classification.

## Getting started

### Windows — recommended

1. Select **Code → Download ZIP** and extract the archive, or clone this repository:

   ```bash
   git clone https://github.com/manchevamarija/LeafVision-AI.git
   cd LeafVision-AI
   ```

2. Install Python 3.12 if Python is not already available.
3. Double-click **`START.cmd`**. The launcher installs missing dependencies and starts the local Streamlit server.
4. Open the local URL and upload an original leaf photograph (JPG, PNG, or WebP).

### Manual launch

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address localhost
```

The advanced fine-tuned classifier is selected by default. Its complete checkpoint is included; **no GPU, retraining, or dataset download is required to run it.** Internet is needed for initial dependency installation; the baseline and head-adapted comparators may download standard ImageNet weights on first use.

To inspect the models and stored evidence:

```bash
python verify_package.py
python check.py
```

`verify_package.py` uses only the Python standard library and works without PyTorch. The second uses installed ML dependencies for a runtime smoke test; it is not an accuracy test. On Windows, `CHECK.cmd` installs dependencies and launches the runtime check.

Run `download_plantdoc.py` and the training scripts from the repository root in a separate working copy because the downloader reads `head38.pt` and writes `manifest.csv` in the current directory.

## Tests

Install the optional test runner with `python -m pip install pytest`, then run the tests without model files, downloads or a GPU.

```bash
python -m pytest tests -q
```

## Experimental results

### 1. Generalization to natural environments

Three frozen classifiers evaluated on the same **580 PlantWild v1 images**, balanced across 29 available classes from 13 crops (20 photographs per class).

| Metric | Baseline | Adapted head | Partial fine-tuning |
|---|---:|---:|---:|
| Top-1 accuracy | 19.48% | 33.45% | **34.66%** |
| Correct predictions | 113/580 | 194/580 | **201/580** |
| Top-5 accuracy | 42.41% | **66.38%** | 65.69% |
| Macro F1 (present classes) | 18.82% | 31.36% | **32.52%** |
| Crop accuracy (aggregated scores) | 42.93% | 58.97% | **60.00%** |
| Healthy/diseased (derived from top class) | 67.59% | 81.72% | **83.45%** |
| Median CPU latency* | 44.53 ms | 41.21 ms | 41.59 ms |

*Decode, preprocessing and inference on the test machine; timings depend on hardware.

The final model improved Top-1 accuracy by **15.17 percentage points** versus the baseline (88 additional correct predictions). Most of this gain came from domain adaptation. The incremental gain from partial fine-tuning was 7 images (1.21 percentage points; exploratory exact McNemar p = 0.311).

The final model was selected using development validation, not PlantWild performance. PlantWild labels are dataset-provided; overlap screening cannot establish complete independence. The full external results are available in [the evaluation report](results/plantwild/external_report.json), [per-class results](results/plantwild/per_class.csv), [predictions](results/plantwild/predictions.csv) and [confusion matrix](results/plantwild/confusion_advanced11d.csv).

### 2. Development validation

| Dataset / metric | Baseline | Adapted head | Partial fine-tuning |
|---|---:|---:|---:|
| PlantVillage Top-1 (760 images, 38 classes) | 94.47% | 92.76% | 92.63% |
| PlantDoc Top-1 (199 images, 23 classes) | 28.14% | 57.79% | **58.79%** |
| PlantDoc Macro F1 | 27.28% | 58.27% | **60.42%** |

These are development-validation results, not an independent test. They demonstrate the trade-off between controlled-image classification performance and adaptation to more diverse photographs. The selected advanced checkpoint retained high PlantVillage validation accuracy while improving PlantDoc performance compared with the baseline.

### 3. Symptom segmentation

MobileNetV2 U-Net evaluated at 256 × 256 on 141 PlantSeg validation images:

| Crop | Images | Mean Dice | Mean IoU |
|---|---:|---:|---:|
| Apple | 61 | 0.6580 | 0.5332 |
| Grape | 53 | 0.6876 | 0.5532 |
| Potato | 27 | 0.7403 | 0.6465 |
| **Overall** | **141** | **0.6849** | **0.5624** |

Dice and IoU measure overlap with reference masks, not disease severity. Segmentation results cover only these three evaluated crops.

### 4. Robustness and explainability

The historical baseline was evaluated on 380 PlantVillage images under brightness changes, blur, rotation, JPEG compression and noise. The original-image Top-1 score was 93.68%, while blur reduced it to 77.63%. This is a robustness comparison, not an independent test; overlap with training was not excluded.

Grad-CAM visualizes regions that positively influence the chosen prediction. It is distinct from the supervised symptom mask and does not establish the true location of disease.

[Robustness results](results/historical/baseline_robustness/summary.csv) · [Segmentation validation](results/segmentation/validation_06B.csv) · [Detailed methodology](docs/METHODOLOGY.md)

## Repository structure

```text
LeafVision-AI/
├── app.py                    # Streamlit application
├── core.py                   # Preprocessing, inference and Grad-CAM
├── lab.py                    # OpenCV image analysis
├── seg_model.py              # MobileNetV2 U-Net
├── head38.pt                 # Baseline classifier head
├── models/                   # Segmenter and cached training features
├── outputs/                  # Adapted and advanced checkpoints
├── results/                  # Recorded experimental evidence
│   ├── plantwild/            # External evaluation
│   ├── segmentation/        # Segmentation validation
│   ├── training/            # Training evidence
│   └── historical/          # Baseline evaluation and robustness
├── research/                 # Original research notebooks
├── docs/                     # Methodology and screenshots
├── train.py                  # Head adaptation
├── advanced.py               # Partial backbone fine-tuning
├── external_prepare.py       # External data preparation
├── external_eval.py          # Frozen-model evaluation
├── check.py                  # Runtime smoke test
├── verify_package.py         # Model and evidence integrity
├── requirements.txt
├── SETUP.cmd
├── START.cmd
└── CHECK.cmd
```

The full training and data preparation scripts are included for transparency. Published weights are protected against accidental training; use a separate working copy for new experiments. See [methodology](docs/METHODOLOGY.md) for reproducibility details and caveats.

## Technologies

- **Python** — application and experiment pipeline
- **PyTorch / torchvision** — neural network training and inference
- **EfficientNet-B0** — image classification with transfer learning
- **MobileNetV2 U-Net** — symptom segmentation
- **OpenCV** — classical machine vision
- **NumPy, Pandas, Matplotlib** — processing, evaluation and visualization
- **Streamlit** — interactive web application

## Datasets and references

- [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) — controlled leaf images and 38-class taxonomy.
- [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) — diverse plant disease photographs for adaptation and development validation.
- [PlantSeg](https://doi.org/10.5281/zenodo.13958858) — pixel-level symptom segmentation dataset.
- [PlantWild v1](https://huggingface.co/datasets/uqtwei2/PlantWild) — external classification evaluation; [related research repository](https://github.com/tqwei05/MVPDR).

## Limitations and responsible use

LeafVision AI is a university research prototype, not a validated diagnostic tool. Real-world classification remains challenging, and the external 34.66% Top-1 result should not be confused with 92.63% PlantVillage development-validation accuracy. Softmax scores and the 60% warning threshold are not calibrated; crop-score sums may favor crops with more classes. Not all plants and diseases are supported, and PlantWild evaluated only 29 of the 38 classes. The segmentation and Grad-CAM outputs must not be interpreted as confirmed diagnoses or measured disease severity. Data overlap screening reduces but does not eliminate potential leakage. Raw training and test datasets are not redistributed.

Original datasets, pretrained weights and third-party images remain subject to their respective terms. The manual demonstration screenshots include user-selected photographs whose original source permissions have not been established; verify permissions before publicly distributing them.

---

**Marija Mancheva · 231286**  
Machine Vision · FINKI / UKIM
