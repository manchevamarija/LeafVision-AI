# LeafVision AI
**Intelligent Plant Recognition & Leaf Health Analysis**  
Machine Vision · Faculty of Computer Science and Engineering, UKIM  
Marija Mancheva · 231286

LeafVision AI is a CPU-oriented research prototype for recognizing plant crops and leaf conditions. It combines EfficientNet-B0 classification (14 crops, 38 classes), OpenCV image analysis, a MobileNetV2 U-Net symptom-mask predictor and Grad-CAM in a Streamlit interface.

## Run the application

Download the repository as ZIP and extract it (or clone it):

```bash
git clone https://github.com/manchevamarija/LeafVision-AI.git
cd LeafVision-AI
```

**Windows:** double-click `START.cmd`. Python 3.12 is recommended. The launcher installs dependencies if missing (internet required on first setup). Then open the local Streamlit URL. Alternatively:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address localhost
```

The final partial-fine-tuned model, **Advanced 11D**, is selected by default. Upload an original leaf photo (JPG, PNG or WebP). The app displays the top five classes, crop-score aggregates, uncertainty warning, CSV export, optional Grad-CAM and segmentation. The Evaluation tab includes the actual frozen-model comparison and external test results. **No training or dataset download is necessary to run the final model.** The baseline and head-adapted comparator may download standard ImageNet V1 EfficientNet-B0 weights on first use.

For a local runtime smoke test, run `CHECK.cmd` or `python check.py` after installing dependencies. Synthetic smoke tests check functionality, not accuracy. Published model hashes and validation selection can be checked without PyTorch using `python verify_package.py` (standard library only).

## Results

Three frozen classification models evaluated on the same 580 PlantWild v1 images (20 per class, 29 supported classes, 13 crops):

| Metric | Baseline | Domain adaptation (11C) | Partial fine-tuning (11D) |
|---|---:|---:|---:|
| Top-1 accuracy | 19.48% | 33.45% | **34.66%** |
| Correct images | 113/580 | 194/580 | **201/580** |
| Top-5 accuracy | 42.41% | **66.38%** | 65.69% |
| Macro F1 (present classes) | 18.82% | 31.36% | **32.52%** |
| Crop accuracy, aggregated class scores | 42.93% | 58.97% | **60.00%** |
| Healthy/diseased, derived from top class | 67.59% | 81.72% | **83.45%** |
| Median CPU latency (decode + preprocess + inference) | 44.53 ms | 41.21 ms | 41.59 ms |

The final model is preselected on validation, not on PlantWild. The improvement over baseline is **15.17 percentage points** on this external set; the 11C-to-11D difference is only 7 images (1.21 pp; exploratory exact McNemar p=0.311). External 34.66% is not the PlantVillage validation score. PlantWild source labels are dataset-provided; overlap is screened but complete independence is not guaranteed.

Development validation (same images for all three models in the final 11D comparison):

| Metric | Baseline | 11C | 11D |
|---|---:|---:|---:|
| PlantVillage Top-1 (760, 38 classes) | 94.47% | 92.76% | 92.63% |
| PlantDoc Top-1 (199, 23 classes) | 28.14% | 57.79% | 58.79% |
| PlantDoc Macro F1 | 27.28% | 58.27% | 60.42% |

The segmenter achieved mean Dice 0.6849 and mean IoU 0.5624 on 141 PlantSeg validation images (Apple, Grape, Potato; 256×256). It has not been independently evaluated across all 14 crops.

## Architecture and evidence

- `app.py`: Streamlit interface; `core.py`: preprocessing, model loading, inference, Grad-CAM and segmentation integration.
- `lab.py`: OpenCV LAB/HSV analysis; `seg_model.py`: MobileNetV2 U-Net.
- `head38.pt`, `outputs/`: baseline head, adapted head, full final classifier and original selection report.
- `models/`: segmenter weights and original cached PlantVillage features/paths.
- `results/plantwild/`: original external report, manifest, 1,740 predictions, confusion matrices and per-class/summary CSVs.
- `results/training/` and `results/segmentation/`: development and segmentation evidence. `results/historical/`: historical baseline validation and robustness CSV/JSON only (not independent test data).
- `research/`: original baseline and final segmentation training notebooks, with outputs stripped; not required to launch the application.
- `docs/METHODOLOGY.md`: training, evaluation, reproducibility and limitations.
- `train.py`, `advanced.py`, `prepare.py`, `download_plantdoc.py`, `replay_images.py`: classifier training/replay implementation. Shipped for methodological transparency; published weights protected against accidental training.
- `external_prepare.py`, `external_eval.py`, `RUN_11E.cmd`: external classifier test pipeline. Re-run downloads the source images and screens exact/near duplicates using available local development images; on a clean machine perceptual coverage may differ. The original result manifest is preserved and should not be overwritten.

## Limitations
This is an academic prototype, not a validated plant disease diagnostic device. Softmax scores are not calibrated probabilities. Crop sums can favor crops with more classes. Grad-CAM is an activation explanation, not a segmentation mask. Symptom masks are experimental and are not measured disease severity. The supported taxonomy does not include all plants and diseases. PlantWild matched 29/38 classes; orange was not evaluated. PlantWild is related to PlantSeg, so the test evaluates classification only. Exact bytes and approximate hashes were screened against development data, but source-level overlap and near duplicates may remain. Raw images are not redistributed here.

## References and data
- PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset
- PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset
- PlantWild: https://huggingface.co/datasets/uqtwei2/PlantWild
- PlantWild code: https://github.com/tqwei05/MVPDR
- PlantSeg: https://doi.org/10.5281/zenodo.13958858

Respect original data licenses and terms; no license for third-party images or external pretrained weights is granted by this repository.
