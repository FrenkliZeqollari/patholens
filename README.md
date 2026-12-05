# PathoLens

**Explainable tumour tissue detection in lymph node patches — running entirely in your browser.**

PathoLens classifies 96 × 96 px H&E-stained lymph node patches for metastatic cancer and shows, with a class activation map, which regions drove the decision. The model runs client-side via ONNX Runtime Web: the image never leaves the visitor's device.

**[Try the live demo →](https://huggingface.co/spaces/FrenkliZeqollari/patholens)**

> ⚠️ Educational project. Not a medical device and not validated for clinical use.

---

## Results

| Metric | Value |
|---|---|
| Validation AUC | **0.9946** |
| Validation loss | 0.085 |
| Architecture | EfficientNet-B0 (ImageNet pre-trained, 4.0 M parameters) |
| Training data | 176,020 patches · validation 44,005 patches |
| Training time | ~25 min on one NVIDIA T4 (Kaggle) |

![Training curves](assets/training_curves.png)

| Epoch | Train loss | Val loss | Val AUC |
|---|---|---|---|
| 1 | 0.255 | 0.133 | 0.9878 |
| 2 | 0.123 | 0.118 | 0.9905 |
| 3 | 0.094 | 0.093 | 0.9936 |
| 4 | 0.074 | **0.084** | 0.9946 |
| 5 | 0.061 | 0.085 | **0.9946** |

After epoch 4 the training loss keeps falling while the validation loss stops improving — the first sign of overfitting, so training stopped at epoch 5.

## How it works

```mermaid
flowchart LR
    A[Tissue patch<br/>96 × 96 px] --> B[Normalise<br/>ImageNet stats]
    B --> C[EfficientNet-B0]
    C --> D[Tumour probability]
    C --> E[Feature maps<br/>1280 × 3 × 3]
    E --> F[Weighted by<br/>classifier weights]
    F --> G[Attention map]
```

1. **Data** — the [PatchCamelyon](https://github.com/basveeling/pcam) benchmark via Kaggle's *Histopathologic Cancer Detection* competition: 220,025 labelled patches. A patch is positive if its **centre 32 × 32 px** contains tumour tissue.
2. **Training** — transfer learning from ImageNet with PyTorch and `timm`: flips and 90° rotations (tissue has no "up"), colour jitter for stain variation, AdamW with a one-cycle schedule, mixed precision.
3. **Explanation** — a class activation map shows where the model found evidence for tumour.
4. **Deployment** — the model is exported to ONNX and runs in the browser with ONNX Runtime Web (WebAssembly). No server, no uploads, free to host.

### Why the in-browser heatmap is still Grad-CAM

Browsers can't compute gradients with ONNX Runtime Web — but for this architecture they aren't needed. EfficientNet ends with global average pooling followed by one linear layer, so the gradient of the logit with respect to each feature map $A_k$ is constant:

$$\frac{\partial y}{\partial A_k^{ij}} = \frac{w_k}{H \cdot W}$$

Grad-CAM's channel weights are therefore just the classifier weights $w_k$, and

$$\text{Grad-CAM} = \text{ReLU}\Big(\sum_k w_k A_k\Big) = \text{CAM}$$

up to a constant that disappears in min–max normalisation. The exported ONNX model computes this map directly as a second output. Verified against PyTorch: maximum difference `7e-07` for the logit and `0.0` for the map.

## Engineering notes

Problems I ran into and how I solved them:

- **Overconfident start.** The first test run had a loss of 1.89 — far above the 0.69 of a model that knows nothing. `timm` initialises the classifier head for 1,000 classes; with a single output this produced very large initial weights. Re-initialising the head near zero dropped the loss to 0.39 and lifted the AUC from 0.88 to 0.94 on the same data.
- **I/O-bound pipeline.** During training the CPU was maxed out while the GPU idled — decoding 220,000 TIFF files was the bottleneck, not the model. Epoch 1 took 497 s; later epochs ~216 s once files were cached.
- **Safe checkpoint loading.** The checkpoint stored the AUC as a NumPy scalar, which PyTorch's secure `weights_only=True` loader rejects. Instead of loading untrusted pickles, I cleaned the checkpoint once and kept the safe loader.
- **Hosting without a server.** Python-backed Spaces now require a paid plan, so I moved inference into the browser (ONNX + WebAssembly). Side effect: better privacy — images stay on the user's device.
- **Coarse heatmaps.** EfficientNet downsamples a 96 px input to a 3 × 3 grid, so the attention map can only point to one of nine regions. It is upsampled bilinearly for display.

## Limitations

- Trained and validated on one public dataset (PatchCamelyon, derived from Camelyon16 slides from two Dutch hospitals). Other scanners, stains or tissue types may give unreliable results.
- The validation split is random at patch level; patches from the same slide can appear in both sets, so the reported AUC is likely optimistic. A slide-level split or the competition's hidden test set would be a stricter evaluation.
- The attention map shows *where* the model looked, not *why* it is right — a confident map can still be wrong.
- Images of other sizes are resized to 96 × 96 px, which changes the magnification the model was trained on.

## Repository structure

```
patholens/
├── demo/
│   ├── app.py            # Gradio version (Python, Grad-CAM via pytorch-grad-cam)
│   ├── export_onnx.py    # exports model + CAM output to ONNX, verifies against PyTorch
│   └── requirements.txt
├── web/
│   ├── index.html        # in-browser version (ONNX Runtime Web) — the live demo
│   └── meta.json         # normalisation stats + validation AUC
└── assets/
    └── training_curves.png
```

The trained weights (`*.pt`, `*.onnx`) are not stored in this repository — see *Licence and data* below.

## Run locally

```bash
# Python / Gradio version (needs demo/patholens_best.pt)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r demo/requirements.txt gradio
python demo/app.py

# Browser version (needs web/model.onnx)
python demo/export_onnx.py
cd web && python -m http.server 8000
```

## Tech stack

PyTorch · timm · scikit-learn · pytorch-grad-cam · Gradio · ONNX · ONNX Runtime Web · Kaggle (T4 GPU) · GitHub Codespaces · Hugging Face Spaces

## Licence and data

- **Code:** MIT (see `LICENSE`).
- **Model weights and live demo:** CC BY-NC 4.0. The model was trained on Kaggle competition data that may only be used for non-commercial purposes, so the weights inherit that restriction.
- **Data:** not included. Available through the [Kaggle competition](https://www.kaggle.com/c/histopathologic-cancer-detection) under its rules.

**References**
- B. S. Veeling, J. Linmans, J. Winkens, T. Cohen, M. Welling. *Rotation Equivariant CNNs for Digital Pathology.* MICCAI 2018.
- B. Ehteshami Bejnordi et al. *Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer.* JAMA 2017.
- R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.

---

Built by [Frenkli Zeqollari](https://www.frenkli.dev).