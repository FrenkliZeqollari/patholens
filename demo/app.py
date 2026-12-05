"""
PathoLens — demo app
Upload a lymph node tissue patch -> tumour probability + Grad-CAM heatmap.

Educational project. NOT a medical device. Do not use for diagnosis.
"""
from pathlib import Path

import gradio as gr
import numpy as np
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

MODEL_PATH = Path(__file__).parent / "patholens_best.pt"
DISPLAY_SIZE = 384  # patches are tiny (96x96), so we upscale them for display

# ---------- Load model ----------
if MODEL_PATH.exists():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    CFG, MEAN, STD = ckpt["cfg"], ckpt["mean"], ckpt["std"]
    model = timm.create_model(CFG["arch"], pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["state_dict"])
    MODEL_INFO = f"Model: {CFG['arch']} · validation AUC {ckpt['val_auc']:.4f}"
    DEMO_MODE = False
else:
    # No trained model yet -> untrained model so the interface can still be tested
    CFG = {"arch": "efficientnet_b0", "img_size": 96}
    MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    model = timm.create_model(CFG["arch"], pretrained=False, num_classes=1)
    MODEL_INFO = "⚠️ DEMO MODE: no trained model found — predictions are random."
    DEMO_MODE = True

model.eval()
IMG_SIZE = CFG["img_size"]
MEAN = np.array(MEAN, dtype=np.float32)
STD = np.array(STD, dtype=np.float32)

# Grad-CAM looks at the last feature layer before the classifier
cam = GradCAM(model=model, target_layers=[model.bn2])


def preprocess(img: Image.Image):
    """Resize to the training size and normalise like during training."""
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    x = (rgb - MEAN) / STD
    tensor = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float()
    return rgb, tensor


def analyse(img: Image.Image):
    if img is None:
        return None, None, "Please upload an image first."

    rgb, tensor = preprocess(img)

    # 1) Prediction
    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()

    # 2) Grad-CAM: where does the model see evidence FOR tumour?
    heat = cam(input_tensor=tensor, targets=[BinaryClassifierOutputTarget(1)])[0]
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    overlay = Image.fromarray(overlay).resize((DISPLAY_SIZE, DISPLAY_SIZE), Image.BILINEAR)

    verdict = "likely contains tumour tissue" if prob >= 0.5 else "likely no tumour tissue"
    explanation = (
        f"**Tumour probability: {prob:.1%}** → the model thinks this patch {verdict}.\n\n"
        "**Heatmap:** red/yellow areas are where the model found the strongest evidence "
        "for tumour; blue areas contributed little.\n\n"
        "_Remember: the label only depends on the centre 32×32 px of a 96×96 patch._"
    )
    return {"Tumour": prob, "No tumour": 1 - prob}, overlay, explanation


# ---------- Interface ----------
with gr.Blocks(title="PathoLens") as demo:
    gr.Markdown(
        "# 🔬 PathoLens\n"
        "Detecting metastatic cancer in lymph node tissue patches with deep learning "
        "and explainable AI (Grad-CAM).\n\n"
        "> ⚠️ **Educational project — not a medical device.** "
        "Do not use for diagnosis or any clinical decision."
    )
    gr.Markdown(f"`{MODEL_INFO}`")

    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Tissue patch (H&E stained, ideally 96×96 px)")
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column():
            label = gr.Label(label="Prediction", num_top_classes=2)
            heatmap = gr.Image(label="Grad-CAM: where the model looks")
    text = gr.Markdown()

    btn.click(analyse, inputs=inp, outputs=[label, heatmap, text])

    gr.Markdown(
        "---\nBuilt by [Frenkli Zeqollari](https://www.frenkli.dev) · "
        "[Code on GitHub](https://github.com/FrenkliZeqollari/patholens) · "
        "Model: EfficientNet-B0 fine-tuned on the PatchCamelyon (PCam) benchmark."
    )

if __name__ == "__main__":
    demo.launch()