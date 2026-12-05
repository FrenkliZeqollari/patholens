"""
Export PathoLens to ONNX for in-browser inference (ONNX Runtime Web).

The exported model returns two outputs:
  logit : [1, 1]    tumour score (apply sigmoid for the probability)
  cam   : [1, 3, 3] class activation map for the "tumour" output

Why CAM equals Grad-CAM here: EfficientNet ends with global average pooling and
one linear layer. The gradient of the logit w.r.t. each feature map k is then a
constant w_k / (H*W), so the Grad-CAM weights are simply the classifier weights.
ReLU(sum_k w_k * A_k) gives the same heatmap after min-max normalisation.
"""
import json
from pathlib import Path

import timm
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "demo" / "patholens_best.pt"
OUT = ROOT / "web"
OUT.mkdir(exist_ok=True)

# ---------- Load the trained model ----------
ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
cfg = ckpt["cfg"]
model = timm.create_model(cfg["arch"], pretrained=False, num_classes=1)
model.load_state_dict(ckpt["state_dict"])
model.eval()


class PathoLensExport(nn.Module):
    """Wraps the classifier so it also returns the class activation map."""

    def __init__(self, m: nn.Module):
        super().__init__()
        self.m = m
        weight = m.get_classifier().weight.detach()          # [1, 1280]
        self.register_buffer("w", weight.view(1, -1, 1, 1))  # [1, 1280, 1, 1]

    def forward(self, x):
        features = self.m.forward_features(x)                # [1, 1280, 3, 3]
        logit = self.m.forward_head(features)                # [1, 1]
        cam = torch.relu((features * self.w).sum(dim=1))     # [1, 3, 3]
        return logit, cam


wrapper = PathoLensExport(model).eval()
size = cfg["img_size"]
dummy = torch.randn(1, 3, size, size)
onnx_path = OUT / "model.onnx"

# ---------- Export ----------
export_args = dict(input_names=["input"], output_names=["logit", "cam"], opset_version=17)
try:
    torch.onnx.export(wrapper, dummy, onnx_path, dynamo=False, **export_args)
except TypeError:
    torch.onnx.export(wrapper, dummy, onnx_path, **export_args)
print(f"✅ Exported {onnx_path.relative_to(ROOT)} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

# ---------- Metadata for the web page (no weights inside) ----------
meta = {
    "arch": cfg["arch"],
    "img_size": size,
    "mean": [float(v) for v in ckpt["mean"]],
    "std": [float(v) for v in ckpt["std"]],
    "val_auc": round(float(ckpt["val_auc"]), 4),
    "epoch": int(ckpt["epoch"]),
}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(f"✅ Wrote web/meta.json (val AUC {meta['val_auc']})")

# ---------- Sanity check: ONNX output must match PyTorch ----------
try:
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path))
    o_logit, o_cam = session.run(None, {"input": dummy.numpy()})
    with torch.no_grad():
        t_logit, t_cam = wrapper(dummy)
    print(f"🔍 Max difference logit: {np.abs(o_logit - t_logit.numpy()).max():.2e} | "
          f"cam: {np.abs(o_cam - t_cam.numpy()).max():.2e}  (tiny = good)")
except ImportError:
    print("ℹ️ onnxruntime not installed — skipping the comparison check.")