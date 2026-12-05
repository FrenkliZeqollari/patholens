"""
PathoLens — demo app
Upload a lymph node tissue patch -> analysis report with tumour probability + Grad-CAM attention map.

Educational project. NOT a medical device. Not validated for clinical use.
"""
import base64
import html
import io
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import numpy as np
import timm
import torch
from PIL import Image, ImageDraw
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import BinaryClassifierOutputTarget

MODEL_PATH = Path(__file__).parent / "patholens_best.pt"
GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6

# ---------- Load model ----------
if MODEL_PATH.exists():
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    CFG, MEAN, STD = ckpt["cfg"], ckpt["mean"], ckpt["std"]
    model = timm.create_model(CFG["arch"], pretrained=False, num_classes=1)
    model.load_state_dict(ckpt["state_dict"])
    VAL_AUC = f"{ckpt['val_auc']:.4f}"
    DEMO_MODE = False
else:
    CFG = {"arch": "efficientnet_b0", "img_size": 96}
    MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    model = timm.create_model(CFG["arch"], pretrained=False, num_classes=1)
    VAL_AUC = "Not available (no trained model loaded)"
    DEMO_MODE = True

model.eval()
IMG_SIZE = CFG["img_size"]
MEAN = np.array(MEAN, dtype=np.float32)
STD = np.array(STD, dtype=np.float32)
cam = GradCAM(model=model, target_layers=[model.bn2])


# ---------- Helpers ----------
def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def outline_centre(img: Image.Image) -> Image.Image:
    """Draw a dashed box around the centre third — the region that decides the label."""
    img = img.copy()
    draw = ImageDraw.Draw(img)
    s = img.width
    a, b = s // 3, 2 * s // 3
    dash, gap = 6, 4
    for start in range(a, b, dash + gap):
        end = min(start + dash, b)
        draw.line([(start, a), (end, a)], fill=(30, 30, 30), width=2)
        draw.line([(start, b), (end, b)], fill=(30, 30, 30), width=2)
        draw.line([(a, start), (a, end)], fill=(30, 30, 30), width=2)
        draw.line([(b, start), (b, end)], fill=(30, 30, 30), width=2)
    return img


def preprocess(img: Image.Image):
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32) / 255.0
    x = (rgb - MEAN) / STD
    tensor = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float()
    return rgb, tensor


# ---------- Report ----------
def card_head(right: str = "") -> str:
    return f'<div class="pl-card-head"><span>Analysis report</span><span class="pl-mono">{right}</span></div>'


EMPTY_REPORT = f"""
<div class="pl-card">
  {card_head()}
  <div class="pl-empty">No specimen analysed yet. Upload a tissue patch and select <b>Run analysis</b>.</div>
</div>"""


def build_report(filename: str, prob: float, specimen: Image.Image, heatmap: Image.Image) -> str:
    positive = prob >= 0.5
    finding = "Metastatic tissue likely" if positive else "No metastatic tissue detected"
    finding_cls = "pl-pos" if positive else "pl-neg"
    pct = prob * 100
    stamp = datetime.now(timezone.utc).strftime("%d.%m.%Y · %H:%M UTC")
    demo_row = ('<tr><td>Note</td><td class="pl-muted">Demo mode — model not trained, result is random</td></tr>'
                if DEMO_MODE else "")
    return f"""
<div class="pl-card">
  {card_head(stamp)}
  <div class="pl-report">
    <table class="pl-fields">
      <tr><td>Specimen</td><td class="pl-mono">{html.escape(filename)}</td></tr>
      <tr><td>Region assessed</td><td>Centre 32 × 32 px</td></tr>
      <tr><td>Finding</td><td class="{finding_cls}">{finding}</td></tr>
      <tr><td>Probability</td><td>
        <div class="pl-prob">{pct:.1f}%</div>
        <div class="pl-meter"><div class="pl-meter-fill" style="width:{pct:.1f}%"></div><div class="pl-meter-mark"></div></div>
        <div class="pl-small">Threshold 50%</div>
      </td></tr>
      <tr><td>Model</td><td>EfficientNet-B0</td></tr>
      {demo_row}
    </table>
    <figure class="pl-figure">
      <img src="{to_data_uri(specimen)}" alt="Specimen with centre region outlined">
      <figcaption>Specimen · centre region outlined</figcaption>
    </figure>
  </div>
  <div class="pl-attn">
    <img src="{to_data_uri(heatmap)}" alt="Grad-CAM attention map">
    <p><b>Attention map.</b> Red and yellow areas contributed most to the finding; blue areas contributed little.
    It shows where the model looked, not proof that it is right.</p>
  </div>
</div>"""


def analyse(path):
    if path is None:
        return EMPTY_REPORT
    img = Image.open(path)
    rgb, tensor = preprocess(img)
    with torch.no_grad():
        prob = torch.sigmoid(model(tensor)).item()
    heat = cam(input_tensor=tensor, targets=[BinaryClassifierOutputTarget(1)])[0]
    specimen = Image.fromarray((rgb * 255).astype(np.uint8)).resize((192, 192), Image.BILINEAR)
    overlay = Image.fromarray(show_cam_on_image(rgb, heat, use_rgb=True)).resize((120, 120), Image.BILINEAR)
    return build_report(Path(path).name, prob, outline_centre(specimen), overlay)


# ---------- Design ----------
TEAL, TEAL_DARK = "#0F6E56", "#085041"

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
    radius_size=gr.themes.sizes.radius_sm,
).set(
    body_background_fill="#f6f7f7",
    block_background_fill="#ffffff",
    block_border_color="#e3e6e6",
    button_primary_background_fill=TEAL,
    button_primary_background_fill_hover=TEAL_DARK,
    button_primary_text_color="#ffffff",
)

CSS = f"""
:root {{ --ink:#1b2326; --muted:#5f6b70; --soft:#8a9499; --line:#e3e6e6; --teal:{TEAL}; --red:#A32D2D; }}
.gradio-container {{ max-width: 1040px !important; margin: 0 auto !important; }}
footer {{ display: none !important; }}

.pl-top {{ display:flex; justify-content:space-between; align-items:center; padding:14px 2px;
          border-bottom:1px solid var(--line); }}
.pl-brand {{ display:flex; align-items:center; gap:9px; font-weight:600; font-size:16px; color:var(--ink); }}
.pl-logo {{ width:24px; height:24px; border-radius:5px; background:var(--teal); display:flex;
           align-items:center; justify-content:center; }}
.pl-nav {{ display:flex; gap:20px; font-size:14px; }}
.pl-nav a {{ color:var(--muted); text-decoration:none; }}
.pl-nav a:first-child {{ color:var(--ink); }}

.pl-intro {{ padding:26px 2px 18px; }}
.pl-intro h1 {{ margin:0 0 6px; font-size:26px; font-weight:600; letter-spacing:-0.015em; color:var(--ink); }}
.pl-intro p {{ margin:0; font-size:15px; color:var(--muted); line-height:1.6; max-width:640px; }}
.pl-intro .pl-small {{ margin-top:8px; }}

.pl-panel {{ border:1px solid var(--line) !important; border-radius:8px !important; background:#fff !important;
            padding:0 12px 12px !important; }}
.pl-panel-head {{ font-size:13px; font-weight:600; color:var(--muted); padding:10px 0;
                 border-bottom:1px solid var(--line); margin:0 -12px; padding-left:12px; }}

.pl-card {{ border:1px solid var(--line); border-radius:8px; background:#fff; overflow:hidden; }}
.pl-card-head {{ display:flex; justify-content:space-between; padding:10px 14px; border-bottom:1px solid var(--line);
                font-size:13px; font-weight:600; color:var(--muted); }}
.pl-mono {{ font-family:'IBM Plex Mono', monospace; font-weight:400; font-size:12.5px; color:var(--soft); }}
.pl-empty {{ padding:40px 18px; color:var(--muted); font-size:14px; line-height:1.6; text-align:center; }}

.pl-report {{ display:grid; grid-template-columns:minmax(0,1fr) 192px; gap:16px; padding:14px; }}
.pl-fields {{ width:100%; border-collapse:collapse; font-size:14px; }}
.pl-fields td {{ padding:7px 0; border-top:1px solid var(--line); vertical-align:top; color:var(--ink); }}
.pl-fields tr:first-child td {{ border-top:none; }}
.pl-fields td:first-child {{ color:var(--muted); width:40%; }}
.pl-fields td.pl-mono {{ color:var(--ink); }}
.pl-pos {{ color:var(--red) !important; font-weight:600; }}
.pl-neg {{ color:var(--teal) !important; font-weight:600; }}
.pl-muted {{ color:var(--soft) !important; }}
.pl-prob {{ font-weight:600; font-size:16px; }}
.pl-meter {{ position:relative; height:5px; background:#eef0f0; border-radius:3px; margin-top:6px; }}
.pl-meter-fill {{ height:100%; background:var(--teal); border-radius:3px; }}
.pl-meter-mark {{ position:absolute; left:50%; top:-3px; bottom:-3px; width:1px; background:var(--muted); }}
.pl-small {{ font-size:12px; color:var(--soft); margin-top:4px; }}
.pl-figure {{ margin:0; }}
.pl-figure img {{ width:192px; height:192px; border-radius:4px; display:block; }}
.pl-figure figcaption {{ font-size:12px; color:var(--muted); margin-top:6px; }}
.pl-attn {{ display:flex; gap:14px; align-items:center; margin:0 14px 14px; padding-top:12px;
           border-top:1px solid var(--line); }}
.pl-attn img {{ width:120px; height:120px; border-radius:4px; flex-shrink:0; }}
.pl-attn p {{ margin:0; font-size:13.5px; color:var(--muted); line-height:1.6; }}
.pl-attn b {{ color:var(--ink); }}

.pl-disclaimer {{ font-size:12.5px; color:var(--soft); padding:4px 2px 0; }}
.pl-section {{ padding-top:28px; }}
.pl-section h2 {{ font-size:15px; font-weight:600; color:var(--ink); margin:0 0 12px; }}
.pl-steps {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); border:1px solid var(--line);
            border-radius:8px; background:#fff; }}
.pl-step {{ padding:16px; border-right:1px solid var(--line); }}
.pl-step:last-child {{ border-right:none; }}
.pl-step .n {{ font-family:'IBM Plex Mono', monospace; font-size:12px; color:var(--teal); }}
.pl-step h3 {{ margin:4px 0 4px; font-size:15px; font-weight:600; color:var(--ink); }}
.pl-step p {{ margin:0; font-size:13.5px; color:var(--muted); line-height:1.55; }}
.pl-table {{ width:100%; border-collapse:collapse; font-size:14px; background:#fff; border:1px solid var(--line); }}
.pl-table td {{ padding:10px 14px; border-top:1px solid var(--line); vertical-align:top; color:var(--ink); line-height:1.55; }}
.pl-table tr:first-child td {{ border-top:none; }}
.pl-table td:first-child {{ color:var(--muted); width:30%; }}
.pl-foot {{ display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-top:28px;
           padding:14px 2px 34px; border-top:1px solid var(--line); font-size:13px; color:var(--muted); }}
.pl-foot a {{ color:var(--teal); text-decoration:none; }}
@media (max-width: 760px) {{
  .pl-report {{ grid-template-columns:1fr; }}
  .pl-steps {{ grid-template-columns:1fr; }}
  .pl-step {{ border-right:none; border-bottom:1px solid var(--line); }}
  .pl-nav {{ display:none; }}
}}
"""

FORCE_LIGHT = """
function () {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}
"""

MICROSCOPE = ('<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#E1F5EE" stroke-width="2" '
              'stroke-linecap="round" stroke-linejoin="round"><path d="M5 21h14"/><path d="M6 18h2"/>'
              '<path d="M7 18v3"/><path d="M9 11l3 3l6 -6l-3 -3z"/><path d="M10.5 12.5l-1.5 1.5"/>'
              '<path d="M17 3l3 3"/><path d="M12 21a6 6 0 0 0 3.715 -10.712"/></svg>')

HEADER = f"""
<div class="pl-top">
  <div class="pl-brand"><div class="pl-logo">{MICROSCOPE}</div>PathoLens</div>
  <div class="pl-nav"><a href="#analyse">Analyse</a><a href="#how">How it works</a><a href="#model">Model</a></div>
</div>
<div class="pl-intro" id="analyse">
  <h1>Tumour tissue detection</h1>
  <p>Upload a lymph node tissue patch. The model estimates whether it contains metastatic tissue
  and highlights the regions behind its decision.</p>
  {'<div class="pl-small">Demo mode: no trained model is loaded yet, so results are random.</div>' if DEMO_MODE else ''}
</div>"""

DETAILS = f"""
<div class="pl-disclaimer">For education and research only. Not validated for clinical use.</div>

<div class="pl-section" id="how">
  <h2>How it works</h2>
  <div class="pl-steps">
    <div class="pl-step"><div class="n">Step 1</div><h3>Specimen</h3>
      <p>A 96 × 96 px crop from an H&amp;E-stained lymph node slide. Only the centre 32 × 32 px decides the label.</p></div>
    <div class="pl-step"><div class="n">Step 2</div><h3>Classification</h3>
      <p>An EfficientNet-B0, pre-trained on everyday images and fine-tuned on 220,025 labelled patches,
      estimates the probability of metastatic tissue.</p></div>
    <div class="pl-step"><div class="n">Step 3</div><h3>Attention map</h3>
      <p>Grad-CAM traces the decision back to the image and highlights the regions that pushed it
      towards a positive finding.</p></div>
  </div>
</div>

<div class="pl-section" id="model">
  <h2>Model</h2>
  <table class="pl-table">
    <tr><td>Architecture</td><td>EfficientNet-B0, pre-trained on ImageNet, fine-tuned with PyTorch</td></tr>
    <tr><td>Training data</td><td>PatchCamelyon (PCam), 220,025 labelled patches, 80/20 train/validation split</td></tr>
    <tr><td>Validation AUC</td><td>{VAL_AUC}</td></tr>
    <tr><td>Limitations</td><td>Trained on one public dataset from two hospitals; other scanners or stains may give
      unreliable results. The validation split is random, so patches from the same slide can appear in both
      sets and the score is likely optimistic. Images of other sizes are resized to 96 × 96 px.</td></tr>
  </table>
</div>

<div class="pl-foot">
  <span>Built by <a href="https://www.frenkli.dev" target="_blank">Frenkli Zeqollari</a></span>
  <a href="https://github.com/FrenkliZeqollari/patholens" target="_blank">Source code on GitHub</a>
</div>"""

# ---------- Layout ----------
blocks_kwargs = {"title": "PathoLens — tumour tissue detection"}
if not GRADIO_6:
    blocks_kwargs.update(theme=THEME, css=CSS, js=FORCE_LIGHT)

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, elem_classes="pl-panel"):
            gr.HTML('<div class="pl-panel-head">Specimen</div>')
            inp = gr.Image(type="filepath", show_label=False, height=240, sources=["upload", "clipboard"])
            btn = gr.Button("Run analysis", variant="primary")
        with gr.Column(scale=7):
            report = gr.HTML(EMPTY_REPORT)
    gr.HTML(DETAILS)

    btn.click(analyse, inputs=inp, outputs=report)

if __name__ == "__main__":
    if GRADIO_6:
        demo.launch(theme=THEME, css=CSS, js=FORCE_LIGHT)
    else:
        demo.launch()