"""
app.py — Aplikasi NiceGUI untuk demo segmentasi histologi MuViT
(Multi-Resolution Vision Transformer) pada dataset HuBMAP + HPA.

Desain: netral & bersih (zinc), satu aksen ungu hematoxylin.

Jalankan dari folder proyek:
    python app.py            -> http://localhost:8080

Struktur yang dibutuhkan:
    microscopy-segmentation/
    ├── app.py
    ├── muvit_micro/
    ├── model/{best.pt, metrics.json, history.csv}
    ├── runs/<nama_run>/{metrics.json, history.csv}   (opsional, perbandingan)
    └── examples/                                      (opsional, contoh gambar)
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from skimage import measure

from nicegui import events, run, ui

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

# Paket proyek (tidak ditulis ulang di sini). Bila gagal, halaman menampilkan pesan error.
IMPORT_ERROR: str | None = None
try:
    import torch
    from muvit_micro.common import get_device, resolve_postproc
    from muvit_micro.data import extract_levels, load_image, nested_boxes, pad_to_min, tile_origins
    from muvit_micro.inference import colorize, predict_image
    from muvit_micro.metrics import probs_to_pred
    from muvit_micro.model import load_checkpoint
except Exception as exc:  # pragma: no cover - ditampilkan di UI
    IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

# ======================================================================================
# Konstanta & tema
# ======================================================================================
CKPT_CANDIDATES = ["model/best.pt", "runs/muvit_148_unetr_mae/best.pt"]
IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
DISPLAY_MAX = 1100          # sisi terpanjang gambar yang dikirim ke browser
OVERVIEW_MAX = 640          # gambar ringkas di tab multi-resolusi

CLASS_LABEL = {
    "background": "Latar",
    "kidney:glomerulus": "Ginjal — glomerulus",
    "largeintestine:crypt": "Usus besar — kripta",
    "lung:alveolus": "Paru — alveolus",
    "prostate:glandular acinus": "Prostat — asinus kelenjar",
    "spleen:white pulp": "Limpa — pulpa putih",
}
ORGAN_SHORT = {"kidney": "Ginjal", "largeintestine": "Usus besar", "lung": "Paru",
               "prostate": "Prostat", "spleen": "Limpa"}
DEFAULT_CLASSES = list(CLASS_LABEL)

# Warna antarmuka: netral + satu aksen. (Mask/overlay tetap memakai PALETTE model.)
ACCENT = "#6d28d9"

# Palet grafik tervalidasi (urutan tetap, terang/gelap) + ramp sekuensial satu hue (biru).
SERIES = {
    False: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    True: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
CHROME = {
    False: {"ink": "#191919", "ink2": "#666666", "grid": "#e9e9e9", "surface": "#ffffff"},
    True: {"ink": "#efefef", "ink2": "#9c9c9c", "grid": "#2e2e2e", "surface": "#191919"},
}
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
HEAT_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)


LOGO_SVG = """
<svg width="26" height="26" viewBox="0 0 32 32" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <rect width="32" height="32" rx="8" fill="#6d28d9"/>
  <ellipse cx="16" cy="16" rx="10" ry="9" fill="none" stroke="#fff" stroke-width="2"/>
  <circle cx="17.5" cy="15" r="3.6" fill="#fff"/>
</svg>"""

def _hero_svg() -> str:
    """Ilustrasi hero: jaringan sel yang melayang pelan, satu sel 'tersegmentasi' + garis pindai."""
    cells = [  # (cx, cy, rx, ry, kelas animasi)
        (58, 58, 44, 36, "f1"), (165, 36, 34, 28, "f3"), (360, 52, 48, 40, "f2"), (52, 196, 40, 46, "f2"),
        (352, 204, 44, 36, "f1"), (138, 238, 30, 26, "f3"), (408, 128, 26, 30, "f1"), (300, 252, 30, 22, "f2"),
    ]
    out = []
    for i, (cx, cy, rx, ry, f) in enumerate(cells):
        nx, ny, nr = cx + (5 if i % 2 else -4), cy - 3, min(rx, ry) * 0.36
        out.append(
            f'<g class="c {f}" style="animation-delay:-{i * 1.3:.1f}s">'
            f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="url(#hcyto)" stroke="#e9d5ff" stroke-width="2"/>'
            f'<circle class="nuc" cx="{nx}" cy="{ny}" r="{nr:.1f}" fill="url(#hnuc)" opacity=".85"/></g>'
        )
    tx, ty, trx, tr_y = 232, 140, 58, 47          # sel target
    x0, y0, x1, y1, k = tx - 74, ty - 62, tx + 74, ty + 62, 16
    brackets = (f"M{x0} {y0 + k}V{y0}H{x0 + k} M{x1 - k} {y0}H{x1}V{y0 + k} "
                f"M{x1} {y1 - k}V{y1}H{x1 - k} M{x0 + k} {y1}H{x0}V{y1 - k}")
    return f"""
<svg class="hero-art" viewBox="0 0 420 280" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="Ilustrasi sel histologi yang sedang disegmentasi">
  <defs>
    <radialGradient id="hcyto" cx="40%" cy="35%" r="70%">
      <stop offset="0" stop-color="#fdf2f8"/><stop offset="1" stop-color="#f5b4d6"/></radialGradient>
    <radialGradient id="hnuc" cx="35%" cy="30%" r="75%">
      <stop offset="0" stop-color="#8b5cf6"/><stop offset="1" stop-color="#4c1d95"/></radialGradient>
    <linearGradient id="hscan" x1="0" x2="1">
      <stop offset="0" stop-color="#6d28d9" stop-opacity="0"/><stop offset=".55" stop-color="#6d28d9" stop-opacity=".35"/>
      <stop offset=".6" stop-color="#ffffff" stop-opacity=".9"/><stop offset="1" stop-color="#6d28d9" stop-opacity="0"/></linearGradient>
    <clipPath id="hclip"><rect width="420" height="280" rx="16"/></clipPath>
  </defs>
  <g clip-path="url(#hclip)">
    {''.join(out)}
    <g class="c f2">
      <ellipse cx="{tx}" cy="{ty}" rx="{trx}" ry="{tr_y}" fill="url(#hcyto)" stroke="#e9d5ff" stroke-width="2"/>
      <ellipse class="maskfill" cx="{tx}" cy="{ty}" rx="{trx}" ry="{tr_y}" fill="#6d28d9"/>
      <circle class="nuc" cx="{tx + 6}" cy="{ty - 4}" r="18" fill="url(#hnuc)"/>
      <circle cx="{tx + 11}" cy="{ty - 9}" r="4.5" fill="#c4b5fd"/>
    </g>
    <circle class="ring" cx="{tx}" cy="{ty}" r="82" fill="none" stroke="#6d28d9" stroke-opacity=".35"
            stroke-width="1.5" stroke-dasharray="3 9"/>
    <path class="bracket" d="{brackets}" fill="none" stroke="#6d28d9" stroke-width="2.5" stroke-linecap="round"/>
    <g class="tag" transform="translate({x1 - 96} {y0 - 30})">
      <rect width="96" height="22" rx="11" fill="#18181b"/>
      <circle cx="13" cy="11" r="4" fill="#4ade80"/>
      <text x="23" y="15" font-size="11" font-family="Inter, sans-serif" fill="#fff">FTU · 0.92</text>
    </g>
    <rect class="scan" x="-70" y="0" width="70" height="280" fill="url(#hscan)"/>
  </g>
</svg>"""


EMPTY_SVG = """
<svg class="empty-art" width="72" height="56" viewBox="0 0 72 56" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <g class="c f1"><ellipse cx="24" cy="28" rx="18" ry="15" fill="#fce7f3" stroke="#e9d5ff" stroke-width="1.5"/>
     <circle cx="26" cy="27" r="6" fill="#7c3aed" opacity=".8"/></g>
  <g class="c f2"><ellipse cx="52" cy="24" rx="13" ry="11" fill="#fce7f3" stroke="#e9d5ff" stroke-width="1.5"/>
     <circle cx="53" cy="23" r="4.2" fill="#7c3aed" opacity=".7"/></g>
</svg>"""

CSS = f"""
:root {{ --ink:#18181b; --muted:#71717a; --line:#e4e4e7; --page:#fafafa; --surface:#ffffff; --subtle:#f4f4f5;
        --accent:{ACCENT}; }}
.body--dark {{ --ink:#fafafa; --muted:#a1a1aa; --line:#27272a; --page:#09090b; --surface:#18181b; --subtle:#27272a; }}
body {{ font-family:'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; background:var(--page); color:var(--ink);
       -webkit-font-smoothing:antialiased; font-size:14px; }}
.app-header {{ background:var(--surface) !important; color:var(--ink) !important; border-bottom:1px solid var(--line);
              box-shadow:none !important; }}
.side {{ background:var(--surface) !important; }}
.q-drawer--bordered.q-drawer--left {{ border-right:1px solid var(--line) !important; }}
.panel {{ background:var(--surface) !important; color:var(--ink) !important; border:1px solid var(--line);
         border-radius:12px !important; box-shadow:none !important; }}
.h1 {{ font-size:20px; font-weight:600; letter-spacing:-.01em; }}
.title {{ font-size:14px; font-weight:600; }}
.caption {{ font-size:12px; color:var(--muted); }}
.muted {{ color:var(--muted); }}
.side-label {{ font-size:11px; font-weight:600; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); }}
.metric-label {{ font-size:12px; color:var(--muted); }}
.metric-value {{ font-size:24px; font-weight:600; letter-spacing:-.01em; line-height:1.25; font-variant-numeric:tabular-nums; }}
.kv {{ display:flex; justify-content:space-between; font-size:13px; padding:3px 0; }}
.kv span:first-child {{ color:var(--muted); }}
.kv span:last-child {{ font-weight:500; font-variant-numeric:tabular-nums; }}
.pill {{ display:inline-flex; align-items:center; gap:6px; font-size:12px; color:var(--muted);
        padding:3px 10px; border:1px solid var(--line); border-radius:999px; white-space:nowrap; }}
.dot {{ width:6px; height:6px; border-radius:50%; display:inline-block; }}
.swatch {{ width:10px; height:10px; border-radius:3px; display:inline-block; flex:none; }}
.frame {{ border-radius:8px; overflow:hidden; background:var(--subtle); }}
.pixelated img {{ image-rendering:pixelated; }}
.heat-legend {{ height:6px; border-radius:3px; background:linear-gradient(90deg, {', '.join(SEQ_BLUE)}); }}
.empty {{ border:1px dashed var(--line); border-radius:12px; background:var(--surface); }}
.notice {{ font-size:12px; color:var(--muted); background:var(--subtle); border-radius:8px; padding:8px 10px; }}
.q-tabs {{ border-bottom:1px solid var(--line); }}
.q-tab {{ min-height:40px; padding:0 14px; color:var(--muted); }}
.q-tab--active {{ color:var(--ink) !important; }}
.q-tab__label {{ font-weight:500; font-size:14px; }}
.q-field--outlined .q-field__control {{ border-radius:8px; }}
.q-uploader {{ width:100%; box-shadow:none !important; background:transparent !important;
              border:1px dashed var(--line) !important; border-radius:10px !important; }}
.q-uploader__header {{ background:transparent !important; color:var(--ink) !important; }}
.q-table__card, .q-table__container {{ background:transparent !important; box-shadow:none !important; color:var(--ink) !important; }}
.q-table th {{ color:var(--muted); font-weight:500; font-size:12px; }}
.q-table tbody td {{ font-variant-numeric:tabular-nums; }}
.q-btn {{ border-radius:8px; }}
.q-expansion-item .q-item {{ padding-left:0; }}

/* Header kaca */
.app-header {{ background:color-mix(in srgb, var(--surface) 82%, transparent) !important; backdrop-filter:blur(10px); }}

/* Kartu: respons hover halus */
.panel {{ transition:border-color .2s ease, box-shadow .2s ease; }}
.panel.hoverable:hover {{ border-color:color-mix(in srgb, var(--accent) 30%, var(--line)); box-shadow:0 6px 24px rgba(24,24,27,.06) !important; }}

/* Tab bergaya segmented control */
.seg-tabs {{ background:var(--subtle); border:none !important; border-radius:10px; padding:4px; }}
.seg-tabs .q-tab {{ border-radius:7px; min-height:32px; padding:0 14px; }}
.seg-tabs .q-tab--active {{ background:var(--surface); box-shadow:0 1px 2px rgba(0,0,0,.08); }}
.seg-tabs .q-tabs__content {{ gap:2px; }}

/* Hero */
.hero {{ position:relative; overflow:hidden; border:1px solid var(--line); border-radius:16px;
        background:
          radial-gradient(700px 260px at 100% 0%, color-mix(in srgb, #db2777 9%, transparent), transparent 65%),
          radial-gradient(600px 260px at 0% 100%, color-mix(in srgb, var(--accent) 9%, transparent), transparent 65%),
          radial-gradient(circle, color-mix(in srgb, var(--ink) 7%, transparent) 1px, transparent 1.2px) 0 0/18px 18px,
          var(--surface); }}
.eyebrow {{ display:inline-flex; align-items:center; gap:8px; font-size:12px; font-weight:500; color:var(--accent);
           background:color-mix(in srgb, var(--accent) 8%, transparent); padding:4px 10px; border-radius:999px; }}
.display {{ font-size:30px; line-height:1.15; font-weight:600; letter-spacing:-.02em; }}
.display em {{ font-style:normal; background:linear-gradient(90deg, var(--accent), #db2777);
              -webkit-background-clip:text; background-clip:text; color:transparent; }}
.hero-art {{ width:100%; max-width:440px; height:auto; display:block; }}

/* Animasi sel */
.c {{ transform-box:fill-box; transform-origin:center; }}
.f1 {{ animation:float1 9s ease-in-out infinite; }}
.f2 {{ animation:float2 11s ease-in-out infinite; }}
.f3 {{ animation:float1 7.5s ease-in-out infinite reverse; }}
.nuc {{ transform-box:fill-box; transform-origin:center; animation:breathe 6s ease-in-out infinite; }}
.ring {{ transform-box:fill-box; transform-origin:center; animation:spin 18s linear infinite; }}
.bracket {{ animation:pulse 2.8s ease-in-out infinite; }}
.maskfill {{ animation:mask 5.5s ease-in-out infinite; }}
.tag {{ animation:tagin 5.5s ease-in-out infinite; }}
.scan {{ animation:scanx 5.5s cubic-bezier(.45,0,.55,1) infinite; }}
@keyframes float1 {{ 0%,100% {{ transform:translate(0,0); }} 50% {{ transform:translate(4px,-6px); }} }}
@keyframes float2 {{ 0%,100% {{ transform:translate(0,0) rotate(0); }} 50% {{ transform:translate(-5px,4px) rotate(2deg); }} }}
@keyframes breathe {{ 0%,100% {{ transform:scale(1); }} 50% {{ transform:scale(1.08); }} }}
@keyframes spin {{ to {{ transform:rotate(360deg); }} }}
@keyframes pulse {{ 0%,100% {{ opacity:.95; }} 50% {{ opacity:.45; }} }}
@keyframes mask {{ 0%,35% {{ opacity:0; }} 55%,85% {{ opacity:.22; }} 100% {{ opacity:0; }} }}
@keyframes tagin {{ 0%,45% {{ opacity:0; transform:translateY(4px); }} 58%,88% {{ opacity:1; transform:none; }} 100% {{ opacity:0; }} }}
@keyframes scanx {{ 0% {{ transform:translateX(0); }} 100% {{ transform:translateX(500px); }} }}

/* Langkah 1-2-3 */
.steps {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
.step {{ display:flex; align-items:center; gap:8px; font-size:13px; color:var(--muted); transition:color .3s; }}
.step .num {{ width:24px; height:24px; border-radius:50%; border:1px solid var(--line); display:grid; place-items:center;
             font-size:12px; font-weight:600; background:var(--surface); transition:all .3s; }}
.step.active {{ color:var(--ink); font-weight:500; }}
.step.active .num {{ background:var(--accent); border-color:var(--accent); color:#fff;
                    box-shadow:0 0 0 4px color-mix(in srgb, var(--accent) 15%, transparent); }}
.step.done .num {{ background:color-mix(in srgb, var(--accent) 12%, transparent); border-color:transparent; color:var(--accent); }}
.step-line {{ width:28px; height:1px; background:var(--line); }}

/* Efek pindai pada pratinjau saat inferensi */
.scan-wrap {{ position:relative; overflow:hidden; border-radius:10px; flex:none; }}
.scan-wrap .scanline {{ position:absolute; left:0; right:0; height:45%; top:-45%; pointer-events:none; opacity:0;
                       background:linear-gradient(180deg, transparent, color-mix(in srgb, var(--accent) 45%, transparent) 85%, #fff 100%); }}
.scan-wrap.is-scanning .scanline {{ opacity:1; animation:scany 1.4s linear infinite; }}
.scan-wrap.is-scanning img {{ filter:saturate(.7) brightness(.95); }}
@keyframes scany {{ from {{ top:-45%; }} to {{ top:100%; }} }}

/* Ikon metrik & animasi masuk */
.badge {{ width:32px; height:32px; border-radius:9px; display:grid; place-items:center; font-size:18px;
         color:var(--accent); background:color-mix(in srgb, var(--accent) 9%, transparent); }}
.fade-up {{ animation:fadeUp .5s cubic-bezier(.2,.7,.2,1) both; }}
.fade-up > *:nth-child(2) {{ animation:fadeUp .5s .06s cubic-bezier(.2,.7,.2,1) both; }}
.fade-up > *:nth-child(3) {{ animation:fadeUp .5s .12s cubic-bezier(.2,.7,.2,1) both; }}
.fade-up > *:nth-child(4) {{ animation:fadeUp .5s .18s cubic-bezier(.2,.7,.2,1) both; }}
@keyframes fadeUp {{ from {{ opacity:0; transform:translateY(10px); }} to {{ opacity:1; transform:none; }} }}

@media (prefers-reduced-motion: reduce) {{
  .c, .nuc, .ring, .bracket, .maskfill, .tag, .scan, .fade-up, .fade-up > *, .scan-wrap .scanline {{ animation:none !important; }}
  .maskfill {{ opacity:.2; }} .tag {{ opacity:1; }} .scan {{ display:none; }}
}}
"""


# ======================================================================================
# Utilitas
# ======================================================================================
def digest(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:16]


def fmt_int(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def resolve_path(p: str) -> Path:
    path = Path(p).expanduser()
    if not path.is_absolute() and not path.exists() and (APP_DIR / path).exists():
        return APP_DIR / path
    return path


def label_id(name: str) -> str:
    return CLASS_LABEL.get(name, name)


def as_dict(obj) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return dict(obj)
    return dict(vars(obj)) if hasattr(obj, "__dict__") else {}


def to_float_rgb(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, -1)
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    arr = arr.astype(np.float32)
    return arr / 255.0 if arr.max() > 1 else arr


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(to_float_rgb(img), 0, 1) * 255).round().astype(np.uint8)


def colorize_rgb(label: np.ndarray) -> np.ndarray:
    rgb = np.asarray(colorize(label), dtype=np.float32)
    return (rgb / 255.0 if rgb.max() > 1 else rgb)[..., :3]


def class_hex(idx: int) -> str:
    r, g, b = (np.clip(colorize_rgb(np.full((1, 1), idx, np.uint8)).reshape(-1)[:3], 0, 1) * 255).round().astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def thumbnail(img: np.ndarray, max_side: int = DISPLAY_MAX, resample=Image.BILINEAR) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w) / max_side
    if s <= 1:
        return img
    return np.asarray(Image.fromarray(img).resize((round(w / s), round(h / s)), resample))


def data_url(arr: np.ndarray, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    kw = {"quality": 88} if fmt == "JPEG" else {}
    Image.fromarray(arr).save(buf, format=fmt, **kw)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# ======================================================================================
# Model & inferensi (dipanggil di thread lewat run.io_bound)
# ======================================================================================
_MODEL_CACHE: dict[str, dict] = {}
_MODEL_LOCK = threading.Lock()
_INFER_LOCK = threading.Lock()          # satu inferensi sekaligus (hook progres & memori GPU)
_PRED_CACHE: OrderedDict = OrderedDict()  # (img_key, model_key, overlap) -> prob
_PRED_CACHE_MAX = 4


def device_label(device) -> tuple[str, bool]:
    dev = str(device)
    if dev.startswith("cuda"):
        try:
            return torch.cuda.get_device_name(torch.device(dev)), True
        except Exception:
            return "GPU (CUDA)", True
    if dev.startswith("mps"):
        return "Apple MPS", True
    return "CPU", False


def load_bundle(path: Path) -> dict:
    """Muat checkpoint sekali saja (cache per path + waktu modifikasi)."""
    key = f"{path.resolve()}:{path.stat().st_mtime}"
    with _MODEL_LOCK:
        if key in _MODEL_CACHE:
            return _MODEL_CACHE[key]
        device = get_device()
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
        dc = as_dict(ck.get("data_config") if isinstance(ck, dict) else None)
        del ck
        model = load_checkpoint(str(path), device).eval()
        thr, ms = resolve_postproc(str(path), None, None)
        tuned = (path.parent / "metrics.json").exists()
        dev_name, is_gpu = device_label(device)
        bundle = {
            "key": key, "path": str(path), "model": model, "device": device,
            "device_name": dev_name, "is_gpu": is_gpu,
            "class_names": list(dc.get("class_names") or DEFAULT_CLASSES),
            "img_scale": float(dc.get("img_scale", 0.5)), "crop": int(dc.get("crop", 128)),
            "pad_value": dc.get("pad_value", 0),
            "levels": tuple(int(l) for l in getattr(model, "levels", (1, 4, 8))),
            "n_params": sum(p.numel() for p in model.parameters()),
            "threshold": float(thr), "min_size": int(ms),
            "pp_source": "metrics.json (tuning di val)" if tuned else "bawaan (metrics.json tidak ada)",
        }
        _MODEL_CACHE[key] = bundle
        return bundle


def read_image(data: bytes, suffix: str, scale: float) -> np.ndarray:
    """Simpan ke file sementara lalu baca dengan `load_image` (menangani TIFF + resize)."""
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        img = np.asarray(load_image(tmp, scale))
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if img.ndim != 3 or img.shape[2] < 3:
        raise ValueError(f"bentuk gambar tidak didukung: {img.shape}")
    return np.ascontiguousarray(img[..., :3]).astype(np.uint8)


def infer(bundle: dict, img: np.ndarray, overlap: int, batch_size: int, progress: dict) -> np.ndarray:
    """predict_image + hitung progres per batch lewat forward hook (tanpa mengubah kode paket)."""
    key = (progress.get("img_key"), bundle["key"], overlap)
    if key in _PRED_CACHE:
        _PRED_CACHE.move_to_end(key)
        progress.update(done=1, total=1)
        return _PRED_CACHE[key]
    model, crop, levels = bundle["model"], bundle["crop"], bundle["levels"]
    h, w = img.shape[:2]
    side = crop * max(levels)
    n_tiles = len(tile_origins(max(h, side), max(w, side), crop * levels[0], overlap))
    progress.update(done=0, total=max(1, math.ceil(n_tiles / batch_size)))

    def _tick(*_):
        progress["done"] += 1

    with _INFER_LOCK:
        hook = model.register_forward_hook(_tick)
        try:
            prob = predict_image(model, img, bundle["device"], crop=crop, overlap=overlap,
                                 batch_size=batch_size, pad_value=bundle["pad_value"])
        finally:
            hook.remove()
    prob = np.asarray(prob, dtype=np.float32)
    _PRED_CACHE[key] = prob
    while len(_PRED_CACHE) > _PRED_CACHE_MAX:
        _PRED_CACHE.popitem(last=False)
    return prob


def summarize(prob: np.ndarray, pred: np.ndarray, class_names: list[str], img_scale: float) -> tuple[dict, list[dict]]:
    """Organ terdeteksi + keyakinan, jumlah FTU, luas foreground, dan luas per kelas."""
    total, fg = int(pred.size), pred > 0
    n_fg = int(fg.sum())
    counts = np.bincount(pred.ravel(), minlength=len(class_names))[: len(class_names)]
    organ_idx, conf = None, None
    if n_fg:
        organ_idx = int(np.argmax(counts[1:]) + 1)
        conf = float(prob[organ_idx][fg].mean())
    _, n_obj = measure.label(fg, connectivity=2, return_num=True)
    rows = []
    for i, name in enumerate(class_names[1:], start=1):
        mask = pred == i
        rows.append({
            "idx": i, "kelas": label_id(name), "nama": name, "piksel": int(counts[i]),
            "pct_img": float(100.0 * counts[i] / total),
            "pct_fg": float(100.0 * counts[i] / n_fg) if n_fg else 0.0,
            "objek": int(measure.label(mask, connectivity=2, return_num=True)[1]) if counts[i] else 0,
            "prob": float(prob[i][mask].mean()) if counts[i] else None,
            "piksel_asli": int(round(counts[i] / img_scale ** 2)),
        })
    summary = {"organ_idx": organ_idx, "organ": class_names[organ_idx] if organ_idx else None,
               "confidence": conf, "n_objects": int(n_obj), "fg_pixels": n_fg,
               "fg_percent": float(100.0 * n_fg / total), "total_pixels": total, "shape": tuple(pred.shape)}
    return summary, rows


def compose(img: np.ndarray, prob: np.ndarray, threshold: float, min_size: int, alpha: float,
            class_names: list[str], img_scale: float) -> dict:
    """Pascaproses + semua gambar turunan untuk ditampilkan/diunduh."""
    pred = np.asarray(probs_to_pred(prob, threshold, min_size), dtype=np.uint8)
    base, color = to_float_rgb(img), colorize_rgb(pred)
    fgm = (pred > 0)[..., None]
    overlay = (np.clip(np.where(fgm, (1 - alpha) * base + alpha * color, base), 0, 1) * 255).round().astype(np.uint8)
    mask_rgb = (np.clip(color, 0, 1) * 255).round().astype(np.uint8)
    fg_prob = 1.0 - prob[0]
    heat = (HEAT_CMAP(thumbnail_float(fg_prob))[..., :3] * 255).round().astype(np.uint8)
    summary, rows = summarize(prob, pred, class_names, img_scale)
    return {
        "pred": pred, "overlay": overlay, "summary": summary, "rows": rows,
        "url_img": data_url(thumbnail(img)), "url_overlay": data_url(thumbnail(overlay)),
        "url_mask": data_url(thumbnail(mask_rgb, resample=Image.NEAREST), "PNG"),
        "url_heat": data_url(heat), "heat_shape": heat.shape[:2], "fg_prob": fg_prob,
    }


def thumbnail_float(a: np.ndarray, max_side: int = DISPLAY_MAX) -> np.ndarray:
    step = max(1, int(math.ceil(max(a.shape) / max_side)))
    return a[::step, ::step]


def summary_csv(summary: dict, rows: list[dict], settings: dict) -> bytes:
    kv = {"organ_terdeteksi": summary["organ"] or "-",
          "keyakinan": f"{summary['confidence']:.4f}" if summary["confidence"] is not None else "-",
          "jumlah_objek_ftu": summary["n_objects"], "piksel_foreground": summary["fg_pixels"],
          "persen_foreground": f"{summary['fg_percent']:.3f}",
          "ukuran_prediksi_hw": f"{summary['shape'][0]}x{summary['shape'][1]}", **settings}
    buf = io.StringIO()
    pd.DataFrame(list(kv.items()), columns=["kunci", "nilai"]).to_csv(buf, index=False)
    buf.write("\n")
    pd.DataFrame(rows).drop(columns=["idx"]).rename(columns={
        "kelas": "Kelas", "nama": "Nama asli", "piksel": "Piksel", "pct_img": "% gambar",
        "pct_fg": "% foreground", "objek": "Jumlah objek", "prob": "Rata-rata prob.",
        "piksel_asli": "Piksel (resolusi asli, ±)"}).to_csv(buf, index=False, float_format="%.4f")
    return buf.getvalue().encode("utf-8")


def gt_dice(data: bytes, shape: tuple[int, int], pred_fg: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(Image.open(io.BytesIO(data)).convert("L"))
    if arr.shape != tuple(shape):
        arr = np.asarray(Image.fromarray(arr).resize((shape[1], shape[0]), Image.NEAREST))
    gt = arr > 0
    inter, s, union = np.logical_and(pred_fg, gt).sum(), pred_fg.sum() + gt.sum(), np.logical_or(pred_fg, gt).sum()
    return (1.0 if s == 0 else float(2 * inter / s)), (1.0 if union == 0 else float(inter / union))


def levels_view(img: np.ndarray, cy: int, cx: int, crop: int, levels, pad_value):
    """Crop tiap level persis seperti saat inferensi (nested_boxes + extract_levels)."""
    levels = tuple(levels)
    padded = pad_to_min(img, crop * max(levels), pad_value)
    H, W = padded.shape[:2]
    s0 = crop * levels[0]
    boxes = nested_boxes(H, W, crop, levels, (cy - s0 // 2, cx - s0 // 2))
    crops = [to_uint8(np.moveaxis(c, 0, -1)) for c in extract_levels(padded, boxes, crop)]
    inner = [None]
    for (py, px, ps), (y, x, size) in zip(boxes[:-1], boxes[1:]):
        f = crop / size
        inner.append(((py - y) * f, (px - x) * f, ps * f))
    return crops, inner, boxes


# ======================================================================================
# Hasil eksperimen
# ======================================================================================
def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        elif isinstance(v, (int, float, str, bool)) or v is None:
            out[f"{prefix}{k}"] = v
    return out


def load_experiments() -> tuple[list[dict], dict[str, pd.DataFrame]]:
    rows, hist = [], {}
    paths = sorted(APP_DIR.glob("runs/*/metrics.json")) + sorted(APP_DIR.glob("model/metrics.json"))
    for mp in paths:
        try:
            m = json.loads(mp.read_text())
            test = m.get("test") if isinstance(m.get("test"), dict) else m
            row = {"run": mp.parent.name, **_flatten(test)}
            if isinstance(m.get("postprocessing"), dict):
                row.update(_flatten(m["postprocessing"], "pp."))
            rows.append(row)
        except Exception:
            continue
    for hp in sorted(APP_DIR.glob("runs/*/history.csv")) + sorted(APP_DIR.glob("model/history.csv")):
        try:
            hist[hp.parent.name] = pd.read_csv(hp)
        except Exception:
            pass
    return rows, hist


# ======================================================================================
# Opsi ECharts (mengikuti aturan dataviz: satu sumbu, palet urutan tetap, tooltip, grid samar)
# ======================================================================================
def _base_chart(dark: bool) -> dict:
    c = CHROME[dark]
    return {
        "backgroundColor": "transparent",
        "textStyle": {"color": c["ink"], "fontFamily": "Inter, system-ui, sans-serif"},
        "grid": {"left": 8, "right": 56, "top": 36, "bottom": 8, "containLabel": True},
        "tooltip": {"backgroundColor": c["surface"], "borderColor": c["grid"], "textStyle": {"color": c["ink"]}},
    }


def bar_chart(categories: list[str], values: list[float], name: str, dark: bool, fmt: str = "{c}") -> dict:
    """Satu seri, batang horizontal; identitas kategori dibawa oleh label sumbu."""
    c = CHROME[dark]
    opt = _base_chart(dark)
    opt.update({
        "tooltip": {**opt["tooltip"], "trigger": "item", "formatter": "{b}<br/><b>{c}</b> " + name},
        "xAxis": {"type": "value", "splitLine": {"lineStyle": {"color": c["grid"]}},
                  "axisLabel": {"color": c["ink2"]}, "name": name, "nameTextStyle": {"color": c["ink2"]}},
        "yAxis": {"type": "category", "data": categories, "inverse": True,
                  "axisLine": {"lineStyle": {"color": c["grid"]}}, "axisTick": {"show": False},
                  "axisLabel": {"color": c["ink"]}},
        "series": [{"type": "bar", "name": name, "data": values, "barMaxWidth": 18,
                    "itemStyle": {"color": SERIES[dark][0], "borderRadius": [0, 4, 4, 0]},
                    "label": {"show": True, "position": "right", "color": c["ink"], "formatter": fmt}}],
    })
    return opt


def grouped_bar_chart(categories: list[str], series: dict[str, list[float]], dark: bool) -> dict:
    c = CHROME[dark]
    opt = _base_chart(dark)
    multi = len(series) > 1
    opt.update({
        "legend": {"show": multi, "top": 0, "textStyle": {"color": c["ink"]}},
        "tooltip": {**opt["tooltip"], "trigger": "item", "formatter": "{a}<br/>{b}: <b>{c}</b>"},
        "xAxis": {"type": "category", "data": categories, "axisTick": {"show": False},
                  "axisLine": {"lineStyle": {"color": c["grid"]}}, "axisLabel": {"color": c["ink"]}},
        "yAxis": {"type": "value", "max": 1, "splitLine": {"lineStyle": {"color": c["grid"]}},
                  "axisLabel": {"color": c["ink2"]}, "name": "Dice", "nameTextStyle": {"color": c["ink2"]}},
        "series": [{"type": "bar", "name": run, "data": vals, "barMaxWidth": 22, "barGap": "15%",
                    "itemStyle": {"color": SERIES[dark][i % 8], "borderRadius": [4, 4, 0, 0]},
                    "label": {"show": not multi, "position": "top", "color": c["ink"], "formatter": "{c}"}}
                   for i, (run, vals) in enumerate(list(series.items())[:8])],
    })
    return opt


def line_chart(x: list, series: dict[str, list], y_name: str, dark: bool) -> dict:
    c = CHROME[dark]
    opt = _base_chart(dark)
    opt.update({
        "legend": {"show": len(series) > 1, "top": 0, "textStyle": {"color": c["ink"]}},
        "tooltip": {**opt["tooltip"], "trigger": "axis", "axisPointer": {"type": "line", "lineStyle": {"color": c["ink2"]}}},
        "xAxis": {"type": "category", "data": x, "name": "epoch", "nameTextStyle": {"color": c["ink2"]},
                  "boundaryGap": False, "axisLine": {"lineStyle": {"color": c["grid"]}}, "axisLabel": {"color": c["ink2"]}},
        "yAxis": {"type": "value", "scale": True, "name": y_name, "nameTextStyle": {"color": c["ink2"]},
                  "splitLine": {"lineStyle": {"color": c["grid"]}}, "axisLabel": {"color": c["ink2"]}},
        "series": [{"type": "line", "name": n, "data": v, "showSymbol": False, "symbolSize": 8,
                    "lineStyle": {"width": 2}, "itemStyle": {"color": SERIES[dark][i % 8]}}
                   for i, (n, v) in enumerate(list(series.items())[:8])],
    })
    return opt


# ======================================================================================
# State per pengguna (tiap tab browser punya State sendiri)
# ======================================================================================
@dataclass
class State:
    bundle: dict | None = None
    img: np.ndarray | None = None
    img_key: str | None = None
    name: str = ""
    prob: np.ndarray | None = None
    run_key: tuple | None = None
    infer_s: float = 0.0
    result: dict | None = None
    threshold: float = 0.5
    min_size: int = 100
    overlap: int = 32
    batch: int = 16
    alpha: float = 0.5
    dark: bool = False
    running: bool = False
    t0: float = 0.0
    progress: dict = field(default_factory=lambda: {"done": 0, "total": 1})
    mr_y: int = 0
    mr_x: int = 0


def card(classes: str = ""):
    """Panel dasar: permukaan putih, border 1px, sudut 12px, tanpa bayangan."""
    return ui.card().classes(f"panel w-full {classes}")


def section(title: str, caption: str | None = None) -> None:
    """Judul panel (+ keterangan opsional)."""
    with ui.column().classes("gap-0"):
        ui.label(title).classes("title")
        if caption:
            ui.label(caption).classes("caption")


def side_label(text: str) -> None:
    ui.label(text).classes("side-label")


def empty_state(icon: str, title: str, hint: str = "") -> None:
    with ui.column().classes("empty w-full items-center py-12 gap-1"):
        ui.html(EMPTY_SVG, sanitize=False).classes("mb-1")
        ui.label(title).classes("title")
        if hint:
            ui.label(hint).classes("caption")


# ======================================================================================
# Halaman
# ======================================================================================
def root() -> None:
    ui.add_head_html('<link rel="preconnect" href="https://fonts.googleapis.com">'
                     '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap" rel="stylesheet">')
    ui.add_css(CSS)
    ui.colors(primary=ACCENT, secondary=ACCENT, accent=ACCENT,
              positive="#16a34a", negative="#dc2626", warning="#d97706", info="#2563eb")

    if IMPORT_ERROR:
        with ui.column().classes("w-full items-center p-10"):
            with card("max-w-2xl p-6"):
                ui.label("Gagal meng-import muvit_micro").classes("h1 text-negative")
                ui.label(f"Pastikan folder muvit_micro/ ada di {APP_DIR} dan dependensi sudah ter-install.")
                ui.code(IMPORT_ERROR).classes("w-full")
        return

    S = State()
    dark = ui.dark_mode(False)

    # ---------------------------------------------------------------- header
    with ui.header().classes("app-header items-center px-4 h-14 gap-3"):
        ui.button(icon="menu", on_click=lambda: drawer.toggle()).props("flat round dense color=grey-7")
        ui.html(LOGO_SVG, sanitize=False).classes("flex")
        ui.label("Microscopy Segmentation").classes("text-[15px] font-semibold")
        ui.label("Segmentasi FTU · HuBMAP + HPA").classes("caption max-sm:hidden")
        ui.space()
        header_chips = ui.row().classes("items-center gap-2 max-md:hidden")
        dark_btn = ui.button(icon="dark_mode").props("flat round dense color=grey-7")
        dark_btn.tooltip("Mode gelap / terang")

    # ---------------------------------------------------------------- sidebar
    with ui.left_drawer(value=True).props("width=300 bordered").classes("side px-5 py-5 gap-5") as drawer:
        with ui.column().classes("w-full gap-2"):
            side_label("Model")
            ckpt_default = next((c for c in CKPT_CANDIDATES if resolve_path(c).is_file()), CKPT_CANDIDATES[0])
            with ui.row().classes("w-full items-center no-wrap gap-1"):
                ckpt_input = ui.input("Path checkpoint", value=ckpt_default).props("outlined dense").classes("grow")
                load_btn = ui.button(icon="refresh").props("flat round dense color=grey-7")
                load_btn.tooltip("Muat ulang checkpoint")
            ui.upload(label="Upload file .pt", auto_upload=True,
                      on_upload=lambda e: on_ckpt_upload(e)).props('accept=".pt,.pth" flat dense').classes("w-full")
            model_info = ui.column().classes("w-full gap-0")

        with ui.column().classes("w-full gap-1"):
            side_label("Pascaproses")
            thr_label = ui.html().classes("w-full")
            thr_slider = ui.slider(min=0.1, max=0.9, step=0.01, value=S.threshold)
            ms_label = ui.html().classes("w-full")
            ms_slider = ui.slider(min=0, max=2000, step=10, value=S.min_size)
            pp_note = ui.label().classes("caption")
            ui.button("Kembalikan ke hasil tuning", on_click=lambda: reset_postproc()
                      ).props("flat dense no-caps color=primary").classes("self-start -ml-2")

        with ui.column().classes("w-full gap-1"):
            side_label("Inferensi")
            ui.label("Overlap tile (px)").classes("caption")
            overlap_toggle = ui.toggle([0, 16, 32, 64], value=S.overlap).props(
                "spread unelevated no-caps dense toggle-color=primary color=grey-2 text-color=grey-9").classes("w-full")
            batch_label = ui.html().classes("w-full mt-2")
            batch_slider = ui.slider(min=1, max=64, step=1, value=S.batch)

        with ui.column().classes("w-full gap-1"):
            side_label("Tampilan")
            alpha_label = ui.html().classes("w-full")
            alpha_slider = ui.slider(min=0, max=1, step=0.05, value=S.alpha)

        with ui.column().classes("w-full gap-2"):
            side_label("Kelas")
            legend_box = ui.column().classes("gap-1")

    def kv(el: ui.html, key: str, value: str) -> None:
        """Baris kunci–nilai: kunci abu-abu di kiri, nilai di kanan."""
        el.set_content(f'<div class="kv"><span>{key}</span><span>{value}</span></div>')

    def update_labels() -> None:
        kv(thr_label, "Threshold", f"{thr_slider.value:.2f}")
        kv(ms_label, "Objek minimum", f"{fmt_int(ms_slider.value)} px")
        kv(batch_label, "Batch size", f"{int(batch_slider.value)}")
        kv(alpha_label, "Opasitas overlay", f"{alpha_slider.value:.2f}")

    for s in (thr_slider, ms_slider, batch_slider, alpha_slider):
        s.on_value_change(lambda _: update_labels())
    update_labels()

    def render_legend() -> None:
        legend_box.clear()
        names = S.bundle["class_names"] if S.bundle else DEFAULT_CLASSES
        with legend_box:
            for i, n in enumerate(names):
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.element("span").classes("swatch").style(f"background:{class_hex(i)}")
                    ui.label(label_id(n)).classes("text-[13px]")

    def render_model_info() -> None:
        model_info.clear()
        header_chips.clear()
        b = S.bundle
        with model_info:
            if b is None:
                ui.label("Model belum dimuat.").classes("caption")
                return
            for k, v in [("Device", ("GPU · " if b["is_gpu"] else "") + b["device_name"]),
                         ("Parameter", f"{b['n_params'] / 1e6:.2f} M"),
                         ("Level", " · ".join(map(str, b["levels"]))),
                         ("Crop / skala", f"{b['crop']} px · {b['img_scale']}")]:
                ui.html(f'<div class="kv"><span>{k}</span><span>{v}</span></div>').classes("w-full")
            if not b["is_gpu"]:
                ui.label("Berjalan di CPU — inferensi gambar ±3000 px bisa memakan 1–3 menit.").classes("notice mt-2")
        with header_chips:
            dot = "#16a34a" if b["is_gpu"] else "#d97706"
            ui.html(f'<span class="pill"><span class="dot" style="background:{dot}"></span>'
                    f'{b["device_name"] if b["is_gpu"] else "CPU"}</span>')
            ui.html(f'<span class="pill">{b["n_params"] / 1e6:.1f} M parameter</span>')

    # ---------------------------------------------------------------- tabs
    with ui.column().classes("w-full max-w-[1280px] mx-auto px-6 py-6 gap-5"):
        with ui.tabs().props("dense align=left indicator-color=transparent no-caps active-color=grey-10").classes("seg-tabs self-start") as tabs:
            t_seg = ui.tab("seg", "Segmentasi")
            t_mr = ui.tab("mr", "Multi-resolusi")
            t_exp = ui.tab("exp", "Hasil eksperimen")
            t_about = ui.tab("about", "Tentang")
        with ui.tab_panels(tabs, value=t_seg).classes("w-full bg-transparent").props("keep-alive"):
            with ui.tab_panel(t_seg).classes("p-0 gap-4"):
                seg_panel = ui.column().classes("w-full gap-4")
            with ui.tab_panel(t_mr).classes("p-0"):
                mr_panel = ui.column().classes("w-full gap-4")
            with ui.tab_panel(t_exp).classes("p-0"):
                exp_panel = ui.column().classes("w-full gap-4")
            with ui.tab_panel(t_about).classes("p-0"):
                about_panel = ui.column().classes("w-full gap-4")

    # ================================================================ Tab Segmentasi
    with seg_panel:
        with ui.element("div").classes("hero w-full"):
            with ui.grid().classes("w-full items-center gap-6 p-6 md:p-8 grid-cols-1 md:grid-cols-[1.15fr_1fr]"):
                with ui.column().classes("gap-4"):
                    ui.html('<span class="eyebrow"><span class="dot" style="background:currentColor"></span>'
                            'Histologi · HuBMAP + HPA</span>')
                    ui.html('<div class="display">Segmentasi unit jaringan fungsional, <em>piksel demi piksel</em>.</div>')
                    ui.label("Unggah irisan histologi. MuViT melihat lokasi yang sama pada beberapa perbesaran sekaligus — "
                             "detail sel dan konteks jaringan — lalu menandai setiap FTU.").classes("muted max-w-xl")
                    steps_box = ui.html(sanitize=False)
                ui.html(_hero_svg(), sanitize=False).classes("w-full flex justify-center max-md:hidden")

        with ui.grid().classes("w-full gap-4 grid-cols-1 lg:grid-cols-[1.1fr_1fr]"):
            with card("p-5 gap-3 hoverable"):
                section("Gambar input", "TIFF, PNG, atau JPG — sekitar 3000 × 3000 px")
                ui.upload(label="Seret & lepas, atau klik untuk memilih", auto_upload=True,
                          on_upload=lambda e: on_image_upload(e)).props(
                    'accept=".tif,.tiff,.png,.jpg,.jpeg" flat').classes("w-full")
                examples = sorted(p for p in (APP_DIR / "examples").glob("*") if p.suffix.lower() in IMAGE_EXTS)
                if examples:
                    ui.select({str(p): p.name for p in examples}, label="Atau pilih contoh",
                              on_change=lambda e: on_example(e.value)).props("outlined dense clearable").classes("w-full")
                else:
                    ui.label("Tip: taruh gambar di folder examples/ agar bisa dipilih di sini.").classes("caption")
                img_info = ui.label("Belum ada gambar.").classes("caption")
            with card("p-5 gap-3 hoverable"):
                section("Jalankan", "Model memproses gambar per tile, lalu menggabungkannya")
                with ui.row().classes("w-full items-center gap-4 no-wrap"):
                    with ui.element("div").classes("scan-wrap w-28 h-28") as scan_wrap:
                        preview = ui.image().classes("w-28 h-28 frame").props("fit=cover")
                        ui.element("div").classes("scanline")
                    with ui.column().classes("grow gap-2"):
                        run_btn = ui.button("Jalankan segmentasi", on_click=lambda: run_segmentation()
                                            ).props("unelevated no-caps color=primary").classes("w-full")
                        progress_bar = ui.linear_progress(value=0, show_value=False).props("rounded size=4px color=primary track-color=grey-3")
                        progress_text = ui.label("Siap.").classes("caption")
                stale_note = ui.label().classes("caption text-warning")

        results_box = ui.column().classes("w-full gap-4")

    # ================================================================ Tab Multi-resolusi
    with mr_panel:
        with ui.column().classes("gap-1"):
            ui.label("Multi-resolusi").classes("h1")
            ui.markdown(
                "Untuk setiap lokasi, MuViT mengambil **crop berukuran sama dari beberapa level**. Level 1 adalah detail "
                "penuh; level 4 dan 8 mencakup area 4× dan 8× lebih lebar dengan resolusi lebih rendah. "
                "**Klik gambar** atau geser slider untuk memilih lokasi. Kotak putih pada tiap crop menandai area level "
                "yang lebih halus."
            ).classes("muted max-w-3xl")
        mr_box = ui.column().classes("w-full gap-4")

    # ================================================================ Tab Tentang
    with about_panel:
        with ui.grid().classes("w-full gap-4 grid-cols-1 md:grid-cols-2"):
            for title, body in [
                ("Multi-resolusi",
                 "Untuk setiap lokasi, model menerima beberapa crop berukuran sama dari level resolusi berbeda "
                 "(level 1, 4, 8). Level 1 memberi detail sel; level besar memberi konteks jaringan di sekitarnya. "
                 "Token dari semua level diproses bersama oleh satu Transformer."),
                ("RoPE koordinat dunia",
                 "Posisi token dikodekan dengan *rotary position embedding* berdasarkan koordinat fisik pada slide, "
                 "bukan indeks patch. Token dari level berbeda yang menutupi lokasi yang sama mendapat posisi yang "
                 "konsisten, sehingga atensi lintas skala bermakna."),
                ("MAE pretraining",
                 "Encoder dilatih awal dengan *Masked Autoencoder* (menebak patch yang ditutup), lalu di-*fine-tune* "
                 "untuk segmentasi dengan decoder bergaya UNETR."),
                ("Dataset HuBMAP + HPA",
                 "Kompetisi Kaggle *Hacking the Human Body*: segmentasi *functional tissue unit* (FTU) dari 5 organ — "
                 "glomerulus ginjal, kripta usus besar, alveolus paru, asinus kelenjar prostat, dan pulpa putih limpa. "
                 "Gambar berukuran sekitar 3000×3000 px."),
            ]:
                with card("p-5 gap-1"):
                    ui.label(title).classes("title")
                    ui.markdown(body).classes("muted")
        with card("p-5 gap-2"):
            section("Cara pakai")
            ui.markdown(
                "1. Pastikan checkpoint di sidebar termuat (atau upload file `.pt`).\n"
                "2. Di tab **Segmentasi**, upload gambar atau pilih contoh, lalu klik **Jalankan segmentasi**.\n"
                "3. Atur threshold, ukuran objek minimum, dan transparansi overlay — hasil langsung diperbarui.\n"
                "4. Unduh mask, overlay, dan ringkasan CSV; upload mask GT untuk menghitung Dice.\n"
                "5. Tab **Multi-resolusi** menunjukkan apa yang “dilihat” model di tiap level."
            )
        with card("p-5 gap-2"):
            section("Sitasi")
            ui.code(
                "@inproceedings{muvit2026,\n"
                "  title     = {MuViT: Multi-Resolution Vision Transformer},\n"
                "  author    = {TODO: isi nama penulis sesuai paper},\n"
                "  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},\n"
                "  year      = {2026}\n}\n\n"
                "@article{jain2023hubmap,\n"
                "  title   = {Segmenting functional tissue units across human organs using community-driven\n"
                "             development of generalizable machine learning algorithms},\n"
                "  author  = {Jain, Yashvardhan and others},\n"
                "  journal = {Nature Communications}, volume = {14}, pages = {4656}, year = {2023}\n}"
            ).classes("w-full")

    # ================================================================ render: hasil segmentasi
    def render_results() -> None:
        results_box.clear()
        update_steps()
        with results_box, ui.column().classes("w-full gap-4 fade-up"):
            r = S.result
            if r is None:
                empty_state("blur_on", "Belum ada hasil", "Unggah gambar, lalu klik “Jalankan segmentasi”.")
                return
            sm, names = r["summary"], S.bundle["class_names"]

            # --- Metrik ringkas
            conf = sm["confidence"]
            organ = label_id(sm["organ"]).split(" — ") if sm["organ"] else ["Tidak ada", "tidak ada foreground"]
            with ui.grid().classes("w-full gap-4 grid-cols-2 lg:grid-cols-4"):
                with card("p-4 gap-1 hoverable"):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        ui.label("Organ terdeteksi").classes("metric-label")
                        ui.icon("biotech").classes("badge")
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        if sm["organ_idx"]:
                            ui.element("span").classes("swatch").style(f"background:{class_hex(sm['organ_idx'])}")
                        ui.label(organ[0]).classes("metric-value")
                    ui.label(organ[-1]).classes("caption")
                with card("p-4 gap-1 hoverable"):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        ui.label("Keyakinan").classes("metric-label")
                        ui.icon("verified").classes("badge")
                    ui.label(f"{conf * 100:.1f}%" if conf is not None else "–").classes("metric-value")
                    ui.linear_progress(value=conf or 0.0, show_value=False).props(
                        "rounded size=4px color=primary track-color=grey-3").classes("mt-1")
                with card("p-4 gap-1 hoverable"):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        ui.label("Objek FTU").classes("metric-label")
                        ui.icon("bubble_chart").classes("badge")
                    ui.label(fmt_int(sm["n_objects"])).classes("metric-value")
                    ui.label("komponen terhubung").classes("caption")
                with card("p-4 gap-1 hoverable"):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        ui.label("Luas foreground").classes("metric-label")
                        ui.icon("crop_free").classes("badge")
                    ui.label(f"{sm['fg_percent']:.2f}%").classes("metric-value")
                    ui.label(f"{fmt_int(sm['fg_pixels'])} px · {S.infer_s:.1f} s").classes("caption")

            # --- Gambar berdampingan
            with ui.grid().classes("w-full gap-4 grid-cols-1 md:grid-cols-3"):
                for title, url in [("Gambar asli", r["url_img"]), ("Overlay prediksi", r["url_overlay"]),
                                   ("Mask kelas", r["url_mask"])]:
                    with card("p-3 gap-2"):
                        with ui.row().classes("items-center justify-between w-full"):
                            ui.label(title).classes("title")
                            ui.button(icon="open_in_full", on_click=lambda u=url, t=title: zoom(u, t)
                                      ).props("flat round dense size=sm color=grey-7").tooltip("Perbesar")
                        ui.image(url).classes("w-full frame").props("fit=contain")
            with ui.row().classes("items-center gap-4 flex-wrap"):
                for i, n in enumerate(names[1:], start=1):
                    with ui.row().classes("items-center gap-1 no-wrap"):
                        ui.element("span").classes("swatch").style(f"background:{class_hex(i)}")
                        ui.label(label_id(n)).classes("text-[13px]")

            # --- Heatmap + luas per kelas
            with ui.grid().classes("w-full gap-4 grid-cols-1 lg:grid-cols-2"):
                with card("p-4 gap-2"):
                    section("Probabilitas foreground", "1 − P(latar), per piksel")
                    hover = ui.label("Arahkan kursor ke gambar untuk melihat nilainya.").classes("caption")
                    hh, hw = r["heat_shape"]
                    fgp = r["fg_prob"]

                    def on_heat(e: events.MouseEventArguments, hh=hh, hw=hw, fgp=fgp) -> None:
                        y = int(np.clip(e.image_y / hh * fgp.shape[0], 0, fgp.shape[0] - 1))
                        x = int(np.clip(e.image_x / hw * fgp.shape[1], 0, fgp.shape[1] - 1))
                        hover.set_text(f"P(foreground) = {fgp[y, x]:.3f}  ·  piksel (x={x}, y={y})")

                    ui.interactive_image(r["url_heat"], on_mouse=on_heat, events=["mousemove"],
                                         cross="#ffffff").classes("w-full frame")
                    with ui.row().classes("w-full items-center gap-2 no-wrap"):
                        ui.label("0").classes("caption")
                        ui.element("div").classes("heat-legend grow")
                        ui.label("1").classes("caption")
                with card("p-4 gap-2"):
                    section("Luas per kelas", "Persentase piksel gambar")
                    rows = r["rows"]
                    ui.echart(bar_chart([x["kelas"] for x in rows], [round(x["pct_img"], 2) for x in rows],
                                        "% gambar", S.dark, "{c}%")).classes("w-full h-64")
                    ui.table(
                        columns=[
                            {"name": "kelas", "label": "Kelas", "field": "kelas", "align": "left"},
                            {"name": "piksel", "label": "Piksel", "field": "piksel", "sortable": True},
                            {"name": "pct_fg", "label": "% FG", "field": "pct_fg", "sortable": True},
                            {"name": "objek", "label": "Objek", "field": "objek", "sortable": True},
                            {"name": "prob", "label": "Prob.", "field": "prob"},
                        ],
                        rows=[{"kelas": x["kelas"], "piksel": fmt_int(x["piksel"]), "pct_fg": f"{x['pct_fg']:.1f}",
                               "objek": x["objek"], "prob": f"{x['prob']:.3f}" if x["prob"] is not None else "–"}
                              for x in rows],
                        row_key="kelas",
                    ).props("flat dense").classes("w-full")

            # --- Unduhan + Dice GT
            with card("p-4 gap-3"):
                section("Unduh hasil")
                stem = Path(S.name).stem or "hasil"
                settings = {"threshold": S.threshold, "min_size": S.min_size, "overlap": S.run_key[2],
                            "img_scale": S.bundle["img_scale"], "crop": S.bundle["crop"]}
                with ui.row().classes("gap-2 flex-wrap"):
                    ui.button("Mask (PNG, peta kelas)", icon="category",
                              on_click=lambda: ui.download.content(png_bytes(S.result["pred"]), f"{stem}_mask.png", "image/png")
                              ).props("outline no-caps color=grey-8")
                    ui.button("Overlay (PNG)", icon="layers",
                              on_click=lambda: ui.download.content(png_bytes(S.result["overlay"]), f"{stem}_overlay.png", "image/png")
                              ).props("outline no-caps color=grey-8")
                    ui.button("Ringkasan (CSV)", icon="table_view",
                              on_click=lambda: ui.download.content(
                                  summary_csv(S.result["summary"], S.result["rows"], settings), f"{stem}_ringkasan.csv", "text/csv")
                              ).props("outline no-caps color=grey-8")
                ui.label("Mask berisi indeks kelas (0 = latar) pada resolusi prediksi "
                         f"{sm['shape'][1]}×{sm['shape'][0]} px.").classes("caption")
                with ui.expansion("Hitung Dice dengan mask ground truth (opsional)", icon="straighten").classes("w-full"):
                    gt_out = ui.row().classes("gap-6")

                    async def on_gt(e: events.UploadEventArguments) -> None:
                        try:
                            data = await e.file.read()
                            d, j = await run.io_bound(gt_dice, data, S.result["pred"].shape, S.result["pred"] > 0)
                            gt_out.clear()
                            with gt_out:
                                for lbl, v in (("Dice (foreground)", d), ("IoU (foreground)", j)):
                                    with ui.column().classes("gap-0"):
                                        ui.label(lbl).classes("metric-label")
                                        ui.label(f"{v:.4f}").classes("metric-value")
                        except Exception as exc:
                            ui.notify(f"Mask GT tidak bisa dibaca: {exc}", type="negative")
                        e.sender.reset()

                    ui.upload(label="Upload mask GT (PNG biner)", auto_upload=True, on_upload=on_gt
                              ).props('accept=".png,.tif,.tiff" flat bordered dense').classes("w-full max-w-md")
                    ui.label("Mask GT diubah ukurannya (nearest) ke resolusi prediksi bila berbeda.").classes("caption")

    def zoom(url: str, title: str) -> None:
        with ui.dialog() as dlg, ui.card().classes("p-2 max-w-[95vw]"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label(title).classes("title")
                ui.button(icon="close", on_click=dlg.close).props("flat round dense color=grey-7")
            ui.image(url).classes("w-[85vw] max-w-[1100px]").props("fit=contain")
        dlg.open()

    # ================================================================ render: multi-resolusi
    mr_state: dict = {}

    def render_mr() -> None:
        mr_box.clear()
        mr_state.clear()
        with mr_box:
            if S.bundle is None or S.img is None:
                empty_state("zoom_in_map", "Belum ada gambar", "Pilih atau unggah gambar dulu di tab Segmentasi.")
                return
            h, w = S.img.shape[:2]
            ov = thumbnail(S.img, OVERVIEW_MAX)
            mr_state.update(scale=ov.shape[0] / h, h=h, w=w)
            levels, crop = S.bundle["levels"], S.bundle["crop"]
            with ui.grid().classes("w-full gap-4 grid-cols-1 lg:grid-cols-[1.2fr_1fr]"):
                with card("p-4 gap-2"):
                    section("Gambar penuh", "Klik untuk memilih lokasi")
                    mr_state["overview"] = ui.interactive_image(
                        data_url(ov), on_mouse=on_overview_click, events=["click"], cross="#ffffff"
                    ).classes("w-full frame cursor-crosshair")
                with card("p-4 gap-3"):
                    section("Koordinat pusat")
                    ui.label("y (baris)").classes("caption")
                    mr_state["sy"] = ui.slider(min=0, max=h - 1, value=S.mr_y, on_change=lambda e: set_center(y=e.value)).props("label")
                    ui.label("x (kolom)").classes("caption")
                    mr_state["sx"] = ui.slider(min=0, max=w - 1, value=S.mr_x, on_change=lambda e: set_center(x=e.value)).props("label")
                    for i, lv in enumerate(levels):
                        with ui.row().classes("items-center gap-2 no-wrap"):
                            ui.element("span").classes("swatch").style(f"background:{LEVEL_COLORS[i % len(LEVEL_COLORS)]};box-shadow:0 0 0 1px var(--line)")
                            ui.label(f"Level {lv} — {crop * lv}×{crop * lv} px → {crop}×{crop}").classes("text-[13px]")
                    ui.label("Area level kasar digeser otomatis agar tetap di dalam gambar, sama seperti saat inferensi."
                             ).classes("caption")
            with ui.grid().classes(f"w-full gap-4 grid-cols-1 md:grid-cols-{len(levels)}"):
                mr_state["crops"] = []
                for lv in levels:
                    with card("p-3 gap-2"):
                        section(f"Level {lv}", f"cakupan {crop * lv} × {crop * lv} px")
                        mr_state["crops"].append(ui.interactive_image().classes("w-full frame pixelated"))
        update_mr()

    LEVEL_COLORS = ["#ffffff", "#facc15", "#22d3ee", "#f472b6"]

    def update_mr() -> None:
        if not mr_state.get("crops"):
            return
        b = S.bundle
        crops, inner, boxes = levels_view(S.img, S.mr_y, S.mr_x, b["crop"], b["levels"], b["pad_value"])
        s = mr_state["scale"]
        svg = "".join(
            f'<rect x="{x * s:.1f}" y="{y * s:.1f}" width="{size * s:.1f}" height="{size * s:.1f}" fill="none" '
            f'stroke="{LEVEL_COLORS[i % len(LEVEL_COLORS)]}" stroke-width="2.5" rx="3"/>'
            for i, (y, x, size) in enumerate(boxes))
        mr_state["overview"].content = svg
        for el, c, box in zip(mr_state["crops"], crops, inner):
            el.set_source(data_url(c, "PNG"))
            el.content = "" if box is None else (
                f'<rect x="{box[1]:.2f}" y="{box[0]:.2f}" width="{box[2]:.2f}" height="{box[2]:.2f}" '
                f'fill="none" stroke="white" stroke-width="1.4"/>')

    def set_center(y: float | None = None, x: float | None = None) -> None:
        if y is not None:
            S.mr_y = int(y)
        if x is not None:
            S.mr_x = int(x)
        update_mr()

    def on_overview_click(e: events.MouseEventArguments) -> None:
        s = mr_state["scale"]
        S.mr_y = int(np.clip(e.image_y / s, 0, mr_state["h"] - 1))
        S.mr_x = int(np.clip(e.image_x / s, 0, mr_state["w"] - 1))
        mr_state["sy"].set_value(S.mr_y)   # memicu set_center -> update_mr
        mr_state["sx"].set_value(S.mr_x)

    # ================================================================ render: eksperimen
    def render_experiments() -> None:
        exp_panel.clear()
        rows, hist = load_experiments()
        with exp_panel:
            if not rows:
                empty_state("insights", "Belum ada hasil eksperimen", "Tambahkan model/metrics.json atau runs/*/metrics.json.")
                return
            organs = [k for k in rows[0] if k.startswith("dice[") and k.endswith("]") and ":" in k]
            main_cols = [("mDSC", "mDSC"), ("dice", "Dice"), ("iou", "IoU"), ("mIoU", "mIoU"),
                         ("image_class_accuracy", "Akurasi organ")]
            with card("p-4 gap-2"):
                section("Perbandingan run", "Split test")
                cols = [{"name": "run", "label": "Run", "field": "run", "align": "left", "sortable": True}]
                cols += [{"name": k, "label": lbl, "field": k, "sortable": True} for k, lbl in main_cols]
                cols += [{"name": k, "label": f"Dice {label_id(k[5:-1]).split(' — ')[0]}", "field": k, "sortable": True}
                         for k in organs]
                table_rows = [{c["field"]: (f"{r[c['field']]:.3f}" if isinstance(r.get(c["field"]), float) else r.get(c["field"], "–"))
                               for c in cols} for r in rows]
                ui.table(columns=cols, rows=table_rows, row_key="run").props("flat dense").classes("w-full")
                if any("pp.threshold" in r for r in rows):
                    ui.label(" · ".join(f"{r['run']}: threshold {r.get('pp.threshold')}, min_size {r.get('pp.min_size')}"
                                        for r in rows if "pp.threshold" in r)).classes("caption")
            with ui.grid().classes("w-full gap-4 grid-cols-1 lg:grid-cols-2"):
                with card("p-4 gap-2"):
                    section("mDSC per run", "Rata-rata Dice kelas foreground")
                    ui.echart(bar_chart([r["run"] for r in rows], [round(r.get("mDSC", 0.0), 3) for r in rows],
                                        "mDSC", S.dark)).classes("w-full h-64")
                with card("p-4 gap-2"):
                    section("Dice per organ", "Split test")
                    cats = [label_id(k[5:-1]).split(" — ")[0] for k in organs]
                    ui.echart(grouped_bar_chart(cats, {r["run"]: [round(r.get(k, 0.0), 3) for k in organs] for r in rows},
                                                S.dark)).classes("w-full h-64")
            if hist:
                with card("p-4 gap-3"):
                    section("Kurva pelatihan")
                    charts = ui.grid().classes("w-full gap-4 grid-cols-1 lg:grid-cols-2")

                    def draw(selected: list[str]) -> None:
                        charts.clear()
                        loss, val, x = {}, {}, []
                        for run_name in selected or []:
                            df = hist[run_name]
                            x = df["epoch"].tolist() if "epoch" in df else list(range(len(df)))
                            num = df.select_dtypes("number")
                            for c in num.columns:
                                key = f"{run_name}: {c}" if len(selected) > 1 else c
                                vals = [None if pd.isna(v) else round(float(v), 4) for v in num[c]]
                                if "loss" in c.lower():
                                    loss[key] = vals
                                elif c != "epoch" and any(t in c.lower() for t in ("val", "score", "dice", "mdsc")):
                                    val[key] = vals
                        with charts:
                            for title, data, yname in (("Loss", loss, "loss"), ("Skor validasi", val, "skor")):
                                with ui.column().classes("w-full gap-1"):
                                    ui.label(title).classes("title")
                                    if data:
                                        ui.echart(line_chart(x, data, yname, S.dark)).classes("w-full h-72")
                                    else:
                                        ui.label("Tidak ada kolom yang cocok.").classes("caption")

                    names = list(hist)
                    ui.select(names, value=names[:3], multiple=True, label="Run",
                              on_change=lambda e: draw(e.value)).props("outlined dense use-chips").classes("w-full max-w-xl")
                    draw(names[:3])
            else:
                ui.label("Tambahkan history.csv di model/ atau runs/*/ untuk melihat kurva pelatihan.").classes("caption")

    # ================================================================ aksi
    async def load_model_from(path: Path) -> None:
        load_btn.props("loading")
        try:
            if not path.is_file():
                raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")
            S.bundle = await run.io_bound(load_bundle, path)
            S.threshold, S.min_size = S.bundle["threshold"], S.bundle["min_size"]
            thr_slider.set_value(S.threshold)
            ms_slider.set_value(S.min_size)
            batch_slider.set_value(32 if S.bundle["is_gpu"] else 8)
            pp_note.set_text(f"Default: threshold {S.threshold:.2f}, min_size {S.min_size} — {S.bundle['pp_source']}")
            S.img = S.img_key = S.prob = S.result = None
            ui.notify("Model dimuat ✔", type="positive")
        except Exception as exc:
            S.bundle = None
            ui.notify(f"Gagal memuat checkpoint: {exc}", type="negative", multi_line=True)
        finally:
            load_btn.props(remove="loading")
        render_model_info()
        render_legend()
        render_results()
        render_mr()
        refresh_inputs()

    async def on_ckpt_upload(e: events.UploadEventArguments) -> None:
        data = await e.file.read()
        path = Path(tempfile.gettempdir()) / f"muvit_ckpt_{digest(data)}.pt"
        if not path.exists():
            path.write_bytes(data)
        ckpt_input.set_value(e.file.name)
        e.sender.reset()
        await load_model_from(path)

    load_btn.on_click(lambda: load_model_from(resolve_path(ckpt_input.value.strip())))

    async def set_image(data: bytes, name: str) -> None:
        if S.bundle is None:
            ui.notify("Muat model terlebih dahulu.", type="warning")
            return
        try:
            img = await run.io_bound(read_image, data, Path(name).suffix.lower() or ".png", S.bundle["img_scale"])
        except Exception as exc:
            ui.notify(f"Gambar {name} tidak bisa dibaca (TIFF/PNG/JPG valid?): {exc}", type="negative", multi_line=True)
            return
        S.img, S.img_key, S.name = img, digest(data), name
        S.prob = S.result = S.run_key = None
        S.mr_y, S.mr_x = img.shape[0] // 2, img.shape[1] // 2
        refresh_inputs()
        render_results()
        render_mr()

    async def on_image_upload(e: events.UploadEventArguments) -> None:
        data = await e.file.read()
        e.sender.reset()
        await set_image(data, e.file.name)

    async def on_example(path: str | None) -> None:
        if path:
            await set_image(Path(path).read_bytes(), Path(path).name)

    def update_steps() -> None:
        """Langkah 1-2-3 di hero mengikuti progres pengguna."""
        stage = 2 if S.result is not None else (1 if S.img is not None else 0)
        items = ["Unggah gambar", "Jalankan model", "Tinjau & unduh"]
        html = []
        for i, text in enumerate(items):
            state = "done" if i < stage else ("active" if i == stage else "")
            num = "✓" if state == "done" else str(i + 1)
            html.append(f'<div class="step {state}"><span class="num">{num}</span>{text}</div>')
        steps_box.set_content('<div class="steps">' + '<div class="step-line"></div>'.join(html) + "</div>")

    def refresh_inputs() -> None:
        update_steps()
        if S.img is None:
            img_info.set_text("Belum ada gambar.")
            preview.set_source("")
        else:
            img_info.set_text(f"{S.name} — {S.img.shape[1]}×{S.img.shape[0]} px setelah skala {S.bundle['img_scale']}")
            preview.set_source(data_url(thumbnail(S.img, 256)))
        run_btn.set_enabled(S.bundle is not None and S.img is not None and not S.running)
        stale = S.run_key is not None and S.run_key[2] != S.overlap
        stale_note.set_text("Overlap berubah sejak segmentasi terakhir — jalankan ulang untuk menerapkannya." if stale else "")

    def tick() -> None:
        p = S.progress
        progress_bar.set_value(min(1.0, p["done"] / max(p["total"], 1)))
        progress_text.set_text(f"Memproses batch tile {p['done']}/{p['total']} · {time.perf_counter() - S.t0:.1f} s")

    ticker = ui.timer(0.25, tick, active=False)

    async def run_segmentation() -> None:
        if S.bundle is None or S.img is None:
            ui.notify("Muat model dan pilih gambar dulu.", type="warning")
            return
        S.running, S.t0 = True, time.perf_counter()
        S.progress.update(done=0, total=1, img_key=S.img_key)
        run_btn.props("loading")
        scan_wrap.classes(add="is-scanning")
        refresh_inputs()
        ticker.activate()
        try:
            prob = await run.io_bound(infer, S.bundle, S.img, S.overlap, S.batch, S.progress)
            S.prob, S.run_key = prob, (S.img_key, S.bundle["key"], S.overlap)
            S.infer_s = time.perf_counter() - S.t0
            progress_text.set_text("Pascaproses …")
            await recompose()
            progress_bar.set_value(1.0)
            progress_text.set_text(f"Selesai dalam {time.perf_counter() - S.t0:.1f} s ✔")
            ui.notify("Segmentasi selesai", type="positive")
        except Exception as exc:
            oom = "out of memory" in str(exc).lower()
            progress_text.set_text("Gagal.")
            ui.notify("GPU kehabisan memori — kecilkan batch size." if oom else f"Inferensi gagal: {exc}",
                      type="negative", multi_line=True)
        finally:
            ticker.deactivate()
            S.running = False
            run_btn.props(remove="loading")
            scan_wrap.classes(remove="is-scanning")
            refresh_inputs()

    async def recompose() -> None:
        if S.prob is None:
            return
        S.result = await run.io_bound(compose, S.img, S.prob, S.threshold, S.min_size, S.alpha,
                                      S.bundle["class_names"], S.bundle["img_scale"])
        render_results()

    async def on_postproc_change(_=None) -> None:
        S.threshold, S.min_size, S.alpha = float(thr_slider.value), int(ms_slider.value), float(alpha_slider.value)
        await recompose()

    # Hitung ulang hanya saat slider dilepas (event 'change' Quasar), bukan di setiap geseran.
    for s in (thr_slider, ms_slider, alpha_slider):
        s.on("change", on_postproc_change)
    batch_slider.on_value_change(lambda e: setattr(S, "batch", int(e.value)))

    def on_overlap(e) -> None:
        S.overlap = int(e.value)
        refresh_inputs()

    overlap_toggle.on_value_change(on_overlap)

    async def reset_postproc() -> None:
        if S.bundle:
            thr_slider.set_value(S.bundle["threshold"])
            ms_slider.set_value(S.bundle["min_size"])
            await on_postproc_change()

    def toggle_dark() -> None:
        dark.toggle()
        S.dark = bool(dark.value)
        dark_btn.props(f"icon={'light_mode' if S.dark else 'dark_mode'}")
        render_results()
        render_experiments()

    dark_btn.on_click(toggle_dark)

    # ---------------------------------------------------------------- render awal
    render_model_info()
    render_legend()
    render_results()
    render_mr()
    render_experiments()
    refresh_inputs()
    async def initial_load() -> None:
        await load_model_from(resolve_path(ckpt_input.value.strip()))

    ui.timer(0.1, initial_load, once=True)


if __name__ in {"__main__", "__mp_main__"}:
    # PORT dan NO_BROWSER bisa diatur lewat environment (dipakai di Kaggle/Colab/Docker).
    ui.run(root, title="Microscopy Segmentation", favicon="🔬",
           port=int(os.environ.get("PORT", 8080)), reload=False,
           show=not os.environ.get("NO_BROWSER"))
