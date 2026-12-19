"""CAD-Ortopedi — fracture second-reader workstation (Streamlit).

Run:  streamlit run src/app_streamlit.py
Env:  CAD_DEVICE=cpu|0   (default cpu; use 0 for the first CUDA GPU)

Safety-relevant behaviour (hazards H1-H7):
* the operating threshold comes from runs/deployment.json and cannot be moved
  from the UI (H2); below-threshold candidates are shown only on request and
  visually separated;
* preprocessing mirrors training and inference runs in memory (H1, H6, H7);
* out-of-scope inputs raise explicit warnings (H5);
* weights are loaded with weights_only=True and identified by SHA-256 (H4);
* the Grad-CAM layer is labelled as a score contributor, never a location (H3).
"""
from __future__ import annotations

import base64
import html
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.classification_labels import load_label_map  # noqa: E402
from src.classifier_preprocess import preprocess_rgb_tensor  # noqa: E402
from src.explainability import bbox_guided_classifier_cam, cam_for_model  # noqa: E402
from src.inference_service import (  # noqa: E402
    detector_weights_available,
    resolve_detector_record,
    run_detection,
)
from src.input_checks import IN_SCOPE_REGIONS, OUT_OF_SCOPE_REGIONS, check_input  # noqa: E402
from src.model import ResNetClassifier  # noqa: E402
from src.model_provenance import (  # noqa: E402
    WeightValidationError,
    file_fingerprint,
    load_classifier_state_dict,
    load_deployment_record,
)

st.set_page_config(page_title="CAD-Ortopedi · Pembaca kedua", layout="wide", initial_sidebar_state="expanded")

MAX_UPLOAD_MB = 50
MAX_SIDE = 1600
CLS_IMG_SIZE = 224
DEVICE = os.environ.get("CAD_DEVICE", "cpu")
CLASSIFIER_WEIGHTS = PROJECT_ROOT / "runs/classification_resnet50.pt"
CLASSIFIER_LABELS = PROJECT_ROOT / "runs/classification_label_map.yaml"
CLASSIFIER_METRICS = PROJECT_ROOT / "experiments/eval_classifier/metrics.json"
DEPLOYMENT = PROJECT_ROOT / "runs/deployment.json"
HEATMAP_METRICS = PROJECT_ROOT / "experiments/eval_heatmap/metrics.json"

LAYERS = ("Citra asli", "Kotak temuan", "Heatmap kontributor skor")
AMBER = (255, 176, 0)

# --------------------------------------------------------------------------- style
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
:root{
  --paper:#F4F6F8; --surface:#FFFFFF; --ink:#14212B; --muted:#56636F; --rule:#D4DAE0;
  --room:#0A0D10; --room-ink:#C9D1D9; --amber:#FFB000; --info:#1D5C96;
  --caution:#9A5B00; --caution-bg:#FFF6E5; --ok:#2E6B47;
  --sans:'IBM Plex Sans',system-ui,-apple-system,'Segoe UI',sans-serif;
  --cond:'IBM Plex Sans Condensed','IBM Plex Sans',system-ui,sans-serif;
  --mono:'IBM Plex Mono',ui-monospace,'Cascadia Mono',Consolas,monospace;
}
html,body,.stApp,[data-testid="stAppViewContainer"]{background:var(--paper);color:var(--ink);font-family:var(--sans);}
[data-testid="stSidebar"]{background:var(--surface);border-right:1px solid var(--rule);}
.stAppDeployButton{display:none;}
header[data-testid="stHeader"]{background:transparent;height:2.2rem;}
.block-container{padding-top:2.6rem;max-width:1500px;}
h1,h2,h3,h4{font-family:var(--cond);color:var(--ink);letter-spacing:0;}

.appbar{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;
  border-bottom:1px solid var(--rule);padding-bottom:.55rem;margin-bottom:.8rem;}
.appbar .name{font-family:var(--cond);font-weight:600;font-size:1.45rem;text-wrap:balance;}
.appbar .name span{font-weight:500;color:var(--muted);}
.appbar .tag{font-family:var(--mono);font-size:.74rem;text-transform:uppercase;letter-spacing:.06em;
  color:var(--info);border:1px solid var(--info);padding:.15rem .5rem;border-radius:2px;white-space:nowrap;}

.callout{border-left:4px solid var(--info);background:var(--surface);padding:.65rem .9rem;margin:0 0 1rem 0;
  font-size:.92rem;line-height:1.45;}
.callout b{font-weight:600;}
.callout.caution{border-left-color:var(--caution);background:var(--caution-bg);}
.callout.caution .title{color:var(--caution);font-weight:600;display:block;margin-bottom:.15rem;}

.step{font-family:var(--cond);font-weight:600;font-size:1.02rem;margin:.9rem 0 .2rem 0;}
.step .n{display:inline-block;width:1.45rem;height:1.45rem;line-height:1.45rem;text-align:center;
  border:1.5px solid var(--ink);border-radius:50%;font-size:.8rem;margin-right:.45rem;font-family:var(--mono);}
.hint{color:var(--muted);font-size:.82rem;line-height:1.4;}

.viewport{position:relative;background:var(--room);border-radius:3px;overflow:hidden;
  display:flex;align-items:center;justify-content:center;min-height:560px;padding:2.7rem .5rem;}
.viewport img{display:block;max-width:100% !important;max-height:72vh !important;width:auto !important;height:auto;object-fit:contain;}
.viewport .corner{position:absolute;font-family:var(--mono);font-size:.74rem;line-height:1.35;color:var(--room-ink);
  text-shadow:0 0 3px #000;pointer-events:none;}
.viewport .tl{top:.6rem;left:.75rem;} .viewport .tr{top:.6rem;right:.75rem;text-align:right;}
.viewport .bl{bottom:.6rem;left:.75rem;} .viewport .br{bottom:.6rem;right:.75rem;text-align:right;}
.viewport .br{color:var(--amber);}
.viewport .empty{color:var(--room-ink);font-size:.95rem;text-align:center;max-width:26rem;line-height:1.5;}
.viewport .empty b{color:#fff;font-weight:500;}
.caption{font-size:.84rem;color:var(--muted);margin:.45rem 0 0 0;line-height:1.45;}

.panel{background:var(--surface);border:1px solid var(--rule);border-radius:3px;padding:.8rem .95rem;margin-bottom:.8rem;}
.panel .h{font-family:var(--cond);font-size:.98rem;margin:0 0 .5rem 0;font-weight:600;}
.finding{display:grid;grid-template-columns:2.4rem 1fr auto;gap:.6rem;align-items:baseline;
  padding:.42rem 0;border-top:1px solid var(--rule);font-size:.9rem;}
.finding:first-of-type{border-top:none;}
.finding .id{font-family:var(--mono);font-weight:500;background:var(--amber);color:#111;text-align:center;border-radius:2px;}
.finding.cand .id{background:transparent;color:var(--ink);border:1px dashed var(--muted);}
.finding .where{color:var(--muted);font-size:.82rem;}
.finding .score,.kv dd,.score-big{font-variant-numeric:tabular-nums;}
.finding .score{font-family:var(--mono);}
.none{font-size:.9rem;line-height:1.45;}
.kv{margin:0;font-size:.82rem;}
.kv dt{color:var(--muted);margin-top:.45rem;font-size:.76rem;text-transform:uppercase;letter-spacing:.04em;}
.kv dt:first-child{margin-top:0;}
.kv dd{margin:0;font-family:var(--mono);overflow-wrap:anywhere;line-height:1.4;}
.pending{color:var(--caution);font-family:var(--sans);}
.score-big{font-family:var(--mono);font-size:1.5rem;font-weight:500;}
</style>
"""


def fmt(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def rel(path: str) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return Path(path).name


def esc(s: object) -> str:
    return html.escape(str(s))


# --------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner=False)
def load_detector(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)


@st.cache_resource(show_spinner=False)
def load_classifier(weights: str):
    model = ResNetClassifier(backbone="resnet50", num_classes=2, pretrained=False)
    model.load_state_dict(load_classifier_state_dict(weights))
    return model.eval()


@st.cache_data(show_spinner=False)
def fingerprint(path: str, mtime: float) -> dict:
    return file_fingerprint(path)


def fingerprint_of(path: Path) -> dict | None:
    return fingerprint(str(path), path.stat().st_mtime) if path.is_file() else None


def pct(x: float) -> str:
    return f"{x * 100:.1f}".replace(".", ",") + "%"


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except (OSError, json.JSONDecodeError):
        return None


def decode_upload(data: bytes) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("File tidak dapat dibaca sebagai gambar JPG atau PNG.")
    h, w = bgr.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- analysis
def analyse(rgb: np.ndarray, record: dict) -> dict:
    out: dict = {"error": None}
    detector = load_detector(record["weights"])
    det = run_detection(detector, rgb, record, device=DEVICE)
    out["det"] = det

    out["cls_prob"] = None
    out["cam"] = None
    out["cam_mode"] = None
    if not CLASSIFIER_WEIGHTS.is_file():
        return out
    classifier = load_classifier(str(CLASSIFIER_WEIGHTS))
    labels = load_label_map(CLASSIFIER_LABELS) if CLASSIFIER_LABELS.is_file() else None
    frac_idx = labels[1] if labels else 0
    device = torch.device("cuda" if DEVICE not in {"cpu", ""} and torch.cuda.is_available() else "cpu")
    clf = classifier.to(device).eval()
    tensor = preprocess_rgb_tensor(rgb, CLS_IMG_SIZE, device=device)
    with torch.no_grad():
        out["cls_prob"] = float(torch.softmax(clf(tensor)[0], dim=0)[frac_idx].cpu())
    target_layer = clf.net.layer4[-1] if hasattr(clf.net, "layer4") else list(clf.net.children())[-2]

    cam = None
    if det.findings:
        holder = SimpleNamespace(boxes=_Boxes(det.boxes_xyxy))
        cam = bbox_guided_classifier_cam(
            clf, rgb, holder, target_layer, preprocess_rgb_tensor,
            img_size=CLS_IMG_SIZE, device=device, method="gradcam++", fracture_class_idx=frac_idx,
        )
        out["cam_mode"] = "dibatasi ke area temuan"
    if cam is None:
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        cam = cam_for_model(clf, tensor, target_layer, method="gradcam++", targets=[ClassifierOutputTarget(frac_idx)])
        out["cam_mode"] = "seluruh citra"
    out["cam"] = cam.astype(np.float32)
    return out


class _Boxes:
    """Minimal stand-in for ultralytics Boxes used by bbox_guided_classifier_cam."""

    def __init__(self, xyxy: np.ndarray):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.xyxy.shape[0])


# --------------------------------------------------------------------------- drawing
def draw_tag(img: np.ndarray, text: str, x: int, y: int, solid: bool) -> None:
    font, scale, th = cv2.FONT_HERSHEY_SIMPLEX, max(0.7, img.shape[1] / 1000), max(1, img.shape[1] // 900)
    (tw, tht), base = cv2.getTextSize(text, font, scale, th + 1)
    pad = 4
    y0 = max(0, y - tht - 2 * pad)
    if solid:
        cv2.rectangle(img, (x, y0), (x + tw + 2 * pad, y0 + tht + 2 * pad), AMBER, -1)
        cv2.putText(img, text, (x + pad, y0 + tht + pad), font, scale, (17, 17, 17), th + 1, cv2.LINE_AA)
    else:
        cv2.putText(img, text, (x + pad, y0 + tht + pad), font, scale, AMBER, th + 1, cv2.LINE_AA)


def dashed_rect(img, p1, p2, color, thickness, dash=10):
    x1, y1 = p1
    x2, y2 = p2
    for xa in range(x1, x2, dash * 2):
        cv2.line(img, (xa, y1), (min(xa + dash, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (xa, y2), (min(xa + dash, x2), y2), color, thickness, cv2.LINE_AA)
    for ya in range(y1, y2, dash * 2):
        cv2.line(img, (x1, ya), (x1, min(ya + dash, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, ya), (x2, min(ya + dash, y2)), color, thickness, cv2.LINE_AA)


def compose(rgb: np.ndarray, result: dict | None, layer: str, show_candidates: bool, cam_alpha: float) -> np.ndarray:
    img = rgb.copy()
    if result is None or layer == LAYERS[0]:
        return img
    if layer == LAYERS[2]:
        cam = result.get("cam")
        if cam is None:
            return img
        m = cv2.resize(np.clip(cam, 0, 1).astype(np.float32), (img.shape[1], img.shape[0]))
        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(m * 255), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        # weight by the map itself so areas without contribution keep the original radiograph
        w = (cam_alpha * np.sqrt(m))[..., None]
        return np.uint8(np.clip(img * (1 - w) + heat * w, 0, 255))
    det = result["det"]
    th = max(2, img.shape[1] // 500)
    if show_candidates:
        for f in det.below_threshold:
            p1, p2 = (int(f.x1), int(f.y1)), (int(f.x2), int(f.y2))
            dashed_rect(img, p1, p2, AMBER, max(1, th - 1))
            draw_tag(img, f.finding_id, p1[0], p1[1], solid=False)
    for f in det.findings:
        p1, p2 = (int(f.x1), int(f.y1)), (int(f.x2), int(f.y2))
        cv2.rectangle(img, p1, p2, AMBER, th, cv2.LINE_AA)
        draw_tag(img, f.finding_id, p1[0], p1[1], solid=True)
    return img


def viewport(img: np.ndarray | None, corners: dict[str, str] | None, empty_html: str = "") -> str:
    if img is None:
        return f'<div class="viewport" role="img" aria-label="Area tampilan citra kosong"><div class="empty">{empty_html}</div></div>'
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    b64 = base64.b64encode(buf.tobytes()).decode()
    c = corners or {}
    parts = "".join(f'<div class="corner {k}">{v}</div>' for k, v in c.items())
    return (
        f'<div class="viewport"><img src="data:image/jpeg;base64,{b64}" width="{img.shape[1]}" height="{img.shape[0]}" '
        f'alt="Radiograf yang dianalisis dengan layer {esc(c.get("bl", ""))}">{parts}</div>'
    )


# --------------------------------------------------------------------------- page
def region_label(key: str) -> str:
    if key in IN_SCOPE_REGIONS:
        return IN_SCOPE_REGIONS[key]
    return f"{OUT_OF_SCOPE_REGIONS[key]} (di luar cakupan validasi)"


def provenance_panel(record: dict, deployment: dict | None, det_fp: dict | None, cls_fp: dict | None, cls_metrics: dict | None):
    tm = (deployment or {}).get("detector", {}).get("test_metrics") if deployment else None
    rows = [
        ("Detektor", esc(record.get("name", "-"))),
        ("SHA-256", esc(det_fp["sha256"][:16]) + "…" if det_fp else '<span class="pending">berkas tidak ada</span>'),
        ("Ambang operasi", f"{fmt(float(record['operating_threshold']))}"),
        ("Asal ambang", f'<span style="font-family:var(--sans)">{esc(record.get("threshold_source", "-"))}</span>'),
    ]
    if tm:
        s = tm["sensitivity_at_1_fppi"]
        rows.append(("Sens. @1 FPPI (uji)", f"{fmt(s['value'])} [{fmt(s['ci95'][0])}–{fmt(s['ci95'][1])}]"))
        if "fppi_at_threshold" in tm:
            rows.append(("FPPI pada ambang", fmt(tm["fppi_at_threshold"])))
    else:
        rows.append(("Kinerja uji", '<span class="pending">belum dievaluasi untuk model ini</span>'))
    if cls_fp:
        rows.append(("Classifier", "ResNet50 · " + esc(cls_fp["sha256"][:12]) + "…"))
    if cls_metrics:
        a = cls_metrics["auc"]
        rows.append(("AUC classifier (uji)", f"{fmt(a['value'], 3)} [{fmt(a['ci95'][0], 3)}–{fmt(a['ci95'][1], 3)}]"))
    rows.append(("Perangkat", esc(DEVICE)))
    body = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in rows)
    st.markdown(f'<div class="panel"><div class="h" role="heading" aria-level="2">Asal model</div><dl class="kv">{body}</dl></div>', unsafe_allow_html=True)
    if det_fp:
        with st.expander("Hash lengkap dan berkas bobot"):
            for fp in (det_fp, cls_fp):
                if fp:
                    st.code(f"{rel(fp['path'])}\nsha256 {fp['sha256']}", language=None, wrap_lines=True)


def findings_panel(result: dict | None, rgb: np.ndarray | None, record: dict, show_candidates: bool, deployment: dict | None):
    if result is None:
        st.markdown(
            '<div class="panel"><div class="h" role="heading" aria-level="2">Temuan</div><p class="none hint">Temuan muncul di sini setelah citra dianalisis.</p></div>',
            unsafe_allow_html=True,
        )
        return
    det = result["det"]
    h, w = rgb.shape[:2]
    thr = fmt(det.threshold)
    if det.findings:
        rows = "".join(
            f'<div class="finding"><span class="id">{f.finding_id}</span>'
            f'<span><span class="where">pusat {fmt(f.center_rel(w, h)[0] * 100, 0)}% dari kiri, '
            f'{fmt(f.center_rel(w, h)[1] * 100, 0)}% dari atas · {int(f.width)}×{int(f.height)} px</span></span>'
            f'<span class="score">{fmt(f.score)}</span></div>'
            for f in det.findings
        )
        body = rows
    else:
        tm = (deployment or {}).get("detector", {}).get("test_metrics")
        sens = f" Sensitivitas model pada 1 FPPI di data uji: {fmt(tm['sensitivity_at_1_fppi']['value'])}." if tm else ""
        body = (
            f'<p class="none">Tidak ada temuan dengan skor ≥ {thr}. Ini <b>bukan</b> bukti tidak ada fraktur.{sens} '
            "Tetap baca citra secara mandiri.</p>"
        )
    count = f"{len(det.findings)} di atas ambang {thr}"
    st.markdown(f'<div class="panel" aria-live="polite"><div class="h" role="heading" aria-level="2">Temuan <span class="hint">· {count}</span></div>{body}</div>', unsafe_allow_html=True)

    if show_candidates:
        if det.below_threshold:
            rows = "".join(
                f'<div class="finding cand"><span class="id">{f.finding_id}</span>'
                f'<span class="where">{int(f.width)}×{int(f.height)} px</span><span class="score">{fmt(f.score)}</span></div>'
                for f in det.below_threshold[:8]
            )
        else:
            rows = '<p class="none hint">Tidak ada kandidat di bawah ambang.</p>'
        st.markdown(
            '<div class="panel"><div class="h" role="heading" aria-level="2">Kandidat di bawah ambang <span class="hint">· tidak divalidasi</span></div>'
            '<p class="hint" style="margin:0 0 .3rem 0">Skor di bawah ambang operasi menghasilkan lebih banyak positif palsu. '
            f"Tampilkan hanya untuk telaah.</p>{rows}</div>",
            unsafe_allow_html=True,
        )

    if result.get("cls_prob") is not None:
        st.markdown(
            '<div class="panel"><div class="h" role="heading" aria-level="2">Skor classifier tingkat citra</div>'
            f'<div class="score-big">{fmt(result["cls_prob"])}</div>'
            '<p class="hint" style="margin:.2rem 0 0 0">Probabilitas fraktur menurut classifier ResNet50 untuk seluruh citra. '
            "Skor ini terpisah dari detektor dan menjadi sumber heatmap.</p></div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    deployment = load_deployment_record(DEPLOYMENT) if DEPLOYMENT.is_file() else None
    record = resolve_detector_record(deployment)
    weights = PROJECT_ROOT / record["weights"] if not Path(record["weights"]).is_absolute() else Path(record["weights"])
    record["weights"] = str(weights)
    det_fp = fingerprint_of(weights)
    cls_fp = fingerprint_of(CLASSIFIER_WEIGHTS)
    cls_metrics = read_json(CLASSIFIER_METRICS)

    st.markdown(
        '<div class="appbar"><div class="name" role="heading" aria-level="1">CAD-Ortopedi <span>· pembaca kedua fraktur</span></div>'
        '<div class="tag">Riset dan pendidikan · bukan alat diagnosis</div></div>'
        '<div class="callout"><b>Penggunaan yang dimaksud.</b> Alat bantu pembaca kedua untuk radiograf tangan dan tungkai. '
        "Baca citra secara mandiri lebih dulu, lalu bandingkan dengan temuan model. Keputusan klinis tetap di tangan klinisi.</div>",
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------------- sidebar: the actual sequence
    with st.sidebar:
        st.markdown('<div class="step"><span class="n">1</span>Citra radiograf</div>', unsafe_allow_html=True)
        upload = st.file_uploader(
            "Unggah radiograf", type=["jpg", "jpeg", "png"], label_visibility="collapsed", key="upload",
        )
        st.markdown(f'<div class="hint">JPG atau PNG, maks. {MAX_UPLOAD_MB}&nbsp;MB. Citra hanya diproses di memori dan tidak disimpan.</div>', unsafe_allow_html=True)

        st.markdown('<div class="step"><span class="n">2</span>Region anatomi</div>', unsafe_allow_html=True)
        region = st.selectbox(
            "Region anatomi", list(IN_SCOPE_REGIONS) + list(OUT_OF_SCOPE_REGIONS), index=None,
            format_func=region_label, placeholder="Pilih region citra…", label_visibility="collapsed",
        )
        st.markdown('<div class="hint">Model hanya divalidasi untuk tangan dan tungkai.</div>', unsafe_allow_html=True)

        st.markdown('<div class="step"><span class="n">3</span>Analisis</div>', unsafe_allow_html=True)
        ready = upload is not None and region is not None and det_fp is not None
        run = st.button("Analisis citra", type="primary", disabled=not ready, width="stretch")
        if det_fp is None:
            st.markdown(f'<div class="hint pending">Bobot detektor tidak ditemukan: {esc(rel(record["weights"]))}</div>', unsafe_allow_html=True)
        elif not ready:
            st.markdown('<div class="hint">Unggah citra dan pilih region untuk mengaktifkan analisis.</div>', unsafe_allow_html=True)

        st.divider()
        show_candidates = st.toggle("Tampilkan kandidat di bawah ambang", value=False,
                                    help="Kandidat tidak divalidasi pada ambang operasi dan memiliki lebih banyak positif palsu.")
        cam_alpha = st.slider("Opasitas heatmap", 0.2, 0.8, 0.45, 0.05)

    # ---------------------------------------------------------------- state
    rgb = None
    if upload is not None:
        if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"Ukuran berkas {upload.size / 1048576:.1f} MB melebihi batas {MAX_UPLOAD_MB} MB. Kecilkan citra lalu unggah ulang.")
            return
        sig = (upload.file_id, upload.size)
        if st.session_state.get("sig") != sig:
            try:
                st.session_state["rgb"] = decode_upload(upload.getvalue())
            except ValueError as exc:
                st.error(f"{exc} Unggah berkas radiograf lain.")
                return
            st.session_state["sig"] = sig
            st.session_state.pop("result", None)
        rgb = st.session_state["rgb"]
    else:
        st.session_state.pop("result", None)
        st.session_state.pop("sig", None)

    if run and rgb is not None:
        with st.spinner("Menganalisis citra…"):
            try:
                st.session_state["result"] = analyse(rgb, record)
                st.session_state["result_region"] = region
            except WeightValidationError as exc:
                st.error(f"Bobot ditolak: {exc}")
                return
    result = st.session_state.get("result")
    if result is not None and st.session_state.get("result_region") != region:
        result = None  # region changed: warnings and context must be recomputed

    # ---------------------------------------------------------------- layout
    left, right = st.columns([2.3, 1], gap="medium")
    with left:
        layer = st.segmented_control("Layer", LAYERS, default=LAYERS[1], label_visibility="collapsed",
                                     disabled=result is None) or LAYERS[1]
        if rgb is None:
            st.markdown(viewport(None, None, "<b>Belum ada citra.</b><br>Unggah radiograf di panel kiri, pilih region anatomi, lalu jalankan analisis."),
                        unsafe_allow_html=True)
        else:
            h, w = rgb.shape[:2]
            name = upload.name if len(upload.name) <= 28 else upload.name[:25] + "…"
            corners = {
                "tl": f"{esc(name)}<br>{w} × {h} px",
                "tr": f"{esc(record.get('name', ''))}<br>ambang {fmt(record['operating_threshold'])}",
                "bl": esc(layer if result is not None else "Pratinjau, belum dianalisis"),
                "br": "BUKAN UNTUK DIAGNOSIS",
            }
            st.markdown(viewport(compose(rgb, result, layer, show_candidates, cam_alpha), corners), unsafe_allow_html=True)
            if result is not None and layer == LAYERS[2]:
                mode = result.get("cam_mode") or "-"
                st.markdown(
                    f'<p class="caption"><b>Heatmap Grad-CAM++ ({esc(mode)}).</b> Warna terang menandai area yang paling '
                    "memengaruhi skor classifier, bukan lokasi fraktur. Gunakan kotak temuan untuk lokasi.</p>",
                    unsafe_allow_html=True,
                )
                hm = read_json(HEATMAP_METRICS)
                if hm:
                    pg = hm["overall"]["pointing_game"]
                    st.markdown(
                        '<p class="caption">Keandalan lokasi heatmap (seluruh citra, test set, '
                        f'{hm["overall"]["n_images"]} citra fraktur): titik terkuat jatuh di dalam kotak fraktur pada '
                        f'<b>{pct(pg["value"])}</b> citra (CI 95% {pct(pg["ci95"][0])}–{pct(pg["ci95"][1])}; '
                        f'acak {pct(hm["overall"]["chance_level"])}).</p>',
                        unsafe_allow_html=True,
                    )
            elif result is not None and layer == LAYERS[1]:
                st.markdown(
                    '<p class="caption">Kotak kuning: temuan detektor di atas ambang operasi. '
                    "Kotak putus-putus: kandidat di bawah ambang (hanya jika diaktifkan).</p>",
                    unsafe_allow_html=True,
                )

    with right:
        if rgb is not None and region is not None:
            for wmsg in check_input(rgb, region):
                st.markdown(
                    f'<div class="callout caution" role="status"><span class="title">Di luar cakupan validasi</span>{esc(wmsg.message)}</div>',
                    unsafe_allow_html=True,
                )
        findings_panel(result, rgb, record, show_candidates, deployment)
        provenance_panel(record, deployment, det_fp, cls_fp, cls_metrics)


if __name__ == "__main__":
    main()
