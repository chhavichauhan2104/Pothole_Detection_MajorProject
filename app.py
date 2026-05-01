from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.pothole_app.config import load_config
from src.pothole_app.inference import detections_to_rows, run_multimodal_inference
from src.pothole_app.models import load_models

st.set_page_config(
    page_title="Pothole Detection Studio",
    page_icon="🛣️",
    layout="wide",
    menu_items={
        "About": (
            "**Pothole Detection Studio** v1.0\n\n"
            "Two-stage multimodal AI pipeline — YOLOv11 region proposals "
            "verified by ResNet18 DCNN classification.\n\n"
            "Built for fast, accurate road pothole detection."
        ),
    },
)

# ── Helper functions ───────────────────────────────────────────────────────────

def _severity_label(score: float, threshold: float) -> str:
    if score < threshold:
        return "Rejected"
    if score >= 0.85:
        return "High"
    if score >= 0.70:
        return "Medium"
    return "Low"


def build_detection_table(rows: list[dict], dcnn_threshold: float) -> pd.DataFrame:
    data = []
    for row in rows:
        x1, y1, x2, y2 = row["box"]
        score = float(row["dcnn_pothole_score"])
        data.append(
            {
                "ID": int(row["id"]),
                "Decision": "POTHOLE" if score >= dcnn_threshold else "REJECTED",
                "Severity": _severity_label(score, dcnn_threshold),
                "Label": row["label"],
                "YOLO Conf": float(row["yolo_confidence"]),
                "DCNN Score": score,
                "Conf %": round(score * 100, 1),
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            }
        )
    return pd.DataFrame(data)


def build_batch_summary(results: list[dict]) -> pd.DataFrame:
    rows = []
    for item in results:
        boxes = int(item["summary"]["yolo_boxes"])
        conf = int(item["summary"]["potholes_confirmed"])
        rej = int(item["summary"]["rejected_as_non_pothole"])
        rate = round(conf / boxes * 100, 1) if boxes > 0 else 0.0
        rows.append({
            "Image": item["filename"],
            "YOLO Boxes": boxes,
            "Confirmed": conf,
            "Rejected": rej,
            "Rate %": rate,
        })
    return pd.DataFrame(rows)


def encode_jpg_bytes(image_bgr: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image_bgr)
    if not ok:
        raise ValueError("Failed to encode image for download.")
    return encoded.tobytes()


def compact_summary_config() -> dict:
    return {
        "Image": st.column_config.TextColumn(width="medium"),
        "YOLO Boxes": st.column_config.NumberColumn(width="small", format="%d"),
        "Confirmed": st.column_config.NumberColumn(width="small", format="%d"),
        "Rejected": st.column_config.NumberColumn(width="small", format="%d"),
        "Rate %": st.column_config.NumberColumn(width="small", format="%.1f%%"),
    }


def compact_detection_config() -> dict:
    return {
        "ID": st.column_config.NumberColumn(width="small", format="%d"),
        "Decision": st.column_config.TextColumn(width="small"),
        "Severity": st.column_config.TextColumn(width="small"),
        "Label": st.column_config.TextColumn(width="small"),
        "YOLO Conf": st.column_config.NumberColumn(width="small", format="%.3f"),
        "DCNN Score": st.column_config.NumberColumn(width="small", format="%.3f"),
        "Conf %": st.column_config.NumberColumn(width="small", format="%.1f%%"),
        "x1": st.column_config.NumberColumn(width="small", format="%d"),
        "y1": st.column_config.NumberColumn(width="small", format="%d"),
        "x2": st.column_config.NumberColumn(width="small", format="%d"),
        "y2": st.column_config.NumberColumn(width="small", format="%d"),
    }


# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    color: #1a2332;
}

:root { color-scheme: light !important; }
html, body { background: #eef2f7 !important; }

/* ── HIDE STREAMLIT CHROME ── */
#MainMenu, footer, header { visibility: hidden !important; }
[data-testid="stDecoration"] { display: none !important; }

/* ── MAIN LAYOUT ── */
[data-testid="stAppViewContainer"] { background: #eef2f7 !important; }
[data-testid="stMain"] { background: #eef2f7 !important; }
section.main > div { padding-top: 0.8rem !important; }
.block-container { padding: 1.2rem 2rem 3rem 2rem !important; max-width: 1600px !important; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0c1520 0%, #0f1f30 60%, #0c1825 100%) !important;
    border-right: 1px solid rgba(255, 107, 53, 0.12) !important;
}
[data-testid="stSidebar"] * { color: rgba(255,255,255,0.88) !important; }
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #ffffff !important;
    font-weight: 700 !important;
}

/* Sidebar sliders */
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background: #FF6B35 !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, #FF6B35, #ff8c5a) !important;
}

/* Sidebar text inputs */
[data-testid="stSidebar"] input[type="text"],
[data-testid="stSidebar"] input {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255, 107, 53, 0.22) !important;
    color: rgba(255,255,255,0.88) !important;
    border-radius: 8px !important;
}
[data-testid="stSidebar"] input[type="text"]::placeholder { color: rgba(255,255,255,0.35) !important; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: rgba(255,255,255,0.7) !important;
    font-size: 0.81rem !important;
}

/* Sidebar checkbox */
[data-testid="stSidebar"] [data-testid="stCheckbox"] label {
    color: rgba(255,255,255,0.75) !important;
}

/* Sidebar primary button */
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #FF6B35 0%, #c05621 100%) !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: 0 4px 16px rgba(255, 107, 53, 0.38) !important;
    font-weight: 700 !important;
    letter-spacing: 0.5px !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #ff8c5a 0%, #FF6B35 100%) !important;
    box-shadow: 0 6px 22px rgba(255, 107, 53, 0.5) !important;
    transform: translateY(-1px) !important;
}

/* Sidebar expander */
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {
    color: rgba(255,255,255,0.8) !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}

/* Sidebar caption */
[data-testid="stSidebar"] .stCaption { color: rgba(255,255,255,0.4) !important; font-size: 0.73rem !important; }

/* ── SIDEBAR BRAND ── */
.sb-brand {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.6rem 0 1rem 0;
    border-bottom: 1px solid rgba(255, 107, 53, 0.18);
    margin-bottom: 0.9rem;
}
.sb-brand-icon {
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #FF6B35, #c05621);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.2rem;
    flex-shrink: 0;
    box-shadow: 0 4px 12px rgba(255, 107, 53, 0.35);
}
.sb-brand-text { line-height: 1.2; }
.sb-brand-name {
    font-size: 0.92rem;
    font-weight: 800;
    color: #ffffff !important;
    letter-spacing: -0.2px;
    display: block;
}
.sb-brand-sub {
    font-size: 0.7rem;
    color: rgba(255,255,255,0.45) !important;
    display: block;
    font-weight: 400;
}

/* ── SIDEBAR PIPELINE STEPS ── */
.sb-pipeline {
    display: flex;
    flex-direction: column;
    gap: 0.55rem;
    padding: 0.6rem 0;
}
.sb-step {
    display: flex;
    align-items: flex-start;
    gap: 0.5rem;
}
.sb-step-num {
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: rgba(255, 107, 53, 0.25);
    border: 1px solid rgba(255, 107, 53, 0.45);
    color: #FF8C5A !important;
    font-size: 0.7rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 0.05rem;
}
.sb-step-text {
    font-size: 0.78rem;
    color: rgba(255,255,255,0.72) !important;
    line-height: 1.4;
}
.sb-step-title {
    font-weight: 600;
    color: rgba(255,255,255,0.9) !important;
    display: block;
}

/* ── SIDEBAR MODEL INFO ── */
.sb-model-info {
    padding: 0.55rem 0.7rem;
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 9px;
    margin-top: 0.5rem;
}
.sb-model-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 0.73rem;
    padding: 0.18rem 0;
}
.sb-model-name { color: rgba(255,255,255,0.5) !important; }
.sb-model-val {
    color: rgba(255,255,255,0.85) !important;
    font-weight: 600;
    max-width: 120px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    text-align: right;
}

/* ── APP HEADER ── */
.app-header {
    display: flex;
    align-items: center;
    gap: 1.4rem;
    padding: 1.5rem 2rem;
    background: linear-gradient(135deg, #0c1520 0%, #1a3a5c 50%, #0f2640 100%);
    border-radius: 20px;
    margin-bottom: 1.4rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 8px 32px rgba(12, 21, 32, 0.22);
}

.app-header::before {
    content: '';
    position: absolute;
    top: -60px; right: -80px;
    width: 260px; height: 260px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(255,107,53,0.14) 0%, transparent 70%);
    pointer-events: none;
}

.app-header::after {
    content: '';
    position: absolute;
    bottom: -80px; left: 30%;
    width: 200px; height: 200px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(66,153,225,0.1) 0%, transparent 70%);
    pointer-events: none;
}

.header-icon {
    font-size: 3rem;
    line-height: 1;
    position: relative;
    z-index: 1;
    filter: drop-shadow(0 4px 12px rgba(255,107,53,0.4));
}

.header-content { position: relative; z-index: 1; }

.header-title {
    font-size: 1.85rem !important;
    font-weight: 900 !important;
    color: #ffffff !important;
    margin: 0 0 0.25rem 0 !important;
    line-height: 1.1 !important;
    letter-spacing: -0.5px;
}

.header-title span {
    background: linear-gradient(90deg, #FF6B35, #ffaa70);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.header-sub {
    font-size: 0.88rem;
    color: rgba(255,255,255,0.58) !important;
    margin: 0 0 0.7rem 0 !important;
    font-weight: 400;
}

.header-badges { display: flex; gap: 0.45rem; flex-wrap: wrap; }

.hbadge {
    display: inline-flex;
    align-items: center;
    gap: 0.3rem;
    padding: 0.22rem 0.65rem;
    border-radius: 100px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.2px;
}

.hbadge-orange {
    background: rgba(255, 107, 53, 0.18);
    color: #FF8C5A !important;
    border: 1px solid rgba(255, 107, 53, 0.35);
}

.hbadge-blue {
    background: rgba(66, 153, 225, 0.18);
    color: #76b8f0 !important;
    border: 1px solid rgba(66, 153, 225, 0.35);
}

.hbadge-green {
    background: rgba(72, 187, 120, 0.18);
    color: #6dd4a0 !important;
    border: 1px solid rgba(72, 187, 120, 0.35);
}

/* ── CONFIG STRIP ── */
.config-strip {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
    padding: 0.55rem 1rem;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(26, 35, 50, 0.09);
    border-radius: 14px;
    margin-bottom: 1.4rem;
    backdrop-filter: blur(10px);
    box-shadow: 0 2px 8px rgba(26, 35, 50, 0.05);
}

.cpill {
    display: inline-flex;
    align-items: center;
    gap: 0.25rem;
    padding: 0.18rem 0.6rem;
    border-radius: 8px;
    font-size: 0.77rem;
    font-weight: 500;
    color: #4a5568 !important;
    background: rgba(26, 35, 50, 0.05);
    border: 1px solid rgba(26, 35, 50, 0.08);
}

.cpill-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}

/* ── SECTION HEADER ── */
.sec-head {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin: 1.4rem 0 0.75rem 0;
}

.sec-title {
    font-size: 0.78rem;
    font-weight: 700;
    color: #64748b !important;
    margin: 0;
    white-space: nowrap;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}

.sec-line {
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, rgba(26, 35, 50, 0.12), transparent);
}

/* ── METRIC CARDS ── */
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 1rem;
    margin-bottom: 1.4rem;
}

.mcard {
    position: relative;
    border-radius: 18px;
    padding: 1.2rem 1.4rem 1rem 1.4rem;
    background: rgba(255, 255, 255, 0.88);
    border: 1px solid rgba(255, 255, 255, 0.7);
    box-shadow: 0 4px 20px rgba(26, 35, 50, 0.07);
    backdrop-filter: blur(14px);
    overflow: hidden;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}

.mcard:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 32px rgba(26, 35, 50, 0.12) !important;
}

.mcard::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    border-radius: 18px 18px 0 0;
}

.mcard-blue::before   { background: linear-gradient(90deg, #2b6cb0, #63b3ed); }
.mcard-green::before  { background: linear-gradient(90deg, #276749, #48bb78); }
.mcard-red::before    { background: linear-gradient(90deg, #c53030, #fc8181); }
.mcard-orange::before { background: linear-gradient(90deg, #c05621, #f6ad55); }
.mcard-purple::before { background: linear-gradient(90deg, #553c9a, #9f7aea); }

.mcard-icon {
    position: absolute;
    bottom: 0.8rem; right: 1rem;
    font-size: 2.2rem;
    opacity: 0.1;
    line-height: 1;
}

.mcard-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #718096 !important;
    margin: 0 0 0.35rem 0;
}

.mcard-val {
    font-size: 2.1rem;
    font-weight: 800;
    line-height: 1;
    color: #0f1923 !important;
    margin: 0;
}

.mcard-sub {
    font-size: 0.72rem;
    color: #a0aec0 !important;
    margin: 0.25rem 0 0 0;
}

/* ── IMAGE PANELS ── */
.img-panel-wrap {
    border-radius: 18px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.75);
    box-shadow: 0 8px 28px rgba(26, 35, 50, 0.09);
    background: #ffffff;
    margin-bottom: 0.5rem;
}

.img-panel-header {
    padding: 0.6rem 0.95rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}

.img-panel-original .img-panel-header {
    background: #f1f5f9;
    border-bottom: 1px solid #e2e8f0;
}

.img-panel-annotated .img-panel-header {
    background: linear-gradient(90deg, #0c1520, #1a3a5c);
    border-bottom: 1px solid rgba(255, 107, 53, 0.2);
}

.img-panel-tag {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}

.img-panel-original .img-panel-tag  { color: #475569 !important; }
.img-panel-annotated .img-panel-tag { color: rgba(255,255,255,0.85) !important; }

.img-panel-fname {
    font-size: 0.8rem;
    font-weight: 500;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 220px;
}

.img-panel-original .img-panel-fname  { color: #64748b !important; }
.img-panel-annotated .img-panel-fname { color: rgba(255,255,255,0.6) !important; }

/* ── SEVERITY BADGE ── */
.sev-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.22rem;
    padding: 0.14rem 0.55rem;
    border-radius: 100px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.3px;
}
.sev-high   { background: rgba(197,48,48,0.12); color: #c53030 !important; border: 1px solid rgba(197,48,48,0.25); }
.sev-medium { background: rgba(214,158,46,0.12); color: #b7791f !important; border: 1px solid rgba(214,158,46,0.25); }
.sev-low    { background: rgba(56,161,105,0.12); color: #276749 !important; border: 1px solid rgba(56,161,105,0.25); }
.sev-none   { background: rgba(113,128,150,0.10); color: #718096 !important; border: 1px solid rgba(113,128,150,0.2); }

/* ── GALLERY NAV ── */
.gallery-bar {
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    padding: 0.4rem 0.5rem;
    background: transparent;
}

.gallery-fname {
    font-size: 0.9rem;
    font-weight: 600;
    color: #1a2332 !important;
    display: block;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    text-align: center;
}

.gallery-count {
    font-size: 0.72rem;
    color: #94a3b8 !important;
    font-weight: 500;
    text-align: center;
    display: block;
}

/* ── TABLES ── */
.table-wrap {
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid rgba(226, 232, 240, 0.9);
    box-shadow: 0 4px 16px rgba(26, 35, 50, 0.06);
    background: #ffffff;
}

[data-testid="stDataFrame"] [role="grid"] {
    background: #ffffff !important;
    border: none !important;
}

[data-testid="stDataFrame"] [role="columnheader"] {
    background: #f8fafc !important;
    color: #374151 !important;
    font-weight: 700 !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    border-bottom: 2px solid #e2e8f0 !important;
    border-right: 1px solid #e2e8f0 !important;
    padding: 0.55rem 0.7rem !important;
}

[data-testid="stDataFrame"] [role="gridcell"] {
    color: #374151 !important;
    font-size: 0.83rem !important;
    border-bottom: 1px solid #f1f5f9 !important;
    border-right: 1px solid #f1f5f9 !important;
    background: #ffffff !important;
    padding: 0.45rem 0.7rem !important;
}

[data-testid="stDataFrame"] [role="row"]:hover [role="gridcell"] {
    background: #f8fafc !important;
}

/* ── MAIN BUTTONS ── */
.stButton > button {
    border-radius: 12px !important;
    background: linear-gradient(135deg, #0c1520 0%, #1a3a5c 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 107, 53, 0.25) !important;
    box-shadow: 0 4px 12px rgba(12, 21, 32, 0.2) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.18s ease !important;
    padding: 0.5rem 1rem !important;
}

.stButton > button * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #1a3a5c 0%, #FF6B35 100%) !important;
    box-shadow: 0 6px 20px rgba(255, 107, 53, 0.28) !important;
    transform: translateY(-1px) !important;
    border-color: rgba(255, 107, 53, 0.4) !important;
}

/* ── DOWNLOAD BUTTONS ── */
[data-testid="stDownloadButton"] > button {
    border-radius: 12px !important;
    background: linear-gradient(135deg, #276749 0%, #38a169 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(72, 187, 120, 0.3) !important;
    box-shadow: 0 4px 14px rgba(39, 103, 73, 0.25) !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.18s ease !important;
}

[data-testid="stDownloadButton"] > button * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

[data-testid="stDownloadButton"] > button:hover {
    filter: brightness(1.08) !important;
    box-shadow: 0 6px 20px rgba(39, 103, 73, 0.35) !important;
    transform: translateY(-1px) !important;
}

/* ── TABS ── */
[data-baseweb="tab-list"] {
    gap: 0.3rem !important;
    background: rgba(255, 255, 255, 0.65) !important;
    border-radius: 14px !important;
    padding: 0.3rem !important;
    border: 1px solid rgba(26, 35, 50, 0.08) !important;
    backdrop-filter: blur(8px);
    margin-bottom: 0.2rem;
}

[data-baseweb="tab"] {
    border-radius: 10px !important;
    padding: 0.5rem 1.2rem !important;
    font-weight: 500 !important;
    font-size: 0.87rem !important;
    color: #64748b !important;
    border: none !important;
    transition: all 0.15s ease !important;
}

[aria-selected="true"][data-baseweb="tab"] {
    background: #0c1520 !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 10px rgba(12, 21, 32, 0.22) !important;
}

/* ── RADIO ── */
.stRadio > label { display: none !important; }
.stRadio > div {
    display: flex;
    gap: 0.4rem;
    background: rgba(255, 255, 255, 0.7) !important;
    border-radius: 12px;
    padding: 0.3rem 0.45rem;
    border: 1px solid rgba(26, 35, 50, 0.09);
}

/* ── ALERTS ── */
[data-testid="stAlert"] {
    border-radius: 12px !important;
}

/* ── PROGRESS BAR ── */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #FF6B35, #ffaa70) !important;
    border-radius: 999px !important;
}

/* ── FILE UPLOADER ── */
[data-testid="stFileUploaderDropzone"] {
    border-radius: 16px !important;
    border: 2px dashed rgba(66, 153, 225, 0.38) !important;
    background: rgba(255, 255, 255, 0.55) !important;
    transition: all 0.2s ease !important;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: rgba(255, 107, 53, 0.55) !important;
    background: rgba(255, 107, 53, 0.03) !important;
}

/* ── STATUS BAR ── */
.status-bar {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    padding: 0.5rem 1rem;
    background: rgba(39, 174, 96, 0.08);
    border: 1px solid rgba(39, 174, 96, 0.22);
    border-radius: 10px;
    margin-bottom: 1.1rem;
}

@keyframes pulse-dot {
    0%, 100% { box-shadow: 0 0 0 3px rgba(39,174,96,0.2); }
    50%       { box-shadow: 0 0 0 6px rgba(39,174,96,0.08); }
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #27ae60;
    flex-shrink: 0;
    animation: pulse-dot 2s ease-in-out infinite;
}

.status-text {
    font-size: 0.83rem;
    font-weight: 500;
    color: #276749 !important;
}

/* ── VIDEO GRID ── */
.video-meta-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 1rem;
    margin-bottom: 1.4rem;
}

/* ── LANDING HERO ── */
.landing-hero {
    background: linear-gradient(135deg, rgba(255,255,255,0.92) 0%, rgba(238,242,247,0.95) 100%);
    border: 1px solid rgba(26,35,50,0.08);
    border-radius: 20px;
    padding: 2.5rem 2rem;
    text-align: center;
    box-shadow: 0 4px 24px rgba(26,35,50,0.06);
    margin: 1rem 0 1.8rem 0;
}
.landing-hero-title {
    font-size: 1.25rem;
    font-weight: 800;
    color: #1a2332 !important;
    margin: 0 0 0.4rem 0;
}
.landing-hero-sub {
    font-size: 0.9rem;
    color: #64748b !important;
    margin: 0 0 1.8rem 0;
    font-weight: 400;
}
.pipeline-steps {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 1.2rem;
    margin-bottom: 1.6rem;
}
.pipeline-step {
    background: rgba(255,255,255,0.9);
    border: 1px solid rgba(26,35,50,0.07);
    border-radius: 14px;
    padding: 1.2rem 1rem;
    position: relative;
    text-align: left;
    box-shadow: 0 2px 10px rgba(26,35,50,0.05);
}
.ps-num {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: linear-gradient(135deg, #FF6B35, #c05621);
    color: #ffffff !important;
    font-size: 0.78rem;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.7rem;
    box-shadow: 0 3px 8px rgba(255,107,53,0.3);
}
.ps-title {
    font-size: 0.85rem;
    font-weight: 700;
    color: #1a2332 !important;
    margin: 0 0 0.25rem 0;
}
.ps-desc {
    font-size: 0.77rem;
    color: #64748b !important;
    line-height: 1.5;
    margin: 0;
}
.landing-cta {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.5rem 1.2rem;
    background: rgba(255,107,53,0.08);
    border: 1px dashed rgba(255,107,53,0.35);
    border-radius: 10px;
    font-size: 0.83rem;
    font-weight: 600;
    color: #c05621 !important;
}

/* ── EMPTY STATE ── */
.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 2.5rem 1.5rem;
    background: rgba(255,255,255,0.7);
    border: 1px dashed rgba(26,35,50,0.12);
    border-radius: 16px;
    text-align: center;
    gap: 0.5rem;
}
.empty-state-icon { font-size: 2.5rem; opacity: 0.55; }
.empty-state-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #374151 !important;
    margin: 0;
}
.empty-state-sub {
    font-size: 0.8rem;
    color: #94a3b8 !important;
    margin: 0;
}

/* ── DIVIDER ── */
.divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(26, 35, 50, 0.1), transparent);
    margin: 1.2rem 0;
}

/* ── APP FOOTER ── */
.app-footer {
    margin-top: 3rem;
    padding: 1.2rem 1.8rem;
    background: linear-gradient(135deg, rgba(12,21,32,0.95) 0%, rgba(26,58,92,0.92) 100%);
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.8rem;
    box-shadow: 0 -4px 20px rgba(26,35,50,0.06);
}
.footer-left {
    display: flex;
    align-items: center;
    gap: 0.7rem;
}
.footer-logo {
    width: 28px;
    height: 28px;
    border-radius: 7px;
    background: linear-gradient(135deg, #FF6B35, #c05621);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.9rem;
}
.footer-product {
    font-size: 0.82rem;
    font-weight: 700;
    color: rgba(255,255,255,0.9) !important;
}
.footer-version {
    font-size: 0.72rem;
    color: rgba(255,255,255,0.38) !important;
    margin-left: 0.35rem;
}
.footer-center {
    display: flex;
    align-items: center;
    gap: 1rem;
}
.footer-tag {
    font-size: 0.73rem;
    color: rgba(255,255,255,0.45) !important;
    display: flex;
    align-items: center;
    gap: 0.3rem;
}
.footer-right {
    font-size: 0.72rem;
    color: rgba(255,255,255,0.3) !important;
}

/* scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: rgba(0,0,0,0.04); border-radius: 3px; }
::-webkit-scrollbar-thumb { background: rgba(0,0,0,0.18); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: rgba(0,0,0,0.28); }
</style>
""",
    unsafe_allow_html=True,
)

# ── App Header ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="app-header">
    <div class="header-icon">🛣️</div>
    <div class="header-content">
        <h1 class="header-title">Pothole Detection <span>Studio</span></h1>
        <p class="header-sub">
            Two-stage multimodal AI pipeline &nbsp;·&nbsp;
            YOLOv11 region proposals &rarr; ResNet18 DCNN classification
        </p>
        <div class="header-badges">
            <span class="hbadge hbadge-orange">&#9889; YOLOv11</span>
            <span class="hbadge hbadge-blue">&#129504; ResNet18 DCNN</span>
            <span class="hbadge hbadge-green">&#10004; Multimodal Pipeline</span>
        </div>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Config & Models ────────────────────────────────────────────────────────────
config = load_config()


@st.cache_resource(show_spinner=False)
def get_models(yolo_path: str, dcnn_path: str):
    return load_models(Path(yolo_path), Path(dcnn_path))


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
<div class="sb-brand">
    <div class="sb-brand-icon">🛣️</div>
    <div class="sb-brand-text">
        <span class="sb-brand-name">PD Studio</span>
        <span class="sb-brand-sub">Road Intelligence Platform</span>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown("<div style='font-size:0.78rem;font-weight:700;color:rgba(255,255,255,0.45);letter-spacing:1px;text-transform:uppercase;margin-bottom:0.5rem;'>Detection Controls</div>", unsafe_allow_html=True)

    yolo_conf = st.slider(
        "YOLO Proposal Confidence",
        min_value=0.01, max_value=0.95,
        value=float(config.default_yolo_confidence), step=0.01,
        help="Minimum confidence for YOLOv11 to propose a region as a potential pothole.",
    )
    dcnn_threshold = st.slider(
        "DCNN Confirmation Threshold",
        min_value=0.05, max_value=0.95,
        value=float(config.default_dcnn_threshold), step=0.01,
        help="Minimum ResNet18 DCNN score to confirm a proposed region as a pothole.",
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    auto_rerun = st.checkbox("Auto-run on change", value=True)
    run_now = st.button("Run Detection", type="primary", use_container_width=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    with st.expander("Advanced: Model Paths"):
        yolo_model_path = st.text_input("YOLO model path", value=str(config.yolo_model_path))
        dcnn_model_path = st.text_input("DCNN model path", value=str(config.dcnn_model_path))
        st.caption("Class index 0 = non_pothole  |  1 = pothole")

    with st.expander("How It Works"):
        st.markdown(
            """
<div class="sb-pipeline">
    <div class="sb-step">
        <div class="sb-step-num">1</div>
        <div class="sb-step-text">
            <span class="sb-step-title">Upload</span>
            Add road images or a video file using the uploader above.
        </div>
    </div>
    <div class="sb-step">
        <div class="sb-step-num">2</div>
        <div class="sb-step-text">
            <span class="sb-step-title">YOLOv11 Proposes</span>
            Real-time object detector identifies candidate pothole regions.
        </div>
    </div>
    <div class="sb-step">
        <div class="sb-step-num">3</div>
        <div class="sb-step-text">
            <span class="sb-step-title">ResNet18 Confirms</span>
            DCNN classifier verifies each crop, filtering false positives.
        </div>
    </div>
    <div class="sb-step">
        <div class="sb-step-num">4</div>
        <div class="sb-step-text">
            <span class="sb-step-title">Annotated Output</span>
            Green boxes = confirmed potholes. Download results instantly.
        </div>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )

# ── Load models ────────────────────────────────────────────────────────────────
try:
    yolo_model, dcnn_model, device = get_models(yolo_model_path, dcnn_model_path)
    st.markdown(
        f"""
<div class="status-bar">
    <div class="status-dot"></div>
    <span class="status-text">Models loaded &nbsp;&middot;&nbsp;
    Device: <strong>{device}</strong> &nbsp;&middot;&nbsp;
    YOLOv11 + ResNet18 DCNN ready</span>
</div>
""",
        unsafe_allow_html=True,
    )
except Exception as exc:
    st.error("Could not load model weights. Check model paths in Advanced settings.")
    st.exception(exc)
    st.stop()

# ── Input mode ─────────────────────────────────────────────────────────────────
input_mode = st.radio("Input Type", ["Images", "Video"], horizontal=True)

# ══════════════════════════════════════════════════════════════════════════════
# VIDEO MODE
# ══════════════════════════════════════════════════════════════════════════════
if input_mode == "Video":
    uploaded_video = st.file_uploader(
        "Upload a road video",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        accept_multiple_files=False,
        key="video_uploader",
        help="Supports MP4, MOV, AVI, MKV, WebM. Frame-by-frame detection applied.",
    )

    if not uploaded_video:
        st.markdown(
            """
<div class="landing-hero">
    <p class="landing-hero-title">Video Pothole Detection</p>
    <p class="landing-hero-sub">Upload a road survey video to run frame-by-frame detection across the entire footage.</p>
    <div class="pipeline-steps">
        <div class="pipeline-step">
            <div class="ps-num">1</div>
            <p class="ps-title">Upload Video</p>
            <p class="ps-desc">MP4, MOV, AVI, MKV or WebM road survey footage.</p>
        </div>
        <div class="pipeline-step">
            <div class="ps-num">2</div>
            <p class="ps-title">Frame Inference</p>
            <p class="ps-desc">Every frame is processed by YOLOv11 + ResNet18 pipeline.</p>
        </div>
        <div class="pipeline-step">
            <div class="ps-num">3</div>
            <p class="ps-title">Download Result</p>
            <p class="ps-desc">Annotated MP4 with bounding boxes on all detected potholes.</p>
        </div>
    </div>
    <span class="landing-cta">&#8593; Use the uploader above to get started</span>
</div>
""",
            unsafe_allow_html=True,
        )
        st.stop()

    st.markdown(
        f"""
<div class="config-strip">
    <span class="cpill"><span class="cpill-dot" style="background:#FF6B35;"></span>Video mode</span>
    <span class="cpill"><span class="cpill-dot" style="background:#4299e1;"></span>YOLO &ge; {yolo_conf:.2f}</span>
    <span class="cpill"><span class="cpill-dot" style="background:#9f7aea;"></span>DCNN &ge; {dcnn_threshold:.2f}</span>
    <span class="cpill"><span class="cpill-dot" style="background:#48bb78;"></span>Device: {device}</span>
    <span class="cpill">&#128196; {uploaded_video.name}</span>
</div>
""",
        unsafe_allow_html=True,
    )

    video_signature = (
        uploaded_video.name,
        len(uploaded_video.getbuffer()),
        float(yolo_conf),
        float(dcnn_threshold),
        yolo_model_path,
        dcnn_model_path,
    )
    last_video_signature = st.session_state.get("latest_video_signature")
    should_run_video = run_now or (auto_rerun and video_signature != last_video_signature)

    if should_run_video:
        output_dir = Path("outputs")
        output_dir.mkdir(parents=True, exist_ok=True)

        input_video_path = output_dir / f"uploaded_{uploaded_video.name}"
        with open(input_video_path, "wb") as f:
            f.write(uploaded_video.getbuffer())

        out_video_path = output_dir / f"annotated_{Path(uploaded_video.name).stem}.mp4"

        cap = cv2.VideoCapture(str(input_video_path))
        if not cap.isOpened():
            st.error("Could not open the uploaded video. Try MP4 or MOV format.")
            st.stop()

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = 1

        writer = cv2.VideoWriter(
            str(out_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        progress = st.progress(0.0, text="Processing frames...")
        status   = st.empty()

        frame_idx       = 0
        total_yolo      = 0
        total_confirmed = 0
        total_rejected  = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated_frame, _, frame_summary = run_multimodal_inference(
                image_bgr=frame,
                yolo_model=yolo_model,
                dcnn_model=dcnn_model,
                device=device,
                dcnn_input_size=config.dcnn_input_size,
                yolo_confidence_threshold=yolo_conf,
                dcnn_pothole_threshold=dcnn_threshold,
                pothole_class_index=config.dcnn_pothole_class_index,
            )
            writer.write(annotated_frame)

            total_yolo      += int(frame_summary["yolo_boxes"])
            total_confirmed += int(frame_summary["potholes_confirmed"])
            total_rejected  += int(frame_summary["rejected_as_non_pothole"])

            frame_idx += 1
            progress.progress(
                min(frame_idx / total_frames, 1.0),
                text=f"Analysing frame {frame_idx} of {total_frames}…",
            )

        cap.release()
        writer.release()
        progress.empty()
        status.empty()

        st.session_state["video_result"] = {
            "output_video_path": str(out_video_path),
            "input_video_name":  uploaded_video.name,
            "frames":            frame_idx,
            "total_yolo":        total_yolo,
            "total_confirmed":   total_confirmed,
            "total_rejected":    total_rejected,
        }
        st.session_state["latest_video_signature"] = video_signature

    if "video_result" not in st.session_state:
        st.markdown(
            """<div class="empty-state">
            <div class="empty-state-icon">▶️</div>
            <p class="empty-state-title">No results yet</p>
            <p class="empty-state-sub">Press <strong>Run Detection</strong> to process the video.</p>
            </div>""",
            unsafe_allow_html=True,
        )
        st.stop()

    vr = st.session_state["video_result"]
    detect_rate = round(vr["total_confirmed"] / vr["total_yolo"] * 100, 1) if vr["total_yolo"] > 0 else 0.0

    st.markdown(
        f"""
<div class="sec-head">
    <span class="sec-title">VIDEO ANALYSIS SUMMARY</span>
    <div class="sec-line"></div>
</div>
<div class="video-meta-grid">
    <div class="mcard mcard-blue">
        <p class="mcard-label">Input File</p>
        <p class="mcard-val" style="font-size:0.95rem;word-break:break-all;line-height:1.3;">{vr['input_video_name']}</p>
        <div class="mcard-icon">&#127916;</div>
    </div>
    <div class="mcard mcard-orange">
        <p class="mcard-label">Frames Analysed</p>
        <p class="mcard-val">{vr['frames']}</p>
        <p class="mcard-sub">@ {vr['frames']} frames total</p>
        <div class="mcard-icon">&#127902;</div>
    </div>
    <div class="mcard mcard-red">
        <p class="mcard-label">Confirmed Potholes</p>
        <p class="mcard-val">{vr['total_confirmed']}</p>
        <p class="mcard-sub">Across all frames</p>
        <div class="mcard-icon">&#128371;</div>
    </div>
    <div class="mcard mcard-green">
        <p class="mcard-label">Rejected Regions</p>
        <p class="mcard-val">{vr['total_rejected']}</p>
        <p class="mcard-sub">False positive detections filtered</p>
        <div class="mcard-icon">&#10004;</div>
    </div>
    <div class="mcard mcard-purple">
        <p class="mcard-label">Detection Rate</p>
        <p class="mcard-val">{detect_rate}<span style="font-size:1rem;font-weight:600;">%</span></p>
        <p class="mcard-sub">Proposals confirmed as potholes</p>
        <div class="mcard-icon">&#127919;</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """<div class="sec-head"><span class="sec-title">ANNOTATED OUTPUT</span>
        <div class="sec-line"></div></div>""",
        unsafe_allow_html=True,
    )
    st.video(vr["output_video_path"])

    with open(vr["output_video_path"], "rb") as f:
        st.download_button(
            label="⬇ Download Annotated Video",
            data=f,
            file_name=Path(vr["output_video_path"]).name,
            mime="video/mp4",
            use_container_width=True,
        )

    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
# IMAGE MODE
# ══════════════════════════════════════════════════════════════════════════════
uploaded_files = st.file_uploader(
    "Upload one or more road images",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    accept_multiple_files=True,
    help="Supports JPG, PNG, BMP, WebP. Batch upload supported — drop multiple files at once.",
)

if not uploaded_files:
    st.markdown(
        """
<div class="landing-hero">
    <p class="landing-hero-title">Batch Pothole Detection</p>
    <p class="landing-hero-sub">Upload road images to run the two-stage AI pipeline across your entire batch in one click.</p>
    <div class="pipeline-steps">
        <div class="pipeline-step">
            <div class="ps-num">1</div>
            <p class="ps-title">Upload Images</p>
            <p class="ps-desc">JPG, PNG, BMP or WebP. Drop an entire batch at once.</p>
        </div>
        <div class="pipeline-step">
            <div class="ps-num">2</div>
            <p class="ps-title">YOLO Proposes</p>
            <p class="ps-desc">YOLOv11 scans every image for candidate pothole regions.</p>
        </div>
        <div class="pipeline-step">
            <div class="ps-num">3</div>
            <p class="ps-title">DCNN Confirms</p>
            <p class="ps-desc">ResNet18 verifies each region, cutting false positives.</p>
        </div>
        <div class="pipeline-step">
            <div class="ps-num">4</div>
            <p class="ps-title">Review &amp; Export</p>
            <p class="ps-desc">Browse annotated results, download individual images or a ZIP.</p>
        </div>
    </div>
    <span class="landing-cta">&#8593; Use the uploader above to get started</span>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()

st.markdown(
    f"""
<div class="config-strip">
    <span class="cpill"><span class="cpill-dot" style="background:#4299e1;"></span>Image mode</span>
    <span class="cpill"><span class="cpill-dot" style="background:#FF6B35;"></span>{len(uploaded_files)} image{'s' if len(uploaded_files) != 1 else ''} queued</span>
    <span class="cpill"><span class="cpill-dot" style="background:#4299e1;"></span>YOLO &ge; {yolo_conf:.2f}</span>
    <span class="cpill"><span class="cpill-dot" style="background:#9f7aea;"></span>DCNN &ge; {dcnn_threshold:.2f}</span>
    <span class="cpill"><span class="cpill-dot" style="background:#48bb78;"></span>Device: {device}</span>
</div>
""",
    unsafe_allow_html=True,
)

# ── Run inference ──────────────────────────────────────────────────────────────
file_signature = tuple((f.name, len(f.getbuffer())) for f in uploaded_files)
input_signature = (
    file_signature,
    float(yolo_conf),
    float(dcnn_threshold),
    yolo_model_path,
    dcnn_model_path,
)
last_signature = st.session_state.get("latest_signature")
should_run = run_now or (auto_rerun and input_signature != last_signature)

if should_run:
    results = []
    progress = st.progress(0.0, text="Starting inference…")
    status   = st.empty()
    total    = len(uploaded_files)

    for idx, uploaded in enumerate(uploaded_files, start=1):
        status.info(f"Analysing **{uploaded.name}** — image {idx} of {total}")
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        input_bgr  = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if input_bgr is None:
            continue

        annotated_bgr, detections, summary = run_multimodal_inference(
            image_bgr=input_bgr,
            yolo_model=yolo_model,
            dcnn_model=dcnn_model,
            device=device,
            dcnn_input_size=config.dcnn_input_size,
            yolo_confidence_threshold=yolo_conf,
            dcnn_pothole_threshold=dcnn_threshold,
            pothole_class_index=config.dcnn_pothole_class_index,
        )

        results.append(
            {
                "filename":      uploaded.name,
                "input_bgr":     input_bgr,
                "annotated_bgr": annotated_bgr,
                "detections":    detections,
                "summary":       summary,
            }
        )
        progress.progress(idx / total, text=f"Processed {idx} / {total} images")

    progress.empty()
    status.empty()
    st.session_state["latest_results"]   = results
    st.session_state["latest_signature"] = input_signature

if "latest_results" not in st.session_state:
    st.markdown(
        """<div class="empty-state">
        <div class="empty-state-icon">🔍</div>
        <p class="empty-state-title">Ready to detect</p>
        <p class="empty-state-sub">Press <strong>Run Detection</strong> in the sidebar to start batch inference.</p>
        </div>""",
        unsafe_allow_html=True,
    )
    st.stop()

results = st.session_state["latest_results"]
if not results:
    st.error("No valid images were decoded from the uploaded files. Please check the file formats.")
    st.stop()

# ── Gallery session state ──────────────────────────────────────────────────────
if "selected_idx" not in st.session_state:
    st.session_state["selected_idx"] = 0
if st.session_state["selected_idx"] >= len(results):
    st.session_state["selected_idx"] = 0

summary_df = build_batch_summary(results)

# ── Tabs ───────────────────────────────────────────────────────────────────────
overview_tab, confidence_tab, data_tab = st.tabs(
    ["Batch Overview", "Detection Confidence", "Data Tables"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — BATCH OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with overview_tab:
    total_boxes     = int(summary_df["YOLO Boxes"].sum())
    total_confirmed = int(summary_df["Confirmed"].sum())
    total_rejected  = int(summary_df["Rejected"].sum())
    total_images    = len(results)
    images_with_pothole = int((summary_df["Confirmed"] > 0).sum())
    detection_rate  = round(total_confirmed / total_boxes * 100, 1) if total_boxes > 0 else 0.0

    st.markdown(
        f"""
<div class="sec-head">
    <span class="sec-title">BATCH METRICS</span>
    <div class="sec-line"></div>
</div>
<div class="metrics-grid">
    <div class="mcard mcard-blue">
        <p class="mcard-label">Images Processed</p>
        <p class="mcard-val">{total_images}</p>
        <p class="mcard-sub">{images_with_pothole} with confirmed potholes</p>
        <div class="mcard-icon">&#128444;</div>
    </div>
    <div class="mcard mcard-orange">
        <p class="mcard-label">Proposals (YOLO)</p>
        <p class="mcard-val">{total_boxes}</p>
        <p class="mcard-sub">Regions identified across batch</p>
        <div class="mcard-icon">&#128228;</div>
    </div>
    <div class="mcard mcard-red">
        <p class="mcard-label">Confirmed Potholes</p>
        <p class="mcard-val">{total_confirmed}</p>
        <p class="mcard-sub">Passed DCNN threshold</p>
        <div class="mcard-icon">&#128371;</div>
    </div>
    <div class="mcard mcard-green">
        <p class="mcard-label">Rejected Regions</p>
        <p class="mcard-val">{total_rejected}</p>
        <p class="mcard-sub">False positives filtered</p>
        <div class="mcard-icon">&#10004;</div>
    </div>
    <div class="mcard mcard-purple">
        <p class="mcard-label">Detection Rate</p>
        <p class="mcard-val">{detection_rate}<span style="font-size:1rem;font-weight:600;">%</span></p>
        <p class="mcard-sub">Proposals confirmed as potholes</p>
        <div class="mcard-icon">&#127919;</div>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """<div class="sec-head"><span class="sec-title">BATCH SUMMARY TABLE</span>
        <div class="sec-line"></div></div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="table-wrap">', unsafe_allow_html=True)
    st.dataframe(
        summary_df,
        hide_index=True,
        use_container_width=True,
        column_config=compact_summary_config(),
        height=min(340, 70 + 38 * len(summary_df)),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in results:
            zf.writestr(f"annotated_{item['filename']}", encode_jpg_bytes(item["annotated_bgr"]))
    zip_buffer.seek(0)
    st.download_button(
        label="⬇ Download All Annotated Images (.zip)",
        data=zip_buffer,
        file_name="annotated_batch_results.zip",
        mime="application/zip",
        use_container_width=True,
    )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)

    st.markdown(
        """<div class="sec-head"><span class="sec-title">IMAGE VIEWER</span>
        <div class="sec-line"></div></div>""",
        unsafe_allow_html=True,
    )

    nav_l, nav_m, nav_r = st.columns([1, 10, 1], vertical_alignment="center")
    with nav_l:
        if st.button("◀", key="gal_left", use_container_width=True):
            st.session_state["selected_idx"] = (st.session_state["selected_idx"] - 1) % len(results)
            st.rerun()
    with nav_m:
        sel_idx = st.session_state["selected_idx"]
        sel     = results[sel_idx]
        st.markdown(
            f"""
<div class="gallery-bar">
    <span class="gallery-fname">&#128196; {sel['filename']}</span>
    <span class="gallery-count">Image {sel_idx + 1} of {len(results)}</span>
</div>
""",
            unsafe_allow_html=True,
        )
    with nav_r:
        if st.button("▶", key="gal_right", use_container_width=True):
            st.session_state["selected_idx"] = (st.session_state["selected_idx"] + 1) % len(results)
            st.rerun()

    sel_idx       = st.session_state["selected_idx"]
    sel           = results[sel_idx]
    output_dir    = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = output_dir / f"annotated_{sel['filename']}"
    cv2.imwrite(str(selected_path), sel["annotated_bgr"])

    confirmed_n = int(sel["summary"]["potholes_confirmed"])
    rejected_n  = int(sel["summary"]["rejected_as_non_pothole"])

    if confirmed_n == 0:
        sev_html = '<span class="sev-badge sev-none">&#10003; No Potholes</span>'
    elif confirmed_n >= 4:
        sev_html = '<span class="sev-badge sev-high">&#9888; High Severity</span>'
    elif confirmed_n >= 2:
        sev_html = '<span class="sev-badge sev-medium">&#9678; Medium Severity</span>'
    else:
        sev_html = '<span class="sev-badge sev-low">&#9679; Low Severity</span>'

    col_orig, col_ann = st.columns(2, gap="medium")

    with col_orig:
        st.markdown(
            f"""
<div class="img-panel-wrap img-panel-original">
    <div class="img-panel-header">
        <span class="img-panel-tag">Original</span>
        <span class="img-panel-fname">{sel['filename']}</span>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.image(cv2.cvtColor(sel["input_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)

    with col_ann:
        st.markdown(
            f"""
<div class="img-panel-wrap img-panel-annotated">
    <div class="img-panel-header">
        <span class="img-panel-tag">Annotated</span>
        <span class="img-panel-fname">
            &#128308; {confirmed_n} confirmed &nbsp;&middot;&nbsp; &#9989; {rejected_n} rejected
        </span>
    </div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.image(cv2.cvtColor(sel["annotated_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
        st.markdown(f"<div style='margin-bottom:0.4rem;'>{sev_html}</div>", unsafe_allow_html=True)
        with open(selected_path, "rb") as f:
            st.download_button(
                label=f"⬇ Download annotated_{sel['filename']}",
                data=f,
                file_name=selected_path.name,
                mime="image/jpeg",
                use_container_width=True,
            )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — DETECTION CONFIDENCE
# ══════════════════════════════════════════════════════════════════════════════
with confidence_tab:
    sel_idx = st.session_state["selected_idx"]
    sel     = results[sel_idx]

    if sel["detections"]:
        df = build_detection_table(detections_to_rows(sel["detections"]), dcnn_threshold)
        conf_count = len(df[df["Decision"] == "POTHOLE"])
        rej_count  = len(df[df["Decision"] == "REJECTED"])

        high_count   = len(df[df["Severity"] == "High"])
        medium_count = len(df[df["Severity"] == "Medium"])
        low_count    = len(df[df["Severity"] == "Low"])

        st.markdown(
            f"""
<div class="sec-head">
    <span class="sec-title">CONFIDENCE ANALYSIS</span>
    <div class="sec-line"></div>
</div>
<div class="config-strip" style="margin-bottom:0.9rem;">
    <span class="cpill">&#128196; {sel['filename']}</span>
    <span class="cpill"><span class="cpill-dot" style="background:#e53e3e;"></span>{conf_count} confirmed</span>
    <span class="cpill"><span class="cpill-dot" style="background:#718096;"></span>{rej_count} rejected</span>
    <span class="cpill">Total: {len(df)} proposals</span>
    <span class="sev-badge sev-high" style="margin-left:auto;">{high_count} High</span>
    <span class="sev-badge sev-medium">{medium_count} Med</span>
    <span class="sev-badge sev-low">{low_count} Low</span>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="table-wrap">', unsafe_allow_html=True)
        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
            column_config=compact_detection_config(),
            height=min(380, 70 + 40 * len(df)),
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            f"""<div class="empty-state">
            <div class="empty-state-icon">&#10003;</div>
            <p class="empty-state-title">No detections found</p>
            <p class="empty-state-sub">No regions proposed for <strong>{sel['filename']}</strong> at current thresholds.<br>Try lowering the YOLO confidence slider.</p>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown(
        """<div class="sec-head"><span class="sec-title">ANNOTATED PREVIEW</span>
        <div class="sec-line"></div></div>""",
        unsafe_allow_html=True,
    )
    st.image(
        cv2.cvtColor(sel["annotated_bgr"], cv2.COLOR_BGR2RGB),
        caption=f"Annotated output — {sel['filename']}",
        use_container_width=True,
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — DATA TABLES
# ══════════════════════════════════════════════════════════════════════════════
with data_tab:
    sel_idx = st.session_state["selected_idx"]
    sel     = results[sel_idx]

    st.markdown(
        """<div class="sec-head"><span class="sec-title">BATCH SUMMARY</span>
        <div class="sec-line"></div></div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="table-wrap">', unsafe_allow_html=True)
    st.dataframe(
        summary_df,
        hide_index=True,
        use_container_width=True,
        column_config=compact_summary_config(),
        height=min(340, 70 + 38 * len(summary_df)),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='divider'></div>", unsafe_allow_html=True)
    st.markdown(
        f"""<div class="sec-head">
        <span class="sec-title">DETECTION DATA &mdash; {sel['filename']}</span>
        <div class="sec-line"></div></div>""",
        unsafe_allow_html=True,
    )

    if sel["detections"]:
        df = build_detection_table(detections_to_rows(sel["detections"]), dcnn_threshold)
        st.markdown('<div class="table-wrap">', unsafe_allow_html=True)
        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
            column_config=compact_detection_config(),
            height=min(380, 70 + 40 * len(df)),
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            f"""<div class="empty-state">
            <div class="empty-state-icon">&#10003;</div>
            <p class="empty-state-title">No detection data</p>
            <p class="empty-state-sub">No proposals for <strong>{sel['filename']}</strong> at current thresholds.</p>
            </div>""",
            unsafe_allow_html=True,
        )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="app-footer">
    <div class="footer-left">
        <div class="footer-logo">🛣️</div>
        <span>
            <span class="footer-product">Pothole Detection Studio</span>
            <span class="footer-version">v1.0</span>
        </span>
    </div>
    <div class="footer-center">
        <span class="footer-tag">&#9889; YOLOv11</span>
        <span class="footer-tag">&#129504; ResNet18 DCNN</span>
        <span class="footer-tag">&#127979; PyTorch</span>
        <span class="footer-tag">&#9989; Multimodal Pipeline</span>
    </div>
    <div class="footer-right">For demonstration purposes &nbsp;&middot;&nbsp; Results subject to model thresholds</div>
</div>
""",
    unsafe_allow_html=True,
)
