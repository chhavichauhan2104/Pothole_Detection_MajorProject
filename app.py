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


st.set_page_config(page_title="Pothole Detection Studio", page_icon="🛣️", layout="wide")


def build_detection_table(rows: list[dict], dcnn_threshold: float) -> pd.DataFrame:
    data = []
    for row in rows:
        x1, y1, x2, y2 = row["box"]
        score = float(row["dcnn_pothole_score"])
        data.append(
            {
                "ID": int(row["id"]),
                "Decision": "POTHOLE" if score >= dcnn_threshold else "REJECTED",
                "Label": row["label"],
                "YOLO": float(row["yolo_confidence"]),
                "DCNN": score,
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            }
        )
    return pd.DataFrame(data)


def build_batch_summary(results: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Image": item["filename"],
                "YOLO Boxes": int(item["summary"]["yolo_boxes"]),
                "Confirmed": int(item["summary"]["potholes_confirmed"]),
                "Rejected": int(item["summary"]["rejected_as_non_pothole"]),
            }
            for item in results
        ]
    )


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
    }


def compact_detection_config() -> dict:
    return {
        "ID": st.column_config.NumberColumn(width="small", format="%d"),
        "Decision": st.column_config.TextColumn(width="small"),
        "Label": st.column_config.TextColumn(width="small"),
        "YOLO": st.column_config.NumberColumn(width="small", format="%.3f"),
        "DCNN": st.column_config.NumberColumn(width="small", format="%.3f"),
        "x1": st.column_config.NumberColumn(width="small", format="%d"),
        "y1": st.column_config.NumberColumn(width="small", format="%d"),
        "x2": st.column_config.NumberColumn(width="small", format="%d"),
        "y2": st.column_config.NumberColumn(width="small", format="%d"),
    }


st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif;
    color: #13273d;
}

:root {
    color-scheme: light !important;
}

html,
body {
    background: #f5f9ff !important;
}

.stApp {
    background:
        radial-gradient(circle at 10% 10%, rgba(255, 172, 91, 0.22) 0%, rgba(255, 172, 91, 0) 36%),
        radial-gradient(circle at 88% 14%, rgba(54, 165, 177, 0.2) 0%, rgba(54, 165, 177, 0) 45%),
        linear-gradient(145deg, #f5f9ff 0%, #e8f2ff 58%, #d8e9ff 100%);
}

[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main,
section.main,
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
[data-testid="stSidebar"],
[data-testid="stHeader"],
[data-testid="stToolbar"],
header {
    background: transparent !important;
}

[data-testid="stSidebar"] *,
[data-testid="stMarkdownContainer"] *,
[data-testid="stHeadingWithActionElements"],
[data-testid="stCaptionContainer"],
[data-testid="stFileUploaderDropzone"] *,
[data-testid="stDataFrame"] {
    color: #13273d;
}

h1, h2, h3, h4, h5, h6, p, label {
    color: #13273d !important;
}

.block-container {
    padding-top: 1rem;
    padding-bottom: 2rem;
}

.hero-card {
    border-radius: 18px;
    padding: 1.05rem 1.1rem;
    background: linear-gradient(120deg, #0e3f6d 0%, #1b7da0 50%, #ff8d4d 100%);
    color: #ffffff;
    box-shadow: 0 16px 32px rgba(12, 25, 44, 0.25);
    border: 1px solid rgba(255, 255, 255, 0.16);
    margin-bottom: 0.9rem;
}

.hero-head {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}

.hero-title {
    margin: 0;
    font-size: clamp(1.3rem, 2.6vw, 1.95rem);
    line-height: 1.15;
    color: #ffffff !important;
}

.hero-sub {
    margin: 0.35rem 0 0 0;
    opacity: 0.95;
    font-size: 0.98rem;
    color: #ffffff !important;
}

.info-dot {
    position: relative;
    width: 26px;
    height: 26px;
    min-width: 26px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(255, 255, 255, 0.2);
    border: 1px solid rgba(255, 255, 255, 0.5);
    color: #ffffff;
    font-weight: 700;
    cursor: help;
}

.info-dot:hover::after {
    content: attr(data-tip);
    position: absolute;
    top: 35px;
    left: 0;
    width: 290px;
    max-width: 74vw;
    background: #ffffff;
    color: #13273d;
    border-radius: 10px;
    padding: 0.55rem 0.65rem;
    border: 1px solid rgba(19, 39, 61, 0.16);
    box-shadow: 0 8px 20px rgba(9, 20, 33, 0.18);
    z-index: 999;
    font-size: 0.84rem;
    line-height: 1.35;
}

.soft-card {
    border-radius: 14px;
    padding: 0.7rem 0.8rem;
    background: rgba(255, 255, 255, 0.74);
    border: 1px solid rgba(27, 90, 130, 0.15);
    color: #13273d;
}

.metric {
    border-radius: 14px;
    padding: 0.75rem 0.82rem;
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid rgba(27, 90, 130, 0.18);
    color: #122b42;
}

.chip {
    display: inline-block;
    margin-right: 0.3rem;
    margin-bottom: 0.26rem;
    border-radius: 999px;
    padding: 0.2rem 0.56rem;
    background: rgba(242, 248, 255, 0.96);
    border: 1px solid rgba(27, 90, 130, 0.24);
    color: #13314d;
    font-size: 0.8rem;
}

.table-shell {
    border-radius: 14px;
    padding: 0.4rem;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid rgba(27, 90, 130, 0.18);
}

[data-baseweb="tab-list"] {
    gap: 0.4rem;
}

[data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 0.5rem 0.8rem;
}

.stButton > button,
[data-testid="stDownloadButton"] > button {
    border-radius: 12px !important;
    background: linear-gradient(130deg, #1b70b1 0%, #2b92b8 50%, #ff8b48 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    box-shadow: 0 6px 12px rgba(15, 37, 58, 0.2) !important;
}

.stButton > button *,
[data-testid="stDownloadButton"] > button * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

.stButton > button:hover,
[data-testid="stDownloadButton"] > button:hover {
    filter: brightness(1.07);
}

/* Compact data tables with explicit black borders on headers and all cells. */
[data-testid="stDataFrame"] [role="grid"] {
    background: #ffffff !important;
    color: #000000 !important;
    border: 1px solid #000000 !important;
}

[data-testid="stDataFrame"] [role="columnheader"],
[data-testid="stDataFrame"] [role="gridcell"] {
    border-right: 1px solid #000000 !important;
    border-bottom: 1px solid #000000 !important;
    color: #000000 !important;
    background: #ffffff !important;
}

[data-testid="stDataFrame"] [role="columnheader"] {
    font-weight: 700 !important;
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero-card">
    <div class="hero-head">
        <div class="info-dot" data-tip="This app runs a two-stage pothole pipeline. Upload multiple images, run batch inference, navigate through image results with arrows, and download single or ZIP annotated outputs.">i</div>
        <h1 class="hero-title">Pothole Detection Studio</h1>
    </div>
    <p class="hero-sub">End-to-end multimodal detection with a compact dashboard layout and batch image workflow.</p>
</div>
""",
    unsafe_allow_html=True,
)

config = load_config()


@st.cache_resource(show_spinner=False)
def get_models(yolo_path: str, dcnn_path: str):
    return load_models(Path(yolo_path), Path(dcnn_path))


with st.sidebar:
    st.header("Runtime Controls")
    yolo_model_path = st.text_input("YOLO model path", value=str(config.yolo_model_path))
    dcnn_model_path = st.text_input("DCNN model path", value=str(config.dcnn_model_path))

    yolo_conf = st.slider("YOLO proposal confidence", 0.01, 0.95, float(config.default_yolo_confidence), 0.01)
    dcnn_threshold = st.slider("DCNN pothole confirmation threshold", 0.05, 0.95, float(config.default_dcnn_threshold), 0.01)

    auto_rerun = st.checkbox("Auto-run when controls change", value=True)
    run_now = st.button("Run Detection", type="primary", use_container_width=True)
    st.caption("Class mapping: index 0 = non_pothole, index 1 = pothole")

try:
    yolo_model, dcnn_model, device = get_models(yolo_model_path, dcnn_model_path)
    st.success(f"Models loaded on device: {device}")
except Exception as exc:
    st.error("Could not load model weights. Check configured model paths.")
    st.exception(exc)
    st.stop()

input_mode = st.radio("Input Type", ["Images", "Video"], horizontal=True)

if input_mode == "Video":
    uploaded_video = st.file_uploader(
        "Upload a road video",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        accept_multiple_files=False,
        key="video_uploader",
    )

    if not uploaded_video:
        st.info("Upload a video to run end-to-end detection.")
        st.stop()

    st.markdown(
        f"""
<div class="soft-card">
    <span class="chip">Mode: Video</span>
    <span class="chip">YOLO ≥ {yolo_conf:.2f}</span>
    <span class="chip">DCNN ≥ {dcnn_threshold:.2f}</span>
    <span class="chip">Device: {device}</span>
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
            st.error("Could not open uploaded video. Try mp4 or mov format.")
            st.stop()

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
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

        progress = st.progress(0.0)
        status = st.empty()

        frame_idx = 0
        total_yolo = 0
        total_confirmed = 0
        total_rejected = 0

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

            total_yolo += int(frame_summary["yolo_boxes"])
            total_confirmed += int(frame_summary["potholes_confirmed"])
            total_rejected += int(frame_summary["rejected_as_non_pothole"])

            frame_idx += 1
            progress.progress(min(frame_idx / total_frames, 1.0))
            status.info(f"Processing frame {frame_idx}/{total_frames}")

        cap.release()
        writer.release()
        progress.empty()
        status.empty()

        st.session_state["video_result"] = {
            "output_video_path": str(out_video_path),
            "input_video_name": uploaded_video.name,
            "frames": frame_idx,
            "total_yolo": total_yolo,
            "total_confirmed": total_confirmed,
            "total_rejected": total_rejected,
        }
        st.session_state["latest_video_signature"] = video_signature

    if "video_result" not in st.session_state:
        st.info("Run detection to generate annotated output video.")
        st.stop()

    vr = st.session_state["video_result"]

    st.subheader("Video Detection Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"<div class='metric'><b>Input Video</b><br>{vr['input_video_name']}</div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric'><b>Frames Processed</b><br>{vr['frames']}</div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric'><b>Total Confirmed</b><br>{vr['total_confirmed']}</div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='metric'><b>Total Rejected</b><br>{vr['total_rejected']}</div>", unsafe_allow_html=True)

    st.subheader("Annotated Video")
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

uploaded_files = st.file_uploader(
    "Upload one or more road images",
    type=["jpg", "jpeg", "png", "bmp", "webp"],
    accept_multiple_files=True,
)

if not uploaded_files:
    st.info("Upload one or more images to run batch detection.")
    st.stop()

st.markdown(
    f"""
<div class="soft-card">
    <span class="chip">Mode: Images</span>
    <span class="chip">Images: {len(uploaded_files)}</span>
    <span class="chip">YOLO ≥ {yolo_conf:.2f}</span>
    <span class="chip">DCNN ≥ {dcnn_threshold:.2f}</span>
    <span class="chip">Device: {device}</span>
</div>
""",
    unsafe_allow_html=True,
)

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
    progress = st.progress(0.0)
    status = st.empty()
    total = len(uploaded_files)

    for idx, uploaded in enumerate(uploaded_files, start=1):
        status.info(f"Running inference for {uploaded.name} ({idx}/{total})")
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        input_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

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
                "filename": uploaded.name,
                "input_bgr": input_bgr,
                "annotated_bgr": annotated_bgr,
                "detections": detections,
                "summary": summary,
            }
        )
        progress.progress(idx / total)

    progress.empty()
    status.empty()
    st.session_state["latest_results"] = results
    st.session_state["latest_signature"] = input_signature

if "latest_results" not in st.session_state:
    st.info("Run batch detection to view results.")
    st.stop()

results = st.session_state["latest_results"]
if not results:
    st.error("No valid images were decoded.")
    st.stop()

if "selected_idx" not in st.session_state:
    st.session_state["selected_idx"] = 0
if st.session_state["selected_idx"] >= len(results):
    st.session_state["selected_idx"] = 0

selected = results[st.session_state["selected_idx"]]
summary_df = build_batch_summary(results)

main_tab, confidence_tab, data_tab = st.tabs(["Batch Overview", "Image Confidence", "Data Tables"])

with main_tab:
    total_boxes = int(summary_df["YOLO Boxes"].sum())
    total_confirmed = int(summary_df["Confirmed"].sum())
    total_rejected = int(summary_df["Rejected"].sum())

    m1, m2, m3 = st.columns(3)
    m1.markdown(f"<div class='metric'><b>Total YOLO Boxes</b><br>{total_boxes}</div>", unsafe_allow_html=True)
    m2.markdown(f"<div class='metric'><b>Total Confirmed</b><br>{total_confirmed}</div>", unsafe_allow_html=True)
    m3.markdown(f"<div class='metric'><b>Total Rejected</b><br>{total_rejected}</div>", unsafe_allow_html=True)

    st.subheader("Batch Summary")
    st.markdown("<div class='table-shell'>", unsafe_allow_html=True)
    st.dataframe(
        summary_df,
        hide_index=True,
        use_container_width=True,
        column_config=compact_summary_config(),
        height=min(320, 70 + 35 * len(summary_df)),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in results:
            zf.writestr(f"annotated_{item['filename']}", encode_jpg_bytes(item["annotated_bgr"]))
    zip_buffer.seek(0)
    st.download_button(
        label="Download All Annotated Images (.zip)",
        data=zip_buffer,
        file_name="annotated_batch_results.zip",
        mime="application/zip",
    )

    nav_left, nav_mid, nav_right = st.columns([1, 8, 1], vertical_alignment="center")
    with nav_left:
        if st.button("◀", key="gallery_left", use_container_width=True):
            st.session_state["selected_idx"] = (st.session_state["selected_idx"] - 1) % len(results)
            st.rerun()
    with nav_mid:
        selected = results[st.session_state["selected_idx"]]
        st.markdown(
            f"<div class='soft-card' style='text-align:center;'><b>{st.session_state['selected_idx'] + 1}/{len(results)}</b> - {selected['filename']}</div>",
            unsafe_allow_html=True,
        )
    with nav_right:
        if st.button("▶", key="gallery_right", use_container_width=True):
            st.session_state["selected_idx"] = (st.session_state["selected_idx"] + 1) % len(results)
            st.rerun()

    selected = results[st.session_state["selected_idx"]]
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = output_dir / f"annotated_{selected['filename']}"
    cv2.imwrite(str(selected_path), selected["annotated_bgr"])

    left, right = st.columns(2)
    with left:
        st.subheader(f"Original - {selected['filename']}")
        st.image(cv2.cvtColor(selected["input_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
    with right:
        st.subheader("Annotated")
        st.image(cv2.cvtColor(selected["annotated_bgr"], cv2.COLOR_BGR2RGB), use_container_width=True)
        with open(selected_path, "rb") as f:
            st.download_button(
                label=f"⬇ Download {selected_path.name}",
                data=f,
                file_name=selected_path.name,
                mime="image/jpeg",
                use_container_width=True,
            )

with confidence_tab:
    selected = results[st.session_state["selected_idx"]]
    st.subheader(f"Confidence Table - {selected['filename']}")
    if selected["detections"]:
        df = build_detection_table(detections_to_rows(selected["detections"]), dcnn_threshold)
        st.markdown("<div class='table-shell'>", unsafe_allow_html=True)
        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
            column_config=compact_detection_config(),
            height=min(340, 70 + 35 * len(df)),
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("No detections for selected image.")

with data_tab:
    selected = results[st.session_state["selected_idx"]]
    st.subheader("Batch Data")
    st.markdown("<div class='table-shell'>", unsafe_allow_html=True)
    st.dataframe(
        summary_df,
        hide_index=True,
        use_container_width=True,
        column_config=compact_summary_config(),
        height=min(320, 70 + 35 * len(summary_df)),
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader(f"Detection Data - {selected['filename']}")
    if selected["detections"]:
        df = build_detection_table(detections_to_rows(selected["detections"]), dcnn_threshold)
        st.markdown("<div class='table-shell'>", unsafe_allow_html=True)
        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True,
            column_config=compact_detection_config(),
            height=min(340, 70 + 35 * len(df)),
        )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("No detection rows for selected image.")
