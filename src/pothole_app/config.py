from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    yolo_model_path: Path
    dcnn_model_path: Path
    dcnn_input_size: int
    dcnn_pothole_class_index: int
    default_yolo_confidence: float
    default_dcnn_threshold: float


load_dotenv()


def load_config() -> AppConfig:
    return AppConfig(
        yolo_model_path=Path(os.getenv("YOLO_MODEL_PATH", "models/yolo_best.pt")),
        dcnn_model_path=Path(os.getenv("DCNN_MODEL_PATH", "models/dcnn_resnet18_finetuned.pth")),
        dcnn_input_size=int(os.getenv("DCNN_INPUT_SIZE", "224")),
        dcnn_pothole_class_index=int(os.getenv("DCNN_POTHOLE_CLASS_INDEX", "1")),
        default_yolo_confidence=float(os.getenv("DEFAULT_YOLO_CONFIDENCE", "0.25")),
        default_dcnn_threshold=float(os.getenv("DEFAULT_DCNN_THRESHOLD", "0.5")),
    )
