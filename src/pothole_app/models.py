from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models
from ultralytics import YOLO


def resolve_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response, open(destination, "wb") as out_file:
        shutil.copyfileobj(response, out_file)


def _ensure_model_file(model_path: Path, model_url_env_var: str, model_name: str) -> None:
    if model_path.exists():
        return

    model_url = os.getenv(model_url_env_var, "").strip()
    if not model_url:
        return

    print(f"[INFO] Downloading {model_name} from {model_url_env_var} to {model_path}")
    _download_file(model_url, model_path)
    print(f"[INFO] {model_name} downloaded successfully.")


def load_yolo_model(model_path: Path) -> YOLO:
    _ensure_model_file(model_path, "YOLO_MODEL_URL", "YOLO model")

    if model_path.exists():
        return YOLO(str(model_path))

    # Fallback keeps the app runnable while users copy their custom weights.
    print(f"[WARN] YOLO model not found at {model_path}. Falling back to yolo11n.pt")
    return YOLO("yolo11n.pt")


def load_dcnn_model(model_path: Path, device: torch.device) -> nn.Module:
    _ensure_model_file(model_path, "DCNN_MODEL_URL", "DCNN model")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)

    if not model_path.exists():
        # Fallback keeps the two-stage pipeline executable for demo purposes.
        print(f"[WARN] DCNN model not found at {model_path}. Creating bootstrap weights.")
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), str(model_path))

    state_dict = torch.load(str(model_path), map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_models(yolo_model_path: Path, dcnn_model_path: Path) -> Tuple[YOLO, nn.Module, torch.device]:
    device = resolve_device()
    yolo = load_yolo_model(yolo_model_path)
    dcnn = load_dcnn_model(dcnn_model_path, device)
    return yolo, dcnn, device
