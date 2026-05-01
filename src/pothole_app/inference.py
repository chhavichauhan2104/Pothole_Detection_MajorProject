from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import transforms
from ultralytics import YOLO


@dataclass
class DetectionResult:
    box: Tuple[int, int, int, int]
    yolo_confidence: float
    dcnn_pothole_score: float
    label: str


def _build_transform(input_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
        ]
    )


def _clip_box(x1: int, y1: int, x2: int, y2: int, w: int, h: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(1, min(x2, w))
    y2 = max(1, min(y2, h))
    return x1, y1, x2, y2


def run_multimodal_inference(
    image_bgr: np.ndarray,
    yolo_model: YOLO,
    dcnn_model: nn.Module,
    device: torch.device,
    dcnn_input_size: int,
    yolo_confidence_threshold: float,
    dcnn_pothole_threshold: float,
    class_names: Sequence[str] = ("non_pothole", "pothole"),
    pothole_class_index: int = 1,
) -> Tuple[np.ndarray, List[DetectionResult], Dict[str, int]]:
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")

    image = image_bgr.copy()
    h, w = image.shape[:2]
    transform = _build_transform(dcnn_input_size)

    yolo_results = yolo_model.predict(
        source=image,
        conf=yolo_confidence_threshold,
        device=str(device),
        verbose=False,
    )

    detections: List[DetectionResult] = []
    result = yolo_results[0]

    if result.boxes is None or len(result.boxes) == 0:
        summary = {"yolo_boxes": 0, "potholes_confirmed": 0, "rejected_as_non_pothole": 0}
        return image, detections, summary

    boxes_xyxy = result.boxes.xyxy.detach().cpu().numpy()
    confs = result.boxes.conf.detach().cpu().numpy()

    for raw_box, yolo_conf in zip(boxes_xyxy, confs):
        x1, y1, x2, y2 = map(int, raw_box)
        x1, y1, x2, y2 = _clip_box(x1, y1, x2, y2, w, h)

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        inp = transform(crop).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = dcnn_model(inp)
            probs = torch.softmax(logits, dim=1)[0]
            pothole_score = float(probs[pothole_class_index].item())

        label = class_names[pothole_class_index] if pothole_score >= dcnn_pothole_threshold else class_names[0]

        color = (46, 204, 113) if label == class_names[pothole_class_index] else (231, 76, 60)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            image,
            f"{label}: {pothole_score:.2f} | yolo: {float(yolo_conf):.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        detections.append(
            DetectionResult(
                box=(x1, y1, x2, y2),
                yolo_confidence=float(yolo_conf),
                dcnn_pothole_score=pothole_score,
                label=label,
            )
        )

    pothole_label = class_names[pothole_class_index]
    potholes_confirmed = sum(1 for d in detections if d.label == pothole_label)
    summary = {
        "yolo_boxes": len(detections),
        "potholes_confirmed": potholes_confirmed,
        "rejected_as_non_pothole": len(detections) - potholes_confirmed,
    }

    return image, detections, summary


def detections_to_rows(detections: Sequence[DetectionResult]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for idx, detection in enumerate(detections, start=1):
        data = asdict(detection)
        data["id"] = idx
        rows.append(data)
    return rows
