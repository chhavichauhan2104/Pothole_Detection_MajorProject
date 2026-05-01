# Pothole Detection Major Project (End-to-End)

This project is now structured as a full end-to-end multimodal application:

1. Model 1 (YOLO): detects pothole candidate regions.
2. Model 2 (DCNN ResNet18): validates each crop as pothole or non-pothole.
3. Streamlit UI: upload an image, run inference, visualize detections, and download output.

## Project Structure

```text
Pothole_Detection_MajorProject/
  app.py
  requirements.txt
  .env.example
  README.md
  PotholeDetection.ipynb
  potholedetection.py
  models/
    yolo_best.pt
    dcnn_resnet18_finetuned.pth
  outputs/
  src/
    pothole_app/
      __init__.py
      config.py
      models.py
      inference.py
```

## 1) Create and activate virtual environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

## 2) Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

## 3) Configure model paths

Copy `.env.example` to `.env` and update model paths if needed.

Expected model artifacts:

- `models/yolo_best.pt` (your trained YOLO pothole detector)
- `models/dcnn_resnet18_finetuned.pth` (your trained ResNet18 classifier)

If these files are missing, the app still starts in bootstrap mode:

- YOLO falls back to `yolo11n.pt`
- DCNN creates a temporary untrained 2-class ResNet18 weights file at the configured path

For accurate pothole results, replace bootstrap weights with your trained files.

## 4) Run the app

```powershell
streamlit run app.py
```

## How inference works

1. YOLO generates bounding boxes for potential potholes.
2. Each box is cropped from the input image.
3. DCNN classifies crop: `pothole` or `non_pothole`.
4. Green box = confirmed pothole, red box = rejected candidate.

## Notes

- Your original notebook export file (`potholedetection.py`) is preserved.
- UI thresholds are adjustable from sidebar:
  - YOLO confidence threshold
  - DCNN pothole decision threshold
- Annotated outputs are also saved under `outputs/`.

## Public Deployment

### Option A: Streamlit Community Cloud (fastest)

1. Push this project to a GitHub repository.
2. Open Streamlit Community Cloud and choose **New app**.
3. Select your repo, branch, and set main file path to `app.py`.
4. Deploy.

Your app becomes publicly accessible via a Streamlit URL.

### Option B: Render (Docker, public URL)

This repo includes:

- `Dockerfile`
- `render.yaml`

Steps:

1. Push code to GitHub.
2. In Render, choose **New +** -> **Blueprint**.
3. Connect the GitHub repo and deploy.
4. Render provisions a public URL automatically.

### Important for real model accuracy in cloud

To get true pothole predictions (not bootstrap fallback), ensure these model files are available to deployment:

- `models/yolo_best.pt`
- `models/dcnn_resnet18_finetuned.pth`

If your model files are too large for regular Git, use Git LFS or host model files remotely and download them at startup.

For full copy-paste deployment instructions, see `DEPLOYMENT.md`.
