# Deployment Guide (Public)

This guide provides copy-paste steps to deploy your Streamlit pothole detection app publicly.

## 1) Pre-deployment checks

### Model size check (GitHub limit awareness)

Current model sizes in `models/`:

- `dcnn_resnet18_finetuned.pth` = 44,789,771 bytes (~42.7 MB)
- `dcnn_resnet18_weighted.pth` = 44,789,643 bytes (~42.7 MB)
- `yolo_best.pt` = 5,475,674 bytes (~5.2 MB)

Notes:

- GitHub regular file hard limit is 100 MB per file.
- Your listed model files are below 100 MB.
- If models grow larger later, use Git LFS or remote model URLs.

## 2) Model strategy in cloud

App supports two model-loading methods:

1. Local file paths
- `YOLO_MODEL_PATH`
- `DCNN_MODEL_PATH`

2. Auto-download if missing (recommended for many cloud setups)
- `YOLO_MODEL_URL`
- `DCNN_MODEL_URL`

If local files are absent and URL vars are set, app downloads models automatically at startup.

## 3) Deploy on Streamlit Community Cloud (quickest)

1. Push repository to GitHub.
2. Open Streamlit Community Cloud.
3. Click **New app** and select repo + branch.
4. Set main file to `app.py`.
5. In app settings/secrets or environment config, set:
   - `YOLO_MODEL_PATH=models/yolo_best.pt`
   - `DCNN_MODEL_PATH=models/dcnn_resnet18_finetuned.pth`
   - optional `YOLO_MODEL_URL` and `DCNN_MODEL_URL`
6. Deploy.

## 4) Deploy on Render (Docker)

Project already includes `Dockerfile` and `render.yaml`.

1. Push repository to GitHub.
2. In Render: **New +** -> **Blueprint**.
3. Select your repo.
4. Confirm service from `render.yaml` and deploy.
5. Set environment variables in Render dashboard if needed:
   - `YOLO_MODEL_PATH`
   - `DCNN_MODEL_PATH`
   - optional `YOLO_MODEL_URL`
   - optional `DCNN_MODEL_URL`

## 5) Local production-like run (Docker)

```powershell
docker build -t pothole-app .
docker run -p 8501:8501 --env YOLO_MODEL_PATH=models/yolo_best.pt --env DCNN_MODEL_PATH=models/dcnn_resnet18_finetuned.pth pothole-app
```

If using remote model URLs:

```powershell
docker run -p 8501:8501 --env YOLO_MODEL_URL="https://.../yolo_best.pt" --env DCNN_MODEL_URL="https://.../dcnn_resnet18_finetuned.pth" pothole-app
```

## 6) Post-deployment verification checklist

1. Open public URL and verify homepage loads.
2. Test image mode:
   - upload 2-3 images
   - run detection
   - verify annotated image download
3. Test video mode:
   - upload short video
   - verify annotated output video playback
   - verify video download
4. Confirm model logs show either local load or URL download success.
