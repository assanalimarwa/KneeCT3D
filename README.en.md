# KneeCT3D — Knee CT → 3D Reconstruction

Nazarbayev University · Satbayev University

A web app that takes a knee CT scan (DICOM, ZIP, NRRD or NIfTI) and builds 3D models of the **femur, tibia,
fibula and patella** with a Vision Transformer–based segmentation network (SwinUNETR). Results are shown in a
four-up viewer (axial, sagittal and coronal CT slices + 3D model) and can be downloaded as STL, GLB and NRRD.

> Research prototype. Not a medical device and not intended for diagnosis.

The full documentation is in Russian: [README.md](README.md). This page is a short summary.

## Quick start (Windows)

1. Install **Python 3.11** from https://www.python.org/downloads/ (tick *“Add python.exe to PATH”*).
2. Download the project: https://github.com/assanalimarwa/KneeCT3D/archive/refs/heads/release-v1.0.zip
   and unpack it to a short path such as `C:\KneeCT3D` (or `git clone -b release-v1.0 https://github.com/assanalimarwa/KneeCT3D.git`).
3. Double-click **`setup.bat`** once (needs internet, ~10–20 min). It creates `.venv`, installs PyTorch
   (CUDA if an NVIDIA GPU is present, otherwise CPU) and the packages, and downloads the model
   (`model/best.pt`, 256 MB) from the [v1.0 release](https://github.com/assanalimarwa/KneeCT3D/releases/tag/v1.0),
   checking its SHA-256.
4. Double-click **`start.bat`**; the browser opens **http://127.0.0.1:8000**. Keep the window open while using the app.

Linux / macOS: `./setup.sh` then `./start.sh` (Python 3.11 or 3.12).

## Using the app

Choose a DICOM folder (or a `.zip` / `.nrrd` / `.nii.gz`) → **Build 3D model** → explore the result:

- **Slice views:** wheel scrolls, left drag uses the active tool (crosshair, window/level, pan, zoom, length),
  right drag zooms, middle drag pans; clicking with the crosshair moves the other views to that point.
- **3D view:** left drag rotates, wheel zooms; front/side/back views, auto-rotate, X-ray, slices in 3D, screenshot.
- **Bones:** show/hide each bone (3D and slices), volumes in mL, overlay fill/outline/opacity.
- **Downloads:** STL per bone (LPS, mm — aligned with the CT in 3D Slicer), `knee.glb`, `segmentation.nrrd`, or all as ZIP.

## Model

SwinUNETR, 5 classes, 1 mm isotropic input, HU window [-500, 1500], sliding window 128³. Trained on 107 manually
annotated legs, patient-level split 83 / 12 / 12. Test set (12 legs):

| Bone | Dice | HD95 |
|---|---|---|
| Femur | 0.933 | 1.2 mm |
| Tibia | 0.927 | 1.3 mm |
| Fibula | 0.952 | 1.0 mm |
| Patella | 0.938 | 1.7 mm |

## Command line and API

```bash
.venv\Scripts\python -m knee.inference "D:\path\to\DICOM_folder" --ckpt model\best.pt --out result
```

REST API: `POST /api/reconstruct`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/files/{name}`,
`GET /api/jobs/{id}/download`, `GET /api/jobs/{id}/slice/{axial|coronal|sagittal}/{index}`;
interactive docs at http://127.0.0.1:8000/docs.

Mesh smoothing, retraining, network access and troubleshooting: see [README.md](README.md).
