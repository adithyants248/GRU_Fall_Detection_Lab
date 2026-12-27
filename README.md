# GRU Fall Detection Lab

A standalone development workspace for the YOLO pose + 20-feature temporal preprocessing + GRU fall-prediction pipeline. This repository is intentionally separate from the full application (API, Flutter dashboard, caregiver and hospital simulation).

## Requirements

- Python 3.12 recommended
- A webcam for live inference, or a local video file for replay
- The runtime artifacts in `artifacts/` and `models/`

## Setup (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Keras is configured by the inference code to use the PyTorch backend unless `KERAS_BACKEND` is already set in the environment.

## Validate packaged runtime artifacts

```powershell
python -m scripts.validate_runtime_artifacts
```

This checks the model file, scaler, training medians, threshold and YOLO weights. It does **not** establish live detection accuracy or reproduce the original training-data parity test. The original Colab notebook, feature CSV and train/validation/test arrays are not included in this standalone repository.

## Run the GRU pipeline

Webcam:

```powershell
python -m scripts.run_gru_pipeline --device cpu
```

Video file:

```powershell
python -m scripts.run_gru_pipeline --source path\to\video.mp4 --device cpu
```

Press `q` to quit and `r` to reset the current inference state. First-person selection is the default. Tracked-person selection requires the optional tracking module, which is not included in this minimal workspace.

## Project development milestones

- `v0.1-yolo-pose`: stable YOLO pose extraction
- `v0.2-feature-extraction`: all 20 features verified
- `v0.3-temporal-processing`: 60-frame preprocessing verified
- `v0.4-gru-inference`: valid GRU probability output
- `v0.5-fall-verification`: post-fall verification tested
- `v0.6-false-positive-testing`: non-fall activities evaluated
- `v1.0-standalone-pipeline`: integrated standalone pipeline

Create each Git tag only after its milestone has been tested and committed.

## Important limitations

- A valid model probability is not proof of real-world fall-detection accuracy.
- The 0.30 threshold and post-fall motion limits require evaluation on representative videos.
- This standalone pipeline prints local events only; it does not send caregiver notifications or contact hospitals.
- The original full-project validation script `scripts/validate_gru_artifacts.py` requires the original `colab_reference/` training materials, which are intentionally not copied here.
