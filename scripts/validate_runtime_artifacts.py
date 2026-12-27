"""Validate the standalone runtime artifacts without the original training dataset."""
import json
import zipfile

import joblib
import numpy as np

from src.core.fall_detection.model_schema import ArtifactPaths, FEATURE_NAMES


def main():
    paths = ArtifactPaths()
    required = {
        "GRU model": paths.model,
        "scaler": paths.scaler,
        "training medians": paths.medians,
        "threshold": paths.threshold,
        "YOLO pose weights": paths.pose,
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.is_file()]
    if missing:
        raise SystemExit("Missing runtime artifacts:\n" + "\n".join(missing))

    scaler = joblib.load(paths.scaler)
    medians = joblib.load(paths.medians)
    if getattr(scaler, "n_features_in_", None) != len(FEATURE_NAMES):
        raise SystemExit("Scaler does not contain the expected 20 features.")
    if tuple(getattr(scaler, "feature_names_in_", ())) != FEATURE_NAMES:
        raise SystemExit("Scaler feature names/order do not match the model schema.")
    if tuple(getattr(medians, "index", ())) != FEATURE_NAMES:
        raise SystemExit("Training medians do not match the canonical feature order.")
    if not np.isfinite(np.asarray(medians, dtype=float)).all():
        raise SystemExit("Training medians contain non-finite values.")
    threshold = float(paths.threshold.read_text(encoding="utf-8").strip())
    if threshold != 0.30:
        raise SystemExit(f"Expected threshold 0.30, found {threshold}.")
    with zipfile.ZipFile(paths.model) as archive:
        config = json.loads(archive.read("config.json"))
    batch_shape = config["config"]["layers"][0]["config"]["batch_shape"]
    if batch_shape != [None, 60, 20]:
        raise SystemExit(f"Unexpected GRU input shape: {batch_shape}")

    print(json.dumps({
        "status": "runtime artifacts valid",
        "model_input": batch_shape,
        "feature_count": len(FEATURE_NAMES),
        "window_size": 60,
        "threshold": threshold,
        "artifacts": {name: str(path) for name, path in required.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
