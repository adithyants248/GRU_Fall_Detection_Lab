"""Train the existing GRU architecture on transition-labelled windows.

Reads X/y arrays produced by scripts/build_transition_dataset.py.
Writes to a NEW artifact directory; never overwrites live model artifacts.
"""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, GRU, Dropout, Dense, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

BASE = Path("/content/drive/MyDrive/fall_detection_project")
DATA = BASE / "temporal_dataset/UR_transition"
OUT = BASE / "models/transition_candidate"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
tf.keras.utils.set_random_seed(SEED)

def load_split(name):
    return (np.load(DATA / f"X_{name}.npy"),
            np.load(DATA / f"y_{name}.npy"))

def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    if X_train.ndim != 3 or X_train.shape[1:] != (60, 20):
        raise ValueError(f"Expected training input (N,60,20), got {X_train.shape}")
    for name, X, y in [("val", X_val, y_val), ("test", X_test, y_test)]:
        if X.shape[1:] != (60, 20) or len(X) != len(y):
            raise ValueError(f"Invalid {name} arrays: X={X.shape}, y={y.shape}")
    if any(len(np.unique(y)) != 2 for y in (y_train, y_val, y_test)):
        raise ValueError("Every split must contain both classes.")

    classes = np.array([0, 1])
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = {int(k): float(v) for k, v in zip(classes, weights)}

    model = Sequential([
        Input(shape=(60, 20)),
        GRU(64, return_sequences=True),
        Dropout(0.30),
        GRU(32),
        Dropout(0.30),
        Dense(32, activation="relu"),
        BatchNormalization(),
        Dropout(0.20),
        Dense(1, activation="sigmoid")
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")]
    )
    candidate = OUT / "ur_gru_transition_candidate.keras"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        ModelCheckpoint(candidate, monitor="val_loss", save_best_only=True)
    ]
    history = model.fit(
        X_train, y_train, validation_data=(X_val, y_val),
        epochs=50, batch_size=16, class_weight=class_weights,
        callbacks=callbacks, verbose=1
    )
    model = tf.keras.models.load_model(candidate)
    probs = model.predict(X_test, verbose=0).ravel()
    # Report threshold sweep; do not silently alter live threshold.
    threshold_rows = []
    for threshold in np.arange(0.10, 0.91, 0.05):
        pred = (probs >= threshold).astype(int)
        threshold_rows.append({
            "threshold": round(float(threshold), 2),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
        })
    report = {
        "input_shape": list(X_train.shape[1:]),
        "test_samples": int(len(y_test)),
        "classification_report_at_0.30": classification_report(
            y_test, (probs >= 0.30).astype(int),
            target_names=["non_transition", "fall_transition"],
            output_dict=True, zero_division=0),
        "threshold_sweep": threshold_rows,
        "candidate_model": str(candidate),
        "note": "Candidate only. Live threshold and production artifacts were not changed."
    }
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2))
    np.save(OUT / "test_probabilities.npy", probs)
    print(json.dumps(report, indent=2))
    print(f"Candidate saved: {candidate}")

if __name__ == "__main__":
    main()
