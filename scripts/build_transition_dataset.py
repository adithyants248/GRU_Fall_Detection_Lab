"""Build 60x20 GRU windows using verified fall-transition intervals.

Input: existing *_features.csv files plus fall_transition_annotations.csv.
Labels: 1 only when the window centre falls inside a verified transition.
Windows that intersect a transition but have their centre outside it are
excluded as ambiguous. ADL videos and Fall-video windows outside intervals
are negatives. Split is by video before scaler fitting.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE = Path("/content/drive/MyDrive/fall_detection_project")
FEATURE_DIR = BASE / "extracted_features/UR"
ANNOTATIONS = FEATURE_DIR / "fall_transition_annotations.csv"
OUT = BASE / "temporal_dataset/UR_transition"
WINDOW, STRIDE, MIN_DETECTION = 60, 15, 0.70
SEED = 42

FEATURE_COLUMNS = [
    "shoulder_center_x", "shoulder_center_y", "hip_center_x", "hip_center_y",
    "knee_center_x", "knee_center_y", "ankle_center_x", "ankle_center_y",
    "torso_angle", "bbox_width", "bbox_height", "aspect_ratio",
    "person_confidence", "hip_vertical_velocity", "hip_vertical_acceleration",
    "hip_horizontal_velocity", "body_center_movement", "torso_angle_change",
    "aspect_ratio_change", "person_detected"
]

def load_data():
    paths = sorted(FEATURE_DIR.glob("*_features.csv"))
    if not paths:
        raise FileNotFoundError(f"No feature CSVs in {FEATURE_DIR}")
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    required = set(FEATURE_COLUMNS + ["sequence_id", "frame", "label"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Feature data missing columns: {sorted(missing)}")
    df["sequence_id"] = df.sequence_id.astype(str)
    df["frame"] = pd.to_numeric(df.frame, errors="raise")
    df["label"] = pd.to_numeric(df.label, errors="raise").astype(int)
    return df

def load_annotations(df):
    if not ANNOTATIONS.exists():
        raise FileNotFoundError(
            f"Missing {ANNOTATIONS}. Run scripts/create_fall_annotation_template.py, "
            "visually annotate every Fall video, and set review_status=verified."
        )
    ann = pd.read_csv(ANNOTATIONS)
    required = {"sequence_id", "fall_start_frame", "fall_end_frame", "review_status"}
    if not required.issubset(ann.columns):
        raise ValueError(f"Annotation CSV needs columns {sorted(required)}")
    ann = ann[ann.review_status.astype(str).str.lower().eq("verified")].copy()
    if ann.empty:
        raise ValueError("No verified intervals. Do not train with guessed boundaries.")
    ann["sequence_id"] = ann.sequence_id.astype(str)
    ann["fall_start_frame"] = pd.to_numeric(ann.fall_start_frame, errors="raise")
    ann["fall_end_frame"] = pd.to_numeric(ann.fall_end_frame, errors="raise")
    if (ann.fall_start_frame > ann.fall_end_frame).any():
        raise ValueError("Some fall_start_frame values exceed fall_end_frame.")
    known_falls = set(df.loc[df.label.eq(1), "sequence_id"].unique())
    if set(ann.sequence_id) - known_falls:
        raise ValueError("Annotation contains sequence IDs not marked as Fall in feature CSVs.")
    ranges = df.groupby("sequence_id").frame.agg(["min", "max"])
    for r in ann.itertuples():
        if r.sequence_id not in ranges.index:
            raise ValueError(f"Unknown sequence_id: {r.sequence_id}")
        lo, hi = ranges.loc[r.sequence_id, ["min", "max"]]
        if r.fall_start_frame < lo or r.fall_end_frame > hi:
            raise ValueError(f"{r.sequence_id}: annotation outside available frame range.")
    return {r.sequence_id: (int(r.fall_start_frame), int(r.fall_end_frame))
            for r in ann.itertuples()}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_data()
    intervals = load_annotations(df)
    stats = df.groupby("sequence_id").agg(
        label=("label", "first"),
        detection_rate=("person_detected", "mean")
    )
    valid_ids = stats.index[stats.detection_rate >= MIN_DETECTION].tolist()
    df = df[df.sequence_id.isin(valid_ids)].copy()
    fall_ids = [s for s in valid_ids if int(stats.loc[s, "label"]) == 1]
    adl_ids = [s for s in valid_ids if int(stats.loc[s, "label"]) == 0]
    unannotated = sorted(set(fall_ids) - set(intervals))
    if unannotated:
        raise ValueError("Verified annotations required for every retained Fall video: "
                         + ", ".join(unannotated))
    if len(fall_ids) < 3 or len(adl_ids) < 3:
        raise ValueError("Too few valid Fall/ADL videos for train/validation/test split.")

    # Stratified split at video level prevents overlapping-window leakage.
    all_ids = fall_ids + adl_ids
    labels = [1] * len(fall_ids) + [0] * len(adl_ids)
    train_ids, temp_ids, _, temp_y = train_test_split(
        all_ids, labels, test_size=0.30, random_state=SEED, stratify=labels)
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=0.50, random_state=SEED, stratify=temp_y)

    # Interpolate within each video only. Fit medians/scaler on training videos.
    df["person_detected"] = df.person_detected.astype(float)
    for col in FEATURE_COLUMNS[:-1]:
        df[col] = df.groupby("sequence_id")[col].transform(
            lambda x: x.interpolate(method="linear", limit_direction="both"))
    train_rows = df[df.sequence_id.isin(train_ids)]
    medians = train_rows[FEATURE_COLUMNS].median().fillna(0.0)
    scaler = StandardScaler().fit(train_rows[FEATURE_COLUMNS].fillna(medians))

    def make(ids):
        xs, ys, metadata = [], [], []
        for sid in ids:
            seq = df[df.sequence_id.eq(sid)].sort_values("frame").copy()
            if len(seq) < WINDOW:
                continue
            raw = seq[FEATURE_COLUMNS].fillna(medians).to_numpy(dtype=np.float64)
            scaled = scaler.transform(raw).astype(np.float32)
            frames = seq.frame.to_numpy()
            video_label = int(seq.label.iloc[0])
            interval = intervals.get(sid)
            for start in range(0, len(seq) - WINDOW + 1, STRIDE):
                stop = start + WINDOW
                f0, f1 = int(frames[start]), int(frames[stop - 1])
                if video_label == 1:
                    a, b = interval
                    intersects = not (f1 < a or f0 > b)
                    centre = (f0 + f1) / 2
                    positive = a <= centre <= b
                    if intersects and not positive:
                        continue
                    label = int(positive)
                else:
                    label = 0
                xs.append(scaled[start:stop])
                ys.append(label)
                metadata.append({"sequence_id": sid, "start_frame": f0,
                                 "end_frame": f1, "label": label})
        if not xs:
            raise ValueError("No windows created; check video lengths and annotations.")
        return np.stack(xs), np.asarray(ys, dtype=np.int64), pd.DataFrame(metadata)

    sets = {}
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        X, y, meta = make(ids)
        if len(np.unique(y)) < 2:
            raise ValueError(f"{name} split contains only one class. Review video split/annotations.")
        np.save(OUT / f"X_{name}.npy", X)
        np.save(OUT / f"y_{name}.npy", y)
        meta.to_csv(OUT / f"{name}_windows.csv", index=False)
        sets[name] = {"windows": int(len(y)), "positive": int((y == 1).sum()),
                      "negative": int((y == 0).sum()), "shape": list(X.shape)}
    joblib.dump(scaler, OUT / "scaler.pkl")
    joblib.dump(medians, OUT / "train_medians.pkl")
    schema = {"window_size": WINDOW, "stride": STRIDE, "features": FEATURE_COLUMNS,
              "input_shape": [None, WINDOW, len(FEATURE_COLUMNS)],
              "train_videos": train_ids, "validation_videos": val_ids,
              "test_videos": test_ids, "sets": sets,
              "label_rule": "window centre inside verified fall interval; intersecting boundary windows ignored"}
    (OUT / "dataset_report.json").write_text(json.dumps(schema, indent=2))
    print(json.dumps(schema, indent=2))
    print(f"\nSaved corrected temporal dataset to {OUT}")

if __name__ == "__main__":
    main()
