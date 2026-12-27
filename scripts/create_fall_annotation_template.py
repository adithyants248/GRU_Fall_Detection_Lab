"""Create a human-verifiable annotation template for UR fall transition intervals.

Run after mounting Google Drive and extracting the 70 UR feature CSV files.
This script does NOT invent fall boundaries. It creates one blank annotation
row per Fall sequence, with the valid frame range copied from the CSV.
"""
from pathlib import Path
import pandas as pd

FEATURE_DIR = Path("/content/drive/MyDrive/fall_detection_project/extracted_features/UR")
OUTPUT_FILE = FEATURE_DIR / "fall_transition_annotations.csv"

REQUIRED = {"sequence_id", "frame", "label"}

def main():
    if not FEATURE_DIR.exists():
        raise FileNotFoundError(f"Feature directory not found: {FEATURE_DIR}")

    rows = []
    files = sorted(FEATURE_DIR.glob("*_features.csv"))
    if not files:
        raise FileNotFoundError(f"No *_features.csv files found in {FEATURE_DIR}")

    for path in files:
        df = pd.read_csv(path)
        missing = REQUIRED - set(df.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
        ids = df["sequence_id"].dropna().astype(str).unique()
        labels = pd.to_numeric(df["label"], errors="raise").dropna().unique()
        if len(ids) != 1 or len(labels) != 1:
            raise ValueError(f"{path.name}: expected one sequence_id and one label")
        if int(labels[0]) != 1:
            continue
        frames = pd.to_numeric(df["frame"], errors="raise").dropna()
        if frames.empty:
            raise ValueError(f"{path.name}: no frame numbers")
        rows.append({
            "sequence_id": ids[0],
            "first_frame": int(frames.min()),
            "last_frame": int(frames.max()),
            "fall_start_frame": "",
            "fall_end_frame": "",
            "review_status": "needs_review",
            "notes": "",
        })

    if not rows:
        raise RuntimeError("No Fall sequences (label=1) were found.")

    out = pd.DataFrame(rows).sort_values("sequence_id")
    out.to_csv(OUTPUT_FILE, index=False)
    print(f"Created: {OUTPUT_FILE}")
    print(f"Fall videos requiring visual review: {len(out)}")
    print("\nFill fall_start_frame and fall_end_frame for each video.")
    print("Use the first frame of the actual loss-of-balance/descent as start,")
    print("and the frame where the descent/impact ends as end.")
    print("Do not include the later lying-still period.")
    print("Set review_status to 'verified' only after checking the video.")
    print("\nNo model or existing dataset files were modified.")

if __name__ == "__main__":
    main()
