# Transition-label correction workflow

## Confirmed training defect
The old notebook assigned the video-level label to every sliding window. Thus all windows from each Fall video were positive, including normal pre-fall motion and post-fall lying. That target does not match live fall-transition detection.

## New scripts
1. `scripts/create_fall_annotation_template.py`: creates a blank interval CSV for each Fall sequence. It does not infer event boundaries.
2. `scripts/build_transition_dataset.py`: requires all retained Fall videos to have verified intervals. It builds 60-frame, 20-feature windows. Positive windows have their centre inside the verified interval. Boundary-overlapping windows whose centre is outside the interval are discarded as ambiguous. Other windows are negative.
3. `scripts/train_transition_gru.py`: trains the same two-layer GRU architecture and saves a candidate model separately from live artifacts.

## Run order (Colab)
After Drive is mounted and the existing feature CSVs are present:

```bash
python scripts/create_fall_annotation_template.py
```

Open `extracted_features/UR/fall_transition_annotations.csv`. For each Fall video, inspect the original video and fill:
- `fall_start_frame`: first frame of actual loss of balance/descent.
- `fall_end_frame`: end of descent/impact.
- `review_status`: set to `verified` only after visual review.

Do not include the post-fall lying/still period. Frame numbers must match the feature CSV `frame` column.

Then run:

```bash
python scripts/build_transition_dataset.py
python scripts/train_transition_gru.py
```

Review `temporal_dataset/UR_transition/dataset_report.json` and `models/transition_candidate/evaluation.json`. Compare missed falls and false alarms before any live integration.

## Safety
- No interval is guessed by code.
- Split is by video before model windows are created.
- Imputation/scaling statistics are fitted only on training videos.
- Model input remains (60, 20).
- Existing production/live model, threshold 0.30, and post-fall 3-second verifier are untouched.
- A candidate is not automatically a validated production model.
