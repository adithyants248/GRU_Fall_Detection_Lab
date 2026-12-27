"""Smoke-test the configured YOLO pose model against a camera or video.

Run from the repository root:
    python -m scripts.test_yolo --source 0 --device cpu
Press q to quit.
"""
import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.core.fall_detection.model_schema import ArtifactPaths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or video filename")
    parser.add_argument("--device", default=None, help="YOLO device, e.g. cpu or 0")
    parser.add_argument("--model", type=Path, default=ArtifactPaths().pose)
    args = parser.parse_args()

    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"YOLO pose model not found: {model_path}. "
            "Restore models/pose/yolov8n-pose.pt or pass --model."
        )

    source = int(args.source) if args.source.isdecimal() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open camera/video source: {args.source}")

    try:
        model = YOLO(str(model_path))
        print(f"YOLO pose test started | model={model_path} | source={args.source}")
        print("Press q to quit.")
        while True:
            ok, frame = capture.read()
            if not ok:
                if isinstance(source, int):
                    raise RuntimeError("Camera stopped returning frames.")
                print("Video ended.")
                break

            results = model(frame, device=args.device, conf=0.25, verbose=False)
            annotated = results[0].plot()
            person_count = 0 if results[0].keypoints is None else len(results[0].keypoints)
            cv2.putText(
                annotated, f"People with pose: {person_count}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
            )
            cv2.imshow("YOLOv8 Pose Camera Test", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
