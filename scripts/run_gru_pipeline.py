"""GRU camera/video inference; q quits, r resets ML episodes (not caregiver acknowledgement).

First-person selection follows Colab (no identity guarantee). --selection tracked
reuses PersonTracker with ByteTrack; that mode is a deployment difference.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from src.core.fall_detection.model_schema import ArtifactPaths
from src.core.fall_detection.camera import GRUCameraSource, first_person



def _diagnostic_lines(result):
    """Compact, read-only explanation of the live decision gates."""
    d = result.get("transition_diagnostics") or {}
    temporal = d.get("temporal") or {}
    changes = temporal.get("changes") or {}
    def value(name, digits=2):
        item = changes.get(name)
        return "-" if item is None else f"{item:.{digits}f}"
    pose = result.get("pose_quality") or {}
    confidence = pose.get("minimum_core_confidence")
    confidence_text = "-" if confidence is None else f"{confidence:.3f}"
    return [
        f"POSE valid={pose.get('valid', '-')} reason={pose.get('reason', 'not_reported')} core_conf={confidence_text}",
        f"PERSON_DETECTED={result.get('person_detected', '-')}",
        f"GATE transition={bool(result.get('transition_supported'))}  quiet={d.get('quiet', '-')}",
        f"GEOMETRY={d.get('geometry_supported', '-')} ({d.get('geometry_false_reason') or 'passed'})",
        f"TEMPORAL={temporal.get('supported', '-')}  baseline={temporal.get('baseline_ready', '-')}  state={temporal.get('episode_state', '-')}",
        f"TEMP reason={temporal.get('rejection_reason') or 'passed'}  moves={temporal.get('movement_observations', 0)}",
        f"CHANGE hip_down={value('hip_down')} shoulder_down={value('shoulder_down')} shrink={value('height_shrink')}",
        f"CHANGE torso_short={value('torso_shortening')} angle={value('angle_change')} aspect={value('aspect_change')}",
        f"CANDIDATE_ALLOWED={d.get('candidate_allowed', '-')}  decision={result.get('reason')}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or video filename")
    parser.add_argument("--selection", choices=("first", "tracked"), default="first")
    parser.add_argument("--device", default=None, help="YOLO device: cpu or 0; auto by default")
    defaults = ArtifactPaths()
    for name in ("model", "scaler", "medians", "threshold", "pose"):
        parser.add_argument(f"--{name}", type=Path, default=getattr(defaults, name))
    args = parser.parse_args()
    import cv2
    paths = replace(defaults, **{name: getattr(args, name) for name in ("model", "scaler", "medians", "threshold", "pose")})
    source = GRUCameraSource(args.source, args.selection, args.device, paths)
    diagnostics_visible = True
    try:
        source.open()
        while True:
            observation = source.read()
            if observation is None:
                break
            frame, results = observation
            for row_index, result in enumerate(results):
                track_id = result["track_id"]
                probability = result["fall_probability"]
                probability_text = "warmup" if probability is None else f"{probability:.3f}"
                label = (f"ID {track_id} {result['state']} | P {probability_text} | "
                         f"{result['buffer_frames']}/60 | {result['elapsed_seconds']:.1f}s | {result['reason']}")
                color = (0, 0, 255) if result["fall_confirmed"] else (0, 255, 0)
                width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
                scale = 0.5 * min(1.0, (frame.shape[1] - 20) / max(width, 1))
                y = 25 + row_index * 28
                cv2.rectangle(frame, (0, y - 20), (frame.shape[1], y + 5), (0, 0, 0), -1)
                cv2.putText(frame, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)
                if diagnostics_visible:
                    for line_index, diagnostic in enumerate(_diagnostic_lines(result), start=1):
                        dy = y + line_index * 20
                        cv2.rectangle(frame, (0, dy - 16), (frame.shape[1], dy + 4), (0, 0, 0), -1)
                        cv2.putText(frame, diagnostic, (10, dy), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.46, (255, 255, 255), 1)
                if result["event"] is not None:
                    print(json.dumps(result["event"]))  # local event only
            cv2.imshow("GRU Fall Detection - q quit / r reset / d diagnostics", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                source.reset_all()
            if key == ord("d"):
                diagnostics_visible = not diagnostics_visible
    finally:
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
