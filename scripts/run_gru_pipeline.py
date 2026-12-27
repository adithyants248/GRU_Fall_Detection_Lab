"""GRU camera/video inference with per-frame terminal and CSV diagnostics.

q quits, r resets ML episodes, d toggles on-frame diagnostics.
Every processed frame is written to a timestamped CSV log and summarized
in the terminal so live events can be inspected after the camera session.
"""
import argparse
import csv
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path

from src.core.fall_detection.model_schema import ArtifactPaths
from src.core.fall_detection.camera import GRUCameraSource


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


def _csv_row(frame_index, result):
    """Flatten the current frame into a stable, spreadsheet-friendly record."""
    pose = result.get("pose_quality") or {}
    diagnostics = result.get("transition_diagnostics") or {}
    temporal = diagnostics.get("temporal") or {}
    changes = temporal.get("changes") or {}
    features = result.get("features") or {}
    row = {
        "wall_time": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "frame_index": frame_index,
        "track_id": result.get("track_id"),
        "state": result.get("state"),
        "reason": result.get("reason"),
        "fall_probability": result.get("fall_probability"),
        "fall_threshold": result.get("fall_threshold"),
        "fall_confirmed": result.get("fall_confirmed"),
        "buffer_frames": result.get("buffer_frames"),
        "warmup": result.get("warmup"),
        "person_detected": result.get("person_detected"),
        "pose_valid": pose.get("valid"),
        "pose_reason": pose.get("reason"),
        "core_confidence": pose.get("minimum_core_confidence"),
        "transition_supported": result.get("transition_supported"),
        "candidate_allowed": diagnostics.get("candidate_allowed"),
        "quiet": diagnostics.get("quiet"),
        "geometry_supported": diagnostics.get("geometry_supported"),
        "geometry_false_reason": diagnostics.get("geometry_false_reason"),
        "temporal_supported": temporal.get("supported"),
        "baseline_ready": temporal.get("baseline_ready"),
        "episode_state": temporal.get("episode_state"),
        "temporal_rejection_reason": temporal.get("rejection_reason"),
        "movement_observations": temporal.get("movement_observations"),
        "elapsed_seconds": result.get("elapsed_seconds"),
        "candidate_elapsed_seconds": result.get("candidate_elapsed_seconds"),
        "inference_seconds": result.get("inference_seconds"),
        "observation_interval_seconds": result.get("observation_interval_seconds"),
        "buffer_reset_reason": diagnostics.get("reset_before_update"),
        "buffer_resets": json.dumps(diagnostics.get("buffer_resets", {}), sort_keys=True),
        "change_hip_down": changes.get("hip_down"),
        "change_shoulder_down": changes.get("shoulder_down"),
        "change_height_shrink": changes.get("height_shrink"),
        "change_torso_shortening": changes.get("torso_shortening"),
        "change_angle": changes.get("angle_change"),
        "change_aspect": changes.get("aspect_change"),
    }
    for name, value in features.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            row[f"feature_{name}"] = value
    return row


def _terminal_line(frame_index, result):
    pose = result.get("pose_quality") or {}
    diagnostics = result.get("transition_diagnostics") or {}
    temporal = diagnostics.get("temporal") or {}
    probability = result.get("fall_probability")
    p_text = "NA" if probability is None else f"{probability:.3f}"
    confidence = pose.get("minimum_core_confidence")
    c_text = "NA" if confidence is None else f"{confidence:.3f}"
    return (
        f"frame={frame_index:06d} ID={result.get('track_id')} "
        f"state={result.get('state')} P={p_text} "
        f"pose={pose.get('valid')}:{pose.get('reason')} core={c_text} "
        f"person={result.get('person_detected')} "
        f"transition={result.get('transition_supported')} "
        f"geometry={diagnostics.get('geometry_supported')} "
        f"temporal={temporal.get('supported')} "
        f"candidate={diagnostics.get('candidate_allowed')} "
        f"still={result.get('elapsed_seconds', 0):.2f}s "
        f"decision={result.get('reason')}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index or video filename")
    parser.add_argument("--selection", choices=("first", "tracked"), default="first")
    parser.add_argument("--device", default=None, help="YOLO device: cpu or 0; auto by default")
    parser.add_argument(
        "--log", type=Path, default=None,
        help="CSV output path; default is logs/live_diagnostics_TIMESTAMP.csv",
    )
    defaults = ArtifactPaths()
    for name in ("model", "scaler", "medians", "threshold", "pose"):
        parser.add_argument(f"--{name}", type=Path, default=getattr(defaults, name))
    args = parser.parse_args()

    import cv2

    paths = replace(
        defaults,
        **{name: getattr(args, name) for name in ("model", "scaler", "medians", "threshold", "pose")},
    )
    source = GRUCameraSource(args.source, args.selection, args.device, paths)
    diagnostics_visible = True
    frame_index = 0
    log_path = args.log or Path("logs") / f"live_diagnostics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = None

    try:
        source.open()
        print(f"Per-frame CSV log: {log_path.resolve()}", flush=True)
        while True:
            observation = source.read()
            if observation is None:
                break
            frame, results = observation
            frame_index += 1

            for row_index, result in enumerate(results):
                row = _csv_row(frame_index, result)
                if log_file is None:
                    fieldnames = list(row.keys())
                    log_file = log_path.open("w", newline="", encoding="utf-8")
                    writer = csv.DictWriter(log_file, fieldnames=fieldnames, extrasaction="ignore")
                    writer.writeheader()
                writer.writerow(row)
                log_file.flush()

                print(_terminal_line(frame_index, result), flush=True)
                track_id = result["track_id"]
                probability = result["fall_probability"]
                probability_text = "warmup" if probability is None else f"{probability:.3f}"
                label = (
                    f"ID {track_id} {result['state']} | P {probability_text} | "
                    f"{result['buffer_frames']}/60 | {result['elapsed_seconds']:.1f}s | {result['reason']}"
                )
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
                        cv2.putText(
                            frame, diagnostic, (10, dy), cv2.FONT_HERSHEY_SIMPLEX,
                            0.46, (255, 255, 255), 1,
                        )
                if result["event"] is not None:
                    print("EVENT " + json.dumps(result["event"]), flush=True)

            cv2.imshow("GRU Fall Detection - q quit / r reset / d diagnostics", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                source.reset_all()
            if key == ord("d"):
                diagnostics_visible = not diagnostics_visible
    finally:
        if log_file is not None:
            log_file.close()
        source.close()
        cv2.destroyAllWindows()
        print(f"Diagnostic log saved: {log_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
