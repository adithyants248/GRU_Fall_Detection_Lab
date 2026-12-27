"""Shared camera/video orchestration; inference and verification remain unchanged.

All methods belong to one processing thread. Imports/model loading are lazy so
the dashboard-only application does not import ML or open a camera.
"""
import math
import time


MIN_CORE_KEYPOINT_CONFIDENCE = 0.05


def pose_quality(person, frame_shape, keypoint_confidence=None):
    """Reject unusable live torso geometry without changing trained features.

    Frame bounds are a validity check, not a posture/fall threshold. Joint
    confidence is reported; only nonfinite/zero confidence is treated as absent.
    """
    import numpy as np
    height, width = frame_shape[:2]
    quality = dict(valid=False, reason="person_missing", frame_width=width,
                   frame_height=height, minimum_core_confidence=None)
    if person.get("keypoints") is None:
        return quality
    kp = np.asarray(person["keypoints"])
    if kp.ndim != 2 or kp.shape[0] < 17 or kp.shape[1] < 2:
        quality["reason"] = "invalid_keypoint_shape"
        return quality
    core = kp[[5, 6, 11, 12], :2]
    if not np.isfinite(core).all():
        quality["reason"] = "nonfinite_core_keypoints"
        return quality
    if keypoint_confidence is None and kp.shape[1] >= 3:
        keypoint_confidence = kp[:, 2]
    if keypoint_confidence is not None:
        confidence = np.asarray(keypoint_confidence)[[5, 6, 11, 12]]
        if not np.isfinite(confidence).all() or np.any(confidence <= 0):
            quality["reason"] = "unobserved_core_keypoints"
            return quality
        quality["minimum_core_confidence"] = float(confidence.min())
        if quality["minimum_core_confidence"] < MIN_CORE_KEYPOINT_CONFIDENCE:
            quality["reason"] = "low_core_keypoint_confidence"
            return quality
    # Zero coordinates can also be YOLO's missing-joint sentinel. A coordinate
    # pinned to either edge is not trustworthy evidence of downward movement.
    if np.any(core <= 0) or np.any(core[:, 0] >= width - 1) or np.any(core[:, 1] >= height - 1):
        quality["reason"] = "core_keypoints_clipped_or_missing"
        return quality
    box = np.asarray(person.get("bbox", ()), dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
        quality["reason"] = "invalid_person_box"
        return quality
    quality.update(valid=True, reason="valid")
    return quality


class CameraUnavailable(RuntimeError):
    pass


def first_person(results):
    """Notebook selection, including keypoints-without-boxes behavior."""
    if not results or results[0].keypoints is None or len(results[0].keypoints.xy) == 0:
        return {}
    result = results[0]
    person = {"keypoints": result.keypoints.xy[0].cpu().numpy()}
    if result.boxes is not None and len(result.boxes) > 0:
        person.update(bbox=result.boxes.xyxy[0].cpu().numpy(),
                      confidence=float(result.boxes.conf[0].cpu().numpy()))
    return person


class GRUCameraSource:
    def __init__(self, source="0", selection="first", device=None, paths=None):
        self.source, self.selection, self.device = str(source), selection, device
        self.paths = paths
        self.capture = None
        self.inference = None
        self.frame_index = 0

    def open(self):
        if not self.source.strip() or self.selection not in ("first", "tracked"):
            raise ValueError("Camera source must be nonempty and selection must be first or tracked.")
        import cv2
        import torch
        from ultralytics import YOLO
        from .model_schema import ArtifactPaths
        from .gru_inference import GRUInference
        self.cv2 = cv2
        self.paths = self.paths or ArtifactPaths()
        self.camera_source = self.source.isdecimal()
        self.capture = cv2.VideoCapture(int(self.source) if self.camera_source else self.source)
        if not self.capture.isOpened():
            raise CameraUnavailable(f"Cannot open source: {self.source}")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not self.camera_source and (not math.isfinite(self.fps) or self.fps <= 0):
            raise CameraUnavailable("Video has no valid FPS for source timestamps.")
        self.inference = GRUInference(self.paths)
        if self.device is None:
            self.device = 0 if torch.cuda.is_available() else "cpu"
        if self.selection == "tracked":
            # Tracking is optional; first-person GRU mode must not depend on it.
            try:
                from src.core.tracking.tracker import PersonTracker
            except ImportError as exc:
                raise ImportError(
                    "Tracked-person mode requires src/core/tracking/tracker.py. "
                    "Use --selection first or add the tracking module."
                ) from exc
            self.tracker = PersonTracker(str(self.paths.pose), confidence=0.25,
                                         device=self.device, tracker="bytetrack.yaml")
        else:
            self.pose = YOLO(str(self.paths.pose))

    def read(self):
        ok, frame = self.capture.read()
        if not ok:
            if self.camera_source:
                raise CameraUnavailable("Camera stopped returning frames.")
            return None
        timestamp = time.monotonic() if self.camera_source else self.frame_index / self.fps
        self.frame_index += 1
        return frame, self._results(frame, timestamp)

    def _results(self, frame, timestamp):
        confidence = {}
        if self.selection == "tracked":
            people = {p["track_id"]: {k: p[k] for k in ("keypoints", "bbox", "confidence") if k in p}
                      for p in self.tracker.track(frame)}
        else:
            detections = self.pose(frame, device=self.device, conf=0.25, verbose=False)
            people = {0: first_person(detections)}
            if people[0]:
                scores = getattr(detections[0].keypoints, "conf", None)
                if scores is not None:
                    confidence[0] = scores[0].cpu().numpy()
        quality = {track: pose_quality(person, frame.shape, confidence.get(track))
                   for track, person in people.items()}
        # Keep absence distinct from a detected person's rejected geometry.
        # Neither supplies raw motion, but only absence implies reacquisition.
        people = {track: person if quality[track]["valid"] else
                  {"pose_rejected": True} if person else {}
                  for track, person in people.items()}
        visible = {track for track, person in people.items() if person.get("keypoints") is not None}
        self.inference.expire_absent(visible, timestamp)
        for track_id in sorted(set(people) | set(self.inference.buffers)):
            # Yield immediately: an event is handed off before another person's
            # inference can fail. Never accumulate an entire frame's events first.
            result = self.inference.update(track_id, timestamp=timestamp, **people.get(track_id, {}))
            result["pose_quality"] = quality.get(track_id, pose_quality({}, frame.shape))
            yield result

    def reset(self, track_id):
        self.inference.reset(track_id)

    def reset_all(self):
        for track_id in list(self.inference.verifier._tracks):
            self.reset(track_id)

    def close(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None
