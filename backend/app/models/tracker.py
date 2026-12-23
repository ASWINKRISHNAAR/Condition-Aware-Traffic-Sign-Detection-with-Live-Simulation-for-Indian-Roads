"""
Temporal Tracking and Video Voting Module.
Provides multi-frame tracking, coordinate smoothing, class-vote accumulation,
and false-positive flicker suppression across video driving sequences.
"""
from collections import deque
from typing import List, Dict, Any, Optional
import numpy as np

from app.models.base import Detection, compute_iou
from app.classes import CLASS_MAP, CLASSES

class Track:
    """Represents a continuous track trajectory of a traffic sign across video frames."""

    def __init__(self, track_id: int, initial_det: Detection, max_history: int = 10):
        self.track_id = track_id
        self.max_history = max_history
        self.history = deque(maxlen=max_history)
        self.history.append(initial_det)
        
        self.box = list(initial_det.box)
        self.class_id = initial_det.class_id
        self.confidence = initial_det.confidence
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.alpha_pos = 0.65  # Coordinate EMA smoothing factor

    def update(self, det: Detection):
        """Updates track with a new detection in the current frame."""
        self.history.append(det)
        self.hits += 1
        self.age += 1
        self.time_since_update = 0

        # 1. Coordinate smoothing (Exponential Moving Average)
        self.box = [
            self.alpha_pos * det.box[0] + (1 - self.alpha_pos) * self.box[0],
            self.alpha_pos * det.box[1] + (1 - self.alpha_pos) * self.box[1],
            self.alpha_pos * det.box[2] + (1 - self.alpha_pos) * self.box[2],
            self.alpha_pos * det.box[3] + (1 - self.alpha_pos) * self.box[3]
        ]

        # 2. Confidence-weighted temporal class voting
        class_scores: Dict[int, float] = {}
        for past_det in self.history:
            cid = past_det.class_id
            class_scores[cid] = class_scores.get(cid, 0.0) + past_det.confidence

        best_cls = max(class_scores, key=class_scores.get)
        self.class_id = best_cls
        self.confidence = float(np.mean([d.confidence for d in self.history if d.class_id == best_cls]))

    def predict_next(self):
        """Advances track age when detection is temporarily missed."""
        self.age += 1
        self.time_since_update += 1
        # Slightly decay confidence when unobserved
        self.confidence *= 0.88

    def to_detection(self) -> Detection:
        """Converts smoothed track state into a Detection object."""
        cls_info = CLASS_MAP.get(self.class_id, CLASSES[0])
        return Detection(
            id=self.track_id,
            class_id=self.class_id,
            class_name=cls_info.name,
            confidence=round(float(self.confidence), 3),
            box=[round(c, 2) for c in self.box],
            is_priority=cls_info.is_priority,
            track_id=self.track_id
        )

class VideoVotingTracker:
    """
    Temporal tracking with rolling class-vote smoothing and flicker suppression.
    """

    def __init__(
        self,
        iou_threshold: float = 0.35,
        max_missed_frames: int = 3,
        min_hits_to_confirm: int = 2
    ):
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self.min_hits_to_confirm = min_hits_to_confirm
        self.tracks: List[Track] = []
        self.next_track_id = 1
        self.frame_count = 0

    def reset(self):
        """Resets tracker state."""
        self.tracks = []
        self.next_track_id = 1
        self.frame_count = 0

    def process_frame(self, raw_detections: List[Detection]) -> Dict[str, Any]:
        """
        Updates tracks with detections from the current frame and returns
        both raw detections and temporally smoothed/voted detections.
        """
        self.frame_count += 1
        unmatched_dets = set(range(len(raw_detections)))
        unmatched_tracks = set(range(len(self.tracks)))

        # 1. Compute IoU matrix between existing tracks and incoming detections
        matches = []
        for t_idx, track in enumerate(self.tracks):
            for d_idx, det in enumerate(raw_detections):
                iou = compute_iou(track.box, det.box)
                if iou >= self.iou_threshold:
                    matches.append((iou, t_idx, d_idx))

        # Sort matches by IoU descending
        matches.sort(key=lambda x: x[0], reverse=True)

        assigned_tracks = set()
        assigned_dets = set()
        for iou, t_idx, d_idx in matches:
            if t_idx in assigned_tracks or d_idx in assigned_dets:
                continue
            assigned_tracks.add(t_idx)
            assigned_dets.add(d_idx)
            self.tracks[t_idx].update(raw_detections[d_idx])

        # 2. Advance unmatched tracks
        for t_idx in range(len(self.tracks)):
            if t_idx not in assigned_tracks:
                self.tracks[t_idx].predict_next()

        # 3. Create new tracks for unmatched detections
        for d_idx in range(len(raw_detections)):
            if d_idx not in assigned_dets:
                new_track = Track(self.next_track_id, raw_detections[d_idx])
                self.next_track_id += 1
                self.tracks.append(new_track)

        # 4. Prune dead tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_missed_frames]

        # 5. Extract confirmed, stable detections
        voted_detections: List[Detection] = []
        for track in self.tracks:
            # Only output if track meets confirmation threshold and was observed recently
            if track.hits >= self.min_hits_to_confirm and track.time_since_update == 0:
                voted_detections.append(track.to_detection())

        return {
            "frame_idx": self.frame_count,
            "raw_detections": [d.model_dump() for d in raw_detections],
            "voted_detections": [d.model_dump() for d in voted_detections],
            "active_tracks_count": len(self.tracks),
            "suppressed_flickers": len(raw_detections) - len([d for d in raw_detections if any(compute_iou(d.box, vd.box) > 0.4 for vd in voted_detections)])
        }
