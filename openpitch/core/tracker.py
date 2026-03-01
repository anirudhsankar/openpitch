"""
OpenPitch — Player Tracking Module

Multi-object tracking using ByteTrack via the Supervision library.
Maintains consistent player IDs across frames.
"""

from dataclasses import dataclass, field

import numpy as np

from openpitch.core.detector import Detection, FrameDetections

try:
    import supervision as sv
except ImportError:
    sv = None


@dataclass
class TrackState:
    """Tracked state of a single player across frames."""

    track_id: int
    positions: list[tuple[float, float]] = field(default_factory=list)  # bottom center positions
    timestamps: list[float] = field(default_factory=list)
    team: str | None = None
    jersey_number: int | None = None
    is_active: bool = True

    @property
    def last_position(self) -> tuple[float, float] | None:
        return self.positions[-1] if self.positions else None

    @property
    def distance_covered(self) -> float:
        """Total distance covered in pixels."""
        if len(self.positions) < 2:
            return 0.0
        total = 0.0
        for i in range(1, len(self.positions)):
            dx = self.positions[i][0] - self.positions[i - 1][0]
            dy = self.positions[i][1] - self.positions[i - 1][1]
            total += (dx**2 + dy**2) ** 0.5
        return total


class PlayerTracker:
    """
    Multi-object tracker for maintaining consistent player identities across frames.

    Uses ByteTrack via the Supervision library for robust tracking
    through occlusions and crowded scenes.

    Args:
        track_activation_threshold: Minimum confidence to start tracking
        lost_track_buffer: Frames to keep lost tracks before deletion
        minimum_matching_threshold: IoU threshold for matching detections to tracks
        frame_rate: Expected frame rate for velocity estimation
    """

    def __init__(
        self,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        frame_rate: int = 15,
    ):
        if sv is None:
            raise ImportError(
                "supervision is required for tracking. "
                "Install with: pip install supervision"
            )

        self.tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            frame_rate=frame_rate,
        )
        self.track_history: dict[int, TrackState] = {}

    def update(self, frame_detections: FrameDetections) -> FrameDetections:
        """
        Update tracker with new detections and assign track IDs.

        Args:
            frame_detections: Detections from the current frame

        Returns:
            Updated FrameDetections with track_id assigned to each detection
        """
        player_dets = frame_detections.players
        if not player_dets:
            return frame_detections

        # Convert to supervision Detections format
        bboxes = np.array([d.bbox for d in player_dets])
        confidences = np.array([d.confidence for d in player_dets])
        class_ids = np.array([d.class_id for d in player_dets])

        sv_detections = sv.Detections(
            xyxy=bboxes,
            confidence=confidences,
            class_id=class_ids,
        )

        # Run ByteTrack
        tracked = self.tracker.update_with_detections(sv_detections)

        # Map back track IDs to our Detection objects
        if tracked.tracker_id is not None:
            for i, det in enumerate(player_dets):
                if i < len(tracked.tracker_id):
                    track_id = int(tracked.tracker_id[i])
                    det.track_id = track_id

                    # Update track history
                    if track_id not in self.track_history:
                        self.track_history[track_id] = TrackState(track_id=track_id)

                    state = self.track_history[track_id]
                    state.positions.append(det.bottom_center)
                    state.timestamps.append(frame_detections.timestamp)
                    state.is_active = True

        return frame_detections

    def get_active_tracks(self) -> list[TrackState]:
        """Get all currently active track states."""
        return [t for t in self.track_history.values() if t.is_active]

    def get_track(self, track_id: int) -> TrackState | None:
        """Get track state by ID."""
        return self.track_history.get(track_id)

    def reset(self):
        """Reset all tracking state."""
        self.tracker.reset()
        self.track_history.clear()
