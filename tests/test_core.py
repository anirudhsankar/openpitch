"""
OpenPitch Test Suite
"""

import numpy as np
import pytest


class TestDetection:
    """Tests for the Detection data class."""

    def test_detection_center(self):
        from openpitch.core.detector import Detection

        det = Detection(
            bbox=np.array([100, 200, 150, 300]),
            confidence=0.95,
            class_id=0,
            class_name="person",
        )
        assert det.center == (125.0, 250.0)

    def test_detection_bottom_center(self):
        from openpitch.core.detector import Detection

        det = Detection(
            bbox=np.array([100, 200, 150, 300]),
            confidence=0.95,
            class_id=0,
            class_name="person",
        )
        assert det.bottom_center == (125.0, 300)

    def test_detection_area(self):
        from openpitch.core.detector import Detection

        det = Detection(
            bbox=np.array([0, 0, 100, 200]),
            confidence=0.9,
            class_id=0,
            class_name="person",
        )
        assert det.area == 20000.0


class TestFrameDetections:
    """Tests for FrameDetections."""

    def test_players_filter(self):
        from openpitch.core.detector import Detection, FrameDetections

        dets = FrameDetections(
            frame_id=0,
            timestamp=0.0,
            detections=[
                Detection(bbox=np.array([0, 0, 1, 1]), confidence=0.9, class_id=0, class_name="person"),
                Detection(bbox=np.array([0, 0, 1, 1]), confidence=0.8, class_id=32, class_name="sports ball"),
                Detection(bbox=np.array([0, 0, 1, 1]), confidence=0.7, class_id=0, class_name="person"),
            ],
        )
        assert len(dets.players) == 2

    def test_ball_detection(self):
        from openpitch.core.detector import Detection, FrameDetections

        dets = FrameDetections(
            frame_id=0,
            timestamp=0.0,
            detections=[
                Detection(bbox=np.array([50, 50, 60, 60]), confidence=0.8, class_id=32, class_name="sports ball"),
            ],
        )
        assert dets.ball is not None
        assert dets.ball.class_name == "sports ball"

    def test_no_ball(self):
        from openpitch.core.detector import Detection, FrameDetections

        dets = FrameDetections(
            frame_id=0,
            timestamp=0.0,
            detections=[
                Detection(bbox=np.array([0, 0, 1, 1]), confidence=0.9, class_id=0, class_name="person"),
            ],
        )
        assert dets.ball is None


class TestTrackState:
    """Tests for TrackState."""

    def test_distance_covered(self):
        from openpitch.core.tracker import TrackState

        track = TrackState(
            track_id=1,
            positions=[(0, 0), (3, 4), (6, 8)],
            timestamps=[0.0, 1.0, 2.0],
        )
        # Distance: sqrt(9+16) + sqrt(9+16) = 5 + 5 = 10
        assert abs(track.distance_covered - 10.0) < 0.001

    def test_empty_track(self):
        from openpitch.core.tracker import TrackState

        track = TrackState(track_id=1)
        assert track.distance_covered == 0.0
        assert track.last_position is None


class TestMatchStats:
    """Tests for MatchStats."""

    def test_possession_tracking(self):
        from openpitch.analytics.stats import PossessionTracker

        pos = PossessionTracker(home_frames=60, away_frames=40)
        assert abs(pos.home_pct - 0.6) < 0.001
        assert abs(pos.away_pct - 0.4) < 0.001

    def test_empty_possession(self):
        from openpitch.analytics.stats import PossessionTracker

        pos = PossessionTracker()
        assert pos.home_pct == 0.5  # Default 50/50


class TestCLI:
    """Tests for CLI interface."""

    def test_cli_version(self):
        from openpitch import __version__

        assert __version__ == "0.1.0"
