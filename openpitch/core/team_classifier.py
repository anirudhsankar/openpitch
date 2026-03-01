"""
OpenPitch — Team Classifier

Classifies detected players into teams based on jersey color analysis.
Uses K-means clustering on the dominant colors within player bounding boxes.
"""

from dataclasses import dataclass

import numpy as np

from openpitch.core.detector import Detection, FrameDetections

try:
    from sklearn.cluster import KMeans
except ImportError:
    KMeans = None

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class TeamColors:
    """Dominant colors for each team."""

    home_color: np.ndarray  # BGR color
    away_color: np.ndarray  # BGR color
    home_color_name: str = "Team A"
    away_color_name: str = "Team B"


class TeamClassifier:
    """
    Classifies players into home/away teams based on jersey color.

    Strategy:
    1. Extract the upper body region from each player bounding box
    2. Compute dominant color using K-means in HSV space
    3. Cluster all player colors into 2-3 groups (home, away, referee)
    4. Assign team labels based on cluster membership

    Args:
        n_clusters: Number of color clusters (2 for home/away, 3 to include referee)
        sample_frames: Number of initial frames to analyze for team color calibration
    """

    def __init__(self, n_clusters: int = 3, sample_frames: int = 30):
        if KMeans is None:
            raise ImportError(
                "scikit-learn is required for team classification. "
                "Install with: pip install scikit-learn"
            )
        if cv2 is None:
            raise ImportError(
                "opencv-python is required. Install with: pip install opencv-python"
            )

        self.n_clusters = n_clusters
        self.sample_frames = sample_frames
        self.team_colors: TeamColors | None = None
        self._color_samples: list[np.ndarray] = []
        self._calibrated = False

    def _extract_jersey_color(self, frame: np.ndarray, detection: Detection) -> np.ndarray | None:
        """
        Extract dominant jersey color from the upper body region of a player.

        Returns:
            Dominant HSV color as numpy array, or None if extraction fails
        """
        x1, y1, x2, y2 = detection.bbox.astype(int)
        h = y2 - y1
        w = x2 - x1

        if h < 10 or w < 5:
            return None

        # Crop upper body (top 40% of bounding box — jersey area)
        jersey_y1 = y1
        jersey_y2 = y1 + int(h * 0.4)
        jersey_x1 = x1 + int(w * 0.15)  # Slight inward crop to avoid background
        jersey_x2 = x2 - int(w * 0.15)

        # Bounds check
        jersey_y1 = max(0, jersey_y1)
        jersey_y2 = min(frame.shape[0], jersey_y2)
        jersey_x1 = max(0, jersey_x1)
        jersey_x2 = min(frame.shape[1], jersey_x2)

        if jersey_y2 <= jersey_y1 or jersey_x2 <= jersey_x1:
            return None

        crop = frame[jersey_y1:jersey_y2, jersey_x1:jersey_x2]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        pixels = hsv.reshape(-1, 3).astype(float)

        if len(pixels) < 10:
            return None

        # K-means to find dominant color (ignore very dark/bright — likely shadows/highlights)
        mask = (pixels[:, 2] > 30) & (pixels[:, 2] < 240)
        pixels = pixels[mask]

        if len(pixels) < 10:
            return None

        km = KMeans(n_clusters=2, n_init=3, random_state=42)
        km.fit(pixels)

        # Return the cluster center with the most members
        labels, counts = np.unique(km.labels_, return_counts=True)
        dominant_idx = labels[np.argmax(counts)]
        return km.cluster_centers_[dominant_idx]

    def calibrate(self, frames: list[np.ndarray], detections_list: list[FrameDetections]):
        """
        Calibrate team colors from initial frames.

        Collects jersey colors from multiple frames and clusters them
        to identify home and away team colors.
        """
        self._color_samples = []

        for frame, frame_dets in zip(frames, detections_list):
            for det in frame_dets.players:
                color = self._extract_jersey_color(frame, det)
                if color is not None:
                    self._color_samples.append(color)

        if len(self._color_samples) < self.n_clusters * 2:
            return

        samples = np.array(self._color_samples)
        km = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=42)
        km.fit(samples)

        # Sort clusters by size (largest = likely teams, smallest = referee)
        labels, counts = np.unique(km.labels_, return_counts=True)
        sorted_indices = np.argsort(-counts)
        centers = km.cluster_centers_[sorted_indices]

        # Convert back to BGR for storage
        home_hsv = centers[0].astype(np.uint8).reshape(1, 1, 3)
        away_hsv = centers[1].astype(np.uint8).reshape(1, 1, 3)
        home_bgr = cv2.cvtColor(home_hsv, cv2.COLOR_HSV2BGR)[0, 0]
        away_bgr = cv2.cvtColor(away_hsv, cv2.COLOR_HSV2BGR)[0, 0]

        self.team_colors = TeamColors(
            home_color=home_bgr,
            away_color=away_bgr,
        )
        self._team_centers = centers[:2]  # HSV centers for classification
        self._calibrated = True

    def classify(self, frame: np.ndarray, frame_detections: FrameDetections) -> FrameDetections:
        """
        Assign team labels to each detected player.

        Args:
            frame: Current video frame (BGR)
            frame_detections: Detections to classify

        Returns:
            FrameDetections with team labels assigned
        """
        if not self._calibrated:
            return frame_detections

        for det in frame_detections.players:
            color = self._extract_jersey_color(frame, det)
            if color is None:
                continue

            # Assign to nearest team center
            distances = [
                np.linalg.norm(color - self._team_centers[i])
                for i in range(min(2, len(self._team_centers)))
            ]
            team_idx = int(np.argmin(distances))
            det.team = "home" if team_idx == 0 else "away"

        return frame_detections
