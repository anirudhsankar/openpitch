"""
OpenPitch — Player Detection Module

Uses YOLOv8 for detecting players, referees, ball, and goalposts in football video frames.
"""

from dataclasses import dataclass, field

import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import supervision as sv
except ImportError:
    sv = None


@dataclass
class Detection:
    """A single detected object in a frame."""

    bbox: np.ndarray  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None
    team: str | None = None  # "home" | "away" | "referee"
    jersey_number: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        """Get center point of bounding box."""
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2,
        )

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Get bottom center (foot position) — used for pitch mapping."""
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            self.bbox[3],
        )

    @property
    def area(self) -> float:
        """Bounding box area in pixels."""
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])


@dataclass
class FrameDetections:
    """All detections in a single frame."""

    frame_id: int
    timestamp: float  # seconds from match start
    detections: list[Detection] = field(default_factory=list)

    @property
    def players(self) -> list[Detection]:
        """Get only player detections."""
        return [d for d in self.detections if d.class_name == "person"]

    @property
    def ball(self) -> Detection | None:
        """Get ball detection if found."""
        balls = [d for d in self.detections if d.class_name == "sports ball"]
        return balls[0] if balls else None


class PlayerDetector:
    """
    Detects players, referees, and ball in football video frames using YOLOv8.
    
    Args:
        model_name: YOLOv8 model variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
        device: Processing device ('cuda:0', 'cpu')
        confidence: Minimum confidence threshold for detections
        person_class_id: COCO class ID for person (default: 0)
        ball_class_id: COCO class ID for sports ball (default: 32)
    """

    # COCO class IDs relevant to football
    PERSON_CLASS = 0
    SPORTS_BALL_CLASS = 32

    def __init__(
        self,
        model_name: str = "yolov8s",
        device: str = "cuda:0",
        confidence: float = 0.3,
    ):
        if YOLO is None:
            raise ImportError(
                "ultralytics is required for detection. "
                "Install with: pip install ultralytics"
            )

        self.model = YOLO(f"{model_name}.pt")
        self.device = device
        self.confidence = confidence
        self.class_filter = [self.PERSON_CLASS, self.SPORTS_BALL_CLASS]

    def detect(self, frame: np.ndarray, frame_id: int = 0, timestamp: float = 0.0) -> FrameDetections:
        """
        Run detection on a single frame.

        Args:
            frame: BGR image as numpy array (H, W, 3)
            frame_id: Frame number in the video
            timestamp: Time in seconds from match start

        Returns:
            FrameDetections with all detected objects
        """
        results = self.model.predict(
            source=frame,
            device=self.device,
            conf=self.confidence,
            classes=self.class_filter,
            verbose=False,
        )

        detections = []
        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            for i in range(len(boxes)):
                bbox = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu())
                cls_id = int(boxes.cls[i].cpu())
                cls_name = result.names[cls_id]

                detections.append(
                    Detection(
                        bbox=bbox,
                        confidence=conf,
                        class_id=cls_id,
                        class_name=cls_name,
                    )
                )

        return FrameDetections(
            frame_id=frame_id,
            timestamp=timestamp,
            detections=detections,
        )

    def detect_batch(
        self, frames: list[np.ndarray], start_frame_id: int = 0, fps: float = 25.0
    ) -> list[FrameDetections]:
        """
        Run detection on a batch of frames.

        Args:
            frames: List of BGR images
            start_frame_id: Starting frame number
            fps: Video FPS for timestamp calculation

        Returns:
            List of FrameDetections
        """
        all_detections = []
        for i, frame in enumerate(frames):
            frame_id = start_frame_id + i
            timestamp = frame_id / fps
            det = self.detect(frame, frame_id=frame_id, timestamp=timestamp)
            all_detections.append(det)

        return all_detections
