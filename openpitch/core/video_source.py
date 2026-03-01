"""
OpenPitch — Video Ingestion Module

Handles loading video from files, URLs, and RTSP streams.
Uses OpenCV for local files and yt-dlp for URL-based sources.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None


class VideoSource:
    """
    Unified video source that handles files, URLs, and RTSP streams.

    Args:
        source: File path, URL, or RTSP stream URL
        target_fps: Desired FPS for processing (frames will be skipped to match)
        max_frames: Maximum frames to process (None = all)
    """

    def __init__(
        self,
        source: str,
        target_fps: int = 15,
        max_frames: int | None = None,
    ):
        if cv2 is None:
            raise ImportError("opencv-python is required. Install: pip install opencv-python")

        self.source = source
        self.target_fps = target_fps
        self.max_frames = max_frames
        self._cap: cv2.VideoCapture | None = None
        self._video_path: str | None = None
        self._temp_file: str | None = None

    @property
    def is_url(self) -> bool:
        return self.source.startswith(("http://", "https://"))

    @property
    def is_rtsp(self) -> bool:
        return self.source.startswith("rtsp://")

    @property
    def is_file(self) -> bool:
        return not self.is_url and not self.is_rtsp

    def _download_video(self) -> str:
        """Download video from URL using yt-dlp."""
        temp_dir = tempfile.mkdtemp(prefix="openpitch_")
        output_path = os.path.join(temp_dir, "video.mp4")

        try:
            subprocess.run(
                [
                    "yt-dlp",
                    "-f", "best[height<=1080]",
                    "-o", output_path,
                    "--no-playlist",
                    self.source,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            raise RuntimeError(
                "yt-dlp is required to download videos from URLs. "
                "Install with: pip install yt-dlp"
            )
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to download video: {e.stderr}")

        self._temp_file = output_path
        return output_path

    def open(self) -> VideoSource:
        """Open the video source and prepare for reading."""
        if self.is_url:
            self._video_path = self._download_video()
        elif self.is_file:
            if not Path(self.source).exists():
                raise FileNotFoundError(f"Video file not found: {self.source}")
            self._video_path = self.source
        else:
            self._video_path = self.source  # RTSP URL passed directly to OpenCV

        self._cap = cv2.VideoCapture(self._video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self.source}")

        return self

    def close(self):
        """Release video capture and clean up temp files."""
        if self._cap is not None:
            self._cap.release()
        if self._temp_file and os.path.exists(self._temp_file):
            os.unlink(self._temp_file)
            temp_dir = os.path.dirname(self._temp_file)
            if os.path.isdir(temp_dir):
                os.rmdir(temp_dir)

    @property
    def fps(self) -> float:
        """Original video FPS."""
        if self._cap is None:
            raise RuntimeError("Video source not opened. Call open() first.")
        return self._cap.get(cv2.CAP_PROP_FPS) or 25.0

    @property
    def total_frames(self) -> int:
        """Total frame count (0 for RTSP streams)."""
        if self._cap is None:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    @property
    def resolution(self) -> tuple[int, int]:
        """Video resolution (width, height)."""
        if self._cap is None:
            return (0, 0)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    @property
    def frame_skip(self) -> int:
        """Number of frames to skip to achieve target FPS."""
        return max(1, int(self.fps / self.target_fps))

    def frames(self):
        """
        Generator that yields frames at the target FPS.

        Yields:
            Tuple of (frame_id, timestamp_seconds, frame_bgr_array)
        """
        if self._cap is None:
            raise RuntimeError("Video source not opened. Call open() first.")

        frame_count = 0
        processed = 0

        while True:
            ret, frame = self._cap.read()
            if not ret:
                break

            # Frame skipping for target FPS
            if frame_count % self.frame_skip == 0:
                timestamp = frame_count / self.fps
                yield frame_count, timestamp, frame
                processed += 1

                if self.max_frames and processed >= self.max_frames:
                    break

            frame_count += 1

    def __enter__(self):
        return self.open()

    def __exit__(self, *args):
        self.close()
