"""
OpenPitch — Analysis Pipeline Orchestrator

Ties together video ingestion, detection, tracking, team classification,
analytics, and LLM analysis into a single end-to-end pipeline.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from openpitch.core.video_source import VideoSource
from openpitch.core.detector import PlayerDetector, FrameDetections
from openpitch.core.tracker import PlayerTracker
from openpitch.core.team_classifier import TeamClassifier
from openpitch.analytics.stats import MatchStats

try:
    import cv2
except ImportError:
    cv2 = None

console = Console()


class AnalysisPipeline:
    """
    End-to-end match analysis pipeline.

    Processes video through: ingestion → detection → tracking →
    team classification → analytics → LLM analysis → report.

    Args:
        source: Video file path, URL, or RTSP stream
        output_dir: Directory to save results
        config_path: Optional YAML config file
        model_name: YOLOv8 model variant
        device: Processing device (cuda:0, cpu)
        target_fps: Frames per second to process
        enable_llm: Whether to run LLM analysis
    """

    def __init__(
        self,
        source: str,
        output_dir: str = "results/",
        config_path: str | None = None,
        model_name: str = "yolov8s",
        device: str = "cuda:0",
        target_fps: int = 15,
        enable_llm: bool = True,
    ):
        self.source = source
        self.output_dir = Path(output_dir)
        self.config_path = config_path
        self.model_name = model_name
        self.device = device
        self.target_fps = target_fps
        self.enable_llm = enable_llm

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self):
        """Execute the full analysis pipeline."""
        console.print("\n[bold green]━━━ Phase 1: Video Ingestion ━━━[/bold green]\n")

        with VideoSource(self.source, target_fps=self.target_fps) as video:
            console.print(f"  📐 Resolution: {video.resolution[0]}x{video.resolution[1]}")
            console.print(f"  🎬 FPS: {video.fps:.1f} (processing at {self.target_fps})")
            console.print(f"  📊 Total frames: {video.total_frames}")
            console.print(f"  ⏱️  Duration: {video.total_frames / video.fps:.0f}s")

            # Initialize components
            console.print("\n[bold green]━━━ Phase 2: Initializing Models ━━━[/bold green]\n")

            detector = PlayerDetector(
                model_name=self.model_name,
                device=self.device,
            )
            console.print(f"  ✅ Detector loaded: {self.model_name}")

            tracker = PlayerTracker(frame_rate=self.target_fps)
            console.print("  ✅ Tracker initialized: ByteTrack")

            classifier = TeamClassifier()
            console.print("  ✅ Team classifier ready")

            stats = MatchStats()
            console.print("  ✅ Analytics engine ready")

            # Process frames
            console.print("\n[bold green]━━━ Phase 3: Processing Frames ━━━[/bold green]\n")

            all_detections: list[FrameDetections] = []
            calibration_frames: list[np.ndarray] = []
            calibration_dets: list[FrameDetections] = []

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                total = video.total_frames // video.frame_skip if video.total_frames > 0 else None
                task = progress.add_task("Processing frames...", total=total)

                for frame_id, timestamp, frame in video.frames():
                    # 1. Detect
                    frame_dets = detector.detect(frame, frame_id=frame_id, timestamp=timestamp)

                    # 2. Track
                    frame_dets = tracker.update(frame_dets)

                    # 3. Collect calibration data (first N frames)
                    if len(calibration_frames) < classifier.sample_frames:
                        calibration_frames.append(frame.copy())
                        calibration_dets.append(frame_dets)

                        # Calibrate team colors once we have enough samples
                        if len(calibration_frames) == classifier.sample_frames:
                            classifier.calibrate(calibration_frames, calibration_dets)
                            console.print("  🎨 Team colors calibrated")

                    # 4. Classify teams
                    frame_dets = classifier.classify(frame, frame_dets)

                    # 5. Accumulate stats
                    stats.update(frame_dets)

                    all_detections.append(frame_dets)
                    progress.update(task, advance=1)

            console.print(f"\n  ✅ Processed {len(all_detections)} frames")
            console.print(f"  👥 Tracked {len(tracker.track_history)} unique players")

            # Generate stats summary
            console.print("\n[bold green]━━━ Phase 4: Analytics ━━━[/bold green]\n")

            match_summary = stats.summary()
            console.print(f"  ⚽ Ball detections: {match_summary.get('ball_detection_rate', 0):.0%}")
            console.print(f"  🏠 Home possession: {match_summary.get('home_possession', 0):.0%}")
            console.print(f"  ✈️  Away possession: {match_summary.get('away_possession', 0):.0%}")

            # Save tracking data
            tracking_output = self.output_dir / "tracking_data.json"
            self._save_tracking_data(all_detections, tracking_output)
            console.print(f"\n  💾 Tracking data saved to: {tracking_output}")

            # LLM Analysis
            if self.enable_llm:
                console.print("\n[bold green]━━━ Phase 5: AI Analysis ━━━[/bold green]\n")
                self._run_llm_analysis(match_summary, stats)
            else:
                console.print("\n[dim]Skipping LLM analysis (--no-llm flag)[/dim]")

            console.print("\n[bold green]✅ Analysis complete![/bold green]")
            console.print(f"📂 Results saved to: {self.output_dir}\n")

    def _save_tracking_data(self, detections: list[FrameDetections], output_path: Path):
        """Save tracking data as JSON for downstream analysis."""
        data = {
            "source": self.source,
            "model": self.model_name,
            "target_fps": self.target_fps,
            "total_frames": len(detections),
            "frames": [],
        }

        for fd in detections:
            frame_data = {
                "frame_id": fd.frame_id,
                "timestamp": fd.timestamp,
                "detections": [],
            }
            for det in fd.detections:
                frame_data["detections"].append({
                    "class": det.class_name,
                    "confidence": round(det.confidence, 3),
                    "bbox": det.bbox.tolist(),
                    "track_id": det.track_id,
                    "team": det.team,
                    "center": list(det.center),
                })
            data["frames"].append(frame_data)

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

    def _run_llm_analysis(self, match_summary: dict, stats: MatchStats):
        """Run LLM-powered tactical analysis."""
        try:
            from openpitch.llm.analyzer import MatchAnalyzer

            analyzer = MatchAnalyzer()
            report = analyzer.analyze(match_summary)

            # Save report
            report_path = self.output_dir / "match_report.md"
            with open(report_path, "w") as f:
                f.write(report)
            console.print(f"  📝 Match report saved to: {report_path}")

        except ImportError:
            console.print(
                "  [yellow]⚠️  LLM dependencies not installed. "
                "Install with: pip install openpitch[llm][/yellow]"
            )
        except Exception as e:
            console.print(f"  [red]❌ LLM analysis failed: {e}[/red]")
