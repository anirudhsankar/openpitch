"""
OpenPitch — Match Statistics Engine

Accumulates and computes match-level statistics from frame-by-frame tracking data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from openpitch.core.detector import FrameDetections


@dataclass
class PossessionTracker:
    """Tracks ball possession per team based on ball-player proximity."""

    home_frames: int = 0
    away_frames: int = 0
    unknown_frames: int = 0

    @property
    def total(self) -> int:
        return self.home_frames + self.away_frames + self.unknown_frames

    @property
    def home_pct(self) -> float:
        contested = self.home_frames + self.away_frames
        return self.home_frames / contested if contested > 0 else 0.5

    @property
    def away_pct(self) -> float:
        return 1.0 - self.home_pct


class MatchStats:
    """
    Accumulates match statistics from frame-by-frame detection and tracking data.

    Tracks: possession, player counts, ball detection rate, team heatmap data.
    """

    def __init__(self):
        self.possession = PossessionTracker()
        self.total_frames = 0
        self.ball_detected_frames = 0
        self.home_player_counts: list[int] = []
        self.away_player_counts: list[int] = []
        self.home_positions: list[list[tuple[float, float]]] = []
        self.away_positions: list[list[tuple[float, float]]] = []
        self.ball_positions: list[tuple[float, float]] = []
        self.events: list[dict] = []

    def update(self, frame_detections: FrameDetections):
        """
        Update statistics with detections from a single frame.

        Args:
            frame_detections: Detections with tracking and team info
        """
        self.total_frames += 1

        # Count players per team
        home_players = [d for d in frame_detections.players if d.team == "home"]
        away_players = [d for d in frame_detections.players if d.team == "away"]
        self.home_player_counts.append(len(home_players))
        self.away_player_counts.append(len(away_players))

        # Collect positions for heatmaps
        self.home_positions.append([d.bottom_center for d in home_players])
        self.away_positions.append([d.bottom_center for d in away_players])

        # Ball tracking and possession
        ball = frame_detections.ball
        if ball is not None:
            self.ball_detected_frames += 1
            ball_pos = ball.center
            self.ball_positions.append(ball_pos)

            # Determine possession by nearest player to ball
            nearest_team = self._nearest_team_to_ball(ball_pos, home_players, away_players)
            if nearest_team == "home":
                self.possession.home_frames += 1
            elif nearest_team == "away":
                self.possession.away_frames += 1
            else:
                self.possession.unknown_frames += 1
        else:
            self.possession.unknown_frames += 1

    def _nearest_team_to_ball(self, ball_pos, home_players, away_players) -> str | None:
        """Find which team's player is closest to the ball."""
        min_dist = float("inf")
        nearest = None

        for player in home_players:
            dist = (
                (player.center[0] - ball_pos[0]) ** 2
                + (player.center[1] - ball_pos[1]) ** 2
            ) ** 0.5
            if dist < min_dist:
                min_dist = dist
                nearest = "home"

        for player in away_players:
            dist = (
                (player.center[0] - ball_pos[0]) ** 2
                + (player.center[1] - ball_pos[1]) ** 2
            ) ** 0.5
            if dist < min_dist:
                min_dist = dist
                nearest = "away"

        return nearest

    def summary(self) -> dict:
        """Generate a summary of match statistics."""
        avg_home = (
            sum(self.home_player_counts) / len(self.home_player_counts)
            if self.home_player_counts
            else 0
        )
        avg_away = (
            sum(self.away_player_counts) / len(self.away_player_counts)
            if self.away_player_counts
            else 0
        )

        return {
            "total_frames_processed": self.total_frames,
            "ball_detection_rate": (
                self.ball_detected_frames / self.total_frames
                if self.total_frames > 0
                else 0
            ),
            "home_possession": self.possession.home_pct,
            "away_possession": self.possession.away_pct,
            "avg_home_players_detected": round(avg_home, 1),
            "avg_away_players_detected": round(avg_away, 1),
            "ball_positions_count": len(self.ball_positions),
            "events": self.events,
        }
