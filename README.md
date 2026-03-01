<p align="center">
  <h1 align="center">⚽ OpenPitch</h1>
  <p align="center"><strong>Open-source AI match analysis for grassroots football.</strong></p>
  <p align="center"><em>Turn any turf into a smart stadium.</em></p>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#camera-setup">Camera Setup</a> •
  <a href="#contributing">Contributing</a> •
  <a href="#roadmap">Roadmap</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" alt="MIT License"/>
  <img src="https://img.shields.io/badge/status-alpha-orange?style=flat-square" alt="Alpha"/>
  <img src="https://img.shields.io/badge/PRs-welcome-brightgreen?style=flat-square" alt="PRs Welcome"/>
</p>

---

## 🎯 What is OpenPitch?

**OpenPitch** is an open-source AI-powered football analysis system designed for **local turf tournaments and grassroots football**. It uses multi-camera setups (4-6 cameras) and computer vision to deliver professional-grade match analysis — without the six-figure price tag.

Professional clubs use StatsBomb, Opta, and Second Spectrum. Your local 5-a-side league has **nothing**. OpenPitch changes that.

### The Problem
- Professional tracking systems cost $100K+/year
- No analytics tools exist for amateur/grassroots football
- Coaches at local level rely on memory and gut feeling

### The Solution
- **4-6 affordable cameras** around your turf → full pitch coverage
- **AI-powered computer vision** detects and tracks every player and the ball
- **LLM-powered analysis** generates tactical insights, player ratings, and match reports
- **Live dashboard** shows real-time stats during the match

---

## ✨ Features

### 🔍 Computer Vision Pipeline
- **Player Detection** — YOLOv8-based detection of all players, referees, and the ball
- **Multi-Object Tracking** — Consistent player tracking across frames using ByteTrack
- **Team Classification** — Automatic team assignment via jersey color analysis
- **Ball Tracking** — Multi-camera triangulated ball position tracking
- **Pitch Calibration** — Camera-to-pitch homography for accurate 2D tactical view

### 📊 Analytics Engine
- **Formation Detection** — Real-time team formation identification
- **Possession Tracking** — Per-team and per-player possession statistics
- **Pass Mapping** — Pass origin, destination, success rate, and passing networks
- **Heatmaps** — Player and team movement heatmaps
- **Shot Analysis** — Shot locations, xG estimation, on-target percentage
- **Pressing Metrics** — PPDA, pressing triggers, defensive intensity

### 🧠 LLM-Powered Analysis
- **Tactical Narratives** — AI-generated match analysis and commentary
- **Player Ratings** — Data-driven individual performance scores with justification
- **Team Comparison** — Strengths, weaknesses, and style analysis
- **Key Moment Breakdown** — AI identifies and explains turning points
- **Coaching Recommendations** — Training suggestions based on match data

### 📹 Multi-Camera Support
- Supports **4-6 camera** setups via RTSP/RTMP streams
- **Multi-view fusion** for full pitch coverage
- **Camera redundancy** — ball/player visible from multiple angles
- Works with IP cameras, GoPros, or even smartphones on tripods

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA support (RTX 3060+ recommended)
- 4+ cameras with RTSP/RTMP streaming capability

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/openpitch.git
cd openpitch

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -e ".[dev]"
```

### Quick Demo (Single Video)

```bash
# Analyze a local video file
openpitch analyze --source video.mp4 --output results/

# Analyze from URL
openpitch analyze --source "https://example.com/match.mp4" --output results/
```

### Multi-Camera Live Analysis

```bash
# Start with a config file defining your camera setup
openpitch live --config configs/my_tournament.yaml
```

### Configuration Example

```yaml
# configs/my_tournament.yaml
match:
  name: "Sunday League Final"
  teams:
    home: "FC Thunder"
    away: "United Stars"
  pitch_type: "7v7"  # 5v5, 7v7, 11v11

cameras:
  - id: cam1
    url: "rtsp://192.168.1.101:554/stream"
    position: "sideline_left"
    height_meters: 5.0
  - id: cam2
    url: "rtsp://192.168.1.102:554/stream"
    position: "sideline_right"
    height_meters: 5.0
  - id: cam3
    url: "rtsp://192.168.1.103:554/stream"
    position: "birds_eye"
    height_meters: 8.0
  - id: cam4
    url: "rtsp://192.168.1.104:554/stream"
    position: "behind_goal_a"
    height_meters: 3.0

processing:
  detection_model: "yolov8s"  # yolov8n (fast) | yolov8s (balanced) | yolov8m (accurate)
  tracker: "bytetrack"
  fps: 15  # Process every Nth frame
  device: "cuda:0"

analysis:
  llm_provider: "openai"  # openai | anthropic | google | local
  llm_model: "gpt-4o"
  analysis_interval: 300  # Generate LLM analysis every N seconds
  
output:
  dashboard: true
  dashboard_port: 8080
  save_tracking_data: true
  generate_report: true
```

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    OpenPitch System                        │
│                                                            │
│  ┌─────────┐  ┌──────────────┐  ┌───────────────────┐    │
│  │ Cameras  │→│ Stream Ingest │→│  CV Pipeline       │    │
│  │ (4-6)   │  │ & Frame Sync  │  │  • YOLOv8 Detect  │    │
│  └─────────┘  └──────────────┘  │  • ByteTrack       │    │
│                                  │  • Team Classify   │    │
│                                  │  • Ball Track      │    │
│                                  └────────┬──────────┘    │
│                                           │                │
│                                  ┌────────▼──────────┐    │
│                                  │ Multi-View Fusion  │    │
│                                  │ • Homography       │    │
│                                  │ • Position Merge   │    │
│                                  │ • 2D Pitch Map     │    │
│                                  └────────┬──────────┘    │
│                                           │                │
│                    ┌──────────────────────┼────────┐      │
│                    │                      │        │      │
│           ┌────────▼──────┐  ┌───────────▼┐  ┌───▼────┐ │
│           │ Analytics     │  │ LLM Engine  │  │ Live   │ │
│           │ • Formations  │  │ • Tactical  │  │ Dash-  │ │
│           │ • Possession  │  │   Analysis  │  │ board  │ │
│           │ • Passes/Shots│  │ • Ratings   │  │        │ │
│           │ • Heatmaps    │  │ • Reports   │  │        │ │
│           └───────────────┘  └────────────┘  └────────┘ │
└──────────────────────────────────────────────────────────┘
```

---

## 📹 Camera Setup

### Recommended Placement

```
                    Camera 3 (Bird's eye, elevated center)
                    ┌──────────────────────────────────┐
                    │              PITCH                │
   Camera 1         │                                    │         Camera 2
   (Sideline left)  │                                    │  (Sideline right)
                    │                                    │
                    └──────────────────────────────────┘
              Camera 4                              Camera 5
          (Behind Goal A)                       (Behind Goal B)
```

### Hardware Options (Budget → Pro)

| Option | Cost/Camera | Best For |
|---|---|---|
| 📱 Smartphones on tripods | $0 (use existing) | MVP / testing |
| 📷 IP cameras (Reolink, Hikvision) | $80-200 | Production setup |
| 🎬 GoPro Hero 12+ | $300-400 | High quality, wide angle |
| 🏭 Industrial cameras (FLIR) | $500-1000 | Maximum FPS/quality |

---

## 🗺️ Roadmap

### v0.1.0 — Single Camera MVP *(current)*
- [x] Project structure and documentation
- [ ] Single-camera player detection (YOLOv8)
- [ ] Player tracking (ByteTrack)
- [ ] Team classification (jersey colors)
- [ ] Basic stats (possession, heatmap)
- [ ] Post-match LLM summary
- [ ] Simple web dashboard

### v0.2.0 — Multi-Camera
- [ ] Camera calibration tooling
- [ ] Multi-camera frame synchronization
- [ ] Multi-view player fusion
- [ ] Ball triangulation
- [ ] 2D tactical pitch map

### v0.3.0 — Live Analysis
- [ ] RTSP stream ingestion
- [ ] Real-time processing pipeline
- [ ] Live dashboard with WebSocket
- [ ] Event-triggered LLM commentary

### v0.4.0 — Advanced Analytics
- [ ] Pass network visualization
- [ ] xG model
- [ ] Formation change detection
- [ ] Pressing metrics (PPDA)
- [ ] Player distance/speed estimation

### v1.0.0 — Production Ready
- [ ] Mobile app for coaches
- [ ] PDF/video match reports
- [ ] Tournament management
- [ ] Historical data & progression tracking
- [ ] Community model zoo

---

## 🤝 Contributing

We welcome contributions from **developers, coaches, data scientists, and football enthusiasts**!

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Ways to Contribute
- 🐛 Report bugs and request features
- 💻 Submit pull requests
- 📊 Share anonymized tracking datasets
- 🧠 Improve detection/tracking models
- 🎨 Build dashboard visualizations
- 📝 Write documentation and tutorials
- 🌍 Translate to other languages

---

## 📜 License

OpenPitch is released under the [MIT License](LICENSE). See `LICENSE` for details.

---

## 🙏 Acknowledgments

Built with amazing open-source tools:
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — Object detection
- [Roboflow Supervision](https://github.com/roboflow/supervision) — Detection & tracking utilities
- [SoccerNet](https://www.soccer-net.org/) — Football-specific ML benchmarks
- [mplsoccer](https://github.com/andrewRowlworthy/mplsoccer) — Football pitch visualizations

---

<p align="center">
  <strong>Every pitch deserves a data scientist. ⚽</strong>
</p>
