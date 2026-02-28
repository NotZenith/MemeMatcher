# 🎭 MemeMatcher Pro

A high-performance real-time computer vision application that leverages MediaPipe to match user facial expressions and hand gestures with iconic internet memes.

## 🚀 Enhancements (Feb 2026 Update)

- **Modular Architecture**: Decoupled detection engine, similarity scoring, and UI rendering.
- **Dynamic Configuration**: External config.json for fine-tuning weights and performance.
- **Temporal Smoothing**: Intelligent history buffering to prevent frame-to-frame flicker.
- **Snapshot Mode**: Capture and save your best meme matches instantly.
- **Improved UI**: Modern overlay with FPS tracking and confidence indicators.

## 🛠️ Tech Stack

- **MediaPipe**: Landmark detection (Face Mesh & Hands)
- **OpenCV**: High-speed image processing and UI
- **NumPy**: Vectorized similarity calculations

## 📦 Installation

1. Install requirements:
   `ash
   pip install -r requirements.txt
   `
2. Run the app:
   `ash
   python main.py
   `

## 🎮 Controls

- **Q**: Quit Application
- **S**: Save Snapshot to /matches directory
