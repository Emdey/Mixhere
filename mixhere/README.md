# 🎵 MixHere

A clean, browser-based audio metadata & watermark remover.
Built as a bug-free alternative to MMM — **no FFmpeg required**.

## Features
- Strips all metadata (ID3, RIFF, FLAC tags)
- Spectral cleaning to disrupt AI watermark patterns
- Paranoid mode for deeper cleaning
- Drag-and-drop web UI
- Works on MP3, WAV, FLAC, OGG, AIFF

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run
```bash
python app.py
```

### 3. Open browser
Go to: **http://127.0.0.1:5000**

That's it — drag your audio file in and download the cleaned version.

## Requirements
- Python 3.9+
- No FFmpeg needed
- No cmake needed
- Works on Mac, Windows, Linux

## Legal
Use only on audio files you own or have explicit permission to modify.
