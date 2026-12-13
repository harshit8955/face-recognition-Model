# Face Emotion AI

A responsive, full-stack **Facial Expression Recognition** web application built with **FastAPI**, **OpenCV**, and a **Vision Transformer (ViT)** deep learning model (`trpakov/vit-face-expression`).

Works on **Desktop**, **Android**, and **iPhone** browsers for both **image uploads** and **live camera streams**.

## Features
- **7 Emotion Categories:** Happy, Sad, Angry, Fear, Surprise, Disgust, Neutral
- **Multi-Face Detection:** Detects and analyzes multiple faces in a single image or video frame
- **Live Camera Mode:** Real-time bounding boxes, confidence scores, front/back camera toggle, and snapshot download
- **Upload Mode:** Drag-and-drop or file picker with instant probability breakdown

## Quick Start

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run the server
uvicorn app:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` in your browser.
> **Note for Mobile Testing:** Browsers require HTTPS (or `localhost`) for `getUserMedia` camera access. For testing on Android/iPhone over a local network, use a tunnel (e.g., `ngrok` or `cloudflared`) or HTTPS reverse proxy.
