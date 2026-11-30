# SMART TRAFFIC CONTROL — upgraded build

## Features
- Separate Junction Control and Emergency Priority pages
- Four simulated junction controllers with density, phase and mode controls
- Emergency dispatch form for Ambulance / Fire Engine / Police, with all-red safety interval
- Analytics charts with explicitly labelled demonstration values until real AI measurements are available
- RTSP CCTV / IP camera and local webcam (`0`) connection interface
- YOLO11 live frame detection, vehicle class counts, density estimate and annotated MJPEG preview
- Optional uploaded-video analysis remains available
- DDCO logic circuit and six-state FSM simulator

## Run on Windows (PowerShell)
Open this folder in VS Code, then run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

If you already have a virtual environment and dependencies installed, simply run `python app.py`.

## Connect CCTV
1. Open AI Detection.
2. Enter your camera's RTSP URL, e.g. `rtsp://username:password@192.168.1.20:554/stream1`.
3. Click CONNECT CAMERA.
4. The camera must be reachable from this PC and its RTSP stream path/credentials must be correct.
5. For a locally attached USB webcam, enter `0` (some systems use `1`).

The application uses OpenCV to read the stream and YOLO11 (`models/yolo11n.pt`) to annotate frames. A failed connection is reported in the camera status. Camera feed access can vary by CCTV/NVR model, firewall, codec and network.

## Important notes
- Dashboard analytics initially show clearly labelled illustrative/demo values; they are not real traffic measurements. Camera/video results replace the relevant live metrics when available.
- Frame counts are detections in each frame, not unique tracked vehicles.
- This is a classroom software simulation. Do not connect it to or use it to control real public-road traffic signals. Real deployments require certified hardware, fail-safe engineering, validation and authorization.
