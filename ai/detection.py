from pathlib import Path
import cv2

VEHICLE_CLASSES = {2:"Car", 3:"Motorcycle", 5:"Bus", 7:"Truck"}

def density_label(average):
    if average < 4: return "Low"
    if average < 12: return "Medium"
    return "High"

def analyze_video(input_path: Path, output_path: Path, model_path: Path):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("AI packages are missing. Run: pip install -r requirements.txt") from exc
    if not model_path.exists():
        raise RuntimeError("YOLO model not found at models/yolo11n.pt. Copy your yolo11n.pt file into the models folder.")
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video. Try an MP4 encoded with H.264.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 120: fps = 20.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = min(1.0, 960 / max(width,height))
    out_w, out_h = max(2,int(width*scale)), max(2,int(height*scale))
    out_w -= out_w % 2; out_h -= out_h % 2
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w,out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create annotated MP4 output.")
    model = YOLO(str(model_path))
    class_counts = {v:0 for v in VEHICLE_CLASSES.values()}
    frame_count=0; total=0; peak=0
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            if scale != 1.0: frame=cv2.resize(frame,(out_w,out_h))
            pred = model.predict(frame, imgsz=640, conf=0.30, verbose=False)[0]
            count=0
            if pred.boxes is not None:
                for box in pred.boxes:
                    cid=int(box.cls[0].item())
                    if cid in VEHICLE_CLASSES:
                        class_counts[VEHICLE_CLASSES[cid]] += 1
                        count += 1
            annotated=pred.plot()
            cv2.putText(annotated,f"Vehicles in frame: {count}",(18,35),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,255),2)
            writer.write(annotated)
            frame_count += 1; total += count; peak=max(peak,count)
    finally:
        cap.release(); writer.release()
    if frame_count == 0: raise RuntimeError("No readable frames found in the uploaded video.")
    avg=total/frame_count
    return {
        "frames_processed":frame_count, "average_vehicles_per_frame":round(avg,2),
        "maximum_vehicles":peak, "density":density_label(avg),
        "class_detections":class_counts,
        "note":"Counts are per-frame detections; the same vehicle can be counted in multiple frames."
    }
