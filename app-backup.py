from flask import Flask, render_template, jsonify, request, Response
from datetime import datetime
from threading import RLock, Thread, Event
from pathlib import Path
from collections import deque
import os, uuid, json, time
import cv2

BASE = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = BASE / "uploads"
app.config["OUTPUT_FOLDER"] = BASE / "static" / "detections"
app.config["LOG_FILE"] = BASE / "logs" / "events.jsonl"
for folder in (app.config["UPLOAD_FOLDER"], app.config["OUTPUT_FOLDER"], BASE/"logs"):
    folder.mkdir(parents=True, exist_ok=True)

LOCK = RLock()
PHASES = ["NS_GREEN", "NS_YELLOW", "ALL_RED_1", "EW_GREEN", "EW_YELLOW", "ALL_RED_2"]
PHASE_LABELS = {
    "NS_GREEN":"North / South Green", "NS_YELLOW":"North / South Yellow",
    "ALL_RED_1":"All Red Safety Interval", "EW_GREEN":"East / West Green",
    "EW_YELLOW":"East / West Yellow", "ALL_RED_2":"All Red Safety Interval"
}
DENSITY_SECONDS = {"Low": 10, "Medium": 20, "High": 35}
# Clearly labelled demonstration values. Real camera/video detections replace Junction 01.
DEMO_VEHICLES = [18, 27, 12, 34]
DEMO_CLASSES = {"Car": 46, "Motorcycle": 28, "Bus": 7, "Truck": 11}
junctions = {
    f"Junction 0{i}": {
        "phase_index": [0,3,0,3][i-1], "density":["Medium","High","Low","Medium"][i-1],
        "vehicles":DEMO_VEHICLES[i-1], "cycles": [12,9,15,7][i-1],
        "emergency":False, "emergency_type":None, "emergency_direction":None, "mode":"AUTO", "green_remaining": [20,35,10,20][i-1],
        "history":deque(([12,16,14,18,17,18] if i==1 else [20,22,25,23,27,DEMO_VEHICLES[i-1]]), maxlen=30),
        "last_updated":time.time()
    } for i in range(1,5)
}
events = deque(maxlen=150)
video_results = deque(maxlen=30)
demo_class_counts = dict(DEMO_CLASSES)
DEMO_HOURLY = [21, 28, 35, 31, 44, 52, 47, 61, 55, 68, 59, 73]

camera = {"running":False, "source":None, "error":None, "vehicles":0, "density":"—",
          "classes":{k:0 for k in ("Car","Motorcycle","Bus","Truck")}, "last_frame":None,
          "thread":None, "stop":Event(), "fps":0, "started_at":None}

def log_event(message, kind="INFO"):
    item = {"time":datetime.now().strftime("%H:%M:%S"), "kind":kind, "message":message}
    events.appendleft(item)
    try:
        with open(app.config["LOG_FILE"], "a", encoding="utf-8") as f:
            f.write(json.dumps(item) + "\n")
    except OSError:
        pass

def density_label(count):
    if count < 8: return "Low"
    if count < 20: return "Medium"
    return "High"

def phase_info(j):
    phase = PHASES[j["phase_index"]]
    return {"phase":phase, "phase_label":PHASE_LABELS[phase],
        "signal_color":"green" if "GREEN" in phase else "yellow" if "YELLOW" in phase else "red",
        "green_seconds":DENSITY_SECONDS[j["density"]]}

def junction_payload(name, j):
    return {"name":name, **phase_info(j), "density":j["density"], "vehicles":j["vehicles"],
        "cycles":j["cycles"], "emergency":j["emergency"], "emergency_type":j.get("emergency_type"), "emergency_direction":j.get("emergency_direction"), "mode":j["mode"],
        "green_remaining":j["green_remaining"], "history":list(j["history"])}

def advance_junction(name, j):
    if j["emergency"]:
        j["phase_index"] = (0 if j.get("emergency_direction")=="North / South" else 3) if j["phase_index"] in (2,5) else (2 if j.get("emergency_direction")=="North / South" else 5)
        j["green_remaining"] = DENSITY_SECONDS[j["density"]]
        return
    previous = j["phase_index"]
    j["phase_index"] = (previous + 1) % len(PHASES)
    if previous == 5: j["cycles"] += 1
    j["green_remaining"] = DENSITY_SECONDS[j["density"]] if j["phase_index"] in (0,3) else (3 if j["phase_index"] in (1,4) else 2)

@app.get("/")
def index():
    return render_template("index.html")

@app.get("/api/state")
def api_state():
    with LOCK:
        data = [junction_payload(n,j) for n,j in junctions.items()]
        return jsonify({"junctions":data, "server_time":datetime.now().strftime("%H:%M:%S"),
            "total_vehicles":sum(j["vehicles"] for j in junctions.values()),
            "active_emergencies":sum(1 for j in junctions.values() if j["emergency"]),
            "junction_count":len(junctions), "events":list(events)[:12],
            "video_results":list(video_results)[:5], "demo_mode":not bool(video_results) and not camera["running"],
            "class_counts":demo_class_counts, "hourly_traffic":DEMO_HOURLY,
            "camera":{k:camera[k] for k in ("running","source","error","vehicles","density","classes","fps","started_at")}})

@app.post("/api/action")
def api_action():
    body=request.get_json(silent=True) or {}; name=body.get("junction"); command=body.get("command")
    with LOCK:
        j=junctions.get(name)
        if not j: return jsonify(error="Unknown junction"),404
        if command=="advance":
            advance_junction(name,j); log_event(f"{name}: advanced to {PHASES[j['phase_index']]}")
        elif command=="density":
            value=body.get("value")
            if value not in DENSITY_SECONDS: return jsonify(error="Invalid density"),400
            j["density"]=value; j["green_remaining"]=DENSITY_SECONDS[value]; log_event(f"{name}: density set to {value}")
        elif command=="emergency":
            j["emergency"]=bool(body.get("value"))
            if j["emergency"]:
                j["emergency_type"]=body.get("vehicle_type","Emergency vehicle")
                j["emergency_direction"]=body.get("direction","North / South")
                j["phase_index"]=2 if j["emergency_direction"]=="North / South" else 5
                log_event(f"{j['emergency_type']} priority requested at {name} ({j['emergency_direction']}); all-red safety interval initiated","ALERT")
            else:
                j["emergency_type"]=None; j["emergency_direction"]=None; j["phase_index"]=0
                log_event(f"Emergency cleared at {name}","INFO")
        elif command=="mode":
            value=body.get("value")
            if value not in ("AUTO","MANUAL"): return jsonify(error="Invalid mode"),400
            j["mode"]=value; log_event(f"{name}: mode changed to {value}")
        elif command=="reset":
            j.update(phase_index=0,cycles=0,emergency=False,emergency_type=None,emergency_direction=None,mode="AUTO",green_remaining=20)
            log_event(f"{name}: controller reset","WARNING")
        else: return jsonify(error="Unknown command"),400
        return jsonify(junction_payload(name,j))

@app.post("/api/reset-all")
def reset_all():
    with LOCK:
        for j in junctions.values(): j.update(phase_index=0,cycles=0,emergency=False,emergency_type=None,emergency_direction=None,mode="AUTO",green_remaining=20)
        log_event("All junction controllers reset","WARNING")
    return jsonify(message="All junctions reset")

@app.get("/api/logs")
def api_logs(): return jsonify(list(events))

@app.post("/api/detection")
def api_detection():
    uploaded=request.files.get("video")
    if not uploaded or not uploaded.filename: return jsonify(error="Choose a video file first."),400
    ext=Path(uploaded.filename).suffix.lower()
    if ext not in {".mp4",".avi",".mov",".mkv",".webm"}: return jsonify(error="Supported formats: MP4, AVI, MOV, MKV, WEBM."),400
    token=uuid.uuid4().hex[:10]; input_path=app.config["UPLOAD_FOLDER"]/f"{token}{ext}"
    output_name=f"annotated_{token}.mp4"; output_path=app.config["OUTPUT_FOLDER"]/output_name
    uploaded.save(input_path)
    try:
        from ai.detection import analyze_video
        result=analyze_video(input_path,output_path,BASE/"models"/"yolo11n.pt")
        result["video_url"]=f"/static/detections/{output_name}"; result["created_at"]=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        video_results.appendleft(result)
        with LOCK:
            j=junctions["Junction 01"]; j["vehicles"]=result["maximum_vehicles"]; j["density"]=result["density"]
            j["green_remaining"]=DENSITY_SECONDS[result["density"]]; j["history"].append(j["vehicles"])
            demo_class_counts.update(result["class_detections"])
        log_event(f"AI video analysis complete: {result['density']} density, peak {result['maximum_vehicles']} vehicles","AI")
        return jsonify(result)
    except Exception as e:
        app.logger.exception("Video analysis failed"); return jsonify(error=str(e)),500
    finally:
        try: input_path.unlink(missing_ok=True)
        except OSError: pass

def camera_worker(source):
    try:
        from ultralytics import YOLO
        model_path=BASE/"models"/"yolo11n.pt"
        if not model_path.exists(): raise RuntimeError("models/yolo11n.pt is missing.")
        model=YOLO(str(model_path))
        cap=cv2.VideoCapture(source)
        if not cap.isOpened(): raise RuntimeError("Cannot open camera stream. Check the RTSP URL, credentials and network access.")
        last=time.time(); frame_counter=0
        while not camera["stop"].is_set():
            ok,frame=cap.read()
            if not ok:
                time.sleep(.15); continue
            pred=model.predict(frame, imgsz=640, conf=.30, verbose=False)[0]
            counts={k:0 for k in ("Car","Motorcycle","Bus","Truck")}
            if pred.boxes is not None:
                from ai.detection import VEHICLE_CLASSES
                for box in pred.boxes:
                    cid=int(box.cls[0].item())
                    if cid in VEHICLE_CLASSES: counts[VEHICLE_CLASSES[cid]]+=1
            total=sum(counts.values()); annotated=pred.plot()
            cv2.putText(annotated,f"VEHICLES: {total} | DENSITY: {density_label(total).upper()}",
                (18,38),cv2.FONT_HERSHEY_SIMPLEX,.8,(50,235,220),2)
            ok,buf=cv2.imencode(".jpg",annotated)
            if ok:
                with LOCK: camera["last_frame"]=buf.tobytes()
            now=time.time()
            with LOCK:
                camera.update(vehicles=total,density=density_label(total),classes=counts,
                    fps=round(1/max(.001,now-last),1),error=None)
                j=junctions["Junction 01"]; j["vehicles"]=total; j["density"]=density_label(total)
                j["green_remaining"]=DENSITY_SECONDS[j["density"]]; j["history"].append(total)
                demo_class_counts.update(counts)
            last=now; frame_counter+=1
        cap.release()
    except Exception as exc:
        with LOCK:
            camera["error"]=str(exc); camera["running"]=False
        log_event(f"CCTV camera error: {exc}","WARNING")
    finally:
        with LOCK: camera["running"]=False

@app.post("/api/camera/start")
def camera_start():
    body=request.get_json(silent=True) or {}; source=(body.get("source") or "").strip()
    if not source: return jsonify(error="Enter an RTSP URL or camera source (for example rtsp://user:password@192.168.1.10:554/stream1)."),400
    if source.isdigit(): source=int(source)
    with LOCK:
        if camera["running"]: return jsonify(error="Camera is already running."),409
        camera.update(running=True,source=str(source),error=None,vehicles=0,density="—",started_at=datetime.now().strftime("%H:%M:%S"))
        camera["stop"]=Event()
        t=Thread(target=camera_worker,args=(source,),daemon=True); camera["thread"]=t; t.start()
    log_event(f"CCTV connection requested: {source if isinstance(source,int) else 'RTSP stream'}","AI")
    return jsonify(message="Camera connection started. Waiting for first frames.")

@app.post("/api/camera/stop")
def camera_stop():
    camera["stop"].set()
    with LOCK: camera["running"]=False; camera["source"]=None
    log_event("CCTV camera disconnected","WARNING")
    return jsonify(message="Camera stopped.")

@app.get("/camera/stream")
def camera_stream():
    def generate():
        while True:
            with LOCK: frame=camera["last_frame"]
            if frame:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"+frame+b"\r\n")
            time.sleep(.08)
    return Response(generate(),mimetype="multipart/x-mixed-replace; boundary=frame")

@app.get("/api/health")
def health():
    return jsonify(status="online",ai_model_exists=(BASE/"models"/"yolo11n.pt").exists(),camera_connected=camera["running"])

if __name__=="__main__":
    log_event("Smart Traffic Control started")
    app.run(host="127.0.0.1",port=5000,debug=False,threaded=True)
