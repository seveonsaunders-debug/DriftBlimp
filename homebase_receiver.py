"""Receive ESP32 JPEGs, run YOLO and expose search results to the UI server.
Run: python homebase_receiver.py --model glasses.pt yolo11n.pt
The camera continues sending POST /upload to port 5000; no firmware change needed
other than setting its Homebase IP address for the current Wi-Fi network.
"""
import argparse
import math
import os
import threading
import time
import uuid
from pathlib import Path
from queue import Queue, Empty, Full

os.environ['OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS'] = '0'
import cv2
import numpy as np
from flask import Flask, request, jsonify, Response
from ultralytics import YOLO

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024
status_lock = threading.Lock()
image_queue = Queue(maxsize=1)
BOOT_ID = uuid.uuid4().hex
models = {}
model_names = {}
classes_by_name = {}
detection_status = {'event_id': 0, 'target_found': False, 'search_id': None,
                    'active': False, 'target': None, 'confidence': None,
                    'threshold': 0.5, 'boot_id': BOOT_ID, 'frames_received': 0}
target_class_id = None
target_model = None
found_jpeg = None
last_frame_time = None


def normalize(name):
    return ' '.join(name.casefold().split())


@app.post('/upload')
def receive_image():
    global last_frame_time
    if request.mimetype != 'image/jpeg':
        return jsonify(error='Expected JPEG'), 400
    # Bind this upload to the search active when it arrives. A frame decoded
    # or processed after a new search is started must not count for that search.
    with status_lock:
        search_id = detection_status['search_id'] if detection_status['active'] else None
    frame = cv2.imdecode(np.frombuffer(request.get_data(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error='Invalid image'), 400
    with status_lock:
        last_frame_time = time.monotonic()
        detection_status['frames_received'] += 1
        try:
            image_queue.get_nowait()
        except Empty:
            pass
        try:
            image_queue.put_nowait((search_id, frame))
        except Full:
            pass
    return jsonify(status='received'), 200


@app.get('/status')
def get_status():
    with status_lock:
        out = detection_status.copy()
        out['last_frame_age'] = None if last_frame_time is None else round(time.monotonic()-last_frame_time, 1)
    return jsonify(out)


@app.get('/classes')
def get_classes():
    return jsonify(sorted((entry[2] for entry in classes_by_name.values()), key=str.casefold))


@app.post('/target')
def set_target():
    global target_class_id, target_model, found_jpeg
    data = request.get_json(silent=True) or {}
    if not isinstance(data, dict) or not isinstance(data.get('name'), str):
        return jsonify(error='Target name is required'), 400
    key = normalize(data['name'])
    aliases = {'phone': 'cell phone', 'tv remote': 'remote', 'eyeglasses': 'glasses'}
    match = classes_by_name.get(key) or classes_by_name.get(aliases.get(key, ''))
    if not match:
        return jsonify(error='Target not in loaded models', classes=[e[2] for e in classes_by_name.values()]), 400
    try:
        threshold = float(data.get('confidence', 0.5))
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError
    except (TypeError, ValueError):
        return jsonify(error='Confidence must be greater than 0 and at most 1'), 400
    with status_lock:
        target_model, target_class_id, name = match
        found_jpeg = None
        search_id = uuid.uuid4().hex
        detection_status.update(search_id=search_id, target=name, threshold=threshold,
                                target_found=False, confidence=None, active=True, model=target_model)
        try:
            image_queue.get_nowait()
        except Empty:
            pass
        out = detection_status.copy()
    print(f'Search {search_id[:8]}: {name} using {target_model} at {threshold:.0%} confidence')
    return jsonify(out)


@app.post('/cancel')
def cancel():
    global found_jpeg
    data = request.get_json(silent=True) or {}
    with status_lock:
        if not isinstance(data, dict) or data.get('search_id') != detection_status['search_id']:
            return jsonify(error='Search no longer current'), 409
        detection_status.update(active=False, target_found=False, confidence=None, search_id=None)
        found_jpeg = None
    return jsonify(ok=True)


@app.get('/found_image')
def get_found_image():
    with status_lock:
        wanted = request.args.get('search_id')
        if (wanted and wanted != detection_status['search_id']) or found_jpeg is None:
            return jsonify(error='No image for this search'), 404
        jpeg = found_jpeg
    return Response(jpeg, mimetype='image/jpeg', headers={'Cache-Control': 'no-store'})


def crop_image(frame, box):
    """Include the object and some context, bounded by the actual frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return frame
    cw = min(w, max(1, int(max((x2-x1)*1.7, (y2-y1)*1.7*4/3))))
    ch = min(h, max(1, int(max((y2-y1)*1.7, cw*3/4))))
    left = max(0, min(w-cw, int((x1+x2-cw)/2)))
    top = max(0, min(h-ch, int((y1+y2-ch)/2)))
    return frame[top:top+ch, left:left+cw]


def process_frame(frame, frame_search_id, show_other=False):
    global found_jpeg
    with status_lock:
        sid = detection_status['search_id']
        active = detection_status['active'] and sid == frame_search_id
        cid = target_class_id
        model_key = target_model if active else (target_model or next(iter(models), None))
        threshold = detection_status['threshold']
        name = detection_status['target']
    preview = frame.copy()
    best = None
    count = 0
    if model_key is not None and (active or show_other):
        # Pass the threshold to YOLO too, so its default filtering does not
        # silently prevent detections at a lower configured confidence.
        results = models[model_key](frame, conf=threshold, verbose=False)[0]
        for b in results.boxes:
            conf = float(b.conf[0]); cls = int(b.cls[0])
            if conf < threshold:
                continue
            xy = tuple(map(int, b.xyxy[0]))
            if active and cls == cid and (best is None or conf > best[0]):
                best = (conf, xy)
            if not show_other and (not active or cls != cid):
                continue
            x1,y1,x2,y2 = xy
            cv2.rectangle(preview, (x1,y1), (x2,y2), (255,128,0), 2)
            cv2.putText(preview, f'{model_names[model_key][cls]} {conf:.1%}', (x1,max(y1-10,20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,128,0), 2)
            count += 1
    if best is not None:
        conf, xy = best
        # Encode from the unannotated source, not the preview overlay.
        ok, jpg = cv2.imencode('.jpg', crop_image(frame, xy), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            with status_lock:
                # Reject an inference that finished after cancel or retarget.
                if detection_status['active'] and detection_status['search_id'] == sid:
                    found_jpeg = jpg.tobytes()
                    detection_status.update(target_found=True, active=False, confidence=conf)
                    detection_status['event_id'] += 1
                    print(f'Found {name}: {conf:.1%}; event {detection_status["event_id"]}')
    with status_lock:
        state = detection_status.copy()
    label = (f'Found {state["target"]}: {state["confidence"]:.1%}' if state['target_found'] else
             f'Searching for {state["target"]}' if state['active'] else 'Waiting for a UI search')
    cv2.putText(preview, label, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    cv2.putText(preview, f'Objects: {count}', (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
    return preview


def main():
    global models, model_names, classes_by_name
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '--models', nargs='+', default=os.environ.get('DRIFT_MODELS', 'glasses.pt yolo11n.pt').split(),
                        help='One or more local .pt checkpoints; first model wins duplicate class names')
    parser.add_argument('--headless', action='store_true', help='Disable OpenCV preview')
    args = parser.parse_args()
    for value in args.model:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        if not path.is_file():
            raise SystemExit(f'Model not found: {path}. Supply --model PATH [PATH ...].')
        key = str(path.resolve())
        if key in models:
            continue
        yolo = YOLO(str(path))
        names = yolo.names if isinstance(yolo.names, dict) else dict(enumerate(yolo.names))
        models[key] = yolo
        model_names[key] = names
        for cid, name in names.items():
            classes_by_name.setdefault(normalize(name), (key, int(cid), name))
        print('Loaded model:', path, '| classes:', len(names))
    print('Available classes:', ', '.join(sorted(e[2] for e in classes_by_name.values())))
    print('Waiting for UI search and camera JPEG uploads on port 5000')
    threading.Thread(target=lambda: app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False), daemon=True).start()
    window = 'DriftBlimp Homebase Detection'
    show_other = False
    if not args.headless:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 960, 720)
        cv2.moveWindow(window, 100, 100)
    try:
        while True:
            try:
                sid, frame = image_queue.get(timeout=0.1)
                preview = process_frame(frame, sid, show_other)
                if not args.headless:
                    cv2.imshow(window, preview)
            except Empty:
                pass
            if not args.headless:
                key = cv2.waitKey(1) & 0xff
                if key == ord('q'):
                    break
                if key == ord('o'):
                    show_other = not show_other
    except KeyboardInterrupt:
        pass
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
