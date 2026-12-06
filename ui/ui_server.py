"""
DriftBlimp UI server
Sits between the iPad app and the home base receiver (homebase_receiver.py).
It also stores the item list and the item reference photos.

MOCK mode: pretends to be the home base. No blimp needed.
REAL mode (default): forwards searches to the real receiver on port 5000.
           Needs the receiver to have GET /classes and POST /target
           plus GET /status, GET /found_image, and POST /cancel.

Run from the ui folder:
    pip install fastapi uvicorn requests
    python -m uvicorn ui_server:app --host 0.0.0.0 --port 8000

Real mode (PowerShell):
    $env:DRIFT_MODE="real"
    python -m uvicorn ui_server:app --host 0.0.0.0 --port 8000

Item data lives in ui/data/ (items.json + photos/). That folder is
git-ignored automatically; do not force-add or commit personal photos.
"""
import json
import os
import threading
import time
import uuid

import requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

MODE = os.environ.get("DRIFT_MODE", "real").lower()          # "mock" or "real"
HB = os.environ.get("HOMEBASE_URL", "http://127.0.0.1:5000").rstrip("/")  # the real receiver
HERE = os.path.dirname(os.path.abspath(__file__))
STEP_SECONDS = 2.5
MOCK_CLASSES = ["glasses", "keyboard", "cell phone", "remote", "bottle", "cup", "book", "laptop", "mouse", "keys", "pill box"]
CATEGORIES = ["Everyday", "Medicine", "Other"]
MOCK_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480" viewBox="0 0 640 480">'
    '<rect width="640" height="480" fill="#dfe6f0"/>'
    '<rect x="190" y="150" width="260" height="180" rx="24" fill="#0a3d91"/>'
    '<text x="320" y="238" font-family="Verdana,Arial,sans-serif" font-size="34" '
    'font-weight="700" text-anchor="middle" fill="#ffffff">SAMPLE PHOTO</text>'
    '<text x="320" y="285" font-family="Verdana,Arial,sans-serif" font-size="22" '
    'text-anchor="middle" fill="#ffffff">(mock mode)</text></svg>'
)

app = FastAPI()

# ---------------------------------------------------------------- item storage
DATA = os.path.join(HERE, "data")
PHOTOS = os.path.join(DATA, "photos")
ITEMS_FILE = os.path.join(DATA, "items.json")
os.makedirs(PHOTOS, exist_ok=True)
_gi = os.path.join(DATA, ".gitignore")
if not os.path.exists(_gi):                  # keep personal photos out of GitHub
    with open(_gi, "w") as f:
        f.write("*\n")

LOCK = threading.Lock()


def _seed():
    names = [("Glasses", "Everyday", "glasses"), ("Keyboard", "Everyday", "keyboard"),
             ("Phone", "Everyday", "cell phone")]
    return [{"id": n + 1, "name": a, "cat": b, "model_class": c, "notes": "",
             "last_found": None} for n, (a, b, c) in enumerate(names)]


def _load():
    try:
        with open(ITEMS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return _seed()


def _save():
    tmp = ITEMS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(ITEMS, f, indent=2)
    os.replace(tmp, ITEMS_FILE)              # safe write: never a half-written file


ITEMS = _load()
_save()


def _photo_path(item_id, slot):
    return os.path.join(PHOTOS, f"{int(item_id)}_{int(slot)}.jpg")


def _public(item):
    out = dict(item)
    urls = []
    for s in range(3):
        p = _photo_path(item["id"], s)
        urls.append(f"/api/items/{item['id']}/photo/{s}?v={int(os.path.getmtime(p))}"
                    if os.path.exists(p) else None)
    out["photos"] = urls
    return out


def _find(item_id):
    for it in ITEMS:
        if it["id"] == item_id:
            return it
    raise HTTPException(404, "Item not found.")


class ItemBody(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    cat: str = "Everyday"
    model_class: str = Field(min_length=1, max_length=120)
    notes: str = Field(default="", max_length=500)


def _clean(body):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "Please give the item a name.")
    # Read currently loaded classes before acquiring the item storage lock.
    target = body.model_class.strip()
    available = classes()
    match = next((c for c in available if isinstance(c, str) and c.casefold() == target.casefold()), None)
    if not match:
        raise HTTPException(400, "Choose an object type supported by the loaded YOLO models.")
    return {"name": name, "cat": body.cat if body.cat in CATEGORIES else "Other",
            "model_class": match, "notes": body.notes.strip()}


@app.get("/api/items")
def list_items():
    with LOCK:
        return [_public(i) for i in ITEMS]


@app.post("/api/items")
def add_item(body: ItemBody):
    cleaned = _clean(body)
    with LOCK:
        item = {"id": max([i["id"] for i in ITEMS] + [0]) + 1,
                "last_found": None, **cleaned}
        ITEMS.append(item)
        _save()
        return _public(item)


@app.put("/api/items/{item_id}")
def edit_item(item_id: int, body: ItemBody):
    cleaned = _clean(body)
    with LOCK:
        item = _find(item_id)
        item.update(cleaned)
        _save()
        return _public(item)


@app.delete("/api/items/{item_id}")
def delete_item(item_id: int):
    with LOCK:
        item = _find(item_id)
        ITEMS.remove(item)
        _save()
        for s in range(3):
            try:
                os.remove(_photo_path(item_id, s))
            except OSError:
                pass
    return {"ok": True}


@app.put("/api/items/{item_id}/photo/{slot}")
async def put_photo(item_id: int, slot: int, request: Request):
    """Body = the raw JPEG bytes. Slots: 0 front, 1 top, 2 side."""
    with LOCK:
        _find(item_id)
    if slot not in (0, 1, 2):
        raise HTTPException(400, "Photo slot must be 0, 1 or 2.")
    data = await request.body()
    if len(data) > 5_000_000 or not data.startswith(b"\xff\xd8"):
        raise HTTPException(400, "Photo must be a JPEG under 5 MB.")
    with open(_photo_path(item_id, slot), "wb") as f:
        f.write(data)
    return {"ok": True}


@app.get("/api/items/{item_id}/photo/{slot}")
def get_photo(item_id: int, slot: int):
    p = _photo_path(item_id, slot)
    if slot not in (0, 1, 2) or not os.path.exists(p):
        raise HTTPException(404, "No photo.")
    return FileResponse(p, media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=3600"})


# ------------------------------------------------------------ blimp / home base
# STATE_LOCK serializes commands and polling; LOCK protects item storage.
STATE_LOCK = threading.RLock()
STATE = {"mode": "IDLE", "item_id": None, "t0": 0.0, "before_stop": None,
         "map_pct": 0, "battery": 85, "found": False, "baseline": 0,
         "hb_ok": False, "search_id": None, "error": None,
         "last_frame_age": None, "confidence": None, "target_item": None}
FOUND_JPEG = None

class SearchRequest(BaseModel):
    item_id: int | None = None
    model_class: str | None = Field(default=None, max_length=120)
    confidence: float = Field(default=float(os.environ.get("DRIFT_CONFIDENCE", "0.5")), gt=0, le=1)


def _elapsed():
    return time.monotonic() - STATE["t0"]


def _set(mode):
    STATE["mode"] = mode
    STATE["t0"] = time.monotonic()


def _mark_found():
    STATE["found"] = True
    with LOCK:
        for it in ITEMS:
            if it["id"] == STATE["item_id"]:
                it["last_found"] = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "room": None}
                _save()
                break


def _homebase(method, path, **kw):
    try:
        r = requests.request(method, HB + path, timeout=3, **kw)
        STATE["hb_ok"] = r.status_code < 500
        return r
    except requests.RequestException:
        STATE["hb_ok"] = False
        raise HTTPException(502, "Can't reach the Homebase. Check that the receiver is running.")


def _json(r):
    if not r.ok:
        raise HTTPException(502, "The Homebase returned an error.")
    try:
        return r.json()
    except ValueError:
        raise HTTPException(502, "Unexpected Homebase response.")


def _start_real(item, confidence):
    target = (item["model_class"] or item["name"]).strip()
    r = _homebase("POST", "/target", json={"name": target, "confidence": confidence})
    if r.status_code == 400:
        raise HTTPException(400, f'The loaded models cannot find "{item["name"]}". Choose a supported AI class in Caregiver settings.')
    data = _json(r)
    if not isinstance(data, dict) or not data.get("search_id"):
        raise HTTPException(502, "Install the updated Homebase receiver (search_id missing).")
    STATE.update(search_id=data["search_id"], baseline=data["event_id"], threshold=confidence)


def _clear_result():
    global FOUND_JPEG
    FOUND_JPEG = None
    STATE.update(found=False, confidence=None, error=None)


def _cancel_real():
    sid = STATE["search_id"]
    if sid:
        r = _homebase("POST", "/cancel", json={"search_id": sid})
        if not r.ok and r.status_code != 409:
            raise HTTPException(502, "Homebase could not cancel the search.")
    STATE["search_id"] = None


@app.get("/api/status")
def status():
    global FOUND_JPEG
    with STATE_LOCK:
        mode = STATE["mode"]
        stage = 0
        if MODE == "real":
            try:
                data = _json(_homebase("GET", "/status"))
                STATE["hb_ok"] = True
                STATE["last_frame_age"] = data.get("last_frame_age")
                if mode == "SEARCHING":
                    if data.get("search_id") != STATE["search_id"]:
                        STATE["error"] = "The Homebase restarted or the search changed. Please try again."
                        _set("ERROR")
                    elif data.get("target_found") and data.get("event_id", 0) > STATE["baseline"]:
                        r = _homebase("GET", "/found_image", params={"search_id": STATE["search_id"]})
                        if r.ok and r.content.startswith(b"\xff\xd8"):
                            FOUND_JPEG = r.content  # RAM only, tied to current search
                            STATE["confidence"] = data.get("confidence")
                            _mark_found()
                            _set("FOUND")
                    else:
                        stage = 1 if STATE["last_frame_age"] is not None and STATE["last_frame_age"] < 15 else 0
            except (HTTPException, ValueError, TypeError, KeyError):
                STATE["hb_ok"] = False
        else:
            if mode == "SEARCHING":
                stage = int(_elapsed() // STEP_SECONDS)
                if stage >= 3:
                    _mark_found()
                    _set("RETURNING")
                    stage = 0
            if STATE["mode"] == "RETURNING":
                stage = min(3, int(_elapsed() // STEP_SECONDS))
                if stage >= 3:
                    STATE["mode"] = "DOCKED"
        if STATE["mode"] == "MAPPING":
            STATE["map_pct"] = min(100, int(_elapsed() / 0.7) * 4)
        return {"mode": STATE["mode"], "stage": stage, "item_id": STATE["item_id"],
                "found": STATE["found"], "battery": STATE["battery"], "map_pct": STATE["map_pct"],
                "demo": MODE != "real", "homebase_ok": MODE != "real" or STATE["hb_ok"],
                "search_id": STATE["search_id"], "error": STATE["error"],
                "target_item": STATE["target_item"],
                "last_frame_age": STATE["last_frame_age"], "confidence": STATE["confidence"]}


@app.get("/api/classes")
def classes():
    with STATE_LOCK:
        return _json(_homebase("GET", "/classes")) if MODE == "real" else MOCK_CLASSES


@app.get("/api/found_image")
def found_image(search_id: str | None = None):
    with STATE_LOCK:
        if MODE != "real":
            return Response(MOCK_SVG, media_type="image/svg+xml", headers={"Cache-Control": "no-store"})
        if FOUND_JPEG is None or (search_id and search_id != STATE["search_id"]):
            raise HTTPException(404, "No image for this search.")
        return Response(FOUND_JPEG, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/search")
def search(req: SearchRequest):
    with STATE_LOCK:
        if (req.item_id is None) == (req.model_class is None):
            raise HTTPException(400, "Choose one registered item or detectable class.")
        if req.item_id is not None:
            with LOCK:
                item = _public(_find(req.item_id))
        else:
            target = req.model_class.strip()
            if not target:
                raise HTTPException(400, "Choose an object.")
            if MODE != "real" and target not in MOCK_CLASSES:
                raise HTTPException(400, "Class not available in demo mode.")
            item = {"id": None, "name": {"cell phone": "Phone"}.get(target, target.capitalize()),
                    "model_class": target, "photos": []}
        if MODE == "real":
            _start_real(item, req.confidence)
        else:
            STATE["search_id"] = uuid.uuid4().hex
        _clear_result()
        STATE["item_id"] = req.item_id
        STATE["target_item"] = item
        _set("SEARCHING")
        return {"ok": True, "search_id": STATE["search_id"]}


@app.post("/api/ack")
def acknowledge():
    with STATE_LOCK:
        # Detection is already disarmed; keep acknowledgment usable if the receiver is offline.
        STATE["search_id"] = None
        _clear_result()
        _set("IDLE")
        return {"ok": True}


@app.post("/api/return_home")
def return_home():
    with STATE_LOCK:
        if MODE == "real":
            _cancel_real()
            _clear_result()
            _set("IDLE")
        else:
            _set("RETURNING")
        return {"ok": True, "message": "Search ended" if MODE == "real" else "Simulated return"}


@app.post("/api/estop")
def estop():
    with STATE_LOCK:
        if STATE["mode"] != "ESTOPPED":
            prev = STATE["mode"]
            if MODE == "real" and prev == "SEARCHING":
                _cancel_real()
            STATE["before_stop"] = prev
            _set("ESTOPPED")
        return {"ok": True, "message": "Software paused; physical stop not connected"}


@app.post("/api/resume")
def resume():
    with STATE_LOCK:
        prev = STATE["before_stop"] or "IDLE"
        if MODE == "real" and prev == "SEARCHING":
            item = STATE["target_item"]
            if not item:
                raise HTTPException(409, "No previous search to resume.")
            _start_real(item, STATE.get("threshold", 0.5))
            _clear_result()
        _set(prev)
        return {"ok": True}


@app.post("/api/power_off")
def power_off():
    with STATE_LOCK:
        if MODE == "real" and STATE["mode"] == "SEARCHING":
            _cancel_real()
        STATE["search_id"] = None
        _clear_result()
        _set("IDLE")
        return {"ok": True, "message": "Software idle; physical power control not connected"}


@app.post("/api/setup/start")
def setup_start():
    with STATE_LOCK:
        if MODE == "real" and STATE["mode"] == "SEARCHING":
            _cancel_real()
        _clear_result()
        STATE["map_pct"] = 0
        _set("MAPPING")
        return {"ok": True, "message": "Simulated mapping started"}


@app.post("/api/setup/finish")
def setup_finish():
    with STATE_LOCK:
        _set("IDLE")
        return {"ok": True}


@app.get("/")
def home():
    return RedirectResponse("/driftblimp-ui.html")


@app.get("/driftblimp-ui.html")
def page():
    # Serve ONLY the page itself, so data/ and the source code are not browsable.
    return FileResponse(os.path.join(HERE, "driftblimp-ui.html"),
                        headers={"Cache-Control": "no-cache"})
