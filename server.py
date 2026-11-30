#!/usr/bin/env python3
"""
Connected Design A: upload a protocol PDF, add optional equipment, generate steps, frames and videos with rag_img.py.

Setup (put server.py, index.html, rag_img.py and the expvid_data folder all in the same folder):
  pip install flask requests pypdf scikit-learn opencv-python-headless huggingface_hub
  export WAVESPEED_API_KEY="your-key"
  python server.py            # then open http://localhost:5000
Optional env: PORT, WORKERS (parallel steps, default 3), DURATION (5 or 10, default 10), EXPVID_DIR.
Generating a step makes one image and one video, billed by WaveSpeed.
"""
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

import rag_img as R

ROOT = Path(__file__).parent
WORK, MEDIA = ROOT / "workspace", ROOT / "workspace" / "media"
MEDIA.mkdir(parents=True, exist_ok=True)
DUR, EXPVID = int(os.environ.get("DURATION", 10)), os.environ.get("EXPVID_DIR", "expvid_data")
POOL = ThreadPoolExecutor(int(os.environ.get("WORKERS", 3)))
R.TECH_SYSTEM += "\nIf the background lists EQUIPMENT AVAILABLE IN THIS LAB, depict only that equipment and describe how it looks."
UI_SYSTEM = (
    "You turn one lab step into content for a step-by-step guide. Output only JSON: "
    '{"title": "2-5 word step title", "moves": ["3 to 4 short imperative captions, each under 9 words, in order"], '
    '"key_points": ["2 to 4 short points on doing it right"], "expected": "one sentence: what it looks like when done", '
    '"tips": [{"text": "one practical tip the protocol does not state", "cat": "mistake|technique|equipment"}]}. '
    "Use only facts from the step and protocol; do not invent numbers."
)
app = Flask(__name__, static_folder=None)
ST = {"steps": [], "message": "", "equipment": "", "protocol": ""}
_idx = {}


def index():
    if "i" not in _idx:
        clips = R.load_expvid_corpus(EXPVID)
        _idx["i"] = R.CaptionIndex(clips) if clips else None
    return _idx["i"]


def say(s, stage):
    s["stage"], ST["message"] = stage, f"Step {s['id']}: {stage}"


def keyframes(video, out, i):
    import cv2
    cap, urls = cv2.VideoCapture(str(video)), []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for k, f in enumerate((0.02, 0.5, 0.97)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * f))
        ok, img = cap.read()
        if ok:
            cv2.imwrite(str(out / f"kf{k}.jpg"), img)
            urls.append(f"/media/step{i}/kf{k}.jpg")
    cap.release()
    return urls if len(urls) == 3 else None


def run_step(i):
    s = next(x for x in ST["steps"] if x["id"] == i)
    out = MEDIA / f"step{i}"
    out.mkdir(parents=True, exist_ok=True)
    try:
        s["status"] = "working"
        say(s, "writing the script")
        eq = ST["equipment"].strip()
        bg = (f"EQUIPMENT AVAILABLE IN THIS LAB: {eq}\n\n" if eq else "") + ST["protocol"]
        step = {"id": i, "text": s["text"]}
        p = R.write_prompts(step, bg, DUR)
        ui = R.llm_json(UI_SYSTEM, f"STEP: {s['text']}\nEQUIPMENT: {eq or 'not specified'}\nKEY EVENT: {p['key_event']}\n"
                                   f"ACTION: {p['single_action']}", soft=True, max_tokens=700) or {}
        tips = [{"text": t["text"], "cat": t.get("cat") if t.get("cat") in ("mistake", "technique", "equipment") else "technique"}
                for t in ui.get("tips", []) if isinstance(t, dict) and t.get("text")]
        s.update(title=ui.get("title") or s["title"], moves=ui.get("moves") or [p["single_action"]],
                 key_points=ui.get("key_points") or [], expected=ui.get("expected", ""), tips=tips,
                 key_event=p["key_event"], det=[q.strip() for q in eq.split(",") if q.strip()])
        say(s, "finding real lab clips")
        idx = index()
        refs = R.retrieve_refs(step, p["single_action"], idx, EXPVID, out, 2, 0.05) if idx else []
        e = {"refs": refs, "frame_prompt": p["frame_prompt"]}
        say(s, "making the first frame" + (" from real references" if refs else " (text only)"))
        if refs:
            pl = R.edit_payload(e, out, "16:9")
            rid = R.submit(R.EDIT_MODEL, pl, fallbacks=(R.without_aspect(pl),))
        else:
            rid = R.submit(R.IMAGE_MODEL, {"prompt": p["frame_prompt"], "aspect_ratio": "16:9"}, fallbacks=({"prompt": p["frame_prompt"]},))
        url = R.wait_for(rid)
        frame = out / ("frame" + (Path(R.urlparse(url).path).suffix or ".png"))
        R.download(url, frame)
        say(s, "checking the frame")
        e.update(step_text=s["text"], single_action=p["single_action"], key_event=p["key_event"], motion_prompt=p["motion_prompt"])
        g = R.ground_motion(e, frame, DUR)
        say(s, "making the video")
        rid = R.submit(R.VIDEO_MODEL, {"image": R.upload(frame) or url, "prompt": g["motion_prompt"] if g else p["motion_prompt"], "duration": DUR})
        R.download(R.wait_for(rid), out / "video.mp4")
        s["frames"], s["video"], s["status"] = keyframes(out / "video.mp4", out, i), f"/media/step{i}/video.mp4", "ready"
        say(s, "done")
    except (Exception, SystemExit) as ex:
        s["status"] = "failed"
        say(s, f"failed ({ex or 'see the terminal'})")


@app.get("/")
def home():
    if not (ROOT / "index.html").exists():
        return (f"index.html not found. Put it in the same folder as server.py: {ROOT}", 404)
    return send_from_directory(ROOT, "index.html")


@app.get("/favicon.ico")
def favicon():
    return "", 204


@app.get("/media/<path:p>")
def media(p):
    return send_from_directory(MEDIA, p, conditional=True)


@app.get("/api/state")
def state():
    return jsonify(ST)


@app.post("/api/upload")
def upload():
    try:
        f = request.files["pdf"]
        pdf = WORK / "protocol.pdf"
        f.save(pdf)
        text = R.read_pdf(str(pdf))
        steps = R.extract_steps(text)
    except (Exception, SystemExit) as ex:
        return jsonify(error=str(ex) or "could not read the PDF; see the terminal"), 500
    shutil.rmtree(MEDIA, ignore_errors=True)
    MEDIA.mkdir(parents=True)
    ST.update(protocol=text, equipment=request.form.get("equipment", ""), message=f"Found {len(steps)} steps",
              steps=[{"id": s["id"], "text": s["text"], "title": s["text"][:40], "status": "idle", "duration": DUR, "stage": ""} for s in steps])
    return jsonify(ST)


@app.post("/api/generate")
def generate():
    d = request.get_json(force=True)
    ST["equipment"] = d.get("equipment", ST["equipment"])
    for i in d.get("ids", []):
        s = next((x for x in ST["steps"] if x["id"] == i), None)
        if s and s["status"] in ("idle", "failed"):
            s["status"] = "queued"
            say(s, "queued")
            POOL.submit(run_step, i)
    return jsonify(ST)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    if not (ROOT / "index.html").exists():
        print(f"WARNING: index.html not found next to server.py in {ROOT}.")
    print(f"Open http://localhost:{port}")
    app.run(port=port, threaded=True)