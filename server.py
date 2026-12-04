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
import difflib
import os
import re
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

import rag_img as R


def _die(msg):  # rag_img.die() would exit the whole server with code 1 and hide the reason; raise it so the page can show it
    raise RuntimeError(str(msg))


R.die = _die

ROOT = Path(__file__).parent
WORK, MEDIA = ROOT / "workspace", ROOT / "workspace" / "media"
MEDIA.mkdir(parents=True, exist_ok=True)
DUR, EXPVID = int(os.environ.get("DURATION", 10)), os.environ.get("EXPVID_DIR", "expvid_data")
POOL = ThreadPoolExecutor(int(os.environ.get("WORKERS", 3)))
R.TECH_SYSTEM += "\nIf the background lists EQUIPMENT AVAILABLE IN THIS LAB, depict only that equipment and describe how it looks."
_plain = R.plain_system
R.plain_system = lambda d: _plain(d) + ("\nStyle: live-action documentary footage filmed in a real laboratory, natural light, real nitrile gloves and plastic labware; "
                                       "never cartoon, illustration, 3D render or CGI.")
UI_SYSTEM = (
    "You turn one lab step into content for a step-by-step guide. Output only JSON: "
    '{"title": "2-5 word step title", "moves": ["3 to 4 short imperative captions, each under 9 words, in order"], '
    '"key_points": ["2 to 4 short points on doing it right"], "expected": "one sentence: what it looks like when done", '
    '"tips": [{"text": "one practical tip the protocol does not state", "cat": "mistake|technique|equipment", "line": "the exact protocol sentence this tip relates to"}]}. '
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


def protocol_lines(path):
    from pypdf import PdfReader
    out = []
    for n, pg in enumerate(PdfReader(path).pages, 1):
        t = " ".join((pg.extract_text() or "").replace("-\n", "").split())
        out += [(n, x.strip()) for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", t) if len(x.strip()) > 12]
    return out


def snap(text, lines):
    """The extracted step may be paraphrased: find the verbatim sentence (or two) of the PDF that matches it best."""
    key = " ".join(text.lower().split())
    cands = lines + [(a[0], a[1] + " " + b[1]) for a, b in zip(lines, lines[1:]) if a[0] == b[0]]
    score = lambda c: difflib.SequenceMatcher(None, key, " ".join(c[1].lower().split())).ratio()
    best = max(cands, key=score, default=None)
    return (best[0], best[1]) if best and score(best) >= 0.45 else (None, text)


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
        proto = " ".join(ST["protocol"].lower().split())
        tips = [{"text": t["text"], "cat": t.get("cat") if t.get("cat") in ("mistake", "technique", "equipment") else "technique",
                 "line": t["line"] if t.get("line") and " ".join(str(t["line"]).lower().split()) in proto else s["line"]}
                for t in ui.get("tips", []) if isinstance(t, dict) and t.get("text")]
        s.update(title=ui.get("title") or s["title"], moves=ui.get("moves") or [p["single_action"]],
                 key_points=ui.get("key_points") or [], expected=ui.get("expected", ""), tips=tips,
                 key_event=p["key_event"], det=[q.strip() for q in eq.split(",") if q.strip()])
        say(s, "finding real lab clips")
        idx = index()
        refs = R.retrieve_refs(step, p["single_action"], idx, EXPVID, out, 2, 0.05) if idx else []
        ex = [{"video": "/clips/" + r["video_path"], "caption": r["caption"], "score": r["score"]} for r in refs]
        for c, sc in (idx.search(step["text"] + " " + p["single_action"], 8, 0.05) if idx else []):  # more real clips for the Examples tab
            if len(ex) >= 6:
                break
            if all(c["video_path"] not in x["video"] for x in ex):
                try:
                    R.fetch_clip(c["video_path"], EXPVID)
                    ex.append({"video": "/clips/" + c["video_path"], "caption": c["caption"], "score": round(sc, 3)})
                except Exception:
                    pass
        s["examples"] = ex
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


@app.get("/clips/<path:p>")
def clips(p):
    return send_from_directory(Path(EXPVID).resolve(), p, conditional=True)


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
    lines, found = protocol_lines(pdf), []
    for s in steps:
        page, line = snap(s["text"], lines)
        found.append({"id": s["id"], "text": s["text"], "title": s["text"][:40], "status": "idle", "duration": DUR, "stage": "", "line": line, "page": page})
    ST.update(protocol=text, equipment=request.form.get("equipment", ""), message=f"Found {len(steps)} steps", steps=found)
    return jsonify(ST)


@app.post("/api/generate")
def generate():
    d = request.get_json(force=True)
    ST["equipment"] = d.get("equipment", ST["equipment"])
    for i in d.get("ids", []):
        s = next((x for x in ST["steps"] if x["id"] == i), None)
        if s and (s["status"] in ("idle", "failed") or (d.get("force") and s["status"] == "ready")):
            s["status"] = "queued"
            say(s, "queued")
            POOL.submit(run_step, i)
    return jsonify(ST)


def free_port(start):
    import socket
    for p in range(start, start + 20):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:  # nothing is listening on this port
                return p
    return start


if __name__ == "__main__":
    port = free_port(int(os.environ.get("PORT", 5000)))
    url = f"http://127.0.0.1:{port}"
    if not (ROOT / "index.html").exists():
        print(f"WARNING: index.html not found next to server.py in {ROOT}.")
    if not os.environ.get("WAVESPEED_API_KEY"):
        print("WARNING: WAVESPEED_API_KEY is not set in this terminal. Uploads will fail until you set it and restart.")
    print(f"\nServer starting. Open {url}\nKeep this window open while you use the page. Press Ctrl+C to stop.\n")
    threading.Timer(1.0, lambda: __import__("webbrowser").open(url)).start()
    app.run(host="127.0.0.1", port=port, threaded=True)