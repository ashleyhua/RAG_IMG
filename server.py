#!/usr/bin/env python3
"""
Protocol visualizer server: upload a protocol PDF, add optional equipment, generate steps, frames and videos with OpenRouter.

Put server.py, pipeline.py, orouter.py, index.html and the expvid_data folder in the same folder, then:
  pip install flask requests pypdf scikit-learn opencv-python-headless huggingface_hub
  export OPENROUTER_API_KEY="your-key"
  python server.py              # opens the page in your browser
  python server.py --models     # list models, prices and limits (no key needed)
Optional env: PORT, WORKERS (steps in parallel, default 3), DURATION (video seconds, default 10), EXPVID_DIR,
OR_TEXT_MODEL, OR_IMAGE_MODEL, OR_VIDEO_MODEL (see orouter.py). Scores and costs are printed here, not shown in the page.
"""
import difflib
import hashlib
import os
import re
import json
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

import orouter as O
import pipeline as R

ROOT = Path(__file__).parent
OUT = ROOT / "out_rag_image"          # every upload makes its own run folder in here
AUDIO = OUT / "audio"
AUDIO.mkdir(parents=True, exist_ok=True)
RUN = {"dir": None}
SUBS = ("frames", "videos", "keyframes", "steps", "refs", "candidates")
DUR, EXPVID = int(os.environ.get("DURATION", 10)), os.environ.get("EXPVID_DIR", "expvid_data")
POOL = ThreadPoolExecutor(int(os.environ.get("WORKERS", 3)))
R.TECH_SYSTEM += "\nIf the background lists EQUIPMENT AVAILABLE IN THIS LAB, depict only that equipment and describe how it looks."
_plain = R.plain_system
R.plain_system = lambda d: _plain(d) + ("\nStyle: live-action documentary footage filmed in a real laboratory, natural light, real nitrile gloves and plastic labware; "
                                       "never cartoon, illustration, 3D render or CGI.")
UI_SYSTEM = (
    "You turn one lab step into content for a step-by-step guide. Output only JSON: "
    '{"title": "2-5 word step title", "moves": ["3 to 4 short imperative captions, each under 9 words, in order"], '
    '"key_points": ["2 to 4 short points on doing it right"], "expected": "one sentence: what it looks like when done"}. '
    "Use only facts from the step and protocol; do not invent numbers."
)
TIPS_SYSTEM = (
    "You are an experienced bench scientist. Give 3 to 5 practical tips for ONE protocol step, the kind researchers share in lab guides and forums "
    "and that protocols often leave out: common mistakes, technique details, equipment notes. Output only JSON: "
    '{"tips": [{"text": "one or two sentences", "cat": "mistake|technique|equipment", "line": "the exact protocol sentence this tip relates to"}]}. '
    "Do not invent numbers or reagents that the protocol does not mention."
)
app = Flask(__name__, static_folder=None)
ST = {"steps": [], "message": "", "equipment": "", "protocol": "", "run": ""}
_idx = {}


def index():
    if "i" not in _idx:
        clips = R.load_expvid_corpus(EXPVID)
        _idx["i"] = R.CaptionIndex(clips) if clips else None
    return _idx["i"]


def say(s, stage):
    """Short, friendly progress text for the page. Scores and costs go to the terminal instead."""
    s["stage"] = stage
    steps = ST["steps"]
    if any(x["status"] in ("queued", "working") for x in steps):
        ST["message"] = f"Step {s['id']}: {stage}"
    else:
        ST["message"] = f"{sum(x['status'] == 'ready' for x in steps)} of {len(steps)} steps ready"
    save_run()


def slug(t, n=40):
    return re.sub(r"[^a-z0-9]+", "-", str(t).lower()).strip("-")[:n] or "x"


def new_run(pdf_name):
    """out_rag_image/2026-12-07_1530_<protocol-name>/ with frames, videos, keyframes, steps, refs, candidates."""
    base = OUT / (time.strftime("%Y-%m-%d_%H%M") + "_" + slug(Path(pdf_name).stem, 30))
    d, k = base, 2
    while d.exists():
        d, k = Path(f"{base}-{k}"), k + 1
    for sub in SUBS:
        (d / sub).mkdir(parents=True)
    RUN["dir"] = d
    return d


def save_run():
    if RUN["dir"]:
        (RUN["dir"] / "run.json").write_text(json.dumps({k: v for k, v in ST.items() if k != "protocol"}, indent=2), encoding="utf-8")


def resume():
    """After a restart, reopen the newest run so earlier results are still in the page."""
    runs = sorted(OUT.glob("*/run.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        return
    d = runs[-1].parent
    data = json.loads(runs[-1].read_text(encoding="utf-8"))
    for s in data.get("steps", []):
        if s["status"] in ("queued", "working"):
            s["status"], s["stage"] = "idle", "interrupted by a restart"
    ST.update(data)
    ST["protocol"] = (d / "protocol.txt").read_text(encoding="utf-8") if (d / "protocol.txt").exists() else ""
    RUN["dir"] = d


def keyframes(video, d, base):
    import cv2
    cap, urls = cv2.VideoCapture(str(video)), []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for f, name in zip((0.02, 0.5, 0.97), ("before", "during", "after")):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * f))
        ok, img = cap.read()
        if ok:
            p = d / "keyframes" / f"{base}_{name}.jpg"
            cv2.imwrite(str(p), img)
            urls.append(f"/media/{d.name}/keyframes/{p.name}")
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


def make_tips(s, eq):
    """Tips are written by their own call (and retried), so a slip elsewhere never leaves the tips section empty."""
    proto = " ".join(ST["protocol"].lower().split())
    for attempt in (1, 2):
        j = R.llm_json(TIPS_SYSTEM, f"STEP: {s['text']}\nEQUIPMENT: {eq or 'not specified'}\nPROTOCOL (copy the relevant sentence exactly into 'line'):\n{ST['protocol'][:8000]}",
                       soft=True, max_tokens=1500 * attempt) or {}
        tips = [{"text": str(t["text"]).strip(), "cat": t.get("cat") if t.get("cat") in ("mistake", "technique", "equipment") else "technique",
                 "line": t["line"] if t.get("line") and " ".join(str(t["line"]).lower().split()) in proto else s["line"]}
                for t in j.get("tips", []) if isinstance(t, dict) and t.get("text")]
        if tips:
            return tips
    print(f"    [step {s['id']}] no tips came back from the model")
    return []


def run_step(i):
    s = next(x for x in ST["steps"] if x["id"] == i)
    d, stamp = RUN["dir"], time.strftime("%Y-%m-%d_%H%M%S")
    work = d / "candidates" / f"step{i:02d}_{stamp}"  # drafts, retries and reference crops of this attempt
    work.mkdir(parents=True, exist_ok=True)
    info = {"stamp": stamp, "models": {"text": R.LLM_MODEL, "image": O.IMAGE, "video": O.VIDEO}}
    try:
        s["status"] = "working"
        say(s, "writing the script")
        eq = ST["equipment"].strip()
        bg = (f"EQUIPMENT AVAILABLE IN THIS LAB: {eq}\n\n" if eq else "") + ST["protocol"]
        step = {"id": i, "text": s["text"]}
        p = R.write_prompts(step, bg, DUR)
        ui = R.llm_json(UI_SYSTEM, f"STEP: {s['text']}\nEQUIPMENT: {eq or 'not specified'}\nKEY EVENT: {p['key_event']}\nACTION: {p['single_action']}",
                        soft=True, max_tokens=1200) or {}
        s.update(title=ui.get("title") or s["title"], moves=ui.get("moves") or [p["single_action"]], key_points=ui.get("key_points") or [],
                 expected=ui.get("expected", ""), key_event=p["key_event"], det=[q.strip() for q in eq.split(",") if q.strip()])
        info["prompts"] = p
        say(s, "writing tips")
        s["tips"] = make_tips(s, eq)
        say(s, "finding real lab clips")
        idx = index()
        refs = R.retrieve_refs(step, p["single_action"], idx, EXPVID, work, 2, 0.05) if idx else []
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
        say(s, "making the first frame and video")
        frame, video, note = O.make(step, p, refs, work, DUR, eq, lambda m: say(s, m))
        print(f"[step {i}] {note}")
        base = f"step{i:02d}_{slug(s['title'])}_{stamp}"  # e.g. step02_add-staining-solution_2026-12-07_153012
        shutil.copy(frame, d / "frames" / f"{base}.png")
        shutil.copy(video, d / "videos" / f"{base}.mp4")
        for k, r in enumerate(refs, 1):
            shutil.copy(work / r["image"], d / "refs" / f"{base}_ref{k}.jpg")
        s["frames"], s["video"], s["status"] = keyframes(d / "videos" / f"{base}.mp4", d, base), f"/media/{d.name}/videos/{base}.mp4", "ready"
        info.update(note=note, files={"frame": f"frames/{base}.png", "video": f"videos/{base}.mp4"})
        say(s, "done")
    except Exception as ex:
        s["status"] = "failed"
        say(s, f"failed ({ex})")
        info["error"] = str(ex)
        print(f"[step {i}] FAILED: {ex}")
    (d / "steps" / f"step{i:02d}_{stamp}.json").write_text(json.dumps({**info, "step": s}, indent=2, default=str), encoding="utf-8")  # scores and costs live here, not in the page
    save_run()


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
    return send_from_directory(OUT, p, conditional=True)


@app.get("/clips/<path:p>")
def clips(p):
    return send_from_directory(Path(EXPVID).resolve(), p, conditional=True)


@app.post("/api/speak")
def speak():
    """Narration made by OpenRouter's speech model, so reading aloud does not depend on the browser's own voices. Cached per text."""
    text = (request.get_json(force=True).get("text") or "").strip()
    if not text:
        return jsonify(error="no text"), 400
    name = hashlib.sha1(f"{O.SPEECH}|{O.VOICE}|{text}".encode()).hexdigest() + ".mp3"
    if not (AUDIO / name).exists():
        try:
            O.speak(text, AUDIO / name)
        except Exception as ex:
            return jsonify(error=str(ex)), 502
    return jsonify(url="/audio/" + name)


@app.get("/audio/<path:p>")
def audio(p):
    return send_from_directory(AUDIO, p, conditional=True)


@app.get("/api/state")
def state():
    return jsonify({k: v for k, v in ST.items() if k != "protocol"})


@app.post("/api/upload")
def upload():
    try:
        f = request.files["pdf"]
        d = new_run(f.filename or "protocol")
        pdf = d / "protocol.pdf"
        f.save(pdf)
        text = R.read_pdf(str(pdf))
        steps = R.extract_steps(text)
        lines, found = protocol_lines(pdf), []
        for s in steps:
            page, line = snap(s["text"], lines)
            found.append({"id": s["id"], "text": s["text"], "title": s["text"][:40], "status": "idle", "duration": DUR, "stage": "", "line": line, "page": page})
    except Exception as ex:
        return jsonify(error=str(ex) or "could not read the PDF"), 500
    (d / "protocol.txt").write_text(text, encoding="utf-8")
    ST.update(protocol=text, equipment=request.form.get("equipment", ""), message=f"Found {len(found)} steps", steps=found, run=d.name, pdf_name=f.filename)
    save_run()
    return state()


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
    return state()


def free_port(start):
    import socket
    for p in range(start, start + 20):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", p)) != 0:  # nothing is listening on this port
                return p
    return start


resume()

if __name__ == "__main__":
    if "--models" in sys.argv:  # needs no API key
        raise SystemExit(O.list_models())
    port = free_port(int(os.environ.get("PORT", 5000)))
    url = f"http://127.0.0.1:{port}"
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("WARNING: OPENROUTER_API_KEY is not set in this terminal. Uploads will fail until you set it and restart.")
    if not (ROOT / "index.html").exists():
        print(f"WARNING: index.html not found next to server.py in {ROOT}.")
    print(f"Results folder: {OUT}" + (f"  (reopened last run: {RUN['dir'].name})" if RUN["dir"] else ""))
    print(f"Models: text {R.LLM_MODEL} | image {O.IMAGE} | video {O.VIDEO}")
    print(f"\nServer starting. Open {url}\nKeep this window open while you use the page. Press Ctrl+C to stop.\n")
    threading.Timer(1.0, lambda: __import__("webbrowser").open(url)).start()
    app.run(host="127.0.0.1", port=port, threaded=True)