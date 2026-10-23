#!/usr/bin/env python3
"""
rag_img.py - retrieval-augmented reference conditioning for wet-lab protocol visuals (one method only).

What it does, per protocol step you pick:
  1. An LLM reads the step (plus the protocol as background) and writes a frame prompt and a motion prompt.
  2. RETRIEVE: the step text is matched against the narration captions of real lab clips (ExpVid, from JoVE).
     The best-matching clips (at most one per source video) are downloaded and a middle keyframe is taken from each.
  3. AUGMENT + GENERATE: an image-edit model gets the frame prompt plus those real keyframes as reference photos
     and makes a new first frame.
  4. (optional) An image-to-video model animates that frame for 10 s using the motion prompt.
Results are shown in out_rag_img/index.html. Use --with-baseline to also make a frame from the SAME prompt with no
references, so you can see exactly what retrieval changed.

Setup:
  pip install requests pypdf scikit-learn opencv-python-headless huggingface_hub
  export WAVESPEED_API_KEY="your-key"       (Windows PowerShell: $env:WAVESPEED_API_KEY="your-key")
  python download_expvid.py --level 1 --n 15   # once: gets the annotation files (captions) the retrieval searches over

Usage:
  python rag_img.py protocol.pdf                              # list the steps in the PDF
  python rag_img.py protocol.pdf --pick 16 29 --with-baseline # frames (cheap) + baseline frames for comparison
  python rag_img.py protocol.pdf --pick 16 29 --video         # also animate the rag_img frames (10 s each, billed)

ExpVid is CC BY-NC 4.0 and its videos are JoVE content: keep clips and frames for private research use.
"""
import argparse
import html
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = "https://api.wavespeed.ai/api/v3"
LLM_BASE = "https://llm.wavespeed.ai/v1"
LLM_MODEL = os.environ.get("LLM_MODEL", "meta-llama/llama-3.3-70b-instruct")  # text-only use; override with LLM_MODEL=...
EDIT_MODEL = os.environ.get("EDIT_MODEL", "bytedance/seedream-v5.0-flash/edit")       # reference-conditioned image model
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "bytedance/seedream-v5.0-flash")           # only for --with-baseline
VIDEO_MODEL = os.environ.get("VIDEO_MODEL", "kwaivgi/kling-v2.5-turbo-std/image-to-video")  # documented durations: 5 or 10
EXPVID_REPO = "OpenGVLab/ExpVid"
REF_WRAPPER = (
    "Use the reference photos only to learn what real lab equipment, vessels and bench setups look like "
    "(shapes, materials, lighting). Create a NEW photorealistic image of this scene: "
)


# ----------------------------------------------------------------------------- helpers
def die(msg):
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def auth():
    key = os.environ.get("WAVESPEED_API_KEY")
    if not key:
        die("Set the WAVESPEED_API_KEY environment variable first.")
    return {"Authorization": f"Bearer {key}"}


def headers():
    return {**auth(), "Content-Type": "application/json"}


def parse_json(s):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s.strip(), flags=re.M).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def llm(system, user, max_tokens=1500, temperature=0.2):
    r = requests.post(
        f"{LLM_BASE}/chat/completions",
        headers=headers(),
        json={"model": LLM_MODEL, "temperature": temperature, "max_tokens": max_tokens,
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
        timeout=180,
    )
    if r.status_code != 200:
        hint = ""
        if r.status_code in (400, 403, 404) and "model" in r.text.lower():
            hint = (f"\n\nModel '{LLM_MODEL}' is not available to your account. Run:\n"
                    f"  python {Path(__file__).name} --list-llms\n"
                    'then pick an ID and set it, e.g.  export LLM_MODEL="provider/model-name"')
        die(f"LLM call failed ({r.status_code}): {r.text[:400]}{hint}")
    return r.json()["choices"][0]["message"]["content"]


def list_llm_models():
    r = requests.get(f"{LLM_BASE}/models", headers=auth(), timeout=60)
    if r.status_code != 200:
        die(f"Could not list models ({r.status_code}): {r.text[:300]}\n"
            "Check the model IDs in the LLM Playground on wavespeed.ai instead.")
    ids = sorted(m["id"] for m in r.json().get("data", []))
    print(f"{len(ids)} models available to your key:\n")
    for i in ids:
        print(" ", i)


def read_pdf(path):
    text = "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text.strip()) < 500:
        die("Almost no text extracted. The PDF may be scanned (needs OCR).")
    return text


# ----------------------------------------------------------------------------- LLM: steps and prompts
def extract_steps(protocol_text):
    system = "You extract hands-on experimental steps from lab protocols. Output only JSON."
    user = (
        "From the protocol below, list every hands-on bench step in order (skip background, kit contents, "
        "storage, calculations, and data analysis). Keep each step's wording close to the protocol.\n"
        'Return JSON: {"steps": [{"id": 1, "section": "<section title>", "text": "<step text>"}]}\n\n'
        "PROTOCOL:\n" + protocol_text[:60000]
    )
    steps = parse_json(llm(system, user, max_tokens=4000))["steps"]
    for i, s in enumerate(steps, 1):
        s["id"] = i
    return steps


def director_system(duration):
    return (
        "You prepare visuals for ONE wet-lab protocol step: a still frame, then a short video that starts from it.\n"
        "Rules for BOTH prompts:\n"
        "- Fixed third-person camera, close-up of the bench and gloved hands, neutral lab lighting, photorealistic.\n"
        "- Name the specific equipment, vessels and liquids (with their appearance) that this step needs.\n"
        "- Do not invent quantities, equipment or reagents that the protocol does not state.\n"
        "- No text overlays, no readable labels, no faces.\n"
        "frame_prompt: a single still image of the FIRST moment of the step (setup before the action starts), <= 80 words.\n"
        f"motion_prompt: what happens during the {duration} seconds, in order. Focus on the one key action; "
        "camera stays static; <= 60 words.\n"
        'Output only JSON: {"frame_prompt": "...", "motion_prompt": "..."}'
    )


def write_prompts(step, protocol_text, duration):
    user = ("PROTOCOL STEP (depict only this step):\n" + step["text"] +
            "\n\nFULL PROTOCOL (background only, e.g. what 'Reaction Mix' contains):\n" + protocol_text[:12000])
    out = parse_json(llm(director_system(duration), user))
    return out["frame_prompt"].strip(), out["motion_prompt"].strip()


# ----------------------------------------------------------------------------- RETRIEVAL over real lab clips (ExpVid)
# sklearn treats these as stop words, but they carry meaning in lab text ("96-well plate", "up and down")
KEEP_WORDS = {"well", "up", "down", "top", "bottom", "front", "fill", "empty"}


def _stem(s):
    """Lowercase and crudely strip plural 's' so 'well' matches 'wells' (applied to queries and documents alike)."""
    return re.sub(r"\b(\w{3,}?)s\b", r"\1", s.lower())


_STOP = {_stem(w) for w in ENGLISH_STOP_WORDS - KEEP_WORDS}


def _prep(s):
    return " ".join(t for t in re.findall(r"[a-z0-9]+", _stem(s)) if t not in _STOP)


def load_expvid_corpus(root):
    """One entry per level-1 clip. The narration caption (asr_caption) is the text we retrieve over."""
    clips = {}
    for f in sorted((Path(root) / "annotations" / "level1").glob("*.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                vp, cap = r.get("video_path"), r.get("asr_caption")
                if vp and cap and vp not in clips:
                    clips[vp] = {"video_path": vp, "video_id": str(r.get("video_id", vp)), "caption": cap.strip()}
    return list(clips.values())


class CaptionIndex:
    """TF-IDF over the clips' narration captions (free, runs locally, no model download)."""

    def __init__(self, clips):
        self.clips = clips
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, preprocessor=_prep)
        self.mat = self.vec.fit_transform([c["caption"] for c in clips])

    def search(self, query, k, min_score):
        sims = cosine_similarity(self.vec.transform([query]), self.mat)[0]
        out, seen = [], set()
        for i in sims.argsort()[::-1]:
            if sims[i] < min_score or len(out) == k:
                break
            c = self.clips[i]
            if c["video_id"] in seen:  # at most one clip per source video, for variety
                continue
            seen.add(c["video_id"])
            out.append((c, float(sims[i])))
        return out


def fetch_clip(video_path, root):
    local = Path(root) / video_path
    if not local.exists():  # small file (~1 MB); downloaded on demand from the public dataset
        from huggingface_hub import hf_hub_download
        hf_hub_download(EXPVID_REPO, video_path, repo_type="dataset", local_dir=str(root))
    return local


def middle_frame(video, dest, max_side=1024):
    import cv2
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 2, 0))
    ok, f = cap.read()
    cap.release()
    if not ok:
        return False
    h, w = f.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        f = cv2.resize(f, (int(w * k), int(h * k)))
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(dest), f))


def retrieve_refs(step, index, root, out, n_refs, min_score):
    """Best-matching clips -> middle keyframe each -> uploaded so the image model can read them."""
    refs = []
    for c, score in index.search(step["text"], n_refs * 3, min_score):  # extra candidates in case a fetch fails
        if len(refs) == n_refs:
            break
        try:
            video = fetch_clip(c["video_path"], root)
        except Exception as ex:
            print(f"    could not fetch {c['video_path']}: {ex}")
            continue
        rel = f"refs/step{step['id']}_ref{len(refs) + 1}.jpg"
        if not middle_frame(video, out / rel):
            continue
        url = upload(out / rel)
        if not url:
            print("    upload failed; skipping this reference")
            continue
        refs.append({"video_path": c["video_path"], "caption": c["caption"], "score": round(score, 3),
                     "image": rel, "url": url})
    return refs


# ----------------------------------------------------------------------------- WaveSpeed calls
def submit(model, payload, fallbacks=()):
    """POST a task; if rejected, retry with each fallback payload (e.g. without optional fields)."""
    last = None
    for p in (payload, *fallbacks):
        r = requests.post(f"{BASE}/{model}", headers=headers(), json=p, timeout=60)
        if r.status_code == 200:
            body = r.json()
            d = body.get("data", body)
            if isinstance(d, dict) and d.get("id"):
                return d["id"]
        last = r
    die(f"Submit to {model} failed ({last.status_code}): {last.text[:600]}")


def wait_for(req_id, timeout=900, every=4):
    url = f"{BASE}/predictions/{req_id}/result"
    t0 = time.time()
    while time.time() - t0 < timeout:
        r = requests.get(url, headers=headers(), timeout=60)
        r.raise_for_status()
        body = r.json()
        d = body.get("data", body)
        status = d.get("status")
        if status == "completed":
            o = d["outputs"][0]
            return o["url"] if isinstance(o, dict) else o
        if status in ("failed", "cancelled", "timeout", "deleted"):
            die(f"Task {req_id} ended with status '{status}': {d}")
        time.sleep(every)
    die(f"Timed out waiting for {req_id}")


def download(url, path):
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for part in r.iter_content(1 << 20):
                f.write(part)


def upload(path):
    """Upload a local file to WaveSpeed and return a URL usable as model input (kept ~7 days). None on failure."""
    try:
        with open(path, "rb") as f:
            r = requests.post(f"{BASE}/media/upload/binary", headers=auth(), files={"file": f}, timeout=120)
        if r.status_code == 200:
            body = r.json()
            d = body.get("data", body)
            return d.get("download_url") or d.get("url")
    except requests.RequestException:
        pass
    return None


# ----------------------------------------------------------------------------- viewer
def write_html(out, entries):
    def exists(rel):
        return bool(rel) and (out / rel).exists()

    def card(title, frame, video=None, extra=""):
        parts = []
        if exists(frame):
            parts.append(f'<img src="{html.escape(frame)}" alt="frame">')
        if exists(video):
            parts.append(f'<video src="{html.escape(video)}" controls loop muted></video>')
        return f'<div class="card"><h3>{title}</h3>{"".join(parts) or "<p><em>not generated yet</em></p>"}{extra}</div>'

    body = []
    for e in sorted(entries, key=lambda x: x["step_id"]):
        refs = "".join(
            f'<figure><img src="{html.escape(r["image"])}" alt="ref">'
            f'<figcaption>({r["score"]}) {html.escape(r["caption"][:150])}</figcaption></figure>'
            for r in e.get("refs") or [] if exists(r["image"]))
        refs_html = f'<div class="refs"><b>retrieved real-lab keyframes (the references)</b>{refs}</div>' if refs else ""
        prompts = (f'<details><summary>prompts</summary><p><b>frame prompt:</b> {html.escape(e["frame_prompt"])}</p>'
                   f'<p><b>motion prompt:</b> {html.escape(e["motion_prompt"])}</p></details>')
        cards = []
        if e.get("baseline_frame"):
            cards.append(card("baseline: same prompt, no references", e["baseline_frame"]))
        cards.append(card("rag_img: with retrieved references", e.get("frame"), e.get("video"), refs_html + prompts))
        body.append(f'<section><h2>Step {e["step_id"]}</h2><p class="step">{html.escape(e["step_text"])}</p>'
                    f'<div class="grid">{"".join(cards)}</div></section>')
    page = (
        "<!doctype html><meta charset='utf-8'><title>rag_img results</title><style>"
        "body{font-family:system-ui,sans-serif;max-width:1300px;margin:2rem auto;padding:0 1rem;color:#222}"
        ".grid{display:flex;gap:1rem;flex-wrap:wrap}.card{flex:1;min-width:360px;border:1px solid #ccc;border-radius:8px;padding:.8rem}"
        "img,video{width:100%;border-radius:6px;margin-bottom:.5rem}.step{background:#f4f4f4;padding:.6rem;border-radius:6px}"
        "details{font-size:.85rem}.refs{display:flex;gap:.4rem;flex-wrap:wrap;font-size:.72rem;margin-bottom:.5rem}"
        ".refs b{width:100%}.refs figure{margin:0;width:31%}.refs img{margin:0}</style><h1>rag_img results</h1>" + "".join(body)
    )
    (out / "index.html").write_text(page, encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="?")
    ap.add_argument("--list-llms", action="store_true", help="print the LLM model IDs your key can use, then exit")
    ap.add_argument("--out", default="out_rag_img")
    ap.add_argument("--pick", type=int, nargs="*", help="step ids to visualize")
    ap.add_argument("--with-baseline", action="store_true", help="also make a no-reference frame from the same prompt")
    ap.add_argument("--video", action="store_true", help="animate the rag_img frames into videos (costs credits)")
    ap.add_argument("--duration", type=int, default=10)
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--expvid-dir", default="expvid_data", help="folder made by download_expvid.py")
    ap.add_argument("--n-refs", type=int, default=3, help="reference keyframes per step")
    ap.add_argument("--min-score", type=float, default=0.05, help="ignore clips whose caption match is weaker than this")
    ap.add_argument("--max-videos", type=int, default=4, help="most new videos to generate per run (re-run for the rest)")
    ap.add_argument("--steps-file", help="your own steps JSON ([{'id':1,'text':'...'}]) instead of LLM extraction")
    ap.add_argument("--reextract", action="store_true")
    a = ap.parse_args()
    if a.list_llms:
        return list_llm_models()
    if not a.pdf:
        ap.error("give the protocol PDF path")

    out = Path(a.out)
    for sub in ("frames", "videos", "refs"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    text = read_pdf(a.pdf)
    steps_path = out / "steps.json"
    if a.steps_file:
        steps = json.loads(Path(a.steps_file).read_text())
    elif steps_path.exists() and not a.reextract:
        steps = json.loads(steps_path.read_text())
    else:
        print("Extracting steps...")
        steps = extract_steps(text)
    steps_path.write_text(json.dumps(steps, indent=2), encoding="utf-8")

    if not a.pick:
        print(f"\nFound {len(steps)} steps (saved to {steps_path}):\n")
        for s in steps:
            print(f"  [{s['id']:>2}] {s['text'][:110]}")
        print(f"\nNext: python rag_img.py {a.pdf} --pick <ids>")
        return

    by_id = {s["id"]: s for s in steps}
    missing = [i for i in a.pick if i not in by_id]
    if missing:
        die(f"Unknown step ids: {missing}")

    mpath = out / "manifest.json"
    entries = {e["step_id"]: e for e in json.loads(mpath.read_text())} if mpath.exists() else {}

    def save():
        mpath.write_text(json.dumps(list(entries.values()), indent=2), encoding="utf-8")
        write_html(out, list(entries.values()))

    # 1) prompts (existing ones are kept so prompts stay matched to their outputs)
    todo = []
    for sid in a.pick:
        e = entries.get(sid)
        if e is None:
            fp, mp = write_prompts(by_id[sid], text, a.duration)
            e = {"step_id": sid, "step_text": by_id[sid]["text"], "frame_prompt": fp, "motion_prompt": mp,
                 "refs": [], "frame": None, "frame_url": None, "baseline_frame": None, "video": None}
            entries[sid] = e
            print(f"\n[step {sid}]\n  frame:  {fp}\n  motion: {mp}")
        todo.append(e)
    save()

    # 2) RETRIEVE real keyframes for every step that has none yet
    index = None
    for e in todo:
        if e.get("refs"):
            continue
        if index is None:
            clips = load_expvid_corpus(a.expvid_dir)
            if not clips:
                die(f"No ExpVid annotations found in {a.expvid_dir}/annotations/level1. Run download_expvid.py first.")
            index = CaptionIndex(clips)
            print(f"\nExpVid corpus: {len(clips)} clips with narration captions")
        print(f"\n[step {e['step_id']}] retrieving real clips for: {e['step_text'][:90]}")
        e["refs"] = retrieve_refs(by_id[e["step_id"]], index, a.expvid_dir, out, a.n_refs, a.min_score)
        for r in e["refs"]:
            print(f"   ({r['score']}) {r['video_path']}: {r['caption'][:110]}")
        if not e["refs"]:
            print(f"   no clip matched above --min-score {a.min_score}; no rag_img frame for this step")
        save()

    # 3) GENERATE frames: with references (rag_img) and, optionally, the no-reference baseline
    jobs = []
    for e in todo:
        if e["refs"] and not (e["frame"] and (out / e["frame"]).exists()):
            payload = {"prompt": REF_WRAPPER + e["frame_prompt"], "images": [r["url"] for r in e["refs"]], "aspect_ratio": a.aspect}
            jobs.append((e, "frame", submit(EDIT_MODEL, payload, fallbacks=({k: v for k, v in payload.items() if k != "aspect_ratio"},))))
        if a.with_baseline and not (e["baseline_frame"] and (out / e["baseline_frame"]).exists()):
            jobs.append((e, "baseline_frame", submit(IMAGE_MODEL, {"prompt": e["frame_prompt"], "aspect_ratio": a.aspect},
                                                     fallbacks=({"prompt": e["frame_prompt"]},))))
    if jobs:
        print(f"\nGenerating {len(jobs)} frame(s)...")
    for e, field, rid in jobs:
        url = wait_for(rid)
        ext = Path(urlparse(url).path).suffix or ".png"
        rel = f"frames/step{e['step_id']}_{'rag_img' if field == 'frame' else 'baseline'}{ext}"
        download(url, out / rel)
        e[field] = rel
        if field == "frame":
            e["frame_url"] = url
        print(f"  saved {out / rel}")
        save()

    # 4) optional video (billed by duration)
    if a.video:
        need = [e for e in todo if e["frame"] and not (e["video"] and (out / e["video"]).exists())]
        if len(need) > a.max_videos:
            print(f"\n{len(need)} videos are pending; making {a.max_videos} now (--max-videos). "
                  "Re-run the same command to make the rest; finished ones are skipped.")
            need = need[: a.max_videos]
        print(f"\nGenerating {len(need)} video(s) x {a.duration}s = {len(need) * a.duration}s billed with {VIDEO_MODEL}")
        vjobs = []
        for e in need:
            image_url = upload(out / e["frame"]) or e["frame_url"]
            vjobs.append((e, submit(VIDEO_MODEL, {"image": image_url, "prompt": e["motion_prompt"], "duration": a.duration})))
        for e, rid in vjobs:
            rel = f"videos/step{e['step_id']}_rag_img.mp4"
            download(wait_for(rid), out / rel)
            e["video"] = rel
            print(f"  saved {out / rel}")
            save()

    save()
    print(f"\nDone. Open {out / 'index.html'} in your browser.")
    if not a.video:
        print("Happy with the frames? Add --video to animate them.")


if __name__ == "__main__":
    main()