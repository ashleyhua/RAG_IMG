#!/usr/bin/env python3
"""
rag_img.py - retrieval-augmented reference conditioning for wet-lab protocol visuals (one method only).

Per protocol step you pick:
  1. SCRIPT   An LLM writes a technical script and names the step's KEY EVENT (what a viewer must see to recognise the
              step, e.g. 'the rotor spins' for a centrifuge step, not just 'the vial is loaded'), checks that the motion
              shows it, then writes a simple frame prompt and a short single-action motion prompt in plain language.
  2. RETRIEVE The step is matched against narration captions of real lab clips (ExpVid, from JoVE). An LLM then keeps
              only the few clips whose action and equipment really match (weak matches are dropped), and a middle
              keyframe is taken from each.
  3. FRAME    An image-edit model gets the frame prompt plus those real keyframes as numbered reference photos and
              makes a new first frame. If no good reference exists, the frame is made from text alone (and marked so).
  4. VIDEO    (optional) A vision-language model LOOKS at the finished frame and writes the motion prompt from what is
              actually visible; an image-to-video model then animates that frame.
Results are shown in out_rag_img/index.html. --with-baseline also makes a no-reference frame from the same prompt.

Setup:
  pip install requests pypdf scikit-learn opencv-python-headless huggingface_hub
  export WAVESPEED_API_KEY="your-key"       (Windows PowerShell: $env:WAVESPEED_API_KEY="your-key")
  python download_expvid.py --level 1 --n 15   # once: gets the annotation files (captions) the retrieval searches over

Usage:
  python rag_img.py protocol.pdf                              # list the steps in the PDF
  python rag_img.py protocol.pdf --pick 16 29                 # frames only (cheap); open out_rag_img/index.html
  python rag_img.py protocol.pdf --pick 16 29 --video         # also animate the frames (billed by seconds)

ExpVid is CC BY-NC 4.0 and its videos are JoVE content: keep clips and frames for private research use.
"""
import argparse
import base64
import html
import json
import os
import re
import shutil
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
LLM_MODEL = os.environ.get("LLM_MODEL", "meta-llama/llama-3.3-70b-instruct")  # text-only; override with LLM_MODEL=...
VLM_MODEL = os.environ.get("VLM_MODEL")  # vision model that looks at the frame; auto-detected from --list-llms if unset
EDIT_MODEL = os.environ.get("EDIT_MODEL", "bytedance/seedream-v5.0-flash/edit")       # reference-conditioned image model
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "bytedance/seedream-v5.0-flash")           # text-only frames
VIDEO_MODEL = os.environ.get("VIDEO_MODEL", "kwaivgi/kling-v2.5-turbo-std/image-to-video")  # documented durations: 5 or 10
EXPVID_REPO = "OpenGVLab/ExpVid"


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
        return json.loads(s, strict=False)  # strict=False allows raw line breaks inside strings
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if not m:
            raise
        return json.loads(m.group(0), strict=False)


def _chat(model, messages, max_tokens, temperature):
    r = requests.post(
        f"{LLM_BASE}/chat/completions", headers=headers(), timeout=180,
        json={"model": model, "temperature": temperature, "max_tokens": max_tokens, "messages": messages})
    return r.status_code, r.text, (r.json() if r.status_code == 200 else None)


def llm(system, user, max_tokens=1500, temperature=0.2, soft=False):
    status, text, data = _chat(LLM_MODEL, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                               max_tokens, temperature)
    if status != 200:
        if soft:
            return None
        hint = ""
        if status in (400, 403, 404) and "model" in text.lower():
            hint = (f"\n\nModel '{LLM_MODEL}' is not available to your account. Run:\n"
                    f"  python {Path(__file__).name} --list-llms\n"
                    'then pick an ID and set it, e.g.  export LLM_MODEL="provider/model-name"')
        die(f"LLM call failed ({status}): {text[:400]}{hint}")
    return data["choices"][0]["message"]["content"]


def llm_json(system, user, soft=False, **kw):
    """LLM call that returns parsed JSON; asks once more if the reply is not valid JSON. soft=True returns None on failure."""
    for attempt in (1, 2):
        raw = llm(system, user, soft=soft, **kw)
        if raw is None:
            return None
        try:
            return parse_json(raw)
        except json.JSONDecodeError:
            if attempt == 2:
                if soft:
                    return None
                die(f"The model did not return valid JSON (twice). Last reply started with:\n{raw[:600]}")
            user += "\n\nReturn valid JSON only, with each text value on a single line (no line breaks inside strings)."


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


# ----------------------------------------------------------------------------- 1) SCRIPT: one filmable action, plain language
def extract_steps(protocol_text):
    system = "You extract hands-on experimental steps from lab protocols. Output only JSON."
    user = (
        "From the protocol below, list every hands-on bench step in order (skip background, kit contents, "
        "storage, calculations, and data analysis). Keep each step's wording close to the protocol.\n"
        'Return JSON: {"steps": [{"id": 1, "section": "<section title>", "text": "<step text>"}]}\n\n'
        "PROTOCOL:\n" + protocol_text[:60000]
    )
    steps = llm_json(system, user, max_tokens=4000)["steps"]
    for i, s in enumerate(steps, 1):
        s["id"] = i
    return steps


TECH_SYSTEM = (
    "You are an experienced wet-lab scientist and a film director. For ONE protocol step write the fields below.\n"
    "technical_script (120-200 words): how the step is performed correctly at the bench: equipment and vessels (type, size, "
    "material), what they contain, the starting state, each action in order, what visibly changes, the final state. Use only "
    "quantities and materials stated in the protocol; do not invent values. Stay faithful to the step: do not drop its main "
    "event and do not add actions it does not contain.\n"
    "key_event: the ONE thing that makes this step THIS step, using the step's own verb. It is what a viewer must see to "
    "recognise the step. When equipment does the work, the key event is what the equipment visibly does (centrifuge -> the "
    "rotor spins fast and blurs; vortex -> the liquid in the tube swirls; incubate -> tubes sit in the warm block while the "
    "timer runs), NOT the preparation (picking up, loading, lowering, closing). If the user message gives a REQUIRED KEY "
    "EVENT, use it exactly.\n"
    "single_action: one plain sentence a child could picture that SHOWS the key event happening, done by hands or by "
    "equipment. It may begin with one brief setup move but must contain the key event itself.\n"
    "start_state: one plain sentence describing the scene at the very first moment, set up so the single_action can begin "
    "right away (for example: vials already sit in the rotor and the lid is open).\n"
    "visual_score: 1-5. 5 = hands or equipment doing something clearly visible and distinctive; 1 = mostly waiting, "
    "reading, or changes nobody can see.\n"
    'Output only JSON: {"technical_script": "...", "key_event": "...", "single_action": "...", "start_state": "...", '
    '"visual_score": 3}'
)

CHECK_SYSTEM = (
    "You check video prompts for a lab step. The KEY EVENT is what a viewer must see to recognise the step. Decide whether "
    "the MOTION PROMPT shows the key event itself, and not only the preparation (picking up, loading, lowering, closing). "
    "Also decide whether the FRAME PROMPT sets up a scene from which the key event can begin right away.\n"
    'Output only JSON: {"shows_key_event": true, "why": "short reason"}'
)


def plain_system(duration):
    return (
        "You write prompts for an image generator and an image-to-video generator that know nothing about laboratory "
        "jargon. You get a lab step, a technical script, the KEY EVENT, the ONE ACTION to film and the START STATE. "
        "Describe only what a camera would SEE.\n"
        "Rules:\n"
        "- The motion prompt MUST show the key event itself happening, in plain words. Never film only the preparation "
        "(picking up, loading, lowering, closing) unless that is the step itself.\n"
        "- Replace every technical term, abbreviation and unit with a plain description of how it looks and what it does. "
        "Examples: 'pipette' -> 'a slim hand-held pipette with a clear plastic tip'; 'Dounce homogenizer' -> 'a small "
        "glass tube with a snug glass plunger'; 'supernatant' -> 'the clear liquid above the settled lump'; '50 uL' -> "
        "'a small measured amount of liquid'; 'centrifuge' -> 'a spinning machine whose round rotor holds the tubes and "
        "whirls them fast'.\n"
        "- Keep the scene SIMPLE: at most four objects in the shot, hands (if any) large and centred, one action. Describe "
        "each object once, with its shape, colour and material.\n"
        "- Present tense, concrete verbs. Say what IS in the shot (for example 'plain unlabeled tubes') and avoid 'no', "
        "'without' and 'not'.\n"
        "- One continuous shot, fixed camera at bench level, close-up, soft even lab lighting, photorealistic.\n"
        "frame_prompt (70-110 words): the START STATE as a picture, positioned so the key event can begin immediately.\n"
        f"motion_prompt (40-70 words): the one action including the key event, performed smoothly so it fills the whole "
        f"{duration} seconds. Nothing new enters or leaves the shot, the camera does not move, the objects keep their "
        "shape, and the clip ends on a held pose.\n"
        'Output only JSON: {"frame_prompt": "...", "motion_prompt": "..."}'
    )


def write_prompts(step, protocol_text, duration):
    user = ("PROTOCOL STEP (depict only this step):\n" + step["text"] +
            ("\n\nREQUIRED KEY EVENT: " + step["key_event"] if step.get("key_event") else "") +
            "\n\nFULL PROTOCOL (background only, e.g. what 'Reaction Mix' contains):\n" + protocol_text[:12000])
    t = llm_json(TECH_SYSTEM, user, max_tokens=1600)
    script = str(t["technical_script"]).strip()
    key_event = str(step.get("key_event") or t.get("key_event") or step["text"]).strip()
    action = str(t.get("single_action") or key_event).strip()
    start = str(t.get("start_state") or "").strip()
    try:
        score = int(t.get("visual_score", 3))
    except (TypeError, ValueError):
        score = 3
    user2 = ("PROTOCOL STEP:\n" + step["text"] + "\n\nTECHNICAL SCRIPT:\n" + script + "\n\nKEY EVENT:\n" + key_event +
             "\n\nTHE ONE ACTION TO FILM:\n" + action + "\n\nSTART STATE:\n" + start)
    p = llm_json(plain_system(duration), user2, max_tokens=1200)
    aligned = True
    for attempt in (1, 2):  # a cheap check: does the motion show the key event, or only the preparation?
        chk = llm_json(CHECK_SYSTEM, f"LAB STEP: {step['text']}\nKEY EVENT: {key_event}\nFRAME PROMPT: {p['frame_prompt']}\n"
                                     f"MOTION PROMPT: {p['motion_prompt']}", soft=True, max_tokens=200, temperature=0)
        aligned = not chk or str(chk.get("shows_key_event", True)).lower() != "false"
        if aligned or attempt == 2:
            break
        print(f"  [step {step['id']}] the motion prompt did not show the key event ({chk.get('why', '')}); rewriting once")
        p = llm_json(plain_system(duration),
                     user2 + f"\n\nYour previous motion prompt only showed preparation ({chk.get('why', '')}). Rewrite BOTH "
                             f"prompts so the motion prompt shows this happening: {key_event}", max_tokens=1200)
    return {"technical_script": script, "key_event": key_event, "single_action": action, "start_state": start,
            "visual_score": score, "aligned": aligned,
            "frame_prompt": p["frame_prompt"].strip(), "motion_prompt": p["motion_prompt"].strip()}


# ----------------------------------------------------------------------------- 2) RETRIEVE real lab clips (ExpVid)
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


def choose_refs(step, action, cands, n):
    """Keyword matching finds candidates; an LLM keeps only clips whose ACTION and EQUIPMENT really match (maybe none)."""
    listing = "\n".join(f"{i}. {c['caption'][:220]}" for i, (c, _) in enumerate(cands))
    system = (
        "You choose reference photos for a lab-visual generator. Below is a target lab step and numbered narration "
        "captions of real lab video clips. Pick up to " + str(n) + " clips whose caption shows the same kind of bench "
        "action AND the same kind of equipment or vessels as the target (ignore the topic or organism). Prefer fewer, "
        "better matches; return an empty list if none is a good match.\n"
        'Output only JSON: {"choose": [0, 3]}'
    )
    user = f"TARGET STEP: {step['text']}\nTARGET ACTION: {action}\n\nCLIP CAPTIONS:\n{listing}"
    out = llm_json(system, user, soft=True, max_tokens=200, temperature=0)
    if not out or not isinstance(out.get("choose"), list):
        return list(range(min(n, len(cands))))  # the filter was unavailable: fall back to the best keyword matches
    return [i for i in out["choose"] if isinstance(i, int) and 0 <= i < len(cands)][:n]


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


def retrieve_refs(step, action, index, root, out, n_refs, min_score):
    """Candidates by keyword match -> LLM keeps the true matches -> middle keyframe each -> uploaded for the image model."""
    cands = index.search(step["text"] + " " + action, 8, min_score)
    if not cands:
        return []
    refs = []
    for i in choose_refs(step, action, cands, n_refs):
        c, score = cands[i]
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
class TaskError(Exception):
    """A WaveSpeed task could not be submitted or did not finish. Caught in main so other results are still saved."""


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
    hint = "  (top up your WaveSpeed credits)" if "credit" in last.text.lower() else ""
    raise TaskError(f"Submit to {model} failed ({last.status_code}): {last.text[:500]}{hint}")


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
            raise TaskError(f"task {req_id} {status}: {d.get('error') or d}")
        time.sleep(every)
    raise TaskError(f"timed out waiting for task {req_id}")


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


# ----------------------------------------------------------------------------- 3) FRAME
def edit_prompt(frame_prompt, n):
    names = " and ".join(f"image {i + 1}" for i in range(n))
    return (f"{names} {'is a photo' if n == 1 else 'are photos'} of real lab work. Use {'it' if n == 1 else 'them'} only "
            "to learn how this kind of lab equipment and these vessels look (shape, material, size, lighting). Do not edit "
            "them and do not combine them into a collage. Create ONE new photorealistic photo of this scene: " + frame_prompt)


def edit_payload(e, out, aspect, as_base64=False):
    """Inputs for the reference-conditioned image model. Stored reference URLs expire, so the saved keyframe files are
    uploaded again every time; as_base64 embeds the images directly (used as a retry if a URL cannot be read)."""
    images = []
    for r in e["refs"]:
        if as_base64:
            images.append("data:image/jpeg;base64," + base64.b64encode((out / r["image"]).read_bytes()).decode())
        else:
            r["url"] = upload(out / r["image"]) or r["url"]
            images.append(r["url"])
    return {"prompt": edit_prompt(e["frame_prompt"], len(images)), "images": images, "aspect_ratio": aspect}


def without_aspect(payload):
    return {k: v for k, v in payload.items() if k != "aspect_ratio"}


# ----------------------------------------------------------------------------- 4) VIDEO: motion prompt written from the real frame
_VLM = {"checked": False, "id": None}


def get_vlm():
    if _VLM["checked"]:
        return _VLM["id"]
    _VLM["checked"] = True
    if VLM_MODEL:
        _VLM["id"] = VLM_MODEL
        return _VLM["id"]
    try:
        r = requests.get(f"{LLM_BASE}/models", headers=auth(), timeout=30)
        ids = [m["id"] for m in r.json().get("data", [])] if r.status_code == 200 else []
    except (requests.RequestException, ValueError):
        ids = []
    for key in ("qwen3-vl-8b", "qwen3-vl-32b", "qwen3-vl", "pixtral", "llama-4", "gemma-3", "vision"):
        hit = next((i for i in ids if key in i.lower()), None)
        if hit:
            _VLM["id"] = hit
            break
    return _VLM["id"]


def frame_b64(path, max_side=1024):
    import cv2
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        img = cv2.resize(img, (int(w * k), int(h * k)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode() if ok else None


def ground_motion(e, frame_path, duration):
    """A vision model looks at the finished frame and writes a motion prompt that starts from what is visible AND still
    shows the step's key event. If the frame cannot lead into the key event it says so (fits=False)."""
    model = get_vlm()
    b64 = frame_b64(frame_path) if model else None
    if not model or not b64:
        return None
    system = (
        "You write prompts for an image-to-video model. You see the FIRST FRAME of a clip. Write a motion prompt "
        f"(40-70 words) for ONE smooth, continuous action lasting {duration} seconds that starts exactly from what is "
        "visible in this frame and SHOWS THE KEY EVENT of the lab step (given below) happening.\n"
        "Rules: use only objects that are visible in the frame; nothing new enters or leaves; the camera does not move; "
        "the objects keep their shape; end on a held pose. Never replace the key event with an easier action. If the "
        "visible frame cannot lead into the key event, set fits to false and say why in problem (still write the closest "
        "simple motion prompt). Plain language, present tense, say what happens (avoid 'no', 'without', 'not').\n"
        'Output only JSON: {"visible": "one sentence on what the frame shows", "fits": true, "problem": "", '
        '"motion_prompt": "..."}'
    )
    text = (f"LAB STEP: {e['step_text']}\nKEY EVENT (must be shown): {e['key_event']}\n"
            f"PLANNED ACTION: {e['single_action']}\nPLANNED MOTION: {e['motion_prompt']}")
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": [{"type": "text", "text": text},
                                         {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}]}]
    try:
        status, _, data = _chat(model, msgs, 700, 0.2)
        if status != 200:
            return None
        out = parse_json(data["choices"][0]["message"]["content"])
        return {"visible": str(out.get("visible", "")).strip(), "motion_prompt": str(out["motion_prompt"]).strip(),
                "fits": str(out.get("fits", True)).lower() != "false", "problem": str(out.get("problem", "")).strip()}
    except (requests.RequestException, KeyError, ValueError, json.JSONDecodeError):
        return None


# ----------------------------------------------------------------------------- housekeeping + viewer
def archive_outputs(out, e):
    """Move this step's old frames/videos to out/previous/ so nothing is lost when its prompts are rewritten."""
    (out / "previous").mkdir(exist_ok=True)
    for field in ("frame", "baseline_frame", "video"):
        rel = e.get(field)
        if rel and (out / rel).exists():
            shutil.move(str(out / rel), str(out / "previous" / Path(rel).name))
        e[field] = None
    e["frame_url"] = None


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
        if refs:
            refs_html = f'<div class="refs"><b>reference keyframes (real lab clips)</b>{refs}</div>'
        elif e.get("retrieval_done"):
            refs_html = '<p class="warn">No good reference clip found: this frame was made from text only.</p>'
        else:
            refs_html = ""
        grounded = (f'<p><b>seen in the frame:</b> {html.escape(e["visible"])}</p>'
                    f'<p><b>motion prompt (written from the frame):</b> {html.escape(e["motion_prompt"])}</p>'
                    f'<p><b>originally planned motion:</b> {html.escape(e.get("motion_plan", ""))}</p>'
                    if e.get("motion_grounded") else
                    f'<p><b>motion prompt (planned):</b> {html.escape(e["motion_prompt"])}</p>')
        details = (f'<details><summary>script and prompts</summary>'
                   f'<p><b>technical script:</b> {html.escape(e.get("technical_script", ""))}</p>'
                   f'<p><b>frame prompt:</b> {html.escape(e["frame_prompt"])}</p>{grounded}</details>')
        cards = []
        if e.get("baseline_frame"):
            cards.append(card("baseline: same prompt, no references", e["baseline_frame"]))
        label = "rag_img" if e.get("refs") else "text-only fallback (no reference)"
        cards.append(card(label, e.get("frame"), e.get("video"), refs_html + details))
        bad = ('<p class="warn">The vision model says this frame cannot lead into the key event: '
               f'{html.escape(e.get("problem", ""))}</p>') if e.get("fits") is False else ""
        meta = (f'<p class="meta"><b>key event:</b> {html.escape(e.get("key_event", ""))} &nbsp;|&nbsp; '
                f'action to film: {html.escape(e.get("single_action", ""))} &nbsp;|&nbsp; '
                f'visual score {e.get("visual_score", "?")}/5</p>{bad}')
        body.append(f'<section><h2>Step {e["step_id"]}</h2><p class="step">{html.escape(e["step_text"])}</p>{meta}'
                    f'<div class="grid">{"".join(cards)}</div></section>')
    page = (
        "<!doctype html><meta charset='utf-8'><title>rag_img results</title><style>"
        "body{font-family:system-ui,sans-serif;max-width:1300px;margin:2rem auto;padding:0 1rem;color:#222}"
        ".grid{display:flex;gap:1rem;flex-wrap:wrap}.card{flex:1;min-width:360px;border:1px solid #ccc;border-radius:8px;padding:.8rem}"
        "img,video{width:100%;border-radius:6px;margin-bottom:.5rem}.step{background:#f4f4f4;padding:.6rem;border-radius:6px}"
        ".meta{font-size:.85rem;color:#555}.warn{font-size:.85rem;color:#a15c00}"
        "details{font-size:.85rem}.refs{display:flex;gap:.4rem;flex-wrap:wrap;font-size:.72rem;margin-bottom:.5rem}"
        ".refs b{width:100%}.refs figure{margin:0;width:48%}.refs img{margin:0}</style><h1>rag_img results</h1>" + "".join(body)
    )
    (out / "index.html").write_text(page, encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="?")
    ap.add_argument("--list-llms", action="store_true", help="print the LLM model IDs your key can use, then exit")
    ap.add_argument("--out", default="out_rag_img")
    ap.add_argument("--pick", type=int, nargs="*", help="step ids to visualize")
    ap.add_argument("--all-steps", action="store_true", help="use every extracted step instead of --pick")
    ap.add_argument("--with-baseline", action="store_true", help="also make a no-reference frame from the same prompt")
    ap.add_argument("--video", action="store_true", help="animate the frames into videos (costs credits)")
    ap.add_argument("--video-steps", type=int, nargs="*",
                    help="make videos only for these step ids (implies --video); frames are still made for all picked steps")
    ap.add_argument("--no-vlm", action="store_true", help="skip the vision model; use the planned motion prompt as is")
    ap.add_argument("--video-anyway", action="store_true",
                    help="make the video even when the vision model says the frame cannot lead into the step's key event")
    ap.add_argument("--duration", type=int, default=10, help="video seconds (documented: 5 or 10; 5 is cheaper)")
    ap.add_argument("--aspect", default="16:9")
    ap.add_argument("--expvid-dir", default="expvid_data", help="folder made by download_expvid.py")
    ap.add_argument("--n-refs", type=int, default=2, help="most reference keyframes per step")
    ap.add_argument("--min-score", type=float, default=0.05, help="ignore clips whose caption match is weaker than this")
    ap.add_argument("--max-videos", type=int, default=None,
                    help="most new videos per run (default 4, or the number of --video-steps; re-run for the rest)")
    ap.add_argument("--steps-file", help="your own steps JSON ([{'id':1,'text':'...'}]) instead of LLM extraction")
    ap.add_argument("--reextract", action="store_true")
    ap.add_argument("--rewrite-prompts", action="store_true",
                    help="write new prompts for the picked steps (old frames/videos are moved to out/previous/)")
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

    if a.all_steps:
        a.pick = [s["id"] for s in steps]
    a.video = a.video or bool(a.video_steps)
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

    # 1) SCRIPT + prompts (kept between runs so prompts stay matched to their outputs)
    todo = []
    for sid in a.pick:
        e = entries.get(sid)
        changed = e is not None and e.get("step_text") != by_id[sid]["text"]
        stale = e is not None and (a.rewrite_prompts or "key_event" not in e or changed)
        if e is None or stale:
            if stale:
                print(f"\n[step {sid}] writing new prompts; old frames/videos go to {out / 'previous'}")
                archive_outputs(out, e)
            p = write_prompts(by_id[sid], text, a.duration)
            e = {"step_id": sid, "step_text": by_id[sid]["text"], "refs": [], "retrieval_done": False, "used_refs": None,
                 "frame": None, "frame_url": None, "baseline_frame": None, "video": None,
                 "motion_grounded": False, "visible": "", "fits": None, "problem": "", **p}
            entries[sid] = e
            low = "  (low visual score: this step may not film well)" if p["visual_score"] <= 2 else ""
            warn = "" if p["aligned"] else "\n  WARNING: the motion may still miss the key event; consider --rewrite-prompts"
            print(f"\n[step {sid}] visual score {p['visual_score']}/5{low}\n  key event:      {p['key_event']}"
                  f"\n  action to film: {p['single_action']}\n  start state:    {p['start_state']}"
                  f"\n  frame prompt:   {p['frame_prompt']}\n  motion prompt:  {p['motion_prompt']}{warn}")
        todo.append(e)
    save()

    # 2) RETRIEVE
    index = None
    for e in todo:
        if e.get("retrieval_done"):
            continue
        if index is None:
            clips = load_expvid_corpus(a.expvid_dir)
            if not clips:
                die(f"No ExpVid annotations found in {a.expvid_dir}/annotations/level1. Run download_expvid.py first.")
            index = CaptionIndex(clips)
            print(f"\nExpVid corpus: {len(clips)} clips with narration captions")
        print(f"\n[step {e['step_id']}] retrieving real clips for: {e['single_action'][:90]}")
        e["refs"] = retrieve_refs(by_id[e["step_id"]], e["single_action"], index, a.expvid_dir, out, a.n_refs, a.min_score)
        e["retrieval_done"] = True
        for r in e["refs"]:
            print(f"   kept ({r['score']}) {r['video_path']}: {r['caption'][:110]}")
        if not e["refs"]:
            print("   no clip matched well enough; this step's frame will be made from text only")
        save()

    # 3) FRAME
    errors, jobs = [], []
    try:
        for e in todo:
            if not (e["frame"] and (out / e["frame"]).exists()):
                e["used_refs"] = bool(e["refs"])
                if e["refs"]:
                    payload = edit_payload(e, out, a.aspect)
                    jobs.append((e, "frame", submit(EDIT_MODEL, payload, fallbacks=(without_aspect(payload),))))
                else:
                    jobs.append((e, "frame", submit(IMAGE_MODEL, {"prompt": e["frame_prompt"], "aspect_ratio": a.aspect},
                                                    fallbacks=({"prompt": e["frame_prompt"]},))))
            if a.with_baseline and e["refs"] and not (e["baseline_frame"] and (out / e["baseline_frame"]).exists()):
                jobs.append((e, "baseline_frame", submit(IMAGE_MODEL, {"prompt": e["frame_prompt"], "aspect_ratio": a.aspect},
                                                         fallbacks=({"prompt": e["frame_prompt"]},))))
    except TaskError as err:
        errors.append(str(err))
    save()
    if jobs:
        print(f"\nGenerating {len(jobs)} frame(s)...")
    for e, field, rid in jobs:
        try:
            try:
                url = wait_for(rid)
            except TaskError as err:
                if field != "frame" or not e["refs"] or "download" not in str(err).lower():
                    raise
                print("  the image model could not read a reference URL; retrying once with the images embedded...")
                payload = edit_payload(e, out, a.aspect, as_base64=True)
                url = wait_for(submit(EDIT_MODEL, payload, fallbacks=(without_aspect(payload),)))
            ext = Path(urlparse(url).path).suffix or ".png"
            rel = f"frames/step{e['step_id']}_{'rag_img' if field == 'frame' else 'baseline'}{ext}"
            download(url, out / rel)
        except (TaskError, requests.RequestException) as err:
            print(f"  FAILED step {e['step_id']} ({field}): {err}")
            errors.append(f"step {e['step_id']} ({field}): {err}")
            continue
        e[field] = rel
        if field == "frame":
            e["frame_url"] = url
        print(f"  saved {out / rel}")
        save()

    # 4) VIDEO (billed by duration)
    if a.video:
        only = set(a.video_steps) if a.video_steps else None
        if only and only - set(a.pick):
            print(f"\nNote: video steps {sorted(only - set(a.pick))} are not among the picked steps and are ignored.")
        for e in todo:
            if (only is None or e["step_id"] in only) and not e["frame"]:
                print(f"  step {e['step_id']} has no frame, so it gets no video")
        need = [e for e in todo if e["frame"] and (only is None or e["step_id"] in only)
                and not (e["video"] and (out / e["video"]).exists())]
        cap = a.max_videos if a.max_videos is not None else (len(only) if only else 4)
        if len(need) > cap:
            print(f"\n{len(need)} videos are pending; making {cap} now (--max-videos). "
                  "Re-run the same command to make the rest; finished ones are skipped.")
            need = need[:cap]
        for e in need:  # write each motion prompt from the real frame, not from the plan
            if not a.no_vlm and not e.get("motion_grounded"):
                g = ground_motion(e, out / e["frame"], a.duration)
                if g:
                    e["motion_plan"], e["motion_prompt"] = e["motion_prompt"], g["motion_prompt"]
                    e["visible"], e["motion_grounded"] = g["visible"], True
                    e["fits"], e["problem"] = g["fits"], g["problem"]
                    print(f"\n[step {e['step_id']}] frame shows: {g['visible']}\n  motion prompt: {g['motion_prompt']}")
                else:
                    print(f"\n[step {e['step_id']}] vision model unavailable; using the planned motion prompt "
                          "(set VLM_MODEL, see --list-llms)")
        save()
        blocked = [e for e in need if e.get("fits") is False and not a.video_anyway]
        for e in blocked:
            print(f"\n[step {e['step_id']}] SKIPPING the video: the frame cannot lead into the key event "
                  f"({e['key_event']}). Reason: {e['problem'] or 'not stated'}\n"
                  "  Fix: --rewrite-prompts for a new frame, edit this step's key_event in steps.json, or --video-anyway")
        need = [e for e in need if e not in blocked]
        print(f"\nGenerating {len(need)} video(s) x {a.duration}s = {len(need) * a.duration}s billed with {VIDEO_MODEL}")
        vjobs = []
        try:
            for e in need:
                image_url = upload(out / e["frame"]) or e["frame_url"]
                vjobs.append((e, submit(VIDEO_MODEL, {"image": image_url, "prompt": e["motion_prompt"], "duration": a.duration})))
        except TaskError as err:
            errors.append(str(err))
        for e, rid in vjobs:
            rel = f"videos/step{e['step_id']}_rag_img.mp4"
            try:
                download(wait_for(rid), out / rel)
            except (TaskError, requests.RequestException) as err:
                print(f"  FAILED step {e['step_id']} (video): {err}")
                errors.append(f"step {e['step_id']} (video): {err}")
                continue
            e["video"] = rel
            print(f"  saved {out / rel}")
            save()

    save()
    print(f"\nDone. Open {out / 'index.html'} in your browser.")
    if errors:
        print(f"\n{len(errors)} problem(s):")
        for m in errors:
            print("  -", m[:400])
        print("Everything that succeeded is saved. Re-run the same command to retry only what is missing.")
        sys.exit(1)
    if not a.video:
        print("Happy with the frames? Add --video to animate them.")


if __name__ == "__main__":
    main()