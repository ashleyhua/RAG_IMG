"""
Protocol reading, prompt writing and real-clip retrieval for the connected UI. OpenRouter only.
Models: OR_TEXT_MODEL (script, checklist and vision checks), optional OR_VLM_MODEL. Needs OPENROUTER_API_KEY.
"""
import base64
import json
import os
import re
from pathlib import Path

import requests
from pypdf import PdfReader
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ORIGIN = os.environ.get("OPENROUTER_API_ORIGIN", "https://openrouter.ai")
LLM_BASE = ORIGIN + "/api/v1"
LLM_MODEL = os.environ.get("OR_TEXT_MODEL", "openai/gpt-6-luna")
VLM_MODEL = os.environ.get("OR_VLM_MODEL") or LLM_MODEL
EXPVID_REPO = "OpenGVLab/ExpVid"


def die(msg):
    raise RuntimeError(str(msg))


def auth():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        die("Set the OPENROUTER_API_KEY environment variable first.")
    return {"Authorization": f"Bearer {key}"}


def headers():
    return {**auth(), "Content-Type": "application/json"}


def get_vlm():
    return VLM_MODEL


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
                    f"  python server.py --models\n"
                    'then pick an ID and set it, e.g.  export OR_TEXT_MODEL="provider/model-name"')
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


def read_pdf(path):
    text = "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
    text = re.sub(r"-\n(\w)", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text.strip()) < 500:
        die("Almost no text extracted. The PDF may be scanned (needs OCR).")
    return text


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
        refs.append({"video_path": c["video_path"], "caption": c["caption"], "score": round(score, 3),
                     "image": rel})
    return refs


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