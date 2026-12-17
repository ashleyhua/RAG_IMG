"""
OpenRouter image and video generation with automatic quality checks, used by server.py.

  OR_IMAGE_MODEL first-frame model, takes the real reference photos (default bytedance-seed/seedream-5-0-flash)
  OR_VIDEO_MODEL image-to-video model (default bytedance/seedance-2.0-mini; try google/veo-3.1-lite or alibaba/wan-3.0)
  FRAME_TRIES (2) candidates per round, FRAME_ROUNDS (2), VIDEO_TRIES (2): more tries = better results, more cost.
Run `python server.py --models` to see the models, prices and limits (no API key needed).
"""
import base64
import concurrent.futures as cf
import os
import shutil
import time
from pathlib import Path

import requests

import pipeline as R

ORIGIN = os.environ.get("OPENROUTER_API_ORIGIN", "https://openrouter.ai")
TEXT = R.LLM_MODEL
IMAGE = os.environ.get("OR_IMAGE_MODEL", "bytedance-seed/seedream-5-0-flash")
VIDEO = os.environ.get("OR_VIDEO_MODEL", "bytedance/seedance-2.0-mini")
# VIDEO = os.environ.get("OR_VIDEO_MODEL", "bytedance/seedance-2.5")
SPEECH = os.environ.get("OR_SPEECH_MODEL", "mistralai/voxtral-mini-tts-2603")
VOICE = os.environ.get("OR_SPEECH_VOICE", "en_paul_neutral")
FRAME_TRIES, ROUNDS, VIDEO_TRIES = (int(os.environ.get(k, d)) for k, d in (("FRAME_TRIES", 2), ("FRAME_ROUNDS", 2), ("VIDEO_TRIES", 2)))
H = lambda: {"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"}


def data_uri(path):
    mime = "image/png" if str(path).lower().endswith("png") else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def chat(model, content, system=None, max_tokens=900, **extra):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    r = requests.post(f"{ORIGIN}/api/v1/chat/completions", headers=H(), timeout=300,
                      json={"model": model, "messages": msgs, "max_tokens": max_tokens, **extra})
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]


def ask_json(model, content, system, max_tokens=700):
    m = chat(model, content, system=system, max_tokens=max_tokens, temperature=0)
    t = m["content"] if isinstance(m["content"], str) else "".join(x.get("text", "") for x in m["content"])
    return R.parse_json(t)


def _save(d, dest):
    Path(dest).write_bytes(base64.b64decode(d["b64_json"]) if d.get("b64_json") else requests.get(d["url"], timeout=120).content)


def make_image(prompt, refs, dest):
    """Images API (POST /api/v1/images) first; models that only work through chat completions use that route."""
    refs_body = [{"type": "image_url", "image_url": {"url": data_uri(p)}} for p in refs]
    err = None
    for extra in ({"aspect_ratio": "16:9"}, {}):
        r = requests.post(f"{ORIGIN}/api/v1/images", headers=H(), timeout=300,
                          json={"model": IMAGE, "prompt": prompt, **({"input_references": refs_body} if refs else {}), **extra})
        if r.status_code == 200 and r.json().get("data"):
            _save(r.json()["data"][0], dest)
            return dest
        err = f"OpenRouter images {r.status_code}: {r.text[:300]}"
        if r.status_code in (401, 402, 403, 429):  # key, credits or rate limit: another route will not help
            raise RuntimeError(err)
    return _image_via_chat(prompt, refs, dest, err)


def _image_via_chat(prompt, refs, dest, first_error):
    content = [{"type": "text", "text": prompt}] + [{"type": "image_url", "image_url": {"url": data_uri(p)}} for p in refs]
    for extra in ({"modalities": ["image", "text"], "image_config": {"aspect_ratio": "16:9"}}, {"modalities": ["image", "text"]}, {"modalities": ["image"]}):
        try:
            m = chat(IMAGE, content, max_tokens=4096, **extra)
            break
        except RuntimeError:
            m = None
    if not m or not (m.get("images") or []):
        raise RuntimeError(f"image generation failed. {first_error}")
    img = m["images"][0]
    url = (img.get("image_url") or {}).get("url") or img.get("url")
    Path(dest).write_bytes(base64.b64decode(url.split(",", 1)[1]) if url.startswith("data:") else requests.get(url, timeout=120).content)
    return dest


def video_params(want):
    try:
        m = next(x for x in requests.get(f"{ORIGIN}/api/v1/videos/models", timeout=60).json()["data"] if x["id"] == VIDEO)
    except Exception:
        return {"duration": want}
    d = m.get("supported_durations") or [want]
    out = {"duration": max([x for x in d if x <= want] or [min(d)])}
    res, ar = m.get("supported_resolutions") or [], m.get("supported_aspect_ratios") or []
    if res:
        out["resolution"] = "720p" if "720p" in res else res[0]
    if ar:
        out["aspect_ratio"] = "16:9" if "16:9" in ar else ar[0]
    return out


def make_video(frame, prompt, want_s, dest):
    body = {"model": VIDEO, "prompt": prompt, "frame_images": [{"type": "image_url", "image_url": {"url": data_uri(frame)}, "frame_type": "first_frame"}],
            **video_params(want_s)}
    for extra in ({"generate_audio": False}, {}):  # no sound needed, and it costs less
        r = requests.post(f"{ORIGIN}/api/v1/videos", headers=H(), json={**body, **extra}, timeout=120, allow_redirects=False)
        if r.status_code in (200, 202):
            break
    else:
        raise RuntimeError(f"video submit failed ({r.status_code}): {r.text[:300]}")
    job, t0 = r.json(), time.time()
    if not job["polling_url"].startswith(ORIGIN + "/api/v1/videos/"):
        raise RuntimeError("unexpected polling URL")
    while time.time() - t0 < 900:
        time.sleep(10)
        j = requests.get(job["polling_url"], headers=H(), timeout=60, allow_redirects=False).json()
        if j["status"] == "completed":
            break
        if j["status"] in ("failed", "cancelled", "expired"):
            raise RuntimeError(f"video job {j['status']}: {j.get('error')}")
    else:
        raise RuntimeError("video job timed out")
    u = j["unsigned_urls"][0]
    if not u.startswith(ORIGIN + "/api/v1/videos/"):
        raise RuntimeError("unexpected download URL")
    Path(dest).write_bytes(requests.get(u, headers=H(), timeout=300, allow_redirects=False).content)
    return (j.get("usage") or {}).get("cost")


# ---- quality checks: a vision model reviews every frame and video before it is accepted
CHECK_SYS = ('List what must be visible in a lab photo and video for ONE protocol step to be recognizable and correct. Output only JSON: '
             '{"must_see": ["3 to 5 concrete visible things, e.g. a pipette with a clear tip held in a gloved hand", "a multi-well plate"], '
             '"motion": "one sentence: the movement that must happen, using only those things"}')
JUDGE_SYS = ("You are a strict reviewer of lab images made by a generator. For each CHECKLIST item say whether it is clearly visible AND physically correct "
             "(for example a pipette needs a body, a plunger and a tip, held naturally; hands have five fingers). Rate realism 1-5 (5 = indistinguishable "
             'from a real photo, 1 = cartoon or obviously AI) and name the main problem. Output only JSON: {"pass": [true, false], "realism": 4, "problem": "short"}')


def judge(paths, items, extra=""):
    try:
        content = [{"type": "text", "text": "CHECKLIST:\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items)) + extra}] + \
                  [{"type": "image_url", "image_url": {"url": data_uri(p)}} for p in paths]
        j = ask_json(R.VLM_MODEL, content, JUDGE_SYS)
        ok = ([bool(x) for x in j.get("pass", [])] + [False] * len(items))[:len(items)]
        return sum(ok) / max(len(items), 1), float(j.get("realism", 3)), str(j.get("problem", ""))
    except Exception:
        return 0.5, 3.0, ""  # a failed check must not block generation


def sample_frames(video, n=6):
    import cv2
    cap, out = cv2.VideoCapture(str(video)), []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((k + .5) * total / n))
        ok, img = cap.read()
        if ok:
            p = Path(video).with_name(f"{Path(video).stem}_s{k}.jpg")
            cv2.imwrite(str(p), img)
            out.append(p)
    return out


def best_frame(prompt, refs, items, out, note):
    best, fb = (-1, None, "", 0, 0), ""
    for rnd in range(ROUNDS):
        full = ("A real photograph, not an illustration or render: " + prompt + " It must clearly show: " + "; ".join(items) +
                ". Natural light, true-to-life colors and textures, real nitrile gloves and clear plastic labware, 50mm lens, shallow depth of field."
                + (" The reference photos show how real lab work looks; use them for realism but do not copy people or text." if refs else "")
                + (f" Fix these problems from the last attempt: {fb}" if fb else ""))
        outs = [out / f"cand{rnd}_{k}.png" for k in range(FRAME_TRIES)]
        with cf.ThreadPoolExecutor(FRAME_TRIES) as ex:
            list(ex.map(lambda pth: make_image(full, refs, pth), outs))
        for pth in outs:
            frac, rl, prob = judge([pth], items)
            if frac + rl / 10 > best[0]:
                best = (frac + rl / 10, pth, prob, frac, rl)
        print(f"    frame round {rnd + 1}: {best[3] * 100:.0f}% of checks, realism {best[4]:.0f}/5")
        if best[3] == 1 and best[4] >= 4:
            break
        fb = best[2]
    return best


def best_video(frame, motion, items, key_event, out, dur, note):
    best, fb, cost = (-1, None, 0, 0), "", 0.0
    for t in range(VIDEO_TRIES):
        prompt = (motion + " Keep visible in every frame: " + "; ".join(items) + ". Slow, smooth, realistic motion starting exactly from the first frame; one continuous "
                  "handheld documentary shot in natural light; no cuts, no text, no cartoon or CGI look." + (f" Avoid: {fb}" if fb else ""))
        dest = out / f"cand_v{t}.mp4"
        cost += make_video(frame, prompt, dur, dest) or 0
        frac, rl, prob = judge(sample_frames(dest), items + [f"This happens: {key_event}", "Objects keep their shape and stay in view; nothing appears or vanishes; no cuts"],
                               "\nThe images are frames sampled in order from one video.")
        print(f"    video try {t + 1}: {frac * 100:.0f}% of checks, realism {rl:.0f}/5")
        if frac + rl / 10 > best[0]:
            best = (frac + rl / 10, dest, frac, rl)
        if frac == 1 and rl >= 4:
            break
        fb = prob
    return best, cost


def make(step, p, refs, out, dur, equipment, note):
    """Frame (with real references) -> checked -> motion written from the real frame -> video -> checked. Returns paths and a summary."""
    ck = R.llm_json(CHECK_SYS, f"STEP: {step['text']}\nKEY EVENT: {p['key_event']}\nACTION: {p['single_action']}\nEQUIPMENT: {equipment or 'not specified'}",
                    soft=True, max_tokens=500) or {}
    items = [str(x) for x in ck.get("must_see", [])][:5] or [p["single_action"]]
    note("making the first frame")
    _, fpath, _, ffrac, frl = best_frame(p["frame_prompt"], [out / r["image"] for r in refs], items, out, note)
    frame = out / "frame.png"
    shutil.copy(fpath, frame)
    e = {"step_text": step["text"], "key_event": p["key_event"], "single_action": p["single_action"], "motion_prompt": ck.get("motion") or p["motion_prompt"]}
    g = R.ground_motion(e, frame, dur)
    note("making the video")
    (_, vpath, vfrac, vrl), cost = best_video(frame, g["motion_prompt"] if g else e["motion_prompt"], items, p["key_event"], out, dur, note)
    video = out / "video.mp4"
    shutil.copy(vpath, video)
    return frame, video, f"frame {ffrac * 100:.0f}% checks / realism {frl:.0f}/5, video {vfrac * 100:.0f}% / {vrl:.0f}/5" + (f", cost ${cost:.2f}" if cost else "")


def speak(text, dest):
    """Text-to-speech through OpenRouter (priced per character of text). Saves an mp3."""
    r = requests.post(f"{ORIGIN}/api/v1/audio/speech", headers=H(), timeout=120,
                      json={"model": SPEECH, "input": text[:4000], "voice": VOICE, "response_format": "mp3"})
    if r.status_code != 200 or not r.content:
        raise RuntimeError(f"OpenRouter speech {r.status_code}: {r.text[:200]}")
    Path(dest).write_bytes(r.content)


def list_models():
    """Public endpoints: works without an API key, so you can check feasibility and prices before signing up."""
    g = lambda p: requests.get(f"{ORIGIN}/api/v1/{p}", timeout=60).json()["data"]
    print(f"YOUR DEFAULTS\n  text/vision {TEXT}\n  image       {IMAGE}\n  video       {VIDEO}\n")
    print("VIDEO MODELS (OR_VIDEO_MODEL): id, durations, what it accepts, price info")
    for m in g("videos/models"):
        print(f"  {m['id']:<36} {m.get('supported_durations')} frames={m.get('supported_frame_images')} {m.get('pricing_skus') or ''}")
    print("\nIMAGE MODELS that accept reference photos (OR_IMAGE_MODEL): id, max references")
    for m in g("images/models"):
        ref = (m.get("supported_parameters") or {}).get("input_references")
        if ref:
            print(f"  {m['id']:<42} up to {ref.get('max')}")
    try:
        print("\nSPEECH MODELS (OR_SPEECH_MODEL, voice in OR_SPEECH_VOICE):\n  " + "\n  ".join(m["id"] for m in g("audio/speech/models")))
    except Exception:
        pass
    vis = sorted(m["id"] for m in g("models") if "image" in (m.get("architecture") or {}).get("input_modalities", []) and "text" in (m.get("architecture") or {}).get("output_modalities", []))
    print("\nTEXT + VISION MODELS (OR_TEXT_MODEL / OR_VLM_MODEL), first 40:\n  " + "\n  ".join(vis[:40]))