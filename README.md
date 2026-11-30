# rag_img: retrieval-augmented visuals for wet-lab protocol steps

Turns a step from a wet-lab protocol PDF into a **frame** (and optionally a **10-second video**) using
**real lab footage as retrieved references**.

```
protocol.pdf --> steps --> prompts --> RETRIEVE real lab keyframes --> image-edit model (with references) --> frame --> (video)
                                         (ExpVid clips, matched by narration caption)
```

This is a research prototype. It is built to answer one question: *does giving an image generator retrieved real-lab
reference photos make the step visuals more faithful than generating from text alone?* Use `--with-baseline` to see.

---

## Files

| File | What it is |
|---|---|
| `rag_img.py` | The pipeline (this is the one you run) |
| `download_expvid.py` | One-time helper that downloads ExpVid annotation files (the captions retrieval searches) plus a few sample clips |
| `README.md` | This file |

(`protocol2visuals.py`, `protocol2video.py`, and `judge.py` are older versions and are not needed.)

---

## 1. Setup (once)

**Python packages**

```bash
pip install requests pypdf scikit-learn opencv-python-headless huggingface_hub
```

**WaveSpeed API key**

Get a key from your WaveSpeed dashboard, then set it in the terminal you run the script from.

```bash
export WAVESPEED_API_KEY="your-key"              # macOS / Linux
$env:WAVESPEED_API_KEY="your-key"                # Windows PowerShell
```

> **Keep the key private.** Never paste it into chats, screenshots, or code you share. If it is ever exposed,
> revoke it in the dashboard and create a new one.

**Credits.** Frames and the LLM calls cost a little. Videos are billed by generated seconds. If you see
`Insufficient credits`, top up your WaveSpeed account. Check prices on each model's page before large runs.

**Put your protocol PDF in the project folder** and give it a simple name such as `protocol.pdf`.
(File names with spaces or parentheses must be quoted in the terminal, e.g. `"Glucose Assay (website).pdf"`.)

## 2. Get the retrieval data (once)

Retrieval searches the narration captions of real lab clips from **ExpVid** (public on Hugging Face). The caption
files are small. Clips are about 1 MB each and are downloaded on demand, only when retrieved.

```bash
python download_expvid.py --list              # preview, downloads nothing
python download_expvid.py --level 1 --n 15    # annotations + 15 sample clips into ./expvid_data/
```

You do not need to download the full dataset (the videos folder is about 41.7 GB). The folder `expvid_data/` must
sit in the same directory you run `rag_img.py` from, or you must pass `--expvid-dir`.

---

## 3. Run it

### Step A: list the steps found in your PDF

```bash
python rag_img.py protocol.pdf
```

Prints numbered steps (and saves `out_rag_img/steps.json`). Some protocols contain alternative paths (for example
cell vs tissue sample prep), so choose steps that make sense on their own and that have a clear visual action.

### Step B: generate frames (cheap)

```bash
python rag_img.py protocol.pdf --pick 16 29 --with-baseline
```

For each picked step this:

1. writes a frame prompt and a motion prompt (LLM),
2. retrieves the best-matching real clips and prints their captions and match scores,
3. makes a frame with the retrieved keyframes as references (**rag_img**),
4. also makes a frame from the same prompt with no references (**baseline**).

Open the result:

```bash
open out_rag_img/index.html        # macOS
start out_rag_img\index.html       # Windows
xdg-open out_rag_img/index.html    # Linux
```

The page shows, per step: the baseline frame, the rag_img frame, the retrieved reference keyframes with their
captions and scores, and the prompts (under a toggle).

### Step C: animate the frames you like (billed)

```bash
python rag_img.py protocol.pdf --pick 29 --video
```

Makes one 10-second clip per rag_img frame. To make frames for every step but videos for only a few:

```bash
python rag_img.py protocol.pdf --all-steps --rewrite-prompts --video-steps 1 2 3 4 5
```

(`--rewrite-prompts` writes fresh prompts and moves old outputs to `out_rag_img/previous/`; leave it off to reuse existing prompts and frames.)

One clip per rag_img frame: Start with one step to confirm the video endpoint works and to see the
price. Re-running skips anything already generated, so you never pay twice for the same output.

---

## Options

| Option | Default | Meaning |
|---|---|---|
| `--pick N N ...` | none | Step ids to visualize (see Step A). Without it the script only lists steps |
| `--with-baseline` | off | Also make a no-reference frame from the same prompt, for comparison |
| `--all-steps` | off | Use every extracted step instead of `--pick` |
| `--video` | off | Animate the rag_img frames of all picked steps (costs credits) |
| `--video-anyway` | off | Make the video even when the vision model says the frame cannot lead into the step's key event |
| `--no-vlm` | off | Skip the vision model and use the planned motion prompt as written |
| `--video-steps N N ...` | none | Make videos only for these step ids (implies `--video`). Frames are still made for all picked steps |
| `--duration` | 10 | Video length in seconds. The default video model documents 5 or 10. A single slow action usually holds together better at 5, which also costs half as much |
| `--aspect` | 16:9 | Aspect ratio for generated frames |
| `--n-refs` | 2 | Most reference keyframes per step (the LLM filter may keep fewer, or none) |
| `--min-score` | 0.05 | Ignore clips whose keyword match is weaker than this before the LLM filter. If nothing remains, the frame is made from text only |
| `--max-videos` | 4, or the number of `--video-steps` | Most new videos per run. Re-run the same command to make the rest |
| `--expvid-dir` | expvid_data | Where `download_expvid.py` put the data |
| `--out` | out_rag_img | Output folder |
| `--steps-file` | none | Your own steps JSON (`[{"id": 1, "text": "..."}]`) instead of LLM extraction |
| `--reextract` | off | Re-run step extraction even if `steps.json` exists |
| `--rewrite-prompts` | off | Write new scripts and prompts for the picked steps. Their old frames/videos are moved to `out_rag_img/previous/` (only the most recent set is kept there) |
| `--list-llms` | | Print the LLM model IDs your key can use, then exit |

**Changing models** (environment variables, set before running):

| Variable | Default | Used for |
|---|---|---|
| `LLM_MODEL` | `meta-llama/llama-3.3-70b-instruct` | Step extraction and prompt writing (text only) |
| `VLM_MODEL` | auto-detected | Vision model that looks at the frame (found via the model list; set it explicitly if detection fails, see `--list-llms`) |
| `EDIT_MODEL` | `bytedance/seedream-v5.0-flash/edit` | Frame with reference photos |
| `IMAGE_MODEL` | `bytedance/seedream-v5.0-flash` | Text-only frames (fallback and `--with-baseline`) |
| `VIDEO_MODEL` | `kwaivgi/kling-v2.5-turbo-std/image-to-video` | Frame to 10 s video |

## What gets written

```
out_rag_img/
  index.html        <- open this
  steps.json        extracted steps
  manifest.json     everything per step: prompts, retrieved clips + scores, file paths
  frames/           stepN_rag_img.*  and  stepN_baseline.*
  refs/             the retrieved keyframes that were sent as references
  videos/           stepN_rag_img.mp4
```

`manifest.json` keeps each step's technical script and prompts, so re-runs reuse them and outputs stay matched to the
prompt that made them. To write fresh prompts for a step, use `--rewrite-prompts`. Entries made by an older version of
the script (no `single_action`) are upgraded automatically the next time you pick that step: new prompts are written
and the old frames/videos are moved to `out_rag_img/previous/`. That means a first run after upgrading regenerates
those frames (cheap) and, with `--video`, their videos (billed).

---

## How it works

1. **Script and key event.** An LLM extracts the hands-on steps from the PDF. For each step you pick it writes a
   technical shooting script and names the step's **key event**: the one thing a viewer must see to recognise the
   step, in the step's own verb. When equipment does the work, the key event is what the equipment visibly does (for
   "centrifuge", the rotor spins fast), not the preparation (picking up, loading, lowering). It also gives a **start
   state**, the **one action to film**, and a **visual score** from 1 to 5 (steps scoring 1-2 are flagged because they
   usually film badly). A second pass writes plain-language prompts: a **simple frame prompt** (the start state as a
   picture, at most four objects) and a **short single-action motion prompt**. A check then asks whether the motion prompt
   shows the key event itself or only the preparation, and rewrites once if it only shows the preparation. The
   prompts are deliberately simple, because crowded frames and multi-step motion make image and video models produce
   shapes and movements that look wrong.
   You can override the key event for any step by adding a `"key_event"` field to that step in
   `out_rag_img/steps.json`, for example `"key_event": "the lid is shut and the rotor spins at low speed"`, then run
   with `--rewrite-prompts`.
2. **Retrieve.** The step and its action are matched against the narration captions of every level-1 ExpVid clip with
   TF-IDF keyword matching (local, free). An LLM then reads the top 8 captions and keeps only the clips whose action
   **and** equipment really match, at most `--n-refs` (default 2), or none. A middle keyframe is taken from each kept clip.
3. **Frame.** The image-edit model receives the frame prompt plus the keyframes as numbered reference photos ("image 1",
   "image 2"), told to use them only to learn how the equipment looks, not to edit or collage them. If no good reference
   exists, the frame is made from text alone and the results page marks it "text-only fallback", so it is never
   mistaken for a rag_img result.
4. **Video (optional).** A vision model **looks at the finished frame** and writes the motion prompt from what is
   actually visible, while still having to show the step's key event (it may not swap in an easier action). If it
   decides the frame cannot lead into the key event, **no video is made for that step**, so you don't pay for a clip
   that doesn't match the step. The results page shows the reason. Fix it with `--rewrite-prompts`, edit the key event
   in `steps.json`, or force it with `--video-anyway`. Kling then animates the frame. If no vision model is
   available, the planned motion prompt is used.

## Data used

- **Your protocol PDF**: the input.
- **ExpVid** (OpenGVLab; arXiv 2510.11606): 390 experiment videos from JoVE across 13 disciplines. Only the level-1
  annotations are used, specifically each clip's narration caption and file path. Clips are fetched on demand.
  License: **CC BY-NC 4.0**, and the footage is JoVE content. Keep clips and frames for private research use and do
  not republish them.
- **Generated content** from models hosted by WaveSpeed (LLM, image edit, image-to-video). Note that retrieved
  keyframes are uploaded to WaveSpeed so the image model can read them.

## Background and inspiration

- **Re-Imagen** (ICLR 2023): retrieval-augmented text-to-image generation. A diffusion model is conditioned on
  image-text pairs retrieved from an external knowledge base. Re-Imagen *trains* the model to use them. https://iclr.cc/virtual/2023/poster/11381
- **ImageRAG** (arXiv 2502.09411): training-free. Retrieves images and passes them as context to existing generators.
  This is the closest to our setup. It additionally checks what is missing and retrieves to fill gaps, which this
  prototype does not do.
- **ShowHowTo** (CVPR 2025): mines step-aligned keyframes from instructional videos. Inspired using real keyframes as
  the retrieval corpus.
- **Stitch-a-Demo** (CVPR 2026): retrieves clips per step to build demonstrations (retrieval without generation).
- **ExpVid** (arXiv 2510.11606): the dataset used here.

## Limitations (read before trusting results)

- Retrieval is text-to-text: protocol wording vs. narration captions, which are written in a different style.
  Weak matches give irrelevant references. Always read the printed captions.
- References come from other experiments, so they show similar equipment but not your exact setup.
- The middle frame of a clip may not show the key moment of the step.
- The image-edit model was not built to use retrieved references. It may copy them too closely, ignore them, or blend
  them oddly. JoVE footage often contains faces and on-screen text.
- Only about 3,000 level-1 clips are searched, so some steps will have no good match.
- Steps whose point is a machine's internal process (centrifuging, incubating, thawing) are hard to film. Expect a spinning
  rotor or a timer rather than the real thing, and consider skipping them.
- The LLM that writes the script is the weak link for accuracy. A stronger model (`LLM_MODEL`, see `--list-llms`) writes
  more faithful scripts, at a higher price.
- Pure LLM and vision judgments (the reference filter, the frame-aware motion prompt) are not verified. They can be wrong.
- Image-to-video models still struggle with fine hand-object contact (pipette tips, plungers). Expect some failed clips.
- The plain-language rewrite deliberately drops jargon and units, so exact quantities (for example 50 uL) are no longer
  in the prompts. A camera cannot show them anyway, but check that nothing essential was lost. The LLM can also add
  visual details the protocol never states, and longer prompts give the generators more room to drift. Compare the
  technical script with the frame to spot this.
- Nothing here measures correctness. Judge the frames yourself or add a rubric/judge on top.
- The scripts were tested with mocked API calls. The real endpoints are only confirmed as far as you have run them.

## Troubleshooting

| Message | Fix |
|---|---|
| `Set the WAVESPEED_API_KEY environment variable first.` | Run the `export` / `$env:` line above in the same terminal |
| `LLM call failed (404) ... model ... does not exist or you do not have access` | `python rag_img.py --list-llms`, then `export LLM_MODEL="provider/model-name"` |
| `Insufficient credits` | Top up your WaveSpeed account |
| `No ExpVid annotations found in expvid_data/annotations/level1` | Run `download_expvid.py`, or pass `--expvid-dir` |
| `no clip matched above --min-score` | No caption resembled the step. Pick a different step or lower `--min-score` (weaker references) |
| `ModuleNotFoundError: cv2` | `pip install opencv-python-headless` |
| `zsh: no matches found: (website).pdf` | Quote the file name or rename the PDF |
| `Submit ... failed (400)` mentioning duration | Use `--duration 5` or `10`, or set `VIDEO_MODEL` to a model that accepts your value |
| Almost no text extracted | The PDF is scanned and needs OCR first |