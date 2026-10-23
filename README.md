# rag_img: retrieval-augmented visuals for wet-lab protocol steps

Turns a step from a wet-lab protocol PDF into a **frame** (and optionally a **10-second video**) using
**real lab footage as retrieved references**.

```
protocol.pdf --> steps --> prompts --> RETRIEVE real lab keyframes --> image-edit model (with references) --> frame --> (video)
                                         (ExpVid clips, matched by narration caption)
```

---

## Files

| File | What it is |
|---|---|
| `rag_img.py` | The pipeline (this is the one you run) |
| `download_expvid.py` | One-time helper that downloads ExpVid annotation files (the captions retrieval searches) plus a few sample clips |
| `README.md` | This file |

---

## 1. Setup (once)

**Python packages**

```bash
pip install requests pypdf scikit-learn opencv-python-headless huggingface_hub
```

**WaveSpeed API key**

Get a key from your WaveSpeed dashboard, then set it in the terminal you run the script from.

```bash
export WAVESPEED_API_KEY="your-key"
```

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
open out_rag_img/index.html
```

The page shows, per step: the baseline frame, the rag_img frame, the retrieved reference keyframes with their
captions and scores, and the prompts (under a toggle).

### Step C: animate the frames you like (billed)

```bash
python rag_img.py protocol.pdf --pick 29 --video
```

Makes one 10-second clip per rag_img frame. Start with one step to confirm the video endpoint works and to see the
price. Re-running skips anything already generated, so you never pay twice for the same output.

---

## Options

| Option | Default | Meaning |
|---|---|---|
| `--pick N N ...` | none | Step ids to visualize (see Step A). Without it the script only lists steps |
| `--with-baseline` | off | Also make a no-reference frame from the same prompt, for comparison |
| `--video` | off | Animate the rag_img frames (costs credits) |
| `--duration` | 10 | Video length in seconds. The default video model documents 5 or 10 |
| `--aspect` | 16:9 | Aspect ratio for generated frames |
| `--n-refs` | 3 | Reference keyframes per step |
| `--min-score` | 0.05 | Ignore clips whose caption match is weaker than this. If nothing passes, that step gets no rag_img frame |
| `--max-videos` | 4 | Most new videos per run. Re-run the same command to make the rest |
| `--expvid-dir` | expvid_data | Where `download_expvid.py` put the data |
| `--out` | out_rag_img | Output folder |
| `--steps-file` | none | Your own steps JSON (`[{"id": 1, "text": "..."}]`) instead of LLM extraction |
| `--reextract` | off | Re-run step extraction even if `steps.json` exists |
| `--list-llms` | | Print the LLM model IDs your key can use, then exit |

**Changing models** (environment variables, set before running):

| Variable | Default | Used for |
|---|---|---|
| `LLM_MODEL` | `meta-llama/llama-3.3-70b-instruct` | Step extraction and prompt writing (text only) |
| `EDIT_MODEL` | `bytedance/seedream-v5.0-flash/edit` | Frame with reference photos |
| `IMAGE_MODEL` | `bytedance/seedream-v5.0-flash` | Baseline frame (no references) |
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

`manifest.json` keeps each step's prompts, so re-runs reuse them and outputs stay matched to the prompt that made
them. To redo a step from scratch, delete its entry in `manifest.json` (or delete the whole `out_rag_img` folder).

---

## How it works

1. **Steps and prompts.** An LLM extracts the hands-on steps from the PDF. For each step you pick, it writes a *frame
   prompt* (the first moment of the step) and a *motion prompt* (what happens in 10 s). It sees the full protocol as
   background so terms like "Reaction Mix" are understood.
2. **Retrieve.** The step text is compared with the narration caption of every level-1 ExpVid clip using TF-IDF
   keyword matching (runs locally, no cost). The top clips, at most one per source video, are downloaded and a
   middle keyframe is taken from each.
3. **Augment and generate.** The image-edit model receives the frame prompt plus the keyframes as reference photos
   (with an instruction to learn only what equipment looks like, not to copy people, text, or composition).
4. **Animate (optional).** An image-to-video model animates the frame using the motion prompt. The video model only
   sees the frame, so video is indirectly retrieval-augmented.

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

## Limitations

- Retrieval is text-to-text: protocol wording vs. narration captions, which are written in a different style.
  Weak matches give irrelevant references. Always read the printed captions.
- References come from other experiments, so they show similar equipment but not your exact setup.
- The middle frame of a clip may not show the key moment of the step.
- The image-edit model was not built to use retrieved references. It may copy them too closely, ignore them, or blend
  them oddly. JoVE footage often contains faces and on-screen text.
- Only about 3,000 level-1 clips are searched, so some steps will have no good match.
- Nothing here measures correctness. 