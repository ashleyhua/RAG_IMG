#!/usr/bin/env python3
"""
download_expvid.py - pull a SMALL subset of ExpVid (annotations + a few short clips) from Hugging Face.

The full dataset's videos folder is ~41.7 GB, so this script never downloads everything.
Public dataset, no login needed.

Setup:  pip install huggingface_hub
Usage:
  python download_expvid.py --list                  # show what would be downloaded, download nothing
  python download_expvid.py --level 1 --n 15        # annotations + 15 clips from videos/level_1

License note: ExpVid is CC BY-NC 4.0 and the videos are JoVE content. Keep frames/clips for private research use
and do not republish them.
"""
import argparse
import json
import random
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "OpenGVLab/ExpVid"
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".avi")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int, default=1, choices=[1, 2, 3], help="videos/level_N folder to sample from")
    ap.add_argument("--n", type=int, default=15, help="number of clips")
    ap.add_argument("--max-mb", type=float, default=40, help="skip clips larger than this")
    ap.add_argument("--out", default="expvid_data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="only list, do not download")
    a = ap.parse_args()

    api = HfApi()
    files = list(api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=f"videos/level_{a.level}", recursive=True))
    clips = [f for f in files if getattr(f, "size", None) and f.path.lower().endswith(VIDEO_EXT)]
    print(f"videos/level_{a.level}: {len(clips)} video files found")
    if not clips:
        print("No video files found under that path. The repo layout may have changed; browse "
              f"https://huggingface.co/datasets/{REPO}/tree/main and adjust the path.")
        return
    small = [f for f in clips if f.size <= a.max_mb * 1e6]
    random.Random(a.seed).shuffle(small)
    pick = small[: a.n]
    total = sum(f.size for f in pick) / 1e6
    print(f"selected {len(pick)} clips, about {total:.0f} MB in total")
    for f in pick:
        print(f"  {f.size / 1e6:6.1f} MB  {f.path}")
    if a.list:
        return

    # annotation files are small (a few MB each)
    ann = [f.path for f in api.list_repo_tree(REPO, repo_type="dataset", path_in_repo="annotations", recursive=True)
           if f.path.endswith(".jsonl")]
    wanted = ann + [f.path for f in pick]
    for i, path in enumerate(wanted, 1):
        print(f"[{i}/{len(wanted)}] {path}")
        hf_hub_download(REPO, path, repo_type="dataset", local_dir=a.out)

    print("\nANNOTATION SAMPLE (paste these lines back):")
    for path in ann[:6]:
        with open(Path(a.out) / path, encoding="utf-8") as f:
            line = f.readline().strip()
        print(f"\n{path}\n{json.dumps(json.loads(line), ensure_ascii=False)[:700]}")
    print(f"\nDone. Files are in {a.out}/")


if __name__ == "__main__":
    main()