"""Download a real WLASL video subset for the glosses in config.GLOSSES.

Only pulls from sources that serve video without auth: direct-mp4 domains
(tried first, they're short single-sign clips) and YouTube via yt-dlp (top-up).
Each download is validated by actually opening it with OpenCV; junk is deleted.

Run from the repo root:  python -m scripts.download_wlasl
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.parse
from pathlib import Path

import cv2

from asl import config as C

DIRECT = {
    "signstock.blob.core.windows.net",
    "media.asldeafined.com",
    "media.spreadthesign.com",
    "s3-us-west-1.amazonaws.com",
    "aslbricks.org",
    "aslsignbank.haskins.yale.edu",
    "www.aslsearch.com",
}
YT = {"www.youtube.com", "youtu.be"}
CAP_PER_GLOSS = 60
MIRROR = "https://huggingface.co/datasets/Voxel51/WLASL/resolve"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


def is_valid_video(path) -> bool:
    cap = cv2.VideoCapture(str(path))
    ok, _ = cap.read()
    cap.release()
    return ok


def download_direct(url: str, dest) -> bool:
    url = url.replace("://aslsignbank.haskins.yale.edu/", "://aslsignbank.com/")
    result = subprocess.run(
        ["curl", "-fsSL", "-m", "40", "-A", UA, "-o", str(dest),
         url.replace("http://", "https://", 1)],
        capture_output=True,
    )
    if result.returncode == 0 and dest.exists() and is_valid_video(dest):
        return True
    dest.unlink(missing_ok=True)
    return False


def download_youtube(url: str, dest) -> bool:
    # Landmarks only need the video stream. Many older entries no longer
    # offer a combined audio/video format at this resolution.
    result = subprocess.run(
        [sys.executable, "-m", "yt_dlp", "--socket-timeout", "20", "-R", "2",
         "--no-playlist", "--no-warnings", "-q", "--js-runtimes", "node",
         "-f", "18/bv*[ext=mp4][height<=480]/bv*[height<=480]/bv*",
         "--remux-video", "mp4", "-o", str(dest), url],
        capture_output=True,
    )
    if result.returncode == 0 and dest.exists() and is_valid_video(dest):
        return True
    dest.unlink(missing_ok=True)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", action="store_true",
                        help="Also try the Voxel51 WLASL mirror for whole-video instances.")
    args = parser.parse_args()
    mirror = {}
    if args.mirror:
        response = subprocess.check_output(["curl", "-fsSL", "-m", "30",
                                            "https://huggingface.co/api/datasets/Voxel51/WLASL"])
        metadata = json.loads(response)
        for item in metadata["siblings"]:
            name = item["rfilename"]
            if name.endswith(".mp4"):
                mirror[Path(name).stem] = f"{MIRROR}/{metadata['sha']}/{name}"
    C.WLASL_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    data = {e["gloss"]: e for e in json.loads(C.WLASL_JSON.read_text())}
    wanted = [g for g in C.GLOSSES if g in data]

    totals = {}
    for gloss in wanted:
        insts = data[gloss]["instances"]
        # direct domains first (fast, clean), then youtube
        def rank(i):
            net = urllib.parse.urlparse(i.get("url", "")).netloc
            return 0 if net in DIRECT else (1 if net in YT else 2)
        insts = sorted(insts, key=rank)

        got = 0
        for inst in insts:
            if got >= CAP_PER_GLOSS:
                break
            url = inst.get("url", "")
            net = urllib.parse.urlparse(url).netloc
            dest = C.WLASL_VIDEO_DIR / f"{inst['video_id']}.mp4"
            if dest.exists() and is_valid_video(dest):
                got += 1
                continue
            ok = False
            if net in YT:
                ok = download_youtube(url, dest)
            elif net in DIRECT:
                ok = download_direct(url, dest)
            # Mirrors can contain pre-cut clips. Only accept IDs for which
            # WLASL specifies the entire video, so bounds cannot be applied twice.
            if (not ok and inst["video_id"] in mirror and inst["frame_start"] == 1
                    and inst["frame_end"] == -1):
                net = "Voxel51/WLASL"
                ok = download_direct(mirror[inst["video_id"]], dest)
            if ok:
                got += 1
            print(f"  {gloss:10s} {got:2d}  {'ok ' if ok else 'skip'} {net}", flush=True)
        totals[gloss] = got
        print(f"== {gloss}: {got} clips", flush=True)

    print("\nSUMMARY")
    for g in wanted:
        print(f"  {g:10s} {totals.get(g,0)}")
    print("usable glosses (>= MIN_SAMPLES):",
          sum(1 for g in wanted if totals.get(g, 0) >= C.MIN_SAMPLES_PER_GLOSS))


if __name__ == "__main__":
    main()
