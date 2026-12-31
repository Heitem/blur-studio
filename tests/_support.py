"""Shared setup for the tests: the repo on the path, a work folder, the test clips.

The clips are cut from a real drive on first use and kept in tests/.work, which git
ignores. Point BLUR_TEST_SOURCE at the drive if it is not at the default path.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "tests" / ".work"
SOURCE = Path(os.environ.get("BLUR_TEST_SOURCE", "E:/video_2025_11_23_edited.mp4"))
SKIP = 77          # exit code for "could not run", as opposed to failed

# name: (start in seconds, keep audio) - the van nearing at 42:00, the truck at 1:29
CLIPS = {"clip.mp4": (2515, True), "clip2.mp4": (82, False)}

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Offscreen Qt has no fonts of its own, and its placeholder boxes are far too wide
os.environ.setdefault("QT_QPA_FONTDIR", "C:/Windows/Fonts")
sys.path.insert(0, str(ROOT))
WORK.mkdir(parents=True, exist_ok=True)


def clip(name="clip.mp4"):
    """Path to a ten-second test clip, cutting it first if it is not there yet."""
    path = WORK / name
    if path.exists():
        return path
    if not SOURCE.exists():
        print(f"SKIP: {name} is cut from {SOURCE}, which is missing "
              "(set BLUR_TEST_SOURCE)")
        sys.exit(SKIP)
    start, audio = CLIPS[name]
    partial = path.with_name("partial_" + name)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(start), "-i", str(SOURCE),
                    "-t", "10", "-c:v", "hevc_nvenc", "-preset", "p4", "-cq", "24"]
                   + (["-c:a", "aac"] if audio else ["-an"]) + [str(partial)],
                   check=True)
    partial.replace(path)
    return path


clip()             # every suite works on the van clip