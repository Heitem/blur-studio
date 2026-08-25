#!/usr/bin/env python3
"""
Where generated files go.

Everything the pipeline produces for a video - frames, analysis JSON, rendered
clips, the timeline - lives in one folder beside the source video:

    <video folder>/
        clean.mp4
        ai_output/
            metadata_clean.json
            scene_analysis_clean.json
            frames/clean/frame_0000.jpg ...
            clips/clean/clean_scene_01_interesting_1.00x.mov ...
            timeline_davinci_resolve.fcpxml

Keeping it beside the footage means a drive carries its own results, nothing is
written into the checkout, and deleting the folder undoes a run completely.

Analyses written before this layout sat next to the video; `find_analysis` looks
there too so existing work is not silently re-run.
"""

from pathlib import Path

DEFAULT_SUBDIR = "ai_output"


def _paths_cfg(config):
    return (config or {}).get("paths", {}) if isinstance(config, dict) else {}


def per_video_output(config=None):
    """Whether generated files go beside the video (default) or in the checkout."""
    return bool(_paths_cfg(config).get("per_video_output", True))


def output_root(video_path, config=None, create=False):
    """The folder holding everything generated for one video."""
    subdir = _paths_cfg(config).get("output_subdir") or DEFAULT_SUBDIR
    root = Path(video_path).resolve().parent / subdir
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def analysis_dir(video_path, config=None, create=False):
    return output_root(video_path, config, create)


def metadata_path(video_path, config=None):
    stem = Path(video_path).stem
    return analysis_dir(video_path, config) / f"metadata_{stem}.json"


def analysis_path(video_path, config=None):
    stem = Path(video_path).stem
    return analysis_dir(video_path, config) / f"scene_analysis_{stem}.json"


def legacy_metadata_path(video_path):
    """Where analyses landed before the per-video output folder existed."""
    video_path = Path(video_path)
    return video_path.parent / f"metadata_{video_path.stem}.json"


def legacy_analysis_path(video_path):
    video_path = Path(video_path)
    return video_path.parent / f"scene_analysis_{video_path.stem}.json"


def find_analysis(video_path, config=None):
    """Existing analysis for a video: new location first, then the legacy one.

    Returns (metadata_path, analysis_path) of whichever pair exists, else None.
    """
    for meta, scenes in ((metadata_path(video_path, config), analysis_path(video_path, config)),
                         (legacy_metadata_path(video_path), legacy_analysis_path(video_path))):
        if meta.exists() and scenes.exists():
            return meta, scenes
    return None


def frames_dir(video_path, config=None, create=False):
    root = output_root(video_path, config) / "frames" / Path(video_path).stem
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def clips_dir(video_path, config=None, create=False):
    root = output_root(video_path, config) / "clips"
    if create:
        root.mkdir(parents=True, exist_ok=True)
    return root


def timeline_path(video_path, config=None):
    name = Path(_paths_cfg(config).get("timeline")
                or "timeline_davinci_resolve.fcpxml").name
    return output_root(video_path, config) / name


def describe(video_path, config=None):
    """One-line summary of where a run's output will go."""
    return f"output folder: {output_root(video_path, config)}"