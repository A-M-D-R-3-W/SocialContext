"""Report completed pipeline runs and prepare videos for browser playback."""

import json
import shutil
import subprocess
from collections import Counter

import pandas as pd


def gp_report_video_run(run):
    frame_summary = pd.read_csv(run["paths"]["metrics"])
    if not frame_summary.empty:
        projection_failures = Counter()
        with run["paths"]["predictions"].open(encoding="utf-8") as predictions_file:
            for line in predictions_file:
                for person in json.loads(line)["people"]:
                    if person.get("projection_reason"):
                        projection_failures[person["projection_reason"]] += 1

        reasons = pd.DataFrame(
            projection_failures.most_common(), columns=["Primary projection failure", "Detection-frames"]
        )
        print(reasons.to_string(index=False))
        reasons.to_csv(run["output_dir"] / "projection_failures.csv", index=False)
        print(frame_summary[[
            "frame_index", "detected_people", "projected_people", "instantaneous_groups",
            "groups", "held_groups", "normal_fallback",
        ]].head(20).to_string(index=False))

    print(f'Outputs: {run["output_dir"]}')
    print(f'Status: {run["manifest"]["stop_reason"]}')
    for output in sorted(run["output_dir"].iterdir()):
        if output.is_file():
            print(output)


def gp_prepare_browser_video(run, *, prepare_browser_video):
    gp_saved_video = run["paths"]["video"]
    gp_playback_path = gp_saved_video
    if gp_saved_video.is_file() and run["manifest"]["frames_written"]:
        gp_ffmpeg = shutil.which("ffmpeg")
        if prepare_browser_video and gp_ffmpeg:
            gp_browser_video = gp_saved_video.with_name("stabilized_browser.mp4")
            gp_conversion = subprocess.run([
                gp_ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(gp_saved_video), "-an", "-c:v", "libx264", "-preset", "fast",
                "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(gp_browser_video),
            ], capture_output=True)
            if gp_conversion.returncode == 0:
                gp_playback_path = gp_browser_video
            else:
                gp_browser_video.unlink(missing_ok=True)
                print("H.264 conversion unavailable; original MP4 remains available.")
        elif prepare_browser_video:
            print("ffmpeg not found. Download stabilized.mp4 for playback in a local video player.")
        print(f"Playback: {gp_playback_path}")
    else:
        print("No video was written. Check GP_SAVE_VIDEO and the run manifest.")
    return gp_playback_path
