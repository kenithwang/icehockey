"""FFmpeg operations use local paths only. All times are source-relative seconds."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def executable(name):
    program = shutil.which(name)
    if not program:
        raise ValueError(f"找不到 {name}，请安装后加入 PATH")
    return program


def run(args):
    proc = subprocess.run(args, capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.decode("utf-8", "replace")[-1400:] or "命令执行失败")
    return proc.stdout


def probe(source):
    if not source.is_file():
        raise ValueError(f"找不到原片 {source}")
    data = json.loads(run([executable("ffprobe"), "-v", "error", "-show_streams",
                           "-show_format", "-of", "json", str(source.resolve())]))
    streams = data["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise ValueError("没有可用的视频轨道")
    duration = float(video.get("duration") or data["format"].get("duration") or 0)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("无法确定视频时长")
    return dict(duration=duration, width=video["width"], height=video["height"],
                audio=any(s["codec_type"] == "audio" for s in streams))


def reader(source, start, length):
    return [executable("ffmpeg"), "-nostdin", "-v", "error", "-y", "-ss", str(start),
            "-i", str(source), "-t", f"{length:.6f}", "-map", "0:V:0"]


def clip(source, target, start, end, crop=None, preview=False):
    filters = []
    if crop:
        if not re.fullmatch(r"[1-9]\d*:[1-9]\d*:\d+:\d+", crop):
            raise ValueError("裁剪格式为 宽:高:左上角X:左上角Y")
        filters.append("crop=" + crop)
    if preview:
        filters.append("scale='min(1280,iw)':-2")
    filters.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        out = Path(tmp) / "out.mp4"
        run(reader(source, start, end - start) +
            ["-map", "0:a:0?", "-vf", ",".join(filters), "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-movflags", "+faststart", "-map_metadata", "-1", str(out)])
        probe(out)
        os.replace(out, target)


def frames(source, folder, start, end, fps):
    # Round to the next output slot so a very short last window still has an image.
    run(reader(source, start, end - start) + [
        "-vf", f"fps={fps}:start_time=0:round=up,scale='min(1280,iw)':-2",
        "-an", "-q:v", "3", str(folder / "%06d.jpg")])
    images = sorted(folder.glob("*.jpg"))
    if not images:
        raise ValueError("这一段未能提取画面，请检查视频轨道")
    return images
