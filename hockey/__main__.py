"""Run from the checkout with python -m hockey."""
import argparse
import shutil
import subprocess
import sys

from . import media
from .analyze import analyze
from .report import export
from .review import Game, create, filename, read, write


def parser():
    cli = argparse.ArgumentParser(prog="python -m hockey", description="本机冰球录像复盘，时间单位均为秒")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="检查本机依赖")
    def action(name, help_text):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("game", help="场次名")
        return cmd
    init = action("init", "读取录像信息并规划分段")
    init.add_argument("video")
    init.add_argument("--start", type=int, default=0)
    init.add_argument("--until", type=int, help="原片截止秒数，默认至片尾")
    init.add_argument("--window", type=int, default=24)
    init.add_argument("--context", type=int, default=4)
    action("status", "查看进度")
    prepare = action("prepare", "导出下一段带声音的 MP4 和复盘说明")
    prepare.add_argument("--index", type=int)
    detail = action("detail", "从原片裁剪指定时段，供复核")
    detail.add_argument("start", type=float)
    detail.add_argument("end", type=float)
    detail.add_argument("--crop", help="宽:高:X:Y，按原片像素裁剪")
    record = action("record", "校验并保存 inbox 中的 JSON")
    record.add_argument("index", type=int)
    record.add_argument("--replace", action="store_true")
    auto = action("analyze", "联网调用 Codex CLI，发送抽样图片，默认只处理下一段")
    auto.add_argument("--fps", type=int, choices=[1, 2, 4], default=1)
    count = auto.add_mutually_exclusive_group()
    count.add_argument("--limit", type=int, default=1)
    count.add_argument("--all", action="store_true")
    report = action("export", "生成本地 HTML 和 JSON 时间线")
    report.add_argument("--clips", action="store_true", help="同时剪辑精彩回合")
    report.add_argument("--include-candidates", action="store_true", help="剪辑包含待核实事件")
    return cli


def main(args=None):
    options = parser().parse_args(args)
    command = options.command
    if command == "doctor":
        print("Python", sys.version.split()[0])
        for tool in ["ffmpeg", "ffprobe", "codex"]:
            print(tool, shutil.which(tool) or "未安装")
        for tool in ["ffmpeg", "ffprobe"]:
            media.executable(tool)
        if b"libx264" not in media.run(["ffmpeg", "-hide_banner", "-encoders"]):
            raise ValueError("FFmpeg 缺少 libx264 编码器")
        print("本地视频处理依赖已就绪。仅 analyze 需要 Codex CLI。")
        return
    if command == "init":
        create(options.game, options.video, options.start, options.until, options.window, options.context)
    game = Game(options.game)
    if command == "prepare":
        w = game.window(options.index)
        if w:
            game.check_source()
            path = game.folder / "review" / filename(w)
            media.clip(game.source, path.with_suffix(".mp4"), w["left"], w["right"], preview=True)
            prompt = game.prompt(w)
            write(path.with_suffix(".txt"), prompt)
            print(prompt, "\n", path.with_suffix(".mp4"), "→", game.folder / "inbox" / path.name)
    elif command == "detail":
        if not 0 <= options.start < options.end <= game.duration:
            raise ValueError(f"起止时间必须在原片 0 到 {game.duration} 秒以内")
        game.check_source()
        area = options.crop.replace(":", "-") if options.crop else "full"
        path = game.folder / "review" / f"detail-{options.start}-{options.end}-{area}.mp4"
        media.clip(game.source, path, options.start, options.end, options.crop)
        print(path)
    elif command == "record":
        w = game.window(options.index)
        game.record(w, read(game.folder / "inbox" / filename(w)), options.replace)
    elif command == "analyze":
        if options.limit < 1:
            raise ValueError("--limit 应为正整数")
        queue = game.pending()
        for w in queue if options.all else queue[:options.limit]:
            print(f"通过 Codex 发送第 {w['index']} 段的抽样图片…", flush=True)
            analyze(game, w, options.fps)
    elif command == "export":
        if options.include_candidates and not options.clips:
            raise ValueError("--include-candidates 需配合 --clips 使用")
        print(export(game, options.clips, options.include_candidates).resolve())
    pending = game.pending()
    print(f"{game.folder}　进度 {len(game.windows)-len(pending)}/{len(game.windows)}",
          f"下一段 {pending[0]['index']}" if pending else "已完成")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        sys.exit(f"操作失败　{exc}")
