from collections import Counter
from html import escape
from pathlib import Path
import tempfile

from . import media
from .review import KINDS, STATES, filename, read, validate, write


def clock(t):
    minutes, tenths = divmod(round(t * 10), 600)
    return f"{minutes:02}:{tenths / 10:04.1f}"


def collect(game):
    entries, sections = [], []
    for w in game.windows:
        path = game.folder / "results" / filename(w)
        summary = None
        if path.exists():
            result = validate(read(path), w)
            summary = result["summary"]
            for event in result["events"]:
                entries.append(dict(event, at=w["left"] + event["at"], window=w["index"]))
        sections.append(dict(start=w["start"], end=w["end"], summary=summary))
    return sections, sorted(entries, key=lambda item: item["at"])


def highlights(game, entries, folder, include_candidates):
    game.check_source()
    spans = []
    for e in entries:
        if e["kind"] not in ("goal", "shot", "save", "highlight"):
            continue
        if e["state"] != "confirmed" and not include_candidates:
            continue
        start, end = max(0, e["at"] - 12), min(game.duration, e["at"] + 6)
        if spans and start <= spans[-1][1]:
            spans[-1][1] = end
            spans[-1][2].append(e)
        else:
            spans.append([start, end, [e]])
    if not spans:
        return
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        for index, (start, end, events) in enumerate(spans, 1):
            name = f"play-{index:03d}-{start:.3f}-{end:.3f}.mp4"
            media.clip(game.source, work / name, start, end)
            for e in events:
                e["clip"] = "clips/" + name
        manifest = work / "playlist.txt"
        manifest.write_text("".join(f"file '{p.name}'\n" for p in sorted(work.glob("play-*.mp4"))),
                            encoding="ascii")
        reel = work / "highlights.mp4"
        media.run([media.executable("ffmpeg"), "-nostdin", "-v", "error", "-f", "concat",
                   "-safe", "1", "-i", str(manifest.resolve()), "-c", "copy",
                   "-movflags", "+faststart", str(reel)])
        for p in work.glob("*.mp4"):
            p.replace(folder / p.name)


def export(game, clips=False, include_candidates=False):
    folder = game.folder / "report"
    folder.mkdir(exist_ok=True)
    sections, events = collect(game)
    if clips:
        highlights(game, events, folder / "clips", include_candidates)
    write(folder / "timeline.json", dict(game=game.name, sections=sections, events=events))
    confirmed = Counter(e["kind"] for e in events if e["state"] == "confirmed")
    pending = sum(e["state"] == "candidate" for e in events)
    done = sum(s["summary"] is not None for s in sections)
    stats = "　".join(f"{KINDS[k]} {v}" for k, v in confirmed.items()) or "暂无已确认事件"
    rows = []
    for e in events:
        who = " ".join(filter(None, [e["team"], "#" + e["jersey"] if e["jersey"] else ""]))
        link = f'<a href="{e["clip"]}">看回放 ↗</a>' if "clip" in e else ""
        rows.append(f"""<article><time>{clock(e['at'])}</time>
        <div><strong>{KINDS[e['kind']]}　{escape(who)}</strong>
        <small class="{e['state']}">{STATES[e['state']]}</small>
        <p>{escape(e['evidence'])}</p></div>{link}</article>""")
    summaries = "".join(f"""<article><time>{clock(s['start'])} – {clock(s['end'])}</time>
        <div>{escape(s['summary'] or '尚未分析')}</div></article>""" for s in sections)
    reel = ('<a href="clips/highlights.mp4">播放集锦 ↗</a>'
            if any("clip" in e for e in events) else "")
    notice = "集锦包含待核实事件" if reel and include_candidates else ""
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    write(folder / "index.html", template.format(
        name=escape(game.name), done=done, total=len(sections), stats=stats, pending=pending,
        reel=reel, notice=notice, rows="".join(rows) or "<p>当前没有事件</p>", summaries=summaries))
    return folder / "index.html"
