"""A game's non-overlapping review windows own events by time, not discovery order."""
import json
import os
from pathlib import Path
import re
import tempfile

from . import media

KINDS = {
    "goal": "进球", "shot": "射门", "save": "扑救", "faceoff": "争球",
    "stoppage": "停表", "penalty": "判罚", "period_start": "开节",
    "period_end": "节末", "highlight": "精彩回合", "sighting": "球员出现",
}
STATES = {"confirmed": "已确认", "candidate": "待核实"}
FIELDS = {
    "at": {"type": "number"}, "kind": {"type": "string", "enum": list(KINDS)},
    "state": {"type": "string", "enum": list(STATES)},
    "team": {"type": "string"}, "jersey": {"type": "string"}, "evidence": {"type": "string"},
}


def schema():
    def obj(fields):
        return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    return obj({"window": {"type": "integer"}, "summary": {"type": "string"},
                "events": {"type": "array", "items": obj(FIELDS)}})


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / "new"
        temp.write_text(content + "\n", encoding="utf-8")
        os.replace(temp, path)


def root(name):
    reserved = re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", name, re.I)
    if not re.fullmatch(r"[\w-]{1,64}", name) or reserved:
        raise ValueError("场次名仅限字母、数字、中文、下划线和短横线")
    return Path("games") / name


def create(name, video, start=0, until=None, window=24, context=4):
    source = Path(video).resolve()
    info = media.probe(source)
    end = info["duration"] if until is None else min(info["duration"], until)
    if not 0 <= start < end or window < 1 or context < 0:
        raise ValueError("请检查分析范围、分段时长和上下文")
    windows = []
    pos = start
    while pos < end:
        stop = min(pos + window, end)
        windows.append(dict(index=len(windows) + 1, start=pos, end=stop,
                            left=max(start, pos - context), right=min(end, stop + context)))
        pos = stop
    folder = root(name)
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "game.json", dict(source=str(source), size=source.stat().st_size,
                                     **info, windows=windows))
    (folder / "inbox").mkdir()
    (folder / "results").mkdir()
    write(folder / "schema.json", schema())
    return folder


def validate(data, w):
    if not isinstance(data, dict) or set(data) != {"window", "summary", "events"}:
        raise ValueError("结果必须包含 window、summary 和 events")
    if type(data["window"]) is not int or data["window"] != w["index"]:
        raise ValueError("分段编号不匹配")
    if not isinstance(data["summary"], str) or not data["summary"].strip():
        raise ValueError("请填写本段摘要和观察限制")
    if not isinstance(data["events"], list):
        raise ValueError("events 应为数组")
    seen = set()
    for event in data["events"]:
        if not isinstance(event, dict) or event.keys() != FIELDS.keys():
            raise ValueError("事件字段不匹配，请检查 schema.json")
        at = event["at"]
        if type(at) not in (int, float) or not w["start"] - w["left"] <= at < w["end"] - w["left"]:
            raise ValueError(f"时间 {at} 不在当前分段的有效区间")
        if any(not isinstance(event[k], str) for k in FIELDS if k != "at"):
            raise ValueError("除 at 外事件字段应为字符串")
        if event["kind"] not in KINDS or event["state"] not in STATES or not event["evidence"].strip():
            raise ValueError("检查事件类型、确认状态和证据")
        key = (at, event["kind"], event["team"], event["jersey"])
        if key in seen:
            raise ValueError(f"重复事件 {key}")
        seen.add(key)
    return data


def filename(w):
    return f"{w['index']:04d}.json"


class Game:
    def __init__(self, name):
        self.name = name
        self.folder = root(name)
        info = read(self.folder / "game.json")
        self.source = Path(info["source"])
        self.duration = info["duration"]
        self.windows = info["windows"]
        self.size = info["size"]

    def check_source(self):
        if self.source.stat().st_size != self.size:
            raise ValueError("原片大小已改变，请检查文件或新建场次")

    def pending(self):
        return [w for w in self.windows if not (self.folder / "results" / filename(w)).exists()]

    def window(self, index):
        if index is None:
            return next(iter(self.pending()), None)
        if not 1 <= index <= len(self.windows):
            raise ValueError("分段编号超出范围")
        return self.windows[index - 1]

    def record(self, w, data, replace=False):
        path = self.folder / "results" / filename(w)
        if path.exists() and not replace:
            raise ValueError("该段已记录，确认修订时加 --replace")
        write(path, validate(data, w))

    def prompt(self, w):
        return f"""复盘冰球比赛第 {w['index']} 段。用中文写 summary 和 evidence。
片中 0 秒对应原片 {w['left']} 秒。at 使用片内秒数，只记录
{w['start'] - w['left']} <= at < {w['end'] - w['left']} 的事件，其他画面供参考。
观察射门、扑救、进球、停表、争球、判罚、精彩配合和清晰可读的背号等。
以实际动作的时间为准。中圈争球、欢呼、场上人数变化只能提供线索。
仅有推断时标 candidate，直接看到可靠证据才标 confirmed，具体描述证据。
按球衣颜色标 team，无法辨认的 team 或 jersey 用空字符串，不用装备推定身份。
不要猜测看不到的球路或比分。summary 交代覆盖范围、比赛走势和不确定处。
没有事件用空数组。window 为 {w['index']}。按 schema 输出 JSON。"""
