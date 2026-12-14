from contextlib import chdir, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from hockey import media
from hockey.__main__ import main
from hockey.analyze import analyze
from hockey.report import collect, export
from hockey.review import Game, create, read, root, validate, write


def result(index, at=1, state="confirmed"):
    return dict(window=index, summary="合成测试 <script>", events=[
        dict(at=at, kind="goal", state=state, team="蓝", jersey="17", evidence="示例 <b>")])

class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(chdir(tmp.name))
        self.enterContext(redirect_stdout(io.StringIO()))
        Path("原 片.mp4").touch()
        with patch("hockey.media.probe", return_value={"duration": 100}):
            create("周六", "原 片.mp4", 5, 60, window=24, context=4)
        self.game = Game("周六")

    def test_no_overwrite_or_path_traversal(self):
        for name in ["..", "../abc", "a/b", "D:", "nul", "COM1"]:
            with self.assertRaises(ValueError):
                root(name)
        with patch("hockey.media.probe", return_value={"duration": 100}):
            with self.assertRaises(FileExistsError):
                create("周六", "原 片.mp4")

    def test_window_ownership_and_resume(self):
        game = self.game
        self.assertEqual(len(game.pending()), 3)
        w = game.window(2)
        self.assertEqual((w["left"], w["right"]), (25, 57))
        for at in (0, 3.999, 28, True, float("nan"), "4"):
            with self.assertRaises(ValueError):
                validate(result(2, at), w)
        game.record(w, result(2, 4))
        self.assertEqual(collect(game)[1][0]["at"], 29)
        with self.assertRaises(ValueError):
            game.record(w, result(2, 6))
        game.record(w, result(2, 6), replace=True)
        self.assertEqual(collect(game)[1][0]["at"], 31)
        self.assertEqual([w["index"] for w in Game("周六").pending()], [1, 3])
        self.assertEqual(game.window(3)["right"], 60)

    def test_bad_evidence_or_duplicate(self):
        w = self.game.window(1)
        for key, value in [("team", None), ("kind", "other"), ("state", "likely"), ("evidence", "")]:
            data = result(1)
            data["events"][0][key] = value
            with self.assertRaises(ValueError):
                validate(data, w)
        data = result(1)
        data["events"] *= 2
        with self.assertRaises(ValueError):
            validate(data, w)
        with self.assertRaises(ValueError):
            validate(result(2), w)

    def test_report_escapes_text_and_distinguishes_unknown(self):
        g = self.game
        g.record(g.window(1), result(1, state="candidate"))
        page = export(g, clips=True)
        html = page.read_text(encoding="utf-8")
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;b&gt;", html)
        self.assertNotIn("highlights.mp4", html)
        self.assertIn("暂无已确认事件", html)
        self.assertIn("1 / 3", html)
        self.assertIsNone(read(page.parent / "timeline.json")["sections"][2]["summary"])

    @patch("hockey.analyze.media.executable", return_value="codex")
    @patch("hockey.analyze.media.frames")
    @patch("hockey.analyze.subprocess.run")
    def test_cli_adapter(self, run, frames, _):
        def reply(args, cwd, input, **kwargs):
            self.assertEqual(args.count("--image"), 2)
            self.assertIn("gpt-6.3-astra", args)
            self.assertIn("read-only", args)
            self.assertIn("第 1 段", input.decode("utf-8"))
            self.assertEqual(read(cwd / "schema.json")["type"], "object")
            write(cwd / "answer.json", result(1))
            return subprocess.CompletedProcess(args, 0)
        run.side_effect = reply
        frames.return_value = [Path("a.jpg"), Path("b.jpg")]
        main(["analyze", "周六"])
        self.assertEqual(len(self.game.pending()), 2)
        run.side_effect = None
        run.return_value = subprocess.CompletedProcess([], 1, stderr=b"failed")
        with self.assertRaises(ValueError):
            analyze(self.game, self.game.window(2), 1)
        self.assertEqual(len(self.game.pending()), 2)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "需要 FFmpeg")
class MediaTest(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp), redirect_stdout(io.StringIO()):
            source = Path("冰球 合成.mp4")
            media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                       "testsrc2=size=320x180:rate=10:duration=31", "-f", "lavfi", "-i",
                       "sine=frequency=500:duration=31", "-c:v", "libx264", "-c:a", "aac", str(source)])
            main(["init", "demo", str(source), "--window", "10", "--context", "2"])
            main(["prepare", "demo", "--index", "2"])
            g = Game("demo")
            info = media.probe(g.folder / "review/0002.mp4")
            self.assertEqual(info["duration"], 14)
            self.assertTrue(info["audio"])
            main(["detail", "demo", "0", "2", "--crop", "160:90:0:0"])
            detail = next((g.folder / "review").glob("detail*.mp4"))
            self.assertEqual(media.probe(detail)["width"], 160)
            with tempfile.TemporaryDirectory() as images:
                self.assertEqual(len(media.frames(g.source, Path(images), 0, 2, 2)), 4)
            for index, at in [(1, 1), (2, 2), (4, 2)]:
                write(g.folder / "inbox" / f"{index:04d}.json", result(index, at))
                main(["record", "demo", str(index)])
            main(["export", "demo", "--clips"])
            folder = g.folder / "report"
            timeline = json.loads((folder / "timeline.json").read_bytes())
            events = timeline["events"]
            self.assertEqual([e["at"] for e in events], [1, 10, 30])
            self.assertEqual(events[0]["clip"], events[1]["clip"])
            self.assertNotEqual(events[0]["clip"], events[2]["clip"])
            reel = media.probe(folder / "clips/highlights.mp4")
            self.assertTrue(reel["audio"])
            self.assertAlmostEqual(reel["duration"], 29, delta=0.2)
            self.assertEqual(len(g.pending()), 1)

    def test_silent(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            source = Path("silent.mp4").resolve()
            media.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                       "color=blue:size=320x180:duration=0.5", str(source)])
            media.clip(source, Path("out.mp4"), 0, 0.5)
            self.assertFalse(media.probe(Path("out.mp4"))["audio"])
            self.assertEqual(len(media.frames(source, Path.cwd(), 0, 0.5, 1)), 1)
