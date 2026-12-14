# 冰球录像复盘

在家用电脑上读原片、分段、回看、保存进度和剪辑。用 Codex 中的 GPT-6.3 Astra 分析，支持中途退出再继续。无需 Gemini、Python 第三方依赖或常驻服务器。

**本地处理的范围**　Python 和 FFmpeg 的准备、校验和导出步骤可离线运行。让 Astra 看画面、听声音或调用 `analyze` 会联网并使用 Codex 额度。视频工具可能上传所选的整个片段。只处理有权交给模型的素材。若只想离线剪片，可以手填事件。原片建议放在仓库以外。自动生成的文件都在 Git 忽略的 `games/` 下。

## 第一次在家运行

安装 Python 3.11 或更新版本、带 libx264 的 FFmpeg（含 ffprobe），确保命令可在终端使用。准备好已登录且可选择 GPT-6.3 Astra 的 Codex。交互复盘可以用 Codex 桌面应用，批量图片模式需要 Codex CLI。

如果拿到的是 Git bundle，在下载目录运行以下命令。ZIP 用户直接解压并进入 icehockey 目录，跳过克隆。下文的 python 在 Windows 上也可用 py，在 macOS 和 Linux 上通常用 python3。

```sh
git clone icehockey.bundle icehockey
cd icehockey
python -m hockey doctor
python -m unittest -v
```

doctor 检查本机工具，测试用合成视频和模拟模型响应，不联网。用 bundle 克隆的 origin 指向本地包文件，后续协作可改为自己的私有 Git 远程地址。

## 推荐用法　直接和 Astra 复盘

用 Codex 打开仓库根目录，选 GPT-6.3 Astra，把下面这句话里的路径换成自己的。Windows 可用 D:/Hockey/game.mp4。

> $hockey-review 帮我分析 “D:/Hockey/game.mp4” 的前五分钟，场次名叫周六。标记蓝队 17 号，找出进球、射门和扑救，给我一份带回放的时间线。模糊的地方标成待核实。

项目技能位于 [.agents/skills/hockey-review/SKILL.md](.agents/skills/hockey-review/SKILL.md)。若未被发现，可直接让 Codex 阅读该文件并执行。视频工具可用时看带音频片段，否则可抽帧看图。用“继续复盘周六”恢复未完成的范围。初次限定前五分钟后，若要覆盖整场，用新的场次名按整场范围初始化。

双击 `games/周六/report/index.html` 看报告。原片时间线保存在同目录的 `timeline.json`。点击回放看对应片段，播放集锦看合并剪辑。报告会列出所有未分析区间，统计只计算标为已确认的事件。这里的确认表示复盘判断，正式记分前请人工复核。

## 可选用法　命令行批量看图

```sh
python -m hockey init demo "D:/Hockey/game.mp4" --until 300
python -m hockey analyze demo
python -m hockey export demo --clips
python -m hockey status demo
```

`analyze` 调用本机 Codex CLI，默认仅发送下一段的 1 fps 图片序列，无声音。建议先确认首段效果。结果通过校验后才记为完成，失败时可重试。可以随时导出已完成部分。

```sh
python -m hockey analyze demo --limit 3 --fps 2
python -m hockey analyze demo --all
python -m hockey export demo --clips
```

默认核心段 24 秒，两侧各带最多 4 秒的上下文。一小时约 150 次调用，额度依账号而定。图片模式单段上限为 64 张，4 fps 可在建场时用 `--window 10 --context 3`。低频采样会漏掉快速动作，关键片段建议回看原画。使用 [Codex 非交互模式](https://developers.openai.com/codex/noninteractive/) 的结构化输出。若本机 CLI 不支持该模型或选项，使用交互复盘。

## 手动回看和纠错

以下命令从头建立一场分析任务。时间参数均为原片开头起算的秒数。使用 `--start 600 --until 900` 可只分析第 10 到 15 分钟，省略则覆盖整场。

```sh
python -m hockey init match "D:/Hockey/game.mp4"
python -m hockey prepare match
python -m hockey detail match 9 18 --crop 640:360:100:80
```

prepare 生成 `games/match/review/0001.mp4` 和同名说明。加 `--index 2` 可选段。detail 从原片提取指定时间，裁剪可选，参数依次为宽、高、左上角 X 和 Y。

把以下示例替换为真实观察，保存到 `games/match/inbox/0001.json`。UTF-8 编码，完整约束见场次目录里的 schema.json。无事件时 events 填空数组。

```json
{
  "window": 1,
  "summary": "蓝队形成一次门前进攻，未看清是否进球。",
  "events": [
    {
      "at": 12.4, "kind": "shot", "state": "candidate",
      "team": "蓝", "jersey": "", "evidence": "门前有挥杆动作，冰球被挡住。"
    }
  ]
}
```

**at 是该段 MP4 内的秒数**，以 prepare 写出的有效区间为准，左闭右开。默认第 2 段从原片 20 秒开始，片内 4 秒才进入核心区，对应原片 24 秒。事件记实际动作的时间。不要把后续争球或庆祝的时间当进球时间。

```sh
python -m hockey record match 1
python -m hockey export match --clips --include-candidates
```

修订时把 `results/0001.json` 复制到 inbox 修改，运行 `record match 1 --replace`，再导出。原片路径保存在 game.json，移动原片后需更新 source。不要直接换成别场录像。

剪辑默认取已确认的进球、射门、扑救、精彩回合前 12 秒至后 6 秒，合并重叠片段。包含待核实事件需显式加 `--include-candidates`。剪辑从原片取材，可能超出分析区间。重新导出后以 index.html 链接为准，目录内可能保留上次的片段。

## 项目边界

当前版本可做分段观察和按证据记录背号，尚未实现跨场球员追踪、精确冰球轨迹或自动记分。没有用真实比赛标定识别率。建议先挑一段自己记得结果的比赛，对照漏报、误报和剪辑时间。

[2026 年 3 月方案](docs/plans/2026-03-16-ice-hockey-video-analysis.md)、extract_test_frames.sh 和 test_gemini_recognition.py 保留为早期实验，当前流程不会加载它们。
