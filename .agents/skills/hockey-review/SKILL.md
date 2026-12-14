---
name: hockey-review
description: 在 icehockey 仓库用本地单机位冰球录像做分段复盘，核查进球、射门、扑救、指定背号，生成时间线或剪辑。适用于用户提供录像路径或要求继续已有场次。
---

# 冰球复盘

在仓库根目录串行运行命令。以下以 python 为例，按本机情况选择 python3 或 py。先运行 `python -m hockey doctor`。说明模型查看的媒体会联网处理。用户要求完全离线时只做本机处理，保留未分析的片段。

1. 新录像用 `python -m hockey init 练习赛 "视频路径"`，按需求加 `--start 0 --until 300` 限定原片秒数。续做先查 `python -m hockey status 练习赛`。不要覆盖已有场次。
2. 用 `python -m hockey prepare 练习赛` 拿到下一段 MP4、时间范围和输出位置。在当前会话使用视频理解工具读取这段本地 MP4，按支持情况看画面、听音频。核对返回的帧时间和实际覆盖范围。若无视频工具，可在本机用 FFmpeg 抽取连续帧并用看图工具读取，记录采样率和无声音限制。不要用另一个 Codex 进程代替当前会话。无法查看画面时，保留待处理状态。
3. 结合本段提示和 games/练习赛/schema.json 分析。只在核心区间记录事件，at 从当前 MP4 开头算。遇到争议，读取 game.json 的 left，加上 at 得原片秒数，运行 `python -m hockey detail 练习赛 12 19` 回看原画，必要时加 `--crop 640:480:100:80`。中圈争球只能帮助回查上一次停表。若证据属于上一段，修订那一段并重新计算其片内时间。区分未看清和没有发生。记录可见背号，回合间不要依靠同色头盔合并身份。
4. 按提示将 JSON 写入对应的 inbox/0001.json 等，再执行 `python -m hockey record 练习赛 1`。修订时以 results 中已保存的结果为基础，核实变更再加 --replace。每段记录后继续到请求范围结束。保留摘要，说明无法核实的内容。
5. 用 `python -m hockey export 练习赛 --clips` 导出，只有用户希望纳入待核实回合时才加 --include-candidates。查验时间线和剪辑，回复覆盖范围、关键原片时间、报告路径和局限。不要把局部分析写成全场比分。

若需要完整命令及 JSON 示例，查仓库根目录 README.md。用户只查询已有结果时直接读取 report/timeline.json 或 results，不必重新分析。
