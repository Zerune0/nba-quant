# 场中前向采集

从公开 ESPN 单场接口读取快照。源响应、请求时间、接收时间、赛前记录和六份模型文件的哈希均保存。每次从该快照重建可见事件前缀。若前缀有修订，后续快照单独留档，已有概率仍可复算。原始载荷中其他预测、赔率及赛后字段不进入特征。仅在源状态为进行中且有对应的开赛前冻结记录时计入前向预测。三个版本为比分时间基准、逻辑回归增强版和球权版。球权模型使用此前已选定的 C=10 重新拟合并导出。

采集是轮询。一次返回多个新事件时，仅给最新事件位置保存接收时点的概率，避免为批量到达的中间事件补造到达时间。回放时允许供应商更新历史快照，原预测保留。赛后从独立的每日比分端点核对主客队、开赛时间与终场比分，单节结果来自最终逐回合快照的节末比分。

实际接口测试用 11 月 30 日奇才客场对黄蜂的 451 条事件，核实 115 比 103。12 月 1 日步行者客场对骑士的首个快照返回赛前状态。这两份响应均通过重放。当前真实场中预测样本为零。两个端点的采集回执见 [测试记录](smoke.json)。

```bash
python nba_live_events.py GAME_ID data/live/GAME_ID experiments/in-game-v1 experiments/in-game-live --pregame-record /path/to/frozen-pregame.json --polls 480 --interval 30
python nba_live_events.py GAME_ID data/live/GAME_ID experiments/in-game-v1 experiments/in-game-live --verify
python nba_result_snapshot.py YYYY-MM-DD data/final-scoreboard
python nba_live_events.py GAME_ID data/live/GAME_ID experiments/in-game-v1 experiments/in-game-live --settle data/final-scoreboard/receipt.json data/settled-GAME_ID.json
```

长时间运行的采集须确保进程持续运行和网络可用。若来源返回不一致时钟或累计比分，保留原始快照与失败回执。接收延迟与真实比赛覆盖率待首轮完整前向采集后评价。
