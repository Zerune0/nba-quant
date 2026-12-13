# 强基线与球员层直播前向对照

每个目标都比较固定强基线、近期轮换、当前已确认阵容。下一节另加此前冻结的小型 GRU。所有方法使用同一份实际直播节间快照。各方法独立输出概率，阵容未知仍保留该时点并分层报告。预测时点以收到的节末事件为准，已出现下一节事件的快照不补做此前节间预测。

三个逻辑回归沿用历史实验的 C=0.1，只以 2022–23 至 2024–25 拟合。球员组继续使用固定 0.5 的赛季衰减和此前五场的轮换。GRU 直接复用已发布的模型文件。球队分节历史来自 2025–26 及更早档案，球员轮换与表现可使用当时已经完成且载入赛前快照的比赛。冻结参数后才登记测试场次，前向样本不用于选参。

采集首轮必须在赛前观测到启动回执及 ESPN 快照。直接启动监控进程，取消依赖单个长时间 sleep 的启动方式。每场有独占守卫，重启可延续同一目录。每次运行即时记录启动，正常终场或异常退出分别留下回执。定时检查最后一次快照。若进程退出且比赛未结束，重新启动并保留缺口。赛后以独立比分核验终场和各节，报告拟采、合格直播比赛、应有和实采节间、阵容未知、最长直播轮询间隔以及 Accuracy 和 Log Loss。

```bash
python nba_depth_live.py SCHEDULE CONTEXT PLAYERS PRIOR_ARCHIVE PREVIOUS_LOCK NEW_LOCK
python nba_three_layer_live.py HISTORY CONTEXT CURRENT PREGAME PRIOR_ARCHIVE GAME_FOLDER/three-layer-context.json --expanded --depth-lock NEW_LOCK
python nba_advanced_period_live.py enroll NEW_LOCK PREGAME
python nba_capture_watch.py GAME_FOLDER experiments/in-game-v1 experiments/in-game-live NEW_LOCK
python nba_result_snapshot.py GAME_DATE RESULT_FOLDER
python nba_live_events.py GAME_ID GAME_FOLDER/polls experiments/in-game-v1 experiments/in-game-live --advanced-lock NEW_LOCK --settle RESULT_FOLDER/receipt.json GAME_FOLDER/settlement.json
python nba_advanced_period_live.py aggregate SUMMARY GAME_FOLDER/settlement.json
```

工作区的运行依赖可使用固定版本 PyTorch 2.15.0，安装到持久的本地 data 目录。未完成的场次不得从赛后逐回合回填任何预测。

## 前向批次与后台启动

为保留正在运行的上一批，新的前向批次为纽约日期 2026 年 12 月 14–16 日各一天。按赛前公开赛程顺序选择当日第一场有有效冻结记录且仍能赛前登记的常规赛。首次登记后不再替换。若当天无法赛前登记，记录缺口。该批只用于验证，禁止换锁或重训。

正式采集由系统后台任务独立运行。使用绝对路径指定 Python、脚本、模型目录和日志，用独立启动回执确认进程实际进入采集入口。命令成功提交本身不能证明直播在运行。本机后台启动和写入回执已用独立探针验证。设备休眠、网络或数据源中断仍可能导致漏采，继续以真实快照和最终覆盖报告为准。
