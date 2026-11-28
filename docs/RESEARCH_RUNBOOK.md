# NBA 研究系统运行说明

从项目根目录执行命令。2026 年 11 月 27 日的冻结输入在 `data/study-20261127/`，主要结论、实验清单与数据许可见[本轮研究报告](../experiments/2026-11-27/REPORT.md)。所有新实验都写到一个新目录。原有 Elo 只读管线、首次预测日志与本轮候选各有独立入口。

## 本机离线复现

本机已有 `.venv` 和 `.venv-books`。以下命令从冻结的比赛、球员、逐回合、伤病与真实订单簿重新构造输入，完成两次赛前训练与留出评分、赛中训练、伤病消融、盘口回放、逐场损失复算和账本核对。目标目录须尚不存在。

```bash
.venv/bin/python reproduce_nba.py --out "data/replay-$(date -u +%Y%m%dT%H%M%SZ)"
.venv/bin/python -m unittest discover -s tests -v
```

查看新目录的 `receipt.json` 与 `verification.json`。每一步有独立日志和退出码。两次训练或预测产物不一致时，任务以失败结束。市场账本中的 `local_fill` 只写入文件；所有实验均无平台提交路径。

## 在另一台机器建立环境

复制项目和完整的 `data/study-20261127/` 冻结输入，或在原机运行。数据和模型默认仅存本地，Git checkout 本身没有原始快照。离线复现所需子目录为 `schedule`、`players`、`context`、`observation`、`market-books`、`events`。归档完整性来自发布方校验值和本项目的本地摘要。若上游修订了同名文件，重新下载将产生新的数据版本。

训练环境使用 Python 3.13.5。盘口读取环境单独使用 PyArrow 26.0.1；核心训练使用 19.0.0。macOS 的 XGBoost 和 LightGBM 需要可用的 OpenMP 运行时。本机使用 Conda 提供的 libomp。新机器可在已具备 OpenMP 的 Python 环境中执行：

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-clock.txt
python3.13 -m venv .venv-books
.venv-books/bin/python -m pip install -r requirements-books.txt
```

在不同架构上先重训并生成新的本地模型锁。同机同版本执行了字节级验证。跨架构的序列化字节或数值可能不同。只加载本项目自己生成、已校验来源的 joblib 文件。

## 从公开来源采集新一轮数据

将所有输出放在新目录，避免覆盖旧发布版。赛季使用结束年份。下例与本次实验的赛季范围一致：

```bash
R="data/acquisition-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$R"
python3 sdv_data.py --start-season 2021 --end-season 2027 --output "$R/schedule"
python3 study_sources.py players "$R/players"
.venv/bin/python study_context.py "$R/context"
python3 study_sources.py observe "$R/observation"
python3 study_market_data.py events "$R/events" --data "$R"
python3 study_market_data.py books "$R/market-books"
```

`observe` 还支持 `--injury-pdf`，参数是 NBA 官方已发布 PDF 的完整链接。回执列出每个端点实际的 HTTP 状态。市场研究的日期、UTC 小时、费用和窗口取自本轮固定的 `market_protocol.json`。早期订单簿归档尚未按 NBA 拆分，需读取综合体育分区，本轮五份盘口文件合计约 0.70 GB。伤病及深度表未发布的赛季在 manifest 明示。按新来源重跑时须保存新协议和结果目录，已经评分的比赛仍属于已使用数据。

## 分阶段运行及发出新预测

```bash
D=data/study-20261127
.venv/bin/python nba_study.py develop --data "$D" --out data/new-development
.venv/bin/python nba_study.py evaluate --data "$D" --frozen data/new-development --out data/new-evaluation
.venv-books/bin/python nba_paper.py --data "$D" --predictions data/new-evaluation/pregame.csv.gz --out data/new-paper
.venv/bin/python nba_clock.py train --data "$D" --out data/new-clock
.venv/bin/python nba_availability.py --data "$D" --snapshot "$D/observation" --out data/new-availability
```

观察今天的比赛时，先将本季赛程、球员包及历史赛季刷新到新的 `$R`。然后使用训练好的模型抓取即时比分。赛前输出须在开赛前完成计算，赛中输出记录当时比分差、节数和剩余时间。其训练目标是含加时的全场赛果，实时输入支持常规时间第 1–4 节。

```bash
.venv/bin/python nba_clock.py now --data "$R" --clock data/new-clock/clock.json --frozen data/new-development --out data/new-issued
python3 nba_issued_score.py --issued data/new-issued/issued.json --games "$R/schedule/games.json" --out data/issued-check-1.json
```

赛后用更新的独立赛程快照与新的输出文件再次运行最后一条命令。尚无后续终场数据的比赛标记为 pending。单独重放历史比分快照使用 `nba_study.py snapshot --data "$D" --frozen data/new-development --snapshot "$D/observation" --out data/snapshot-replay`，输出显式标注为回放。

原 13 场 Elo 的首次预测按原协议计分：

```bash
python3 nba_forward.py verify --anchor experiments/forward_anchors/2026-11-13-first-freeze.json
python3 nba_forward.py score
```

## 平台与模拟账本

Polymates 只读采集沿用 `nba_readonly.py` 或 `run_nba.py`。服务恢复后可运行 `python3 nba_readonly.py --output data/new-public-snapshot`。历史报价、信号与限额模拟以赛前已知数据和逐档盘口为输入。Polymates 的展示价及历史单价序列缺少可核对深度，不进入本轮本地成交账本。订单簿覆盖、真实手续费、延迟、撮合和队列优先级会影响收益解释。本轮的具体假设和数字见研究报告。
