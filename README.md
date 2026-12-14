# NBA Quant

NBA 胜率研究与 Polymates 模拟交易接入项目。

最新赛前研究覆盖 **18 个完整赛季、23,124 场**。在八季滚动检验的 10,231 场中，按前序赛季选模的命中率为 **64.89%**，固定逻辑回归为 **64.91%**。2026–27 已锁定 LightGBM 与逻辑回归同场记录。数据包、逐场概率、模型权重和核验步骤见[扩展研究报告](experiments/2026-11-28-expanded/REPORT.md)。

```bash
data/nba-extended-venv/bin/python reproduce_expanded.py --out "data/expanded-replay-$(date -u +%Y%m%dT%H%M%SZ)"
```

2026-11-27 已增加多模型滚动回测、隔离校准与留出检验、逐回合动态胜率、伤病与轮换研究，以及基于真实订单簿的本地 dry-run。运行结果见[中文研究报告](experiments/2026-11-27/REPORT.md)，复现与最新比分预测见[运行说明](docs/RESEARCH_RUNBOOK.md)。

```bash
.venv/bin/python reproduce_nba.py --out "data/replay-$(date -u +%Y%m%dT%H%M%SZ)"
```

## 离线事件交易回放

一键验证盘口检查、仓位风控、部分成交、盘中退出、赛后对账和重启幂等，见[离线组合执行验收](experiments/portfolio-forward/OFFLINE_ACCEPTANCE.md)。

使用已有真实原生盘口和 ESPN 历史档案，在全新环境重算概率并验证提交前后断点恢复，见[真实盘口离线验收](experiments/portfolio-forward/REAL_OFFLINE_ACCEPTANCE.md)。

使用仓库自带的两场历史样本，可以离线复现盘口异常跳过、限价成交、手续费和兑付。命令和可核对结果见[同侧盘口与执行验收](experiments/period-entry-exit-ablation/EXECUTABLE_ENTRY_CANDIDATE.md)。[盘中退出、部分成交及风险控制](experiments/portfolio-forward/REPORT.md)和[冻结策略四组评估](experiments/period-entry-exit-ablation/REPORT.md)继续使用各自的研究口径。

以下保留原有 Elo 与 Polymates 只读管线的说明和历史验证记录。

## 一条命令更新研究状态

```bash
python3 nba_cycle.py --refresh-data --shadow-calibration data/calibration/assessment.json
```

依次检查记录完整性、刷新独立数据、核对赛果、获取赛前预测与报价、冻结首次合格记录并生成 `data/status.html`。无需 API key，不下单；没有已生成的校准研究文件时，省略 `--shadow-calibration ...`。这是一轮运行，不在后台持续轮询。

运行回执保存到 `data/cycles/`。任一步失败均会明确标记，并以非零状态退出；市场读取失败时，仍可展示已经独立核对的赛果。记录损坏则停止读取市场和重新生成状态页，不静默修复。旧页面仍保留原有生成时间。详见 [运行与恢复说明](docs/OPERATIONS.md)。

## 当前赛季完整只读运行（无需 API key）

```bash
python3 run_nba.py --refresh-data
```

使用有许可说明的 SportsDataverse 独立比赛文件，完成赛程匹配、Elo 赛前预测和公开报价比较。结果保存到本机 `data/runs/`；不下单。**116 项离线测试通过**，已用真实数据跑通；详见 [数据与评估结果](docs/SPORTSDATAVERSE.md) 和 [完整运行说明](docs/CURRENT_PIPELINE.md)。

当前基准没有阵容、伤病或比赛中途状态，不是收益策略。认证订单簿的只读检查保留为独立工具。

## 单独采集公开市场

需要 Python 3.10+，无需第三方依赖或 API key：

```bash
python3 nba_readonly.py
```

程序从 Polymates 官方公开 REST API 获取 NBA 事件，读取完整事件详情，仅导出未结束比赛的全场胜负盘（moneyline），排除总冠军、MVP、让分、大小分和球员数据盘。

输出保存在 `data/`：原始 JSON 快照和 UTF-8 CSV。每次运行生成独立快照。

详细的认证要求、实测 HTTP 状态与成交限制见 [接口核查报告](docs/API_AUDIT.md)。

## 数据解释

- `outcome_0` / `outcome_1` 保留接口返回的球队顺序；价格与买卖报价对应 `outcome_0`，不要假定它一定是主队或客队。
- `fetched_at_utc` 是本机获取时间，不是交易所报价时间；`quote_timestamp_utc` 暂留空。
- `game_start_utc` 来自 `game.startTime`，不是事件创建时间。
- 这些是市场目录报价，尚未验证订单簿深度、行情新鲜度或可成交性。
- 没有模型时，`model_probability` 为空，`signal` 为 `NOT_EVALUATED`。
- 完整订单簿和联赛持仓接入需要另行验证官方 API key 与联赛权限。不要把密钥写入代码、聊天或提交记录。
- 网站后端公开代码存在旧订单簿缓存及合成报价回退，后续模拟交易验证应检查数据降级。

## 比赛与报价检查

`nba_identity.py` 将球队缩写统一，并交叉检查事件 slug、比赛球队、市场结果中的球队是否一致；不推断主客场。输出新增：

- `game_start_et`：纽约时间（含夏令时偏移）。
- `outcome_0_team` / `outcome_1_team`：标准球队缩写。
- `identity_status` / `identity_issues`：网站内部球队与日期一致性检查。
- `quote_status` / `quote_issues`：报价是否缺失、越界或买价高于卖价。
- `schedule_verified`：当前固定为 `False`；尚未与独立赛程核对。

`PASS` 仅表示上述检查通过，不代表赛程正确、行情实时或可以成交。异常数据保留并标为 `REVIEW`，用于排查。

运行离线测试：

```bash
python3 -m unittest discover -s tests -v
```

2026-11-12 尝试读取 NBA 官方公开赛程端点时返回 HTTP 403，未绕过限制。后续需要可正常访问且允许使用的独立赛程来源。

## 已验证

2026-11-12：成功扫描 11 个 NBA 事件，筛出 7 场未结束比赛的全场胜负盘。此数量是当次采集结果，不代表完整 NBA 赛程或未来运行结果。

## 后续

1. 完善独立数据覆盖检查与概率校准，逐步加入阵容等因素。
2. 获取可验证的历史盘口数据后，再设计包含成本的收益回测。
3. 未来若接执行模块，需要单独授权；当前只做研究。

## 官方资料

- [Polymates Agents & API](https://poly.floatingkeys.com/developers)
- [REST / MCP / scripts 文档](https://github.com/acashmoney-aura/polymates/blob/main/docs/API.md)

市场数据来自 Polymarket，经 Polymates 提供；本项目与两者无关联。运行产生的数据默认仅保存在本机。

## 联赛身份与订单簿只读核验

```bash
python3 polymates_account_check.py --league YOUR_LEAGUE_ID --market YOUR_MARKET_ID
```

在本机终端交互运行，按提示隐藏输入自己通过网站官方页面创建的 API key。不要将密钥放进命令参数、聊天或仓库。工具不保存密钥，不读取浏览器登录凭证，只允许 GET `/api/me`、指定联赛详情、指定市场订单簿三个路由，并拒绝重定向。它要求显式指定联赛，确认成员身份和 mirror 模式。

该密钥本身仍有网站赋予的完整权限，GET 限制仅由这个工具实施。用户在本机运行的结果已显示身份认证和 mirror 联赛订单簿读取成功；代理未接触密钥。离线测试另用虚构数据验证流程。网页已登录不等于本机 Python 已认证。

返回成功也只证明认证与订单簿读取通过，不能识别网站后端隐藏的旧缓存或合成盘口。`execution_verified` 保持 False。公共采集 CSV 的 `price_kind=DISPLAY_ONLY`、`freshness_status=UNVERIFIED` 也不因格式检查通过而改变。

## 模型与报价比较

```bash
python3 nba_signals.py
```

没有模型时逐场输出“未评估”。接入模型的字段、时间要求和结果边界见 [模型输入说明](docs/MODEL_INPUT.md)。比较工具没有网络或下单功能，输出仅作研究记录。

## 第一版历史 Elo 基准

```bash
python3 nba_elo_baseline.py --games data/nbaallelo.csv
```

已用 FiveThirtyEight 公开历史 NBA 比赛结果验证按时间前向评估：2013–2015 赛季 3,944 场，Elo 准确率 66.43%，主场基线 58.98%。数据只到 2015 年，**不能直接预测当前赛季**。数据来源、固定参数、概率误差和复现说明见 [历史基准说明](docs/ELO_BASELINE.md)。

## 概率校准诊断

```bash
python3 nba_calibration.py
```

已完成独立时间段的探索性校准比较、概率分档和日期簇配对重抽样，见 [校准诊断说明](docs/CALIBRATION.md)。结果没有自动替换当前模型；不将已查看过的测试期当作新盲测。

## 未来比赛的预先记录与赛后核对

```bash
python3 run_nba.py --refresh-data --record-forward --shadow-calibration data/calibration/assessment.json
python3 nba_forward.py reconcile --refresh-data
python3 nba_forward.py score
```

只记录第一次合格赛前预测，不回填旧结果；赛果与预测分开追加，检查本机记录完整性。原始模型和校准影子并排观察，均不下单。具体统计口径与存证限制见 [前向验证协议](docs/FORWARD_PROTOCOL.md)。

额外只读研究：[公开市场结算核验](docs/RESOLUTION_AUDIT.md)；[休息与近期分差的离线对照](docs/FEATURE_STUDY.md)。这些结果不自动替换默认模型。

固定参数、聚合历史评估与远程摘要核对回执保存在 [研究产物目录](experiments/README.md)，便于检查后来运行是否改变了口径。

## 本机中文状态页

```bash
python3 nba_status.py
open data/status.html
```

从已有本机文件生成页面；生成与查看均无需服务端或密钥。集中展示合格冻结数、待核对场次、计划开赛、原始和影子概率，以及历史冻结卖价。它是带生成时间的静态快照，不会自动抓取或刷新报价。记录完整性异常时停止生成，重新核对数据后再生成页面。`data/` 不提交到 GitHub。

## 统一手动入口

用 `python nba_quant.py --help` 查看采集、复现和独立核验入口。安装、恢复、交易对账和学习路线见[成品运行与验收手册](docs/DELIVERY.md)；自动采集默认关闭。
