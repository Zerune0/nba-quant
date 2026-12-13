# 成品运行与验收手册

系统的统一入口为 `nba_quant.py`。所有采集均由操作者显式启动。发布包不会安装定时任务、启动后台进程、读取平台凭据或提交订单。仅提供市场只读接入与本地模拟。

## 安装与快速检查

在 GitHub 检出需要审计的提交。使用 Python 3.13。在 macOS 上，LightGBM 和 XGBoost 还需要系统可加载的 OpenMP 运行时。默认安装覆盖历史回测、赔率和账本，需加载 GRU 的机器使用第二个依赖清单。

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-delivery.txt
# 包含 GRU 时安装 requirements-delivery-gru.txt
.venv/bin/python nba_quant.py doctor
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests
.venv/bin/python nba_quant.py verify
```

`doctor` 仅列环境和协议指纹。`verify` 复算已发布的单场模拟费用、份额和结算，核对重启证据、历史概率文件与模型选择记录。逐时点模型概率的完整独立重算见对应实验目录。`verify` 不下载数据，也不能替代读取原始盘口的独立复跑。

## 手动操作入口

| 操作 | 入口 | 产物与故障处理 |
|---|---|---|
| 检查或刷新数据 | `nba_quant.py schedule --help` | 赛程原始文件与哈希。源失败时保留异常，不生成替代比分。 |
| 赛前冻结 | `nba_quant.py pregame issue --help` | 独立逐场预测及运行记录。归档与冻结模型不匹配会拒绝。 |
| 离线历史研究 | `nba_quant.py research --help` | 分阶段日志、逐点概率、数据与结果指纹。中间失败会留下失败回执。 |
| 赛前阵容和直播 | `nba_quant.py lineups --help`、`enroll --help`、`live --help` | 逐期真实 ESPN 快照、阵容确认状态和模型概率。比赛已开始时无法补造赛前登记。 |
| 盘口采集 | `nba_quant.py market --help` | 公开行情、费率和合约证据。Polymates 用 `polymates --help` 查只读入口。两平台记录分开。 |
| 赛后对账 | `nba_quant.py results --help`、`event-replay --help`、`portfolio --help` | 终场回执、逐笔账本、模拟损益及覆盖。缺合格盘口或最终兑付时按未成交或待结算处理。 |

选择对应的冻结模型、数据目录和协议。历史 PBP 用于回放，直播前向样本要求先保存当时收到的数据。许可证不允许公开分发的归档及真实直播原始数据存本地。拿不到完全相同的冻结文件时，可将获取的新版本作为新实验，并重新记录输入指纹。

## 最小离线流程与完整研究

```bash
.venv/bin/python nba_quant.py portfolio experiments/portfolio-forward/protocol.json \
  learning/portfolio_fixture.json OUT-LEARNING.json
.venv/bin/python nba_quant.py event-replay BOOK_ARCHIVE ESPN_CAPTURE \
  experiments/event-execution-acceptance/protocol.json OUT-EVENT
.venv/bin/python nba_quant.py event-replay BOOK_ARCHIVE ESPN_CAPTURE \
  experiments/event-execution-acceptance/protocol.json OUT-RESTART \
  --ledger OUT-EVENT/ledger.sqlite3
.venv/bin/python nba_quant.py research --data FROZEN_STUDY_INPUTS \
  --books-python .venv/bin/python --out OUT-HISTORY
```

合成学习结果用于检查部分成交、退出和结算，禁止计入策略收益。真实验收所需文件与核对结果见[事件执行验收](../experiments/event-execution-acceptance/REPORT.md)。完整历史回测的数据布局见[研究运行说明](RESEARCH_RUNBOOK.md)。日期、数据范围和输入版本不能隐式变化。

## 手动直播与赛后结算

1. 赛前取得当天冻结输入，生成 `GAME/pregame.json` 和 `GAME/three-layer-context.json`，再用相同模型锁登记。用绝对或相对于当前工作目录的明确路径。若持有已有模型包，有用的核验入口是 [强基线场中方案](../experiments/depth-period-forward/REPORT.md) 与 [下一节融合方案](../experiments/blend-period-forward/REPORT.md)。
2. 手动开启体育采集，并在另一个终端用 `market prepare` 和 `market capture` 启动盘口采集。检查体育启动回执和第一份实际快照，同时检查盘口 token、新鲜度与市场是否允许成交。只准备而未运行的比赛不计为实采。
3. 终场后独立获取 ESPN 比分，用同一模型锁核验并结算体育预测。取得市场真实兑付回执后，用 `market assemble` 合并各场目录，再运行 `portfolio`。任何少采或未登记标的用 `--gap` 纳入分母。
4. 用 `verify --portfolio-report REPORT.json` 独立复算逐档成交、现金、费用、结算数量和回撤。只有实际前向捕获的可用数据进入正式交易指标。

```bash
.venv/bin/python nba_quant.py verify --portfolio-report REPORT.json --out VERIFY.json
```

## 恢复与发布验收

- 断线或停止后，从原比赛目录恢复，保留失败回执。采集进程采用同场独占守卫，发现已有进程时先检查并避免重复启动。
- 已冻结输入与报价指纹必须一致，重复事件 ID 被拒绝。组合回放从冻结输入重建账本。单场执行验收的数据库用事务与唯一键继续运行，避免重复扣款。账本恢复后再次核对现金、持仓和未结算状态。
- 每轮发布的最小验收项目包括干净环境安装、单元测试、输入指纹检查、原始数据回放、恢复演练和逐笔对账。
- 独立新比赛的采集已按用户要求暂停。发布准备代码和本地历史验收可运行，缺少的新直播样本与 Polymates 撮合状态仍需分别验证。

[从零复现学习包](../learning/README.md) · [成品交付计划](NBA_QUANT_PROJECT_PLAN.md)

## 手动赛前检查

```bash
.venv/bin/python nba_quant.py pregame-check 2026-12-14 401910104 \
  nba-tor-cha-2026-12-14 OUT-PREFLIGHT --sports GAME_FOLDER --probe-polymates
```

该命令只执行一次。分别核对 ESPN 待开赛比赛、Polymarket 全场胜负合约、两侧订单簿的 token、深度和时效，以及本地冻结登记。可省略 `--sports` 做数据源诊断，或省略 `--probe-polymates` 只检查 Polymarket。缺项逐条写入 `receipt.json`，退出码 2 表示存在未通过项。正式开赛前仍需检查手动采集是否持续写入实际快照，预检回执不纳入前向计分。
