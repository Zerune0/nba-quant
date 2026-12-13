# NBA 节间交易历史回放

2026 年 11 月 15 日至 12 月 12 日（沿用原赛前研究的比赛日期和排除项）共核对 148 场完赛比赛。114 个 UTC 小时的盘口归档完成校验，从对应时间窗提取 6,183 条原生快照。148 场均确认前三个 ESPN 节末事件。130 场同时有原赛前策略可用盘口和已核对的结算。

## 主情景

体育事件假设 5 秒后可用，信号后等 1 秒模拟订单到达。129 场至少一个节间有合格真实盘口，其中 97 场三个节间全覆盖。两种策略在各自的对照中使用同一批比赛和同一组赛前成交。129 场应有 387 个节间，实际可决策 351 个，36 个缺少新鲜盘口并跳过。前序排除的 18 场缺少赛前盘口或结算核验。另外 1 场符合赛前资格，但三个节间都缺合格盘口。

| 同场对照 | 原赛前买入并持有 | 加入 Q1–Q3 节末买卖 |
| --- | ---: | ---: |
| 129 场扣成本净损益 | −$59.41 | −$124.79 |
| 129 场最大已实现权益回撤 | 14.09% | 19.86% |
| 97 场全覆盖净损益 | −$37.40 | −$75.36 |
| 97 场全覆盖最大已实现权益回撤 | 11.53% | 14.78% |

初始资金 $1,000。主情景的盘中增量为 −$65.37。按比赛日聚类重采样，每场增量的 95% 区间约为 [−$1.20, +$0.19]。本批无法建立盘中规则具有稳定优势的证据。将新买入按持有至兑付计算贡献 −$48.96，实际卖出相比持有至兑付再少 $16.42，两项合计 −$65.37。

| 129 场扩展样本 | 信号 | 买入 | 卖出 | 未成交 | 手续费 | 扣费归属损益 | 分桶最大已实现回撤 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 赛前 | 57 | 57 | 0 | 0 | $5.64 | −$56.52 | 13.82% |
| Q1 结束 | 6 | 3 | 0 | 3 | $0.80 | +$2.21 | 1.00% |
| Q2 结束 | 16 | 7 | 2 | 7 | $1.81 | −$66.86 | 6.69% |
| Q3 结束 | 13 | 1 | 3 | 9 | $0.73 | −$3.61 | 1.01% |

盘中 35 笔信号成交 16 笔（45.71%）。此次样本没有部分成交，独立回归测试覆盖部分成交。买入后持有的损益归到买入节间，盘中卖出按分摊成本归到卖出节间。分桶回撤各以 $1,000 为起点。总体回撤在退出与兑付时计算，未兑现仓位按成本持有。盘口档案只覆盖节末附近，盘中盯市回撤无法完整估算。

## 敏感性与已知不足

同一批三个延迟都完整覆盖的 72 场，原赛前模型损益 −$41.45。体育源延迟 0、5、15 秒时，加入盘中规则的损益分别为 −$59.59、−$123.11、−$107.94。只要求至少一个节间有可用盘口时，三个场景的样本不同。敏感性场景仅用于诊断，本批数据未用于选择参数。

体育事件来自赛后 ESPN 存档，带事件发生时间，缺少当时的 ESPN 消息接收时间与修订流。特征只使用节末事件及之前的逐回合记录。盘口来自 Polymarket，按交易所时间加归档接收延迟排序。用最新未过期的本侧双边快照发信号，到达后只接受随后原生快照，并按逐档价量、限价与可用深度模拟成交。信号与到达报价的变动和吃档成本可在账本追踪。使用原生完整快照，全部盘口增量待重建。盘中费用使用冻结的情景函数，当期真实费用待逐市场核验。实际提交订单为零，自动采集保持关闭。

赛前成交以原有成本导入盘中账本，能按节末信号退出，且退出后不会重复建仓。Q2 是本次最大损失桶。后续可以在更早比赛比较盘口锚定的概率模型和原模型，并在另一批独立比赛验证净优势是否跨过盘口变化和费用。

## 复现

沿用[赛前数据及冻结预测生成说明](../expanded-historical-execution/REPORT.md)得到 ARCHIVE 和 PREDICTIONS.csv.gz。以下命令均为手动一次性运行。python26env 是可读 v3.1 盘口的 PyArrow 26 环境，modelpython 是项目已有的 SciPy 模型环境。

    python nba_period_history.py ARCHIVE/independent-finals.json SUMMARIES BOUNDARIES.json --fetch-once
    python26env nba_period_books.py BOUNDARIES.json ARCHIVE PREDICTIONS.csv.gz BOOK_OUTPUT --fetch-once
    python26env - ARCHIVE PREDICTIONS.csv.gz PREGAME_QUOTES.json <<'PY'
    from pathlib import Path
    import sys
    from nba_paper import extraction
    from study_sources import record

    archive, predictions, output = map(Path, sys.argv[1:])
    quotes, _, _ = extraction(archive, predictions)
    record(output, [q for q in quotes if q['settled_at'] and q['timing']=='first_half_hour'])
    PY
    modelpython nba_period_compare.py experiments/period-historical-execution/protocol.json ARCHIVE PREDICTIONS.csv.gz BOUNDARIES.json SUMMARIES BOOK_OUTPUT/hours PREGAME_QUOTES.json RESULT.json

[冻结协议](protocol.json) · [节间事件收据](boundaries.json) · [盘口归档收据](book-manifest.json) · [逐笔账本和结果](results.json) · [盘口归档格式](https://archive.pendulumflow.com/formats/v3.1)
