# 盘中开仓与退出分项实验

## 较早开发集与冻结规则

使用 2026 年 10 月 27 日至 11 月 1 日 40 场完赛比赛。概率检验有 38 场、101 个有效节间。交易开发集进一步要求原赛前窗口和 Q1–Q3 三个节间均有新鲜盘口，剩 28 场。2026 年 11 月 14 日至 12 月 12 日的既有交易样本全部排除。

历史原模型校准用了截至 11 月 12 日的数据。这次更早窗口以逐日 Elo 代替赛前概率，沿用原策略的 22:00 UTC 窗口、成本、净优势和仓位规则。每日 Elo 只从此前完成的比赛更新。节末先用原先的早期赛季事件模型计算胜率，再与同一时点实际可见的盘口中间价线性融合。以比赛等权的 Log Loss 选择开仓权重，交易列仅作诊断。

| 市场权重 | 开仓概率 Log Loss | 28 场赛前加开仓损益 | 盘中信号 / 成交 | 最大已实现回撤 |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0.4663 | −$40.60 | 6 / 4 | 4.99% |
| 25% | 0.4484 | −$35.49 | 4 / 2 | 4.99% |
| 50% | 0.4328 | −$25.49 | 2 / 1 | 3.99% |
| 75% | 0.4189 | −$31.32 | 1 / 0 | 4.09% |

冻结 **25% 原模型＋75% 盘口中间价**用于盘中开仓。上表的赢家来自预定概率指标，收益最好的候选没有被据此替换。75% 版本只有一个下单信号，订单到达后没有成交，因此尚无成交收益改善证据。

退出独立使用原模型概率，在净卖价超过模型继续持有概率的 2、4、6 个百分点时分别进行回放。三档均没有模拟卖出成交，增量收益均为零，保留既有 2 个百分点规则。10 月开发集中的纯赛前策略净损益 −$31.32，最大已实现权益回撤 4.09%。

## 独立四组对照和验证门槛

四组是原赛前持有至结算、赛前加盘中买入、赛前加盘中退出、赛前加盘中买入与退出。所有组共享相同比赛和赛前成交；信号后仍须等到订单到达时的真实逐档盘口、校验参与的合约兑付。最大回撤按已实现权益报告。须有至少 100 场三节均覆盖的独立比赛才输出四组交易指标。

当前按冻结日期窗口核对的独立候选上限见 [验收回执](holdout-capacity.json)。当前候选场次低于门槛，正式净收益、成交率、最大回撤留空。无需用旧批次补齐。自动采集保持关闭，所有历史获取均为一次性手动操作。体育接收延迟和盘中手续费沿用明确的情景假设。盘口来自 [PendulumFlow Polymarket v3.1 原生档案](https://archive.pendulumflow.com/formats/v3.1)。

## 复现

按[节间回放说明](../period-historical-execution/REPORT.md)运行赛果、节间事件、订单簿和赛前报价提取。先用开发日期文件运行一次仅元数据采集，再通过逐日 Elo 准备 priors。若赛前盘口单独下载，应使用相同赛果和球队合约映射。

    python nba_expand_history_sources.py experiments/period-entry-exit-ablation/development-window.json ARCHIVE --metadata-only
    python nba_period_elo_prior.py SCHEDULE.json ARCHIVE PRIORS.csv.gz
    modelpython nba_period_ablation.py develop experiments/period-entry-exit-ablation/design.json experiments/period-historical-execution/protocol.json ARCHIVE PRIORS.csv.gz BOUNDARIES.json SUMMARIES BOOK_OUTPUT/hours PREGAME_QUOTES.json LOCK.json
    modelpython nba_period_ablation.py evaluate experiments/period-entry-exit-ablation/design.json experiments/period-historical-execution/protocol.json NEW_ARCHIVE NEW_PRIORS.csv.gz NEW_BOUNDARIES.json NEW_SUMMARIES NEW_BOOK_OUTPUT/hours NEW_PREGAME_QUOTES.json RESULT.json --lock LOCK.json

[冻结政策和试验结果](policy-lock.json) · [开发盘口校验](development-book-manifest.json) · [开发节间收据](development-boundaries.json)
