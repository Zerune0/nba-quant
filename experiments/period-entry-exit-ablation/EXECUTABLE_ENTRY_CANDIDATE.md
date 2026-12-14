# 同侧估值与订单到达核验

## 研究候选

使用原生同一 token 中间价估值，以当时可买到的卖价和手续费计算净优势。两侧盘口同时存在时，检查原始事件时点和接收时点的差均不超过 2 秒，并检查二元盘口中间价的互补性误差不超过 2 个百分点。双边资料不足时，另行比较允许同侧单独估值与要求双边齐全的版本。盘口、限价、拒绝原因、到达快照、逐档费用与兑付保留在账本。订单到达后复用既有逐档 IOC 撤单和限价规则。冻结策略和代码指纹不变。

19 场早期开发比赛、47 个节间使用同一批逐日向前预测。本次剥离盘前仓位和退出，所有成交持有至兑付。数据不足以验证收益优势。

| 研究候选 | 信号 | 成交 | 买中 | 扣费后净收益 |
| --- | ---: | ---: | ---: | ---: |
| 纯同侧盘口 | 0 | 0 | 0 | $0.00 |
| 所有节间加入比分时间修正 | 1 | 1 | 1 | +$18.47 |
| 只在第一节结束加入修正 | 0 | 0 | 0 | $0.00 |
| 第一节修正且要求双侧齐全 | 0 | 0 | 0 | $0.00 |

允许单侧的口径拒绝了 10 个双侧时间不一致时点和 1 个互补报价异常时点。之前两种模型共同买中的那笔因不同步而被拦截。唯一保留的成交发生在第三节结束，不能支持第一节修正有交易优势。无成交组的成交率为空。 [研究账本](executable-entry-candidate.json)

## 离线复现闭环

使用两场已核验历史比赛的精简输入，覆盖报价不同步导致的跳过，以及真实盘口上的模拟买入、扣费和兑付。在具备项目研究依赖的环境里可直接运行，无需再下载原始档案。

    python nba_executable_entry_candidate.py replay experiments/period-entry-exit-ablation/executable-entry-fixture.json /tmp/nba-entry-replay.json

检验用例有意挑选了可展示机制的两场，只用于确认功能。归档盘口来源为 PendulumFlow v3.1，CC BY-NC 4.0，比分时间来自 ESPN 事件档案。输出可与[固定离线结果](executable-entry-fixture-result.json)对照。回归测试另验证订单到达后卖价越过限价时保留信号但不成交。

使用完整早期缓存重跑研究：

    python nba_executable_entry_candidate.py study experiments/period-entry-exit-ablation/market-calibration-ablation.json experiments/period-historical-execution/protocol.json EARLY_ARCHIVE /tmp/nba-entry-study.json

[已有盘中退出、部分成交及风控代码](../../nba_portfolio_forward.py) · [正式冻结四组评估](REPORT.md)
