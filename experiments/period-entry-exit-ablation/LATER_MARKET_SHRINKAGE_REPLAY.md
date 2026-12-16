# 盘口收缩候选的跨日期复测

固定 50% 的 logit 收缩比例，不重新拟合早期事件模型。将 10 月 30 日至 11 月 1 日先前用于研究的 19 场、47 个节间接入原生盘口。使用 3 秒订单延迟、10% 可用深度、0.05 费用参数和 3 个百分点净优势门槛。这是历史复测，正式冻结独立样本继续保留。

| 原模型发出的同一组信号 | Log Loss | Brier | 平均概率 |
| --- | ---: | ---: | ---: |
| 原模型 | 0.5037 | 0.1631 | 52.27% |
| 50% 盘口收缩 | 0.4643 | 0.1476 | 47.29% |
| 纯同侧盘口中间价 | 0.4379 | 0.1379 | 42.50% |

这 8 个信号来自 7 场，已按比赛等权，实际兑付率为 42.86%。另行按候选自己的信号模拟时，原模型 8 个信号、4 笔成交、2 笔兑付，净损益 −$5.96。盘口收缩版 4 个信号、1 笔成交、0 笔兑付，净损益 −$10.00。早期批次唯一成交盈利的情况没有复现。

两段同场信号评分中收缩均改善原模型，但仍落后于纯盘口。该候选没有通过买入验收。本次没有根据结果选择其他权重或调整正式协议。

[逐笔信号、未成交原因和结算](later-market-shrinkage-replay.json)

    python nba_entry_signal_calibration.py data/period-ablation-dev experiments/period-historical-execution/protocol.json experiments/period-entry-exit-ablation/market-calibration-ablation.json OUTPUT.json --later-replay
