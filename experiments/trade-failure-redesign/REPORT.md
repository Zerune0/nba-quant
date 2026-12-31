# 交易失败归因与机会模型重检

复算先前市场机会研究冻结候选的五笔后段亏损成交。用真实信号和到达订单簿、买入数量及最终兑付，拆出模型相对信号中价的优势、赛果相对模型的偏差、价差、延迟、多档深度及手续费。所有项以美元加总至真实模拟净损益。

| 分项 | USD |
|---|---:|
| 模型相对市场预期优势 | +111.33 |
| 赛果相对模型偏差 | -208.64 |
| 买卖价差 | -3.15 |
| 延迟价差变化 | +4.80 |
| 多档深度成本 | -3.90 |
| 手续费 | -5.57 |
| 合计 | -105.14 |

主要亏损来自赛果相对模型估计偏差，五笔样本不足以证明系统性概率偏高。扣除成本前已为负；延迟期间实际报价变化在这几笔中有利。

在已有退役开发组按日期训练直接净收益模型（Ridge），10月28–29日15场42时点逐日前向验证，比较108组固定50%盘口体育融合的交易筛选：全部/低于0.50/不低于0.50卖一价，全节/各节，全分差/接近/较大分差，未筛选/预计净收益非负/预计净收益率至少5%。每组3秒正常及10秒、可见深度减半压力，固定10美元、3个百分点净优势、0.05费率情景；均无正净收益正常组。至少两情景各3笔成交且逐比赛Bootstrap下界正值的候选数为0，冻结暂不交易。后段19场基线与EV非负筛选均两信号一成交，亏10美元，结算回撤1%。不能证明该筛选产生额外收益。218份账本现金复算通过。独立测试未读取赛果或评分，未提交外部订单，自动采集保持关闭。

```sh
python nba_trade_failure_redesign.py data/period-ablation-dev experiments/model-trade-transfer/forecasts.json experiments/period-historical-execution/protocol.json data/manual-holdout-merged-20261214/coverage.json experiments/market-opportunity-study/results.json experiments/market-opportunity-study/probes.json /tmp/redesign-lock.json /tmp/redesign-results.json
```
