# 深度、节次和分差联合优化

38场100个开发时点，前19场选参及后19场固定对照，独立测试封存。固定50%体育融合。计划216组：全节/第一/第二/第三节，全部/分差不超过5/超过5，信号前依2%净优势限价内显示金额最低0/50/100美元，取显示深度5/10/25%，入场阈值2/3%。先前报价筛选以2%限价计算，实际订单仍按该组自身阈值和深度撮合。正常3秒、压力10秒并将深度减半，统一8秒IOC窗口、固定0.05费率情景。48组没有合格时点，168组运行正常及压力两种情景。前段仅5个时点有合格信号且可计算深度，后段3个。

前段168组中正常净盈利数为0，风险调整候选数为0。冻结为暂不交易。后段固定参考策略准确率84.21%、Log Loss 0.38399，正常情景一笔成交亏9.999999995美元，结算回撤1%；压力情景零成交。338份账本现金复算一致。不同节次和深度组合未显示稳定收益，无独立收益报告。自动采集保持暂停。

```sh
python nba_depth_state_grid.py data/period-ablation-dev experiments/model-trade-transfer/forecasts.json experiments/period-historical-execution/protocol.json data/manual-holdout-merged-20261214/coverage.json /tmp/depth-lock.json /tmp/depth-results.json
```
