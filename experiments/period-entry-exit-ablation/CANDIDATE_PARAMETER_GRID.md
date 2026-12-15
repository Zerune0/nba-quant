# 开仓参数敏感性

对已退为开发用途的 19 场、47 个节间，比较纯盘口、冻结融合、全节间比分时间修正和仅第一节修正。各组复用同一批原生盘口、报价同步检查、到达后逐档限价和费用，隔离盘中开仓并持有到结算。净优势门槛试 2%、3%、4%，预算试 5 美元和 10 美元。订单延迟、深度、费用和组合上限取既有规则。

| 候选 | 净优势门槛 | 5 美元预算的成交和净收益 | 10 美元预算的成交和净收益 |
| --- | ---: | ---: | ---: |
| 全节间比分时间修正 | 2% | 3 笔，−$0.76 | 3 笔，−$1.53 |
| 全节间比分时间修正 | 3% | 1 笔，+$9.24 | 1 笔，+$18.47 |
| 全节间比分时间修正 | 4% | 0 笔，$0 | 0 笔，$0 |
| 纯盘口、冻结融合和仅第一节修正 | 2% 至 4% | 0 笔，$0 | 0 笔，$0 |

3% 的正收益由同一笔成交贡献。相邻门槛出现亏损或零成交，预算变化只是扩大或缩小同一批交易。保留冻结参数，开发记录的最终选参字段为空。独立策略验收所需的证据仍待完成。

    python nba_candidate_parameter_grid.py experiments/period-entry-exit-ablation/market-calibration-ablation.json experiments/period-historical-execution/protocol.json data/period-ablation-dev /tmp/nba-parameter-grid-new.json

[逐笔信号、成交和结算](candidate-parameter-grid.json)
