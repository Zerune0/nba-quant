# 手动追加独立比赛

这次重查了 12 月 13 日的 4 场已完赛比赛。合并后共有 95 场独立候选，合约兑付和三节结束事件均核对通过。合格样本仍是 **60/100**。三场没有冻结赛前窗口的可用盘口。火箭对公牛有赛前盘口，第二、三节仍欠合格盘口。当次最后缺的 UTC 00 点归档清单返回 404，随后手动核对一次仍未发布。四组正式评价入口已实际运行并在样本门槛处停止，未生成净收益、成交率和最大回撤。重建盘口仍独立归档，四项自动任务保持暂停。

下一次手动追加时，把每个独立日期批次按既有一次性流程准备为目录，包含独立比分、合约映射、赛程、Elo 预测、原生赛前盘口、节末事件及原生节间盘口收据。分批目录之间禁止重复比赛。更新某天时使用该天的新版批次，保留旧版的本地读档记录。

## 手动合并与验收

沿用[既有单批收集说明](REPORT.md)，把批次输出放入完整且来源明确的目录。以下命令只合并收据和已抽取数据，大体积 Parquet 不复制。合并后复用原冻结程序判断资格和评价四组，代码与策略哈希保持原样。

    modelpython nba_period_holdout_merge.py DESIGN.json BASE_PROTOCOL.json POLICY_LOCK.json MERGED_DIR HISTORICAL_BATCH NEW_BATCH_1 NEW_BATCH_2
    modelpython nba_period_coverage.py DESIGN.json BASE_PROTOCOL.json POLICY_LOCK.json MERGED_DIR MERGED_DIR/prior.csv.gz MERGED_DIR/boundaries.json MERGED_DIR/summaries MERGED_DIR/hours MERGED_DIR/pregame-quotes.json MERGED_DIR/coverage.json
    modelpython nba_period_ablation.py evaluate DESIGN.json BASE_PROTOCOL.json POLICY_LOCK.json MERGED_DIR MERGED_DIR/prior.csv.gz MERGED_DIR/boundaries.json MERGED_DIR/summaries MERGED_DIR/hours MERGED_DIR/pregame-quotes.json MERGED_DIR/evaluation.json --lock POLICY_LOCK.json

通过门槛后，四组结果在 arms 字段。各组的 combined.net_profit 为扣费后净收益，combined.fill_rate 为盘中模拟订单成交率，combined.max_realized_drawdown 为已实现权益最大回撤。纯赛前组没有盘中订单，因此其盘中成交率为空。赛前和各节间的独立信号及成交数见 period_attribution。

[本次手动补样回执](manual-followup-20261213.json) · [冻结参数与代码指纹](policy-lock.json) · [Polymarket 归档发布状态](https://archive.pendulumflow.com/)
