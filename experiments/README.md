# 固定研究产物

这里只保存参数、聚合评估和摘要存证；没有 API key、账户、订单、逐场公开报价或原始比赛数据。

- `calibration/2026-11-13-assessment.json`：首批13场前向冻结所用的原始校准研究文件，原始字节未改写；其 SHA-256 与冻结 payload 中的 `fit_artifact_sha256` 一致。校准只拟合2025结束年赛季，历史测试到2026-11-11。它不是未来盲测。
- `feature_study/2026-11-13-assessment.json`：休息与近期分差候选的离线结果、固定参数和输入/依赖代码摘要，历史测试到2026-11-12。它不替换默认模型，也不回填到13场既有记录。
- `forward_anchors/2026-11-13-first-freeze.json`：13场首次冻结的摘要承诺，不包含逐场概率或报价。
- `forward_anchors/2026-11-13-first-freeze-receipt.json`：实测 GitHub 指定提交中的锚点字节与本机一致；该提交的服务端 Actions 创建时间为2026-11-13 19:21:54 UTC，早于所记录比赛的计划开赛。它是辅助核对证据，不是可信时间戳服务或不可删除的存档。

校准和特征研究来源为 SportsDataverse / hoopR.nba authors（上游 ESPN）的 NBA 比赛结果与赛程，按 [CC BY 4.0](https://github.com/sportsdataverse/hoopR-nba-data/blob/main/LICENSE.md) 说明使用。处理包括规范化赛程、排除季前赛和特殊球队条目、按时间构造 Elo 和赛前特征，再输出参数及聚合误差。详见数据许可与转换说明 `docs/SPORTSDATAVERSE.md`。

本机 `data/` 的原始快照仍不提交。重新抓取的来源文件可能被修正，因此运行结果应核对输入 SHA-256；仅用最新下载文件重跑，不一定逐字重现这里的旧快照。所有测试期已经查看，不能把这些历史结果称为新的盲测或盈利验证。

2026-11-27 的多模型滚动开发、留出测试、逐回合预测、真实盘口回放、复现回执与验收结果见[本轮研究报告](2026-11-27/REPORT.md)。
