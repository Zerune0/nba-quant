# 独立 NBA 数据：SportsDataverse

本项目默认使用这条**不需要账号或密钥**的路线，BALLDONTLIE 连接器作为可选替代保留。

## 来源和许可

- 发布仓库：[SportsDataverse Data](https://github.com/sportsdataverse/sportsdataverse-data)，数据来自 [hoopR.nba 生产仓库](https://github.com/sportsdataverse/hoopR-nba-data)，上游为 ESPN。
- [源仓库许可说明](https://github.com/sportsdataverse/hoopR-nba-data/blob/main/LICENSE.md)：CC BY 4.0。署名为 SportsDataverse / hoopR.nba authors；本项目改变了字段格式、排除季前赛和球队未定记录。
- [官方 hoopR 读取器](https://github.com/sportsdataverse/hoopR/blob/main/R/load_nba.R) 指向 `espn_nba_schedules` release。Python 连接器读取同一 release 的 CSV，避免新增 R 或 Parquet 依赖。
- 原始 CSV 与规范化 JSON 均默认保存在本机 `data/`，不自动上传。

## 完整性与更新

每次从 GitHub release 元数据读取确切文件名、字节数、SHA-256 和 asset 更新时间。下载字节数与摘要都必须一致；部分下载不能被用作训练数据。相同摘要的旧文件可复用，不通过伪造下载时间宣称源数据已更新。

对于当前赛程的陈旧检查，使用**asset 的 source_updated_at_utc**，不是本机下载时间。上游为批量更新文件，不是实时比赛流：下载成功不能说明比分实时。

逐条保留来源和日期。`date` 转为 UTC，再取得纽约比赛日期。season 是赛季**结束年**：2027 表示 2026–27，与 BDL 开始年定义不同。

- season_type=1 的季前赛排除。
- TBD 等未定球队记录，以及明确识别的全明星表演赛排除并记入 excluded_rows；其他未知球队会阻止发布完整数据，不能静默忽略。
- 只有名称为 FINAL 且 completed=true 的记录视为已完成，并要求合法非平比分。
- 进行中、延期、取消等记录不会进入训练。
- 只读取需要的标量字段，不执行或 eval CSV 的嵌套字符串。

## 已执行的真实数据核验

2026-11-12（纽约日期）获取 2023–2027 赛季文件，全部与发布摘要一致。规范化后共 6,494 条记录：5,452 场 final、1,030 场 scheduled、12 场 postponed；6 条球队未定记录和 9 场全明星表演赛被排除。最新 final 的纽约比赛日期为 2026-11-11。当前赛季文件当时的更新时间为 2026-11-12T12:33:24Z。

以上是当次数据快照，不表示发布方保证全部比赛覆盖或今后持续正常更新。

## 真实数据上的现代基准评估

固定参数与历史基准相同，没有看到结果后调参。训练/预热 2,639 场，评估为结束年 2025–2027（截至快照已结束比赛），共 2,813 场，每个日期预测后再更新。

| 方法 | 准确率 | Brier | Log loss |
|---|---:|---:|---:|
| Elo 基准 | 64.81% | 0.217962 | 0.626067 |
| 训练期固定主场胜率 | 54.76% | 0.247990 | 0.689128 |
| 固定 50% | 50.00% | 0.250000 | 0.693147 |

这是**赛前结果预测**的概率评价，没有与历史盘口赔率比较，没有收益回测；不能表述为盈利策略或超过市场。历史源数据是当前可获得的整理版本，不具备完整的历史发布时间版本信息。伤病、阵容和近期变化尚未建模。

本次完整只读运行发现 11 个全场胜负市场；10 个通过唯一赛程匹配并生成基准概率，1 个已到开赛时间被排除。所有结果 execution_allowed=false，订单数为 0。具体数值是一次本机快照，保存在 data/runs，不提交为持续有效的下注建议。

## 运行

```bash
python3 run_nba.py --refresh-data
```

此命令刷新独立数据、生成预测、重新读取公开报价，输出本机 JSON 与 Markdown 报告。复用现有独立文件只需 `python3 run_nba.py`，但过期数据检查不会因此放宽。
