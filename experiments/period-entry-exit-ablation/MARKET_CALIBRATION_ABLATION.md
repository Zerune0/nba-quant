# 盘口概率校准与比分时间修正

在已经退为开发用途的 2026 年 10 月 27 日至 11 月 1 日资料上做逐日向前实验。前三天用于首次拟合，此后每天只用此前日期的比赛重估。三个验证日共 19 场、47 个节间。相同比赛和时点按比赛等权算分。开发阶段固定 ridge 惩罚为 1，冻结交易模型和参数不变。

| 模型 | Log Loss | Brier | 准确率 |
| --- | ---: | ---: | ---: |
| 纯盘口中间价 | 0.3866 | 0.1208 | 82.46% |
| 只校准盘口 | 0.3956 | 0.1206 | 82.46% |
| 盘口加分差、剩余时间 | **0.3795** | **0.1181** | **84.21%** |
| 校准盘口再加分差、剩余时间 | 0.3927 | 0.1208 | 82.46% |

盘口校准重估截距和盘口 logit 的斜率。比分和时间模型保持盘口 logit 作为偏置项，并加上按剩余分钟缩放的分差和剩余时间。预处理仅从当日之前的数据估计。比分与时间模型是下一版研究候选，改善幅度有限，这批已研究过的开发日期不能作为正式独立验收。阵容沿用前一轮研究结论，未进入这四个候选。此次没有评价交易收益。

[逐日参数、结果和预测](market-calibration-ablation.json)

沿用[早期档案准备说明](Q2_DELTA_AND_EARLY_MODEL.md)并运行：

    modelpython nba_market_calibration_ablation.py EARLY_ARCHIVE EARLY_PRIORS.csv.gz EARLY_BOOK_OUTPUT HISTORICAL_SCHEDULE.json PLAYER_BOX_2026.parquet PLAYER_BOX_MANIFEST.json OUT.json --exclude experiments/period-entry-exit-ablation/holdout-coverage.json
