# 节间模型直播前向对照

赛前冻结全场 LightGBM、随机森林和下一节小型 GRU。两项目标均保留原有三层近期加权逻辑回归，并加入历史六模型对照中的逻辑回归作为同特征基线。参数沿用 2024–25 的选参结果，拟合截至 2024–25。重新导出后对 2025–26 的已发布逐时点概率做了检查，最大绝对差见模型锁。

每场需在开赛前冻结赛前先验、球员上下文和模型文件指纹。每个结束节采用第一个捕获到的有效直播快照，要求比分数据处于比赛中且下一节事件尚未出现。赛后按独立比分核对每节和终场结果。漏掉节间时从所有模型的共同样本中剔除并保留覆盖记录。下一节由客胜、平、主胜组成。重复轮询只结算一次。Accuracy 和 Log Loss 都按场等权。

复现时先按历史报告准备数据，在原训练环境中追加 `--freeze-live` 导出模型。导出的 Joblib 文件仅从本地可信的训练结果读取。对待采集比赛生成 `pregame.json`，用 `nba_three_layer_live.py --expanded` 生成同目录的 `three-layer-context.json`，再执行：

```bash
python nba_advanced_period_live.py enroll /path/to/model-lock-directory /path/to/pregame.json
python nba_live_events.py GAME_ID /path/to/live-polls experiments/in-game-v1 experiments/in-game-live \
  --pregame-record /path/to/pregame.json --advanced-lock /path/to/model-lock-directory --polls 960 --interval 15
python nba_result_snapshot.py GAME_DATE /path/to/independent-final
python nba_live_events.py GAME_ID /path/to/live-polls experiments/in-game-v1 experiments/in-game-live \
  --advanced-lock /path/to/model-lock-directory --settle /path/to/independent-final/receipt.json /path/to/settlement.json
python nba_advanced_period_live.py aggregate /path/to/summary.json /path/to/settlement.json
```

赛后核验和现场样本数以本目录随后发布的结算记录为准。

## 12 月 12 日采集缺口

雄鹿对灰熊已在开赛前登记。计划中的采集进程未留下启动日志或直播快照，恢复采集时 ESPN 已显示完赛。独立比分核验完成，该场有 0 个合格直播节间，不参与模型指标。现有证据无法确认启动未执行的具体原因。
