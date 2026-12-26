# 球员联合参数、跨赛季回测及交易联合优化

## 样本与协议

使用现有归档，无联网采集。体育历史共5,275场、15,825个节间：2023赛季1317场用于初始拟合，2024（1318）与2025（1321）用于滚动开发选参，2026（1319）仅评分预先选出的候选和两个基线。2022球员盒分用于初始化。此前129场交易批次与独立验收清单ID显式排除。2026体育数据曾用于其他模型探索，本轮时间留出属于历史回测，无法提供全新独立验收。

只读取核验哈希的球员盒分及PBP，节末显式事件必须为零时钟，终场比分须与赛程相符。首次运行识别不到档案中的 `0:0.0` 时钟格式，修正解析后重新全量运行。归档有6场节末或终场校验失败、1场缺原始输入。球员历史按日整批更新，当天所有预测完成后才加入当天球员统计；赛前参考概率使用既有跨季滚动档案。原始归档仍可能含事后修订。

36组联合参数：赛季衰减0.25/0.5/0.75/1，近期表现权重0/0.25/0.5，近期出场及轮换窗口5/10/20。固定逻辑回归C=0.1；每场等权；选择2024和2025平均Log Loss最低者。窗口同时影响轮换分钟，零近期权重时仍影响轮换。体育回测使用此前轮换，不要求实时阵容。

| 赛季（结束年） | 方案 | 场次 | Accuracy | Log Loss | Brier |
|---|---|---:|---:|---:|---:|
| 2024 | score_time | 1318 | 76.58% | 0.47362 | 0.15680 |
| 2024 | 0.5/0.25/10 | 1318 | 76.61% | 0.47245 | 0.15631 |
| 2024 | 0.25/0.0/5 | 1318 | 76.81% | 0.47096 | 0.15566 |
| 2025 | score_time | 1321 | 75.62% | 0.47783 | 0.15995 |
| 2025 | 0.5/0.25/10 | 1321 | 75.70% | 0.47479 | 0.15878 |
| 2025 | 0.25/0.0/5 | 1321 | 76.26% | 0.47368 | 0.15818 |
| 2026 | 0.25/0.0/5 | 1319 | 77.18% | 0.46476 | 0.15449 |
| 2026 | 0.5/0.25/10 | 1319 | 77.18% | 0.46427 | 0.15439 |
| 2026 | score_time | 1319 | 76.60% | 0.46786 | 0.15582 |

体育开发选中 `0.25/0/5`。2026准确率较比分时间基线高0.58个百分点，Log Loss下降0.00310；与旧参数相比准确率相同且Log Loss略差，说明联合选参不能保证跨季最优。全部36组开发指标见JSON。

## 真实盘口交易回放

真实原生盘口仍只有先前开发组19场、47个共同预测时点适合本轮候选同场比较。较早10月27–29日有训练及另行交易审计数据，晚期独立及129场不用于选择。体育样本其余比赛缺少本轮同刻可验盘口和交易结算，故无交易收益。将体育选定权重迁移到盘口logit修正模型，比较此前轮换和预计剩余出场时间两版，每日只用此前日拟合。

先对6个既有模型测试72组，再对5个含迁移模型的候选测试60组。每个网格采用2/3/5个百分点入场净优势、5/10美元单笔仓位、允许或禁止盘中退出，沿用原退出阈值2个百分点、费率0.05情景、3秒延迟及10%盘口深度。每笔经实际逐档价格数量、资金及兑付对账。最大回撤为结算权益回撤，缺少完整盘中估值时不可作为盘中最大回撤。两个网格均未产生卖出成交，退出开关收益无差异。

统一固定3个百分点、10美元、关闭退出对照：

| 模型 | Accuracy | Log Loss | 成交/信号 | 净收益USD | 最大回撤 |
|---|---:|---:|---:|---:|---:|
| season_0.75 | 85.96% | 0.3737 | 4/7 | +1.75 | 1.59% |
| season_1.0 | 85.96% | 0.3692 | 4/7 | +1.75 | 1.59% |
| recent_weight_0.0 | 85.96% | 0.3773 | 4/7 | +1.75 | 1.59% |
| joint_rotation | 85.96% | 0.3808 | 4/8 | +1.75 | 1.59% |
| joint_remaining | 85.96% | 0.3800 | 3/7 | -2.33 | 2.00% |

探索性最佳交易为比分时间、净优势2%、10美元，两笔成交净赚7.67美元、回撤0.98%；该结果只作为敏感性诊断。迁移轮换最佳收益1.75美元，迁移剩余分钟在2%阈值也为1.75美元，3%门槛亏2.33美元。没有组合在独立测试中被证实同时改善三指标。

逐日交易选参按此前日净收益减1000美元乘最大结算回撤排序，首日采用旧参考方案；确认此前所有盘口合约结算时间早于新日检查点。每日模拟独立重置1000美元初始资金。结果如下：

| 日期 | 仅先前日选定策略 | 当日净收益USD |
|---|---|---:|
| 2026-10-30 | ['reference', '0.03', '10', False] | -15.93 |
| 2026-10-31 | ['market', '0.02', '5', False] | +0.00 |
| 2026-11-01 | ['score_time', '0.02', '10', False] | -10.00 |

逐日冻结方案三日净亏25.93美元。它比看完整网格后挑选盈利组合更能反映选参风险。原冻结生产规则无修改，独立市场测试未开启，所有订单为本地模拟。

## 复现

在根目录执行（路径均为已有数据目录，输出须使用新文件名）：

```sh
e=experiments/period-entry-exit-ablation
ctx=/path/to/study-expanded-2015-2027
f=data/expanded-history-run/features
python nba_joint_player_walkforward.py "$ctx/schedule/games.json" "$ctx/context" "$ctx/players" experiments/2026-11-28-expanded/run "$e/holdout-coverage.json" experiments/period-historical-execution/results.json /tmp/joint-player-walkforward.json
python nba_joint_player_transfer.py data/period-ablation-dev "$f/schedule/games.json" "$f/players" /tmp/joint-player-walkforward.json "$e/player-market-sensitivity.json" /tmp/joint-player-transfer.json
python nba_joint_player_execution.py data/period-ablation-dev "$e/player-market-sensitivity.json" experiments/period-historical-execution/protocol.json /tmp/joint-player-execution.json
python nba_joint_player_execution.py data/period-ablation-dev /tmp/joint-player-transfer.json experiments/period-historical-execution/protocol.json /tmp/joint-player-transfer-execution.json --models market score_time reference joint_rotation joint_remaining
```

178项既有自动化测试全部通过。4项NBA自动采集任务均保持PAUSED。
