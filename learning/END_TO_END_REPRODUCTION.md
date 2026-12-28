# 从零复现 NBA 概率与事件交易研究系统

学习目标是自己重写每个模块，并用正式版的固定输入和输出检验。每一步采用预测、运行、核对、修改、解释的循环。

## 1. 比赛与时间

先读取 `games_fixture.json`，识别比赛 ID、主客队、比赛时间和终场比分。自己实现按日期排序及同日比赛批处理。检查先预测当天全部比赛，再更新当天结果。对照 `nba_forecast.py` 的 EloState，手算一场 Elo 预测和更新，修改主队优势后再运行。

## 2. 节间特征

读 `nba_event_replay.py`、`nba_three_layer.py`。用一场原始事件，截断到第一节结束，自己计算比分、剩余时间、投篮和失误差。把赛后比分作为标签，输入只允许由截断事件及此前比赛构造。分别模拟阵容未知和换人，核对历史轮换仅从此前五场获得。

## 3. 逐个训练模型

从 `MODEL_SUITE_GUIDE.md` 的顺序开始，每种方法自行实现数学表达、训练目标和概率输出。统一使用较早赛季训练及验证，最终才评分2025–26。运行：

```sh
python -m pip install -r requirements-history.txt -r requirements-learning-models.txt
ctx=/path/to/study-expanded-2015-2027
python nba_learning_model_suite.py "$ctx/schedule/games.json" "$ctx/context" "$ctx/players" experiments/2026-11-28-expanded/run /tmp/my-model-suite --methods probit bayesian_logistic
```

手工计算 Accuracy、Log Loss、Brier，再与代码对照。运行全部方法时去掉 `--methods`。固定模型配置后才评分留出季。用 `verify_learning_model_suite.py` 对齐原六模型逐场概率、标签及配对区间。

## 4. 逐球员贝叶斯层与融合

学习 `nba_model_trade_transfer.py` 的 `exposure`、`player_hierarchy` 与 `fuse`。把过去五场轮换的分钟归一化为每队5个球员的总暴露，客队采用负号。对每名球员估计一个部分收缩系数：在预测设计中使用稀疏向量，给组系数固定高斯先验，正则化 MAP，再以对角 Laplace 近似积分概率。对比0.25、1、4的先验尺度，检查未知球员回退为0增量。该模型是轮换暴露层次模型，当前不拟合逐回合真实球员随机斜率。融合时使用较早赛季的样本外概率拟合Stacking与MoE，最后冻结系数。

## 5. 真实盘口模拟

```sh
e=experiments/period-entry-exit-ablation
python nba_model_trade_transfer.py "$ctx/schedule/games.json" "$ctx/context" "$ctx/players" experiments/2026-11-28-expanded/run data/period-ablation-dev experiments/advanced-period-models/game-selection.json experiments/learning-model-suite/results.json "$e/holdout-coverage.json" experiments/period-historical-execution/results.json /tmp/my-market-forecasts.json
python nba_model_trade_selection.py data/period-ablation-dev /tmp/my-market-forecasts.json experiments/period-historical-execution/protocol.json /tmp/my-development-lock.json /tmp/my-trades.json
python verify_model_trade_transfer.py /tmp/my-market-forecasts.json /tmp/my-development-lock.json /tmp/my-trades.json data/manual-holdout-merged-20261214/coverage.json /tmp/my-verification.json
```

自己实现报价新鲜度、双边盘口一致性、净优势阈值。对一笔买单按逐档卖价和实际可用数量撮合，计算手续费和到达延迟，再逐笔对账。对比 `nba_portfolio_forward.py` 和 `nba_offline_portfolio.py`。固定输入预计38场100个检查点，22模型与盘口基线，232个账本可复算。开发风险门槛未出现可选交易候选，暂不交易是有效输出。改变某个阈值只在开发样本运行，不将后段或独立测试结果回流选参。

## 6. 软件验收与研究验收

```sh
bash reproduce_real_offline.sh data/period-ablation-dev /tmp/my-clean-acceptance
python -m unittest discover -s tests
```

第一条从新环境安装依赖、真实盘口重放、断点恢复。独立市场验收要求100场三个节间合格原生盘口，当前62场；保持封存，不生成收益。只有达到门槛后才运行冻结候选。核对模拟订单数和真实外部订单数，后者应当保持0。

## 7. 市场残差与成交机会建模

阅读 `nba_market_opportunity_study.py`。手算市场logit、体育概率修正及预期净优势。将单订单探针与组合回测区分，每个探针只使用当时已知报价、限价及可见量，调用真实到达快照模拟生成成交和收益标签。分别训练成交概率、成交资金比例与净收益模型，按日期进行训练与前向评分。最后用 `nba_opportunity_robustness.py` 对概率收缩和成交资金比例做敏感性。完整步骤、特征向量及复现命令见 [市场机会模型报告](../experiments/market-opportunity-study/REPORT.md)。自己复算冻结候选五笔损益、Profit Factor、结算回撤和按比赛Bootstrap区间，解释早期利润为什么不能证明可持续性。
