# NBA 概率预测模型实操课程

统一目标：在节间预测全场主队胜负（二分类）和下一节主胜、平、客胜（三分类）。先按较早赛季训练，用2024–25选参，最后用2025–26历史留出评分。每场等权，所有特征必须在该时点可用。交易层需要同刻真实盘口；体育预测历史不自动产生交易收益。

## 学习顺序

| 模型 | 数学原理 | 实操练习 |
|---|---|---|
| Logistic Regression | sigmoid(wᵀx)，最小化交叉熵 | 手写 sigmoid、梯度及 L2 正则 |
| Probit | Φ(wᵀx)，标准正态累积分布 | 比较两种 link 函数在极端分差时的概率 |
| Bayesian Logistic | 高斯先验、MAP 与 Laplace 后验协方差 | 改变先验精度，观察后验预测收缩 |
| GAM | logit(p)=Σ fⱼ(xⱼ)，样条基函数近似非线性 | 绘制分差的单变量响应曲线 |
| Random Forest | bootstrap 树与预测平均 | 改树深、最小叶子数 |
| LightGBM / XGBoost / CatBoost | 梯度提升逐步拟合损失残差 | 改深度和迭代次数，比较训练耗时 |
| SVM | 最大间隔与 RBF 核；概率采用训练内校准 | 改 C 和 gamma，观察边界 |
| MLP | 全连接非线性层与反向传播 | 改隐藏层宽度、学习率 |
| GRU / LSTM | 门控对历史状态进行递归更新 | 手写门控，比较不同隐藏维度 |
| TCN | 因果时序卷积 | 修改卷积窗口，检查未来事件没有进入输入 |
| Transformer | softmax(QKᵀ/√d)V 加位置编码 | 查看注意力矩阵，比较序列长度 |
| Markov Chain | P(sₜ₊₁∣sₜ)，对未来状态概率递推 | 构建节次、分差、赛前强度状态转移计数 |
| Kalman Filter | 预测方差、观测增益、后验更新 | 改过程噪声，观察短期得分变化的滤波 |
| Monte Carlo | 生成剩余分差样本，估计胜率频率 | 增加模拟次数，比较模拟误差 |
| Bayesian Hierarchical | 球队组效应使用共享高斯先验并部分收缩，球员层使用已有统计聚合 | 比较组效应先验精度，后续再加入逐球员随机效应 |
| Stacking | 用早期样本外概率训练二级模型 | 检查一级预测是否真正样本外 |
| Mixture of Experts | w(x)=softmax(g(x))，对专家分布加权 | 绘制各节次及赛前强度下的专家权重 |

Bayesian Logistic 和 hierarchical 使用 Laplace 近似，三分类采用 one-vs-rest 后归一化。Kalman 过滤最近事件的得分差后由逻辑回归输出概率。Monte Carlo 从训练残差按比赛权重抽样；不是完整逐回合比赛生成器。Markov 全场使用训练期状态转移递推，下一节使用状态条件频率。Transformer 仅接收检查点前20条事件。CatBoost 当前使用数值特征，后续可引入原始类别字段。所有模型的复杂度参数先在较早验证季确定，不能根据最终评分选出宣称独立最优的模型。

## 复现

```sh
python -m pip install -r requirements-history.txt -r requirements-learning-models.txt
ctx=/path/to/study-expanded-2015-2027
python nba_learning_model_suite.py "$ctx/schedule/games.json" "$ctx/context" "$ctx/players" experiments/2026-11-28-expanded/run /tmp/learning-model-suite
```

输出包含各模型选参、失败记录、逐时点概率和全场/下一节独立时间段评分。可用 `--methods` 仅运行指定模型；融合专家范围随该选项改变。

每次练习先手算小例子，再运行代码，最后自己修改一个参数并解释概率、Log Loss 与 Brier 的变化。最后再接入已验收的交易回放引擎，比较真实可成交净优势。
