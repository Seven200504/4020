# Risk Modeling ver1：outputs 输出说明

本目录保存风险模型的预测结果、评估结果、稳健性实验、模拟实验及图表。**提供给后续 Portfolio Optimization 的主要结果是 `covariances/YYYY-MM.npz` 中的协方差矩阵；`forecasts.csv` 是这些矩阵应用于指定组合后的风险预测及事后评估明细。**

本文根据现有结果文件及 [run_risk.py](../run_risk.py)、[src/](../src/) 的生成逻辑编写，核对日期为 **2026-12-09**。文件数量、行数、参数均指当前这批结果，重新运行后可能变化。实验结论和研究局限另见 [REPORT.md](../REPORT.md)。

## 1. 文件总览：要做什么，应该看哪里

当前有 **17 个 CSV、1 个 JSON、131 个 NPZ 协方差文件、4 张 PNG 图**，以及本文。CSV 行数不含表头。

| 文件或目录 | 当前规模 | 内容与用途 |
| --- | ---: | --- |
| [covariances/](covariances/) | 131 个 `.npz` | 逐月保存五种方法的协方差矩阵和股票顺序，作为组合优化的风险输入 |
| [forecasts.csv](forecasts.csv) | 5,895 行 | 主实验逐月、逐方法、逐组合的预测方差、VaR、实际收益和损失 |
| [summary.csv](summary.csv) | 90 行 | 按验证/测试期汇总风险预测表现，比较 QLIKE、校准和 VaR 覆盖 |
| [yearly_summary.csv](yearly_summary.csv) | 495 行 | 逐年汇总，检查表现是否集中在少数年份 |
| [method_ranks.csv](method_ranks.csv) | 10 行 | 五种方法在九个组合上的平均排名 |
| [matrix_diagnostics.csv](matrix_diagnostics.csv) | 655 行 | 矩阵秩、特征值、条件数、收缩强度及事后矩阵代理误差 |
| [last_spectrum.csv](last_spectrum.csv) | 500 行 | 最后一个预测月的完整特征值谱 |
| [factor_grid.csv](factor_grid.csv) | 15 行 | 主实验 FACTOR 方法的验证期调参网格 |
| [paired_delta_qlike.csv](paired_delta_qlike.csv) | 72 行 | 各方法相对 SCM 的配对 QLIKE 差及区块 bootstrap 区间 |
| [variance_ratio_vs_scm.csv](variance_ratio_vs_scm.csv) | 9 行 | 测试期各组合预测方差相对 SCM 的平均比值 |
| [robust_forecasts.csv](robust_forecasts.csv) | 11,790 行 | 共同股票池上，60/120 月窗口的逐月风险预测与评估 |
| [robust_summary.csv](robust_summary.csv) | 180 行 | 两个稳健性实验的分期汇总 |
| [robust_method_ranks.csv](robust_method_ranks.csv) | 20 行 | 两个稳健性实验的方法排名 |
| [robust_matrix_diagnostics.csv](robust_matrix_diagnostics.csv) | 1,310 行 | 两个稳健性实验的矩阵诊断 |
| [robust_factor_grid.csv](robust_factor_grid.csv) | 30 行 | 两个稳健性实验各自的验证期调参网格 |
| [robust_coverage.csv](robust_coverage.csv) | 131 行 | 每月共同股票池的股票数 |
| [simulation_raw.csv](simulation_raw.csv) | 6,000 行 | 已知真协方差的模拟实验逐次结果 |
| [simulation_summary.csv](simulation_summary.csv) | 60 行 | 模拟损失的均值、标准差和标准误 |
| [figures/](figures/) | 4 张 PNG | 排名、累计损失差、特征值与校准、模拟结果图 |
| [run_manifest.json](run_manifest.json) | 1 个 JSON | 运行环境、冻结参数、输入与源码校验和、生成时间等 |
| [README.md](README.md) | 本文 | 人工维护的输出接口与使用说明，不参与模型计算 |

## 2. 共同口径与整体 I/O

### 2.1 上游输入和数据准备

生成入口是 [run_risk.py](../run_risk.py)，路径和常量定义在 [src/config.py](../src/config.py)。当前项目实际数据位置如下；代码中尚有旧目录假设，完整重跑前的配置调整见第 8 节。

| 输入 | 当前实际位置，相对于 `Final_Project/` | 使用内容 |
| --- | --- | --- |
| 收益模型输出 | `Return_modeling/Return_modeling_ver7/prediction_scores.csv` | `version`、`period`、`month`、`asset`、`score`、`return`；确定每月股票池、九个评估组合，并核对月收益 |
| 日度复权价格 | `CUHKSZ_Course_Data/daily_adj_close_post_20260630.pkl` | 按月取最后有效价格，重建月度简单收益率 |
| 实验配置 | `Risk_modeling/Risk_modeling_ver1/src/config.py` | 五种方法、验证/测试日期、随机种子和 FACTOR 网格 |

[src/data.py](../src/data.py) 中 `load_inputs()` 的处理是：月末重采样取最后有效价格，沿用上游停牌期间前向填充和末次交易后缺失的约定，再计算 `P_t / P_(t-1) - 1`。随后与 ver7 已发布的收益核对，当前最大绝对差约为 `9.97e-17`。风险估计使用这些月度简单收益，并在历史窗口内按股票做时间方向去均值；此处没有额外执行每月横截面收益中心化。

`make_cases()` 输出每月的股票顺序、历史收益矩阵、历史截止月、实际收益和组合权重。预测月份为 `month=m` 时，只用 `m` 之前的历史收益估计矩阵；当月实际收益只进入事后评估。上游股票池和价格处理仍继承原项目约定，完整 point-in-time 局限见项目报告。

### 2.2 时间、单位和评估组合

| 项目 | 当前设置 |
| --- | --- |
| 主实验股票数 | 每月 100 只，股票池来自上游 ver7，各月代码不应假定完全相同 |
| 主实验历史窗口 | 60 个月，预测月 `m` 对应窗口 `m-60` 至 `m-1` |
| `period=val` | 2015-01—2020-11，共 71 个月 |
| `period=test` | 2021-01—2025-12，共 60 个月 |
| 未评分月份 | 2020-12，不生成该月预测文件，但其收益可进入后续历史窗口 |
| 收益单位 | 月度小数简单收益，例如 `0.01` 表示 1%；没有年化 |
| 协方差单位 | 月度小数收益的平方；对角线为个股方差，非对角线为协方差 |
| 随机种子 | `4020`，用于 bootstrap 和模拟 |

五种风险方法均评估同一组、共九个组合。组合只用于比较风险预测，其权重不由风险矩阵优化得到。

| `portfolio` | 权重制作方式 |
| --- | --- |
| `EW` | 当月股票池全体等权，权重为 `1/N` |
| `A_TOP20`、`B_TOP20`、`C_TOP20`、`D_TOP20` | 按对应收益模型 `score` 降序选前 20 只，每只权重 `+0.05` |
| `A_LS20`、`B_LS20`、`C_LS20`、`D_LS20` | 前 20 只各 `+0.05`，后 20 只各 `-0.05`；净权重 0，总绝对权重 2 |

得分相同时按股票代码升序排序。A/B/C/D 是上游收益模型版本：A 为 raw 标签、120 月窗口；B 为 rank 标签、120 月窗口；C 为 raw 标签、60 月窗口；D 为 rank 标签、60 月窗口。这些是**收益模型的训练窗口**，与主实验统一使用的 **60 月风险估计窗口**分开理解，见 [ver7 README](../../../Return_modeling/Return_modeling_ver7/README.md)。

`score` 在本模块中只负责选股排序。风险评估的均值统一采用历史收益均值，不直接使用 `score` 作为预期收益；尤其不能将 rank score 直接当作 MVE 的收益向量。

### 2.3 生成关系

```mermaid
flowchart TD
    A[ver7 prediction_scores.csv] --> C[load_inputs / make_cases]
    B[日度复权价格] --> C
    C --> D[验证期 tune_factor]
    D --> E[factor_grid.csv 与冻结参数]
    C --> F[evaluate 主实验]
    E --> F
    F --> G[covariances/*.npz]
    F --> H[forecasts.csv]
    F --> I[matrix_diagnostics.csv / last_spectrum.csv]
    H --> J[summary / yearly_summary / method_ranks]
    H --> K[paired_delta_qlike / variance_ratio_vs_scm]
    C --> L[共同股票池 60/120 月实验]
    L --> M[robust_*.csv]
    N[设定真协方差与随机样本] --> O[simulation_raw / simulation_summary]
    H --> P[图表与项目报告]
    I --> P
    J --> P
    K --> P
    M --> P
    O --> P
    G --> Q[下游 Portfolio Optimization]
```

CSV 均保存列名且不写 DataFrame 索引。`month` 是 `YYYY-MM` 字符串，`period` 是 `val/test`，`method` 是 `SCM/LW/FACTOR/OAS/QIS`。合并不同文件时按下文给出的键连接，不按文件行号对齐。诊断表中的空值可能表示参数不适用，`inf` 表示数值奇异，不能一律当作缺失数据删除。

## 3. 主实验输出

### 3.1 `covariances/YYYY-MM.npz`：提供给组合优化的风险矩阵

**内容与用途：** 每个文件保存一个预测月的五种协方差估计及对齐信息。一个文件包含多个 NumPy 数组，并非每个方法一个文件。主实验的五种方法共用当月股票顺序，A/B/C/D 的差异影响评估组合，不另外生成四套风险矩阵。

**输入 → 制作 → 输出：** `make_cases()` 的 `60×100` 历史月收益矩阵及冻结 FACTOR 参数 → `estimate_covariance()` 分别估计五种矩阵 → `evaluate()` 使用 `np.savez_compressed()` 写入 NPZ。生成位置见 [src/estimators.py](../src/estimators.py) 与 [src/evaluation.py](../src/evaluation.py)。

| NPZ 键 | 类型/形状 | 含义 |
| --- | --- | --- |
| `assets` | 字符串数组，`(100,)` | 股票代码及矩阵的行、列顺序，如 `000002.SZ` |
| `month` | 字符串标量，形状 `()` | 要预测的月份，与文件名一致 |
| `cutoff` | 字符串标量，形状 `()` | 历史数据最后一个月份，当前全部为 `month-1` |
| `mean` | 浮点数组，`(100,)` | 历史窗口内每只股票的月收益均值，用于本模块的风险校准和 VaR |
| `window` | 整数标量 | 历史月数，当前为 `60` |
| `factor_k` | 整数标量 | FACTOR 的主成分数量，当前为 `1` |
| `factor_alpha` | 浮点标量 | FACTOR 的收缩强度，当前为 `0.0` |
| `SCM` | 浮点矩阵，`(100,100)` | 样本协方差 |
| `LW` | 浮点矩阵，`(100,100)` | Ledoit–Wolf 线性收缩协方差 |
| `FACTOR` | 浮点矩阵，`(100,100)` | 向 PCA 因子目标收缩的协方差 |
| `OAS` | 浮点矩阵，`(100,100)` | Oracle Approximating Shrinkage 协方差 |
| `QIS` | 浮点矩阵，`(100,100)` | Quadratic Inverse Shrinkage 非线性收缩协方差 |

五种方法的制作方式如下。设窗口去均值后的收益矩阵为 `X`，股票数为 `N`，历史月数为 `T`，样本协方差为 `S=XᵀX/(T-1)`。

| 方法 | 当前实现 |
| --- | --- |
| SCM | 直接输出 `S`，不添加对角 jitter |
| LW | 使用 sklearn `LedoitWolf`；向 `tr(S)/N × I` 收缩，强度由当前历史样本自动估计 |
| OAS | 使用 sklearn `OAS`；与 LW 使用相同目标，采用不同的自动收缩强度 |
| FACTOR | 对 `S` 做特征分解，取最大 `k` 个特征值对应的主成分构造共同部分，补回残差对角方差得到 `F`，再输出 `(1-alpha)S + alpha F` |
| QIS | 使用项目内的 QIS 实现调整特征值，处理 `N>T-1` 时的结构性零特征值，并保持样本矩阵的迹 |

LW/OAS 的库输出统一乘 `T/(T-1)`，转换到本项目的 `T-1` 尺度；其自动收缩系数保持库估计值。所有方法最后做对称化。FACTOR 的 PCA 成分从历史收益提取，不是上游选股特征中的经济因子。

例如 [2025-12.npz](covariances/2025-12.npz) 使用 **2020-12—2025-11** 的 60 个月收益，预测 **2025-12**。当前 131 个文件均有相同键结构，五种矩阵均为 `100×100`。

**下游 I/O：** 读取某月的 `assets` 和所选方法矩阵，按 `assets` 对齐收益预测、行业及权重后，将矩阵作为 MVE 的 `Sigma`。`mean` 是历史均值基准，不是 Return Modeling 的预测得分。NPZ 不保存优化权重、行业标签、约束求解结果、原始历史收益或当月实际收益。

主实验 `T=60<N=100`，去均值后的 SCM 秩最多为 59，因此必然奇异；当前 FACTOR 的 `alpha=0`，与 SCM 相同。这不妨碍计算固定组合的 `wᵀSigma w`，但下游不能假定这些矩阵可直接求逆。

### 3.2 `forecasts.csv`：逐月组合风险预测与事后评估

**用途：** 检查每个月、每种方法在每个组合上的预测风险，追踪预测失准和 VaR 突破。

**输入 → 制作 → 输出：** `evaluate()` 接收历史收益、估计矩阵、九个组合权重和当月实际收益，计算预测方差及评价指标，由 `run_risk.py` 写出 CSV。每行是一组 **`month × method × portfolio`**，共 `131×5×9=5,895` 行；`period` 是月份对应的分期标签。

设历史个股均值为 `mu_hist`，组合权重为 `w`，当月实际个股收益为 `r`，定义 `v=wᵀSigma w`、`e=wᵀ(r-mu_hist)`。

| 字段 | 含义/计算方式 |
| --- | --- |
| `month`、`period`、`method`、`portfolio` | 预测月份、验证/测试期、风险方法和评估组合 |
| `mean` | 预测组合均值 `wᵀmu_hist`，各风险方法使用相同口径 |
| `realized` | 当月实际组合收益 `wᵀr` |
| `variance` | 预测组合方差 `v`；预测波动率是 `sqrt(variance)` |
| `error` | 实际收益减预测均值，即 `e` |
| `squared_error_proxy` | `e²`，作为事后方差代理 |
| `qlike` | `log(v)+e²/v`，同一评估口径下越小越好 |
| `variance_squared_loss` | `(v-e²)²`，越小越好 |
| `standardized_error` | `e/sqrt(v)` |
| `var95`、`var99` | 正态损失 VaR：`-mean + z_c*sqrt(v)`，`z_c` 为标准正态分布的 95%/99% 分位数 |
| `hit95`、`hit99` | 若 `-realized > var95/var99` 则为 `1`，否则为 `0` |

**使用边界：** `variance` 是方差，`var95/var99` 是损失分位数，两者含义不同。QLIKE 为负数可以是正常结果。`realized`、`error`、代理误差、损失和突破标签使用预测月结束后才知道的信息，只用于评估；不能作为该月交易时已知的预测输入。`e²` 是有噪声的代理，并不等于真实条件方差。

### 3.3 `summary.csv`：分期风险表现汇总

**输入 → 制作 → 输出：** `forecasts.csv` 对应的内存表 → `summarize(forecasts)` 按 **`period × method × portfolio`** 分组 → 90 行汇总。用途是比较验证期和测试期的总体风险表现，同时为方法排名和校准图提供输入。

| 字段 | 含义/计算方式 |
| --- | --- |
| `period`、`method`、`portfolio` | 分组键 |
| `n` | 有效预测月数，当前验证期为 71、测试期为 60 |
| `qlike` | 月度 QLIKE 的均值 |
| `mse` | `variance_squared_loss` 的均值 |
| `rmse` | `sqrt(mse)`，不是收益预测的 RMSE |
| `bias` | `std(standardized_error, ddof=1)`，目标为 1 |
| `mean_standardized_error` | 标准化误差的均值，帮助检查均值偏差 |
| `var95_hits`、`var99_hits` | 对应置信水平的 VaR 突破次数 |
| `var95_rate`、`var99_rate` | 突破次数除以 `n`，参考覆盖目标分别为 5%、1% |
| `var95_kupiec_p` | 95% VaR 无条件覆盖检验的 p 值，原假设突破概率为 5% |

这里的 `bias` 不是通常意义上的平均预测偏差。大于 1 表示标准化误差的离散程度偏大，提示预测波动相对偏低；小于 1 则相反。Kupiec 检验只检查无条件覆盖，本表不提供突破独立性检验，也不提供 99% Kupiec p 值。

本表不是投资业绩回测表，不含年化收益、夏普比率或最大回撤；这些需要后续组合持仓和净值序列计算。

### 3.4 `yearly_summary.csv`：逐年风险表现

**输入 → 制作 → 输出：** 同一份主实验预测明细 → `summarize(forecasts, yearly=True)` 从 `month` 提取年份并分组 → 495 行。键为 **`period × method × portfolio × year`**，字段等于 `summary.csv` 的全部字段再加整数 `year`。

指标按各年内部的月度观测重新计算，不能简单把年度 `bias/rmse` 平均来代替全期指标。当前包含 2015—2025 共 11 年；2020 年只有 1—11 月。用途是检查跨年份稳定性，并供项目报告计算逐年平均方法排名。

### 3.5 `method_ranks.csv`：方法的综合排序

**输入 → 制作 → 输出：** `summary.csv` 对应表 → `rank_methods()` → 每个 **`period × method`** 一行，共 10 行。先在每个分期、每个组合内部按平均 QLIKE 排名，再对九个组合等权平均；并列使用平均名次。

| 字段 | 含义 |
| --- | --- |
| `period`、`method` | 分组键 |
| `mean_rank` | 九个组合的平均名次，越小越好 |
| `mean_qlike` | 九个组合平均 QLIKE 的均值 |
| `mean_abs_bias_error` | 九个组合 `abs(bias-1)` 的均值，越小越接近目标校准 |
| `simplicity` | 预设同分排序值：SCM=0、LW=1、OAS=2、FACTOR=3、QIS=4 |

文件按 `period → mean_rank → mean_abs_bias_error → simplicity` 排序。`write_report()` 从验证期排序取前两种方法作为候选，当前为 OAS、SCM；测试期排名用于事后比较，不用于重新选择验证期候选。`mean_rank` 是先排名再平均，与直接按 `mean_qlike` 排序可能不同。

### 3.6 `matrix_diagnostics.csv`：数值性质与矩阵代理误差

**输入 → 制作 → 输出：** `estimate_covariance()` 的矩阵及诊断，加上当月实际收益误差 → `evaluate()` → 每个 **`month × method`** 一行，共 `131×5=655` 行。用途是检查矩阵是否奇异、收缩幅度及矩阵层面的事后误差。

| 字段 | 含义 |
| --- | --- |
| `month`、`period`、`method` | 月份、分期和风险方法 |
| `n_assets` | 矩阵维度，主实验为 100 |
| `rank` | 数值秩，阈值为 `max(max_eigenvalue,0) × N × float64机器精度` |
| `min_eigenvalue`、`max_eigenvalue` | 最小、最大特征值 |
| `condition_number` | 满秩时为最大/最小特征值；不满秩记 `inf` |
| `trace` | 矩阵迹，即个股方差之和 |
| `shrinkage` | LW/OAS 的自动收缩系数或 FACTOR 的 `alpha`；SCM/QIS 不适用，保存为空值 |
| `k` | FACTOR 使用的主成分数量；其他方法为空值 |
| `observations` | 历史窗口月数，主实验为 60 |
| `frobenius_proxy` | `Sigma - u uᵀ` 的 Frobenius 范数，其中 `u=r-mu_hist` 是个股收益误差向量 |
| `squared_frobenius_proxy` | 上述范数的平方 |
| `normalized_squared_proxy` | 上述平方除以 `N²` |

末三列使用事后误差外积 `u uᵀ`，不是与真实条件协方差比较。标准化有助于比较不同股票数下的尺度，但不消除股票池变化的影响。接近零的微小负特征值可能来自浮点误差；SCM 的结构性奇异及 `inf` 按原样报告，没有添加 jitter 后再展示。

### 3.7 `last_spectrum.csv`：最后一期特征值谱

**输入 → 制作 → 输出：** 主实验最后一个 case 的五种矩阵 → `evaluate()` 内 `np.linalg.eigvalsh()` → 每个 **`method × eigen_index`** 一行，共 `5×100=500` 行。

字段为 `method`、`eigen_index`、`eigenvalue`。`eigen_index` 从 1 开始，特征值按升序排列；当前最后一期是 **2025-12**，文件本身没有月份列。用于比较零/小特征值如何被收缩方法改变，并生成 `spectrum_bias.png`。CSV 保存原始特征值，没有执行绘图时的 `1e-15` 显示截断。

### 3.8 `factor_grid.csv`：FACTOR 的验证期参数搜索

**输入 → 制作 → 输出：** 主实验 cases 中 `period=val` 的历史窗口和九个评估组合 → `tune_factor()` → 15 行，键为 **`k × alpha`**。

| 字段 | 含义 |
| --- | --- |
| `k` | PCA 成分数，候选为 `1,3,5` |
| `alpha` | 向因子目标收缩的强度，候选为 `0,0.25,0.5,0.75,1` |
| `qlike` | 该参数对在验证期所有月份、九个组合上的平均 QLIKE |
| `mean_abs_bias_error` | 各组合验证期 `abs(bias-1)` 的均值 |

按 `qlike → mean_abs_bias_error → k → alpha` 升序选择首行，冻结参数后用于实证评估。当前为 **`k=1, alpha=0`**，因此主实验 FACTOR 等于 SCM。这里的参数选择规则与 `method_ranks.csv` 的方法排名规则不同。验证期表现已经用于调参，不能当作独立泛化结果。

### 3.9 `paired_delta_qlike.csv`：相对 SCM 的差异及不确定性

**输入 → 制作 → 输出：** 主实验预测明细 → `paired_bootstrap()` 按月份对齐某方法和 SCM 的 QLIKE → 每个 **`period × portfolio × method`** 一行，共 `2×9×4=72` 行。这里只比较 LW、FACTOR、OAS、QIS，不单列 SCM 与自身的比较。

| 字段 | 含义 |
| --- | --- |
| `period`、`portfolio`、`method` | 比较的分期、组合与风险方法 |
| `delta_qlike` | `mean(QLIKE_method - QLIKE_SCM)`，负数表示该方法平均损失更低 |
| `ci_low`、`ci_high` | bootstrap 均值差分布的 2.5% 与 97.5% 分位数 |
| `block_months` | 循环区块长度，当前为 6 个月 |
| `bootstrap_draws` | 重抽样次数，当前为 1,000 |

制作时每个分期、组合内按月份排序，随机抽取连续 6 个月的循环区块，拼接并截取到原样本长度。同一次抽样保持方法与 SCM 的月份配对。区间完全低于 0 支持该组合下损失较低；跨 0 表示证据不足以区分。区间逐组合计算，未做多重比较校正，也未纳入验证期调参选择的不确定性。

### 3.10 `variance_ratio_vs_scm.csv`：预测方差被放大还是压低

**输入 → 制作 → 输出：** `forecasts.csv` 的测试期数据 → `write_report()` 对同月同组合的方差先除以 SCM 方差，再跨月份求平均 → 每个 **`portfolio`** 一行，共 9 行。

列为 `portfolio, FACTOR, LW, OAS, QIS, SCM`，各方法数值是 `mean_t(v_method,t / v_SCM,t)`。SCM 列恒为 1；当前 FACTOR 列也为 1。数值小于 1 表示该持仓方向的预测方差平均低于 SCM。

用途是解释收缩对具体组合风险的影响。它不是“平均方差之比”，也不是预测准确率；数值越低不意味着越好。此文件由报告生成函数写出，因此 `--report-only` 也会更新它。

## 4. `robust_*.csv`：共同股票池上的窗口稳健性实验

### 4.1 实验如何制作

**目的：** 比较风险估计窗口从 60 月变为 120 月后，方法表现是否稳定，并让两个窗口使用同月相同的股票子集。

**输入：** 与主实验相同的 ver7 得分和月度收益。`make_cases(..., common120=True)` 在每个预测月，先从原股票池中取过去 120 个月收益均完整的股票，再分别提取最近 60/120 个月用于估计。共同子集每月为 **67—90 只**，不是跨所有月份固定不变的一组股票。

| `experiment` | 股票池 | 风险窗口 | 当前冻结 FACTOR 参数 |
| --- | --- | ---: | --- |
| `common120_window60` | 当月具有 120 月完整历史的子集 | 60 月 | `k=3, alpha=0.25` |
| `common120_window120` | 同月相同子集 | 120 月 | `k=1, alpha=0.25` |

在共同子集内沿用原 ver7 得分重新选 TOP20/BOTTOM20，EW 权重改为子集的 `1/N`。两种实验分别调用 `tune_factor()` 在验证期选参，再调用 `evaluate()`、`summarize()` 和 `rank_methods()`；最后由 `run_risk.py` 拼接同类结果保存。

### 4.2 六个文件的 I/O 与字段

以下字段沿用第 3 节同名主实验表的定义；新增 `experiment` 表示上述两个实验，合并或分组时必须保留它。

| 文件 | 输入与生成函数 | 输出粒度/键与字段 | 用途 |
| --- | --- | --- | --- |
| `robust_forecasts.csv` | 两组 cases 和各自参数 → `evaluate()` | `experiment × month × method × portfolio`；`forecasts.csv` 的 16 列加 `experiment`，11,790 行 | 逐月比较两种窗口的预测方差、损失、VaR |
| `robust_summary.csv` | 各实验预测明细 → `summarize()` | `experiment × period × method × portfolio`；`summary.csv` 的 14 列加 `experiment`，180 行 | 比较同一股票池上不同风险窗口的总体表现 |
| `robust_method_ranks.csv` | 各实验汇总 → `rank_methods()` | `experiment × period × method`；`method_ranks.csv` 的 6 列加 `experiment`，20 行 | 查看方法排序是否随窗口变化 |
| `robust_matrix_diagnostics.csv` | 两组 cases 和矩阵 → `evaluate()` | `experiment × month × method`；`matrix_diagnostics.csv` 的 15 列加 `experiment`，1,310 行 | 比较秩、条件数、收缩系数和代理误差；`observations` 为 60 或 120 |
| `robust_factor_grid.csv` | 各实验验证期 cases → `tune_factor()` | `experiment × k × alpha`；`factor_grid.csv` 的 4 列加 `experiment`，30 行 | 查看两种窗口分别如何选取 FACTOR 参数 |
| `robust_coverage.csv` | 共同子集 cases → `run_risk.py` 统计 `len(assets)` | `month` 一行；仅 `month,n_assets` 两列，131 行 | 查看每月可用股票数，两个窗口共用此覆盖表 |

**保存范围：** 稳健性实验调用 `evaluate()` 时没有传入 `covariance_dir`，所以矩阵在内存中计算，但没有另存为 NPZ。`covariances/` 中全部是 **100 股、60 月的主实验矩阵**，不能当作稳健性实验的矩阵使用。`robust_coverage.csv` 只保存股票数，没有保存子集代码；若需要稳健性矩阵及资产顺序，需要重新生成 cases 并显式保存。

两个共同子集实验之间的比较可用于分析窗口影响；它们与主实验的比较还混合了股票池变化。`robust_` 在这里表示实验稳健性检查，并非另外一种“稳健协方差估计器”。

## 5. `simulation_*.csv`：已知真协方差的模拟实验

### 5.1 输入与模拟制作方式

模拟由 [src/simulation.py](../src/simulation.py) 的 `run_simulation(repetitions)` 生成，**不使用真实股票收益或 ver7 得分**。用途是在真协方差已知的条件下比较矩阵估计误差，与实证中使用下一月误差代理的评价互补。

股票维度固定为 `N=100`，随机种子为 `4020`。先构造三类真协方差：

| `structure` | 真协方差的构造 |
| --- | --- |
| `identity` | `0.0025 × I`，独立同方差 |
| `heterogeneous_diagonal` | 对角方差从 `0.0004` 到 `0.01` 取 100 个等比间隔值，独立异方差 |
| `three_factor` | `L Lᵀ + diag(variances)`，`L` 为 `100×3` 的正态随机载荷矩阵，元素标准差 `0.025` |

每种结构分别生成 `gaussian` 和 `t5` 两种分布，历史长度分别为 60、120。高斯样本通过真协方差的 Cholesky 因子变换生成；`t5` 对每个观测向量乘共同径向尺度 `sqrt(3/chi_square_5)`，保持同一个真协方差并引入厚尾。

每种“结构 × 分布 × 窗口”当前重复 100 次，每次五种方法共享同一组样本。模拟中的 FACTOR 固定为 **`k=3, alpha=0.5`**，不使用真值调参，也不采用实证主实验的 `k=1, alpha=0`。

### 5.2 `simulation_raw.csv`：逐次结果

**输入 → 制作 → 输出：** 上述随机样本、真矩阵与五种估计方法 → 计算估计矩阵到真矩阵的相对 Frobenius 损失 → `3×2×2×100×5=6,000` 行。键为 **`structure × distribution × window × repetition × method`**。

| 字段 | 含义 |
| --- | --- |
| `structure`、`distribution` | 真协方差结构与样本分布 |
| `window` | 样本月数，60 或 120 |
| `repetition` | 重复编号，当前为 `0—99` |
| `method` | 五种风险估计方法之一 |
| `relative_frobenius` | 估计误差的 Frobenius 范数，除以真协方差的 Frobenius 范数 |
| `relative_squared_frobenius` | `relative_frobenius` 的平方 |
| `condition_number` | 估计矩阵条件数，奇异时为 `inf` |

用途是复核重复实验、比较方法损失分布，并生成模拟汇总。文件保存损失及条件数，不保存各次随机样本或完整估计矩阵。

### 5.3 `simulation_summary.csv`：模拟汇总

**输入 → 制作 → 输出：** `simulation_raw.csv` 对应的内存表 → 在 `run_simulation()` 内按 **`structure × distribution × window × method`** 分组 → `3×2×2×5=60` 行。

| 字段 | 含义 |
| --- | --- |
| `structure`、`distribution`、`window`、`method` | 分组键 |
| `mean_relative_frobenius` | 相对 Frobenius 损失均值 |
| `std_relative_frobenius` | 相对 Frobenius 损失的样本标准差 |
| `mean_relative_squared_frobenius` | 相对平方 Frobenius 损失的均值 |
| `repetitions` | 重复次数，当前为 100 |
| `se_relative_frobenius` | `std_relative_frobenius / sqrt(repetitions)`，均值的标准误 |

`mean_relative_squared_frobenius` 是“先平方再平均”，不等于 `mean_relative_frobenius` 的平方。表中没有提供相对平方损失的标准误。该汇总供 `simulation.png` 和项目报告使用；模拟损失衡量静态矩阵真值误差，不能直接替代实证的下一月组合风险预测表现。

## 6. `figures/`：展示用图表

四张 PNG 均由 [src/reporting.py](../src/reporting.py) 的 `plot_results()` 使用 Matplotlib 生成，保存分辨率为 160 dpi。它们从已有统计结果绘制，不单独训练模型。

| 图表 | 输入 | 制作方式与输出内容 | 阅读用途 |
| --- | --- | --- | --- |
| [method_ranks.png](figures/method_ranks.png) | `method_ranks.csv` | 左右分别绘制验证、测试期的 `mean_rank` 柱形图 | 比较五方法整体排序，柱越低排名越靠前 |
| [cumulative_qlike.png](figures/cumulative_qlike.png) | `forecasts.csv` 的测试期数据 | 每月先对九组合 QLIKE 求均值，再计算各方法减 SCM 的差并随时间累加 | 看优势或劣势在何时累积；负值有利于该方法。这是累计损失差，不是净值或累计收益 |
| [spectrum_bias.png](figures/spectrum_bias.png) | `last_spectrum.csv`、`summary.csv` | 左图为最后一期升序特征值的对数纵轴图，右图为测试期各组合的 Bias 与目标线 1 | 同时查看矩阵数值性质和持仓方向的风险校准 |
| [simulation.png](figures/simulation.png) | `simulation_summary.csv` | 2×3 子图按两种分布、三种结构排列，比较各方法在 60/120 月窗口下的 `mean_relative_frobenius` | 查看方法在不同真值结构和厚尾条件下的估计误差 |

`spectrum_bias.png` 为便于对数轴显示，将绘图值下限设为 `1e-15`，不修改 CSV 或 NPZ 中的原始特征值；当前图标题写死为 `2025-12`，若未来扩展预测期，需要同步修改绘图标题。`simulation.png` 没有绘制误差条，使用的指标也不是报告中挑选模拟优胜者时的 `mean_relative_squared_frobenius`。

## 7. `run_manifest.json`：运行记录与可复现信息

**输入 → 制作 → 输出：** `run_risk.py` 收集运行环境、实验配置、数据对齐检查结果、冻结参数和文件 SHA-256，序列化为 UTF-8 JSON。`--report-only` 会保留原实验记录并追加或更新报告刷新信息。

用途是识别这批结果对应的环境与参数，并核对输入或源码是否发生变化；它不是预测数据文件。

| JSON 字段 | 记录内容 |
| --- | --- |
| `timestamp_utc` | 完整实验流程写入记录时的 UTC 时间；当前日期为 2026-12-06 |
| `python_executable`、`python_version` | 当时使用的解释器路径与版本，当前记录为 Python 3.11.5 |
| `packages` | numpy、pandas、scipy、scikit-learn 的实际版本；完整依赖要求另见 `../requirements.txt` |
| `seed`、`simulation_repetitions` | 随机种子和每个模拟情形的重复次数，当前为 4020、100 |
| `return_max_difference` | 重建月收益与已发布 ver7 收益的最大绝对差 |
| `factor_parameters` | 主实验 FACTOR 冻结参数 |
| `robust_factor_parameters` | 按 `experiment` 保存的两组稳健性实验参数 |
| `robust_universe` | 共同股票池数量的 `min/max`，当前为 67/90 |
| `period_month_counts` | 验证与测试月数，当前 `val=71, test=60` |
| `input_sha256` | ver7 得分和日度复权价格输入的路径及 SHA-256 |
| `code_sha256` | 当时 `src/*.py` 文件的 SHA-256；不包含入口脚本、Notebook 或本 README |
| `covariance_scale` | 月度简单收益协方差及 `T-1` 口径说明 |
| `portfolio_selection` | EW、A/B/C/D 的 TOP20 和 LS20 组合定义 |
| `qis_reference` | QIS 实现参考版本 |
| `selection_rule` | 按验证期平均组合 QLIKE 排名、校准误差、简单程度选择方法的规则 |
| `bootstrap` | `block_months` 与 `draws`，当前为 6、1,000 |
| `report_generated_utc` | 最近一次 `--report-only` 刷新报告的 UTC 时间 |
| `reporting_source_sha256` | 最近一次报告刷新时 `src/reporting.py` 的 SHA-256 |

清单中的绝对路径反映**生成当时**的目录布局，目录迁移后不一定仍可直接访问。它没有保存输出文件的校验和，也不包含所有依赖版本；不能把它视为完整环境锁文件。完整重跑会重建清单，后两个报告刷新字段由 `refresh_report()` 写入，不保证每次完整重跑后都立即存在。

## 8. 读取、接入与重新生成

### 8.1 读取协方差并计算组合风险

以下示例从 `Final_Project/` 运行，不修改任何输出文件。

```python
from pathlib import Path
import numpy as np
import pandas as pd

out = Path("Risk_modeling/Risk_modeling_ver1/outputs")

with np.load(out / "covariances/2025-12.npz", allow_pickle=False) as data:
    assets = data["assets"].astype(str)
    sigma = data["LW"]
    historical_mean = data["mean"]
    month = data["month"].item()
    cutoff = data["cutoff"].item()

# 加入行列标签，方便按股票代码核对。
sigma_df = pd.DataFrame(sigma, index=assets, columns=assets)

# 这里仅以全池等权组合示范风险计算。
weights = pd.Series(1.0 / len(assets), index=assets)
w = weights.reindex(assets).to_numpy()
portfolio_variance = float(w @ sigma @ w)
portfolio_volatility = np.sqrt(portfolio_variance)
portfolio_historical_mean = float(w @ historical_mean)

print(month, cutoff, sigma.shape)
print("月度预测方差:", portfolio_variance)
print("月度预测波动率:", portfolio_volatility)
print("组合历史均值:", portfolio_historical_mean)
```

NPZ 的 `assets` 是唯一应遵循的矩阵顺序。切换月份时重新读取它；代码中的矩阵和数组可在 `with` 块结束后继续使用，因为已通过键访问加载到内存。

### 8.2 接入 MVE 的输入契约

下游目标为 `max(muᵀw - gamma/2 × wᵀSigma w)` 时，需要准备：

| 输入 | 来源与要求 |
| --- | --- |
| `Sigma` | 对应预测月、所选风险方法的 NPZ 矩阵 |
| `mu` | Return Modeling 提供的月度预期收益向量；按 `assets` 重排，rank score 需先有明确的收益映射方法 |
| 行业信息 | 从下游或股票元数据取得，按 `assets` 对齐，用于行业约束；本目录未保存 |
| 约束及风险厌恶参数 | 由组合优化模块设置满仓、单股 ≤5%、单行业 ≤25% 等约束，以及 `gamma` |
| `w` | 优化器求得的权重，顺序仍对应 `assets` |

若已有以股票代码为索引的 `mu_by_asset` 和 `industry_by_asset`，对齐方式为：

```python
# 接续上一段示例；两个 Series 由下游提供。
mu_aligned = mu_by_asset.reindex(assets)
industry_aligned = industry_by_asset.reindex(assets)
assert mu_aligned.notna().all()
assert industry_aligned.notna().all()
mu = mu_aligned.to_numpy()
```

这些矩阵是月度尺度，输入收益向量也应使用月度小数收益。现有输出没有执行年化。如果只选股票子集，应按同一代码集合、同一顺序同时选取协方差的行和列，并同步处理收益和行业，不能仅截取前若干行。评估用九组合未执行单行业上限等完整优化约束；不能直接把 `forecasts.csv` 视为满足 MVE 约束的回测结果。

### 8.3 查看评估表，并与矩阵核对

```python
forecasts = pd.read_csv(out / "forecasts.csv")
summary = pd.read_csv(out / "summary.csv")
ranks = pd.read_csv(out / "method_ranks.csv")

# 查看某个收益信号组合的测试期风险表现。
print(summary.loc[
    (summary["period"] == "test") & (summary["portfolio"] == "B_TOP20"),
    ["method", "qlike", "bias", "var95_rate", "var95_kupiec_p"],
])

# 验证前面读取的 LW 矩阵与同月 EW 的 CSV 方差一致。
row = forecasts.loc[
    (forecasts["month"] == month)
    & (forecasts["method"] == "LW")
    & (forecasts["portfolio"] == "EW")
].iloc[0]
assert np.isclose(row["variance"], portfolio_variance)
assert np.isclose(row["mean"], portfolio_historical_mean)

# 汇总表比较方法时，显式选择验证期或测试期。
print(ranks.loc[ranks["period"] == "val"])
```

若将 `forecasts.csv` 与矩阵诊断合并，使用 `month,period,method`，关系为多对一；稳健性文件还需增加 `experiment`。CSV 的日期字符串可用 `pd.PeriodIndex(..., freq="M")` 转为月份类型；不要把每行误读为一只股票，预测明细每行对应的是一个组合。

### 8.4 完整重新生成：先修正当前输入路径

截至本文核对时，[src/config.py](../src/config.py) 定义 `ROOT` 为 `Risk_modeling_ver1/`，但输入仍写作 `ROOT.parent / "CUHKSZ_Course_Data"` 和 `ROOT.parent / "Return_modeling_ver7" / "prediction_scores.csv"`。在当前嵌套布局下，它们会指向以下两个**不存在**的位置：

```text
Final_Project/Risk_modeling/CUHKSZ_Course_Data/
Final_Project/Risk_modeling/Return_modeling_ver7/prediction_scores.csv
```

完整重跑前，应在 `config.py` 中把数据输入配置调整为当前实际位置，例如在现有 `ROOT` 定义之后使用：

```python
PROJECT = ROOT.parents[1]  # Final_Project/
DATA = PROJECT / "CUHKSZ_Course_Data"
SCORES = PROJECT / "Return_modeling" / "Return_modeling_ver7" / "prediction_scores.csv"
```

这是本说明给出的配置修正方式；**本次文档编写没有修改配置，也没有重新估计模型。** 单纯切换工作目录不会修复上述问题，因为路径按源码文件位置计算。

安装 [requirements.txt](../requirements.txt) 所需依赖并完成输入路径配置后，从 `Final_Project/` 执行：

```powershell
python .\Risk_modeling\Risk_modeling_ver1\run_risk.py
```

默认每个模拟情形重复 100 次，可通过 `--simulation-repetitions` 调整，例如：

```powershell
python .\Risk_modeling\Risk_modeling_ver1\run_risk.py --simulation-repetitions 100
```

完整运行会重新加载数据、调参、生成主实验与稳健性结果、执行模拟，再写图表和报告。它会覆盖同名 CSV、NPZ、PNG、`run_manifest.json`，以及项目级 `Risk_modeling_ver1/README.md` 和 `Risk_modeling_ver1/REPORT.md`。当前代码不会自动清理旧月份的 NPZ；若更改评估区间，应区分旧文件与本次生成文件，不能仅凭目录文件数判断新结果范围。

### 8.5 只刷新报告与图表

在已有 CSV/JSON 完整、依赖已安装的情况下，从 `Final_Project/` 执行：

```powershell
python .\Risk_modeling\Risk_modeling_ver1\run_risk.py --report-only
```

该路径由 `refresh_report()` 读取冻结结果，不加载上游价格和得分，不重新调参或估计协方差，因此不依赖第 8.4 节的两个原始数据路径。它读取 `run_manifest.json`、`forecasts.csv`、`summary.csv`、`method_ranks.csv`、`last_spectrum.csv`、`simulation_summary.csv`、`matrix_diagnostics.csv`、`paired_delta_qlike.csv`、`robust_method_ranks.csv`；`write_report()` 另外读取 `yearly_summary.csv` 与 `factor_grid.csv`。

输出会更新四张图、`variance_ratio_vs_scm.csv`、项目级 README/REPORT，以及清单中的报告刷新记录。它不会重新汇总或修正其他统计表；若手动修改了原始预测明细，应确保依赖汇总也一致，不能依靠 `--report-only` 自动重算全部评估。

本文 `outputs/README.md` 是人工维护的接口说明，现有生成脚本不会覆盖它。以后修改字段、窗口、文件保存方式或路径布局时，应同步维护本文。
