"""Readable artifacts: figures and a report generated from actual result files."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .config import ROOT, OUT, METHODS

def markdown_table(frame, digits=4):
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            return f"{value:.{digits}f}"
        return str(value)
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    separator = "| " + " | ".join(["---"]*len(frame.columns)) + " |"
    body = ["| " + " | ".join(fmt(x) for x in row) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, separator]+body)

def plot_results(forecasts, summary, ranks, spectrum, simulation):
    directory = OUT / "figures"
    directory.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, period in zip(axes, ("val", "test")):
        r = ranks[ranks.period == period].sort_values("mean_rank")
        ax.bar(r.method, r.mean_rank)
        ax.set(title=f"{period}: average portfolio QLIKE rank", ylabel="Rank (lower is better)")
    fig.tight_layout()
    fig.savefig(directory/"method_ranks.png", dpi=160)
    plt.close(fig)

    test = forecasts[forecasts.period == "test"]
    pivot = test.groupby(["month", "method"]).qlike.mean().unstack().sort_index()
    fig, ax = plt.subplots(figsize=(10, 4))
    for method in METHODS[1:]:
        ax.plot(pd.to_datetime(pivot.index), (pivot[method]-pivot.SCM).cumsum(), label=method)
    ax.axhline(0, color="black", linewidth=.6)
    ax.set(title="Test: cumulative mean QLIKE difference vs SCM",
           ylabel="Negative favors shrinkage")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory/"cumulative_qlike.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    colors = dict(zip(METHODS, plt.rcParams["axes.prop_cycle"].by_key()["color"]))
    for method in METHODS:
        g = spectrum[spectrum.method == method]
        axes[0].semilogy(g.eigen_index, np.maximum(g.eigenvalue, 1e-15), label=method, color=colors[method])
    axes[0].set(title="2025-12 forecast eigenvalues", xlabel="Ascending eigenvalue index",
                ylabel="Monthly variance (display floor 1e-15)")
    axes[0].legend()
    b = summary[summary.period == "test"].pivot(index="portfolio", columns="method", values="bias")
    b[list(METHODS)].plot(ax=axes[1], marker="o", color=[colors[m] for m in METHODS])
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    axes[1].axhline(1, color="black", linestyle="--")
    axes[1].set(title="Test risk calibration", ylabel="Bias statistic (target 1)")
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(directory/"spectrum_bias.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for row, dist in enumerate(("gaussian", "t5")):
        for col, structure in enumerate(("identity", "heterogeneous_diagonal", "three_factor")):
            g = simulation[(simulation.distribution == dist) & (simulation.structure == structure)]
            g.pivot(index="method", columns="window", values="mean_relative_frobenius").reindex(
                METHODS).plot.bar(ax=axes[row, col])
            axes[row, col].set(title=f"{structure} / {dist}", ylabel="Relative Frobenius loss")
    fig.tight_layout()
    fig.savefig(directory/"simulation.png", dpi=160)
    plt.close(fig)

def write_report(manifest, params, forecasts, summary, ranks, matrix, paired, robust, simulation):
    val = ranks[ranks.period == "val"].sort_values(
        ["mean_rank", "mean_abs_bias_error", "simplicity"])
    selected = val.method.iloc[:2].tolist()
    test = ranks[ranks.period == "test"]
    result = ranks[["period", "method", "mean_rank", "mean_qlike", "mean_abs_bias_error"]]
    bias = summary[summary.period == "test"].pivot(index="portfolio", columns="method", values="bias")
    comparison = summary.pivot(index=["period", "portfolio"], columns="method", values="qlike")
    better = {method: int((comparison.loc["test", method] < comparison.loc["test", "SCM"]).sum())
              for method in METHODS[1:]}
    intervals = paired[paired.period == "test"].groupby("method").apply(
        lambda g: pd.Series({"mean_delta": g.delta_qlike.mean(),
                             "negative_ci_count": int((g.ci_high < 0).sum()),
                             "positive_ci_count": int((g.ci_low > 0).sum())}),
        include_groups=False).reset_index()
    diag = matrix.groupby(["period", "method"]).agg(
        median_condition=("condition_number", "median"),
        median_min_eigenvalue=("min_eigenvalue", "median"),
        mean_shrinkage=("shrinkage", "mean"),
        mean_proxy_squared_loss=("normalized_squared_proxy", "mean")).reset_index()
    tail = summary[summary.period == "test"][[
        "portfolio", "method", "var95_hits", "var95_rate", "var95_kupiec_p", "var99_hits"]]
    robust_ranks = robust.groupby(["experiment", "period", "method"]).agg(
        mean_rank=("mean_rank", "mean"), mean_abs_bias_error=("mean_abs_bias_error", "mean")).reset_index()
    nmin = manifest["robust_universe"]["min"]
    nmax = manifest["robust_universe"]["max"]
    tested = ", ".join(f"{m}: {better[m]}/9" for m in METHODS[1:])
    annual = pd.read_csv(OUT/"yearly_summary.csv")
    annual_test = annual[annual.period == "test"].copy()
    annual_test["rank"] = annual_test.groupby(["year", "portfolio"]).qlike.rank()
    annual_rank = annual_test.groupby(["year", "method"])["rank"].mean().unstack().reset_index()
    sim_winners = simulation.loc[simulation.groupby(
        ["structure", "distribution", "window"]).mean_relative_squared_frobenius.idxmin(),
        ["structure", "distribution", "window", "method", "mean_relative_squared_frobenius"]]
    variance = forecasts[forecasts.period == "test"].pivot(
        index=["month", "portfolio"], columns="method", values="variance")
    variance_ratios = variance.div(variance["SCM"], axis=0).groupby(level="portfolio").mean()
    variance_ratios.reset_index().to_csv(OUT/"variance_ratio_vs_scm.csv", index=False)
    factor_grid = pd.read_csv(OUT/"factor_grid.csv")
    best_positive = factor_grid[factor_grid.alpha > 0].sort_values("qlike").iloc[0]
    positive_gap = float(best_positive.qlike - factor_grid.qlike.min())
    test_bias = summary[summary.period == "test"].set_index(["portfolio", "method"]).bias
    med_shrink = matrix[matrix.period == "test"].groupby("method").shrinkage.median()
    synthesis = f"""
**本轮最重要的结论是：数值稳定性、矩阵整体误差和组合风险预测的排序并不一致。**
OAS 可作为后续需要可逆矩阵时的首个收缩候选，SCM 保留为风险预测基准。
当前证据不支持宣称 OAS 或任何收缩法在所有收益模型、窗口和指标上稳定胜出。

- **因子目标退化为 baseline。** 主实验选择 α=0，故 FACTOR 与 SCM 完全相同，不应算两个独立优胜者。
  最好的正收缩候选为 K={int(best_positive.k)}、α={best_positive.alpha}，
  验证平均 QLIKE 仅比最优高 {positive_gap:.6f}。因此只能说本次网格未选中正收缩，
  不能断言因子结构没有价值或该微小差异具有统计显著性。
- **LW 对这些实际持仓方向收缩较强。** 测试期 LW/OAS 的收缩强度中位数分别为
  {med_shrink['LW']:.3f}/{med_shrink['OAS']:.3f}。
  等权组合 LW 预测方差平均为 SCM 的 {variance_ratios.loc['EW','LW']:.1%}，
  Bias 从 SCM 的 {test_bias.loc[('EW','SCM')]:.3f} 升至 {test_bias.loc[('EW','LW')]:.3f}；
  这支持“本样本持仓方向的风险预测被压低”的解释，而不是只凭方法名称判断过度收缩。
- **收益模型好坏与风险是否校准是两个问题。** ver7 的 B 收益信号较优，
  但 B 多空组合在五方法下的 Bias 都超过 1，说明不能把较高 IC 当作风险预测可靠的证据。
  OAS 对部分 TOP20 的 Bias 更接近 1，却没有在测试 QLIKE 上普遍胜过 SCM。
- **结论随窗口变化。** 在共同股票池上，60 月测试期 SCM 排名第一，
  120 月则 LW 排名第一；验证期 120 月排名第一的是 QIS。
  这提示窗口与市场阶段会影响排序，不能用 120 月事后最优方法替换主实验事先选定的候选。
- **不确定性仍很大。** 多数测试期配对损失差的区块置信区间跨 0。
  现有结果支持审慎保留候选，不支持“普遍显著优于 baseline”的表述。
"""
    text = f"""# Risk Modeling 实验报告

## 1. 问题、结论与阅读顺序

本项目在 Return Modeling → Risk Modeling → Portfolio Optimization → Evaluation 中负责第二部分。
目标是用相同信息集比较五种协方差估计，并检查结论能否跨 ver7 的 A/B/C/D 收益模型保持稳定。

**验证期按预定规则推荐的两个候选为：{'、'.join(selected)}。**
候选由验证期九个组合的 QLIKE 平均排名决定，而非根据测试结果改选。
测试期每种收缩优于 SCM 的组合数为：{tested}。
如果方法在测试期退化，应如实报告，不将“矩阵更稳定”等同于“预测更准确”。

{synthesis}

先看第 5 节的实际风险预测，再用第 6–8 节的矩阵、模拟和窗口实验解释原因。
全部数值由同一运行脚本生成，CSV 提供更细的逐月记录。

## 2. 为什么选这五种方法

| 方法 | 与课程的关系 | 要验证的问题 |
| --- | --- | --- |
| SCM | L7 样本协方差 baseline | 无结构约束时，高维估计噪声有多大？ |
| LW | L7 第 23 页 | 向平均方差单位阵收缩，是否改善稳定性与预测？ |
| FACTOR | L7 第 24–25 页 | 保留共同因子的目标，能否减少单位阵目标带来的结构偏差？ |
| OAS | 课外具体算法 | 相同目标下，基于高斯假设推导的收缩强度是否有优势？ |
| QIS | L7 第 26 页动机的算法拓展 | 分别修正特征值，是否优于统一线性收缩？ |

OAS 和 QIS 的选择服务于上述对照问题，而不是为了凑“课外方法”。
对角目标收缩不在此次主实验中；这是对原 README 方法列表的有意调整。
L8 用来解释滚动静态模型未显式刻画的风险动态，L9 用来支撑 VaR 的尾部评价。
本次不另外增加 GARCH、EWMA 或完整组合优化，以免混淆结构收缩实验。

## 3. 数据、时点和可复现设置

- 输入：ver7 的 prediction_scores.csv；同源 daily_adj_close_post_20260630.pkl。
- 重建月收益与已发布收益的最大绝对差：{manifest['return_max_difference']:.3g}。
- 月初 m 预测 m 月，历史窗口截止 m−1；ver7 得分的特征滞后保持原设定。
- 主实验每月 100 股、60 个月历史；验证期 2015-01—2020-11（71 月），测试期 2021-01—2025-12（60 月）。
- 2020-12 不计入评分，但可进入随后预测的历史窗口。
- 主实验所有股票历史完整，不插补上市前收益；120 月比较仅使用共同完整子集，每月 {nmin}–{nmax} 股。
- 所有协方差和均值以月度小数收益表示，不做年化；多空组合多头 +1、空头 −1，总杠杆 2。
- Python：{manifest['python_executable']}；依赖版本见 outputs/run_manifest.json。
- 种子 4020；数值线程固定为 1，模拟每个结构、分布、窗口重复 {manifest['simulation_repetitions']} 次。

沿用上游月末最后有效价格、停牌前向填充、末次交易后的缺失约定。
上游使用全样本价格终点判定末次有效价格，年度股票池亦有静态行业口径；
本研究沿用这些已发布结果，不宣称修复了上游所有 point-in-time 问题。

## 4. 公式与实现思考

### 4.1 统一比较口径

历史去均值矩阵为 X，样本协方差 S=X'X/(T−1)。所有方法使用相同训练窗。
sklearn 的 LW/OAS 原生使用 T 分母，输出乘 T/(T−1)，使五方法处于共同尺度；
其原生自动收缩系数保留不变。这是明确的尺度调整，不声称等同于另一套重新推导的无偏收缩公式。

SCM 不加对角 jitter。60 月去均值后秩最多 59，故 100 维 SCM 必然奇异。
报告原始秩和条件数；奇异记为无穷，不利用修补后的条件数宣称 baseline 稳定。
固定组合的 w'Σw 仍可以为正，因此不需要求逆就能比较风险预测。

### 4.2 LW 与 OAS：相同目标，不同强度

两者都采用 Σ̂=(1−α)S+α·tr(S)/N·I。
LW 通过估计采样误差选择强度；OAS 利用高斯假设近似不可观测的 oracle 强度。
它们都不是“真实协方差已知”的 oracle，实际收益厚尾可能削弱 OAS 的优势。
实现使用 sklearn {manifest['packages']['scikit-learn']} 接口；该库 OAS 相对论文含有忽略 2/p 项的简化，报告采用库实现而非声称逐项复刻原式。

### 4.3 PCA 因子目标：保留共同波动

取 S 的前 K 个主成分，F=U_KΛ_KU_K'+diag(S−U_KΛ_KU_K')，
再令 Σ̂=(1−α)S+αF。这个目标保留样本个股方差，压缩残差之间的相关性。
PCA 仅从当前历史窗口提取，因子是统计成分，不直接命名为市场、价值等经济因子。
不用 FF5/HXZ 的原因是现有文件只到 2024-09，不能覆盖完整测试期。

验证网格 K∈{{1,3,5}}、α∈{{0,.25,.5,.75,1}}，按九组合平均 QLIKE 选择。
主实验冻结结果：**K={params['k']}，α={params['alpha']}**。
测试期不重新选择这两个参数，但每月仍用当时历史重估因子和协方差。
验证期指标属于调参后的表现，不能当作独立泛化证据。

### 4.4 QIS：按特征值修正噪声

QIS 保留样本特征向量，对逆特征值进行非线性收缩再还原协方差。
移植作者公开 QIS.m，使用 n=T−1、作者默认带宽、N>n 的零特征值分支，并保留迹。
它的改善依赖高维近似及样本结构，不意味着能适应所有制度变化或极端收益。

## 5. 风险预测实证结果

### 5.1 共同测试组合与损失

九个组合包括全池等权，以及 A/B/C/D 各自的 TOP20 等权和 TOP20−BOTTOM20 多空。
所有风险方法使用同一组权重；并列得分按股票代码排序。
A/C 的 raw score 和 B/D 的 rank score 均只用于选股排序，不能把 rank score 当作收益均值。

各方法统一用历史均值 μ̂，预测方差 v=w'Σ̂w，误差 e=w'(r−μ̂)。
月度实际条件方差不可观测，因此使用 e² 作为有噪声的代理：
QLIKE=log(v)+e²/v；MSE=mean((v−e²)²)，RMSE=√MSE。
历史均值估计误差也会进入代理损失，故这不是纯粹可观测的条件协方差真值。
Bias=std(e/√v, ddof=1)，目标 1；另输出标准化误差均值检查均值偏差。

### 5.2 方法排序

每个组合分别排名后再平均，九个组合等权。主实验所有方法使用相同月份。
验证期同分时优先 |Bias−1| 较小者，再按预设简单程度排序。

{markdown_table(result)}

![方法排名](outputs/figures/method_ranks.png)

### 5.3 测试期校准与跨模型稳定性

{markdown_table(bias.reset_index())}

Bias>1 表示实现误差相对预测波动偏大，Bias<1 表示预测波动相对偏大。
不以低条件数替代该检验；也不把较小 QLIKE 自动解释为 VaR 尾部预测更准确。

{markdown_table(annual_rank)}

年度排名用于检查平均改善是否集中在少数年份，不按年份事后选择方法。

![相对损失](outputs/figures/cumulative_qlike.png)

### 5.4 配对不确定性

对每月 QLIKE 差值使用 6 个月循环区块 bootstrap，重复 1000 次，保留时间相关性。
以下平均差只用于汇总九个组合；置信区间在各组合内分别计算，不将相关组合当作独立样本。
negative_ci_count 为 95% 区间完全低于 0 的组合数；未作多重检验校正，属于探索性证据。
验证期区间未计入调参选择的不确定性；测试期亦保留历史诊断定位。

{markdown_table(intervals)}

## 6. 矩阵质量与机制证据

{markdown_table(diag)}

实证 Frobenius proxy 使用 Σ̂ 与下一月 ee' 的差异。
表中 mean_proxy_squared_loss 除以 N²，使不同股票数时尺度更容易比较；
它包含实现噪声和均值误差，不能称为相对真实协方差的估计误差。
同时输出未标准化 Frobenius norm 及平方损失以便复核。

![特征值与校准](outputs/figures/spectrum_bias.png)

解释应结合三条证据：
1. 小特征值和秩是否改善，验证数值稳定性；
2. QLIKE/Bias 是否改善，验证预测价值；
3. 因子目标、OAS、QIS 的优势是否随样本量、协方差结构和厚尾变化，验证机制边界。
“收缩降低噪声”是理论动机，不能只根据一张条件数图得出实证结论。

测试期各组合预测方差相对 SCM 的逐月比值均值如下。收缩可提高小特征值，
同时降低某些持仓方向的方差；因此“矩阵变得可逆”和“预测风险变大”不是一回事。

{markdown_table(variance_ratios.reset_index())}

本实验的组合权重不依赖协方差求逆，所以 SCM 的奇异性不会直接阻止评价。
这些结果不能外推为“SCM 更适合无约束均值方差优化”；后者需要单独验证权重极端性、换手和风险。

## 7. 已知真值的模拟

100 维，T=60/120；真协方差为等方差独立、异方差独立、三因子三种结构。
每种结构分别生成高斯和 t5 椭圆样本，t5 用 √(3/χ²₅) 径向缩放以保持相同真协方差。
每次五方法共享同一数据；Frobenius 真值损失为 ||Σ̂−Σ||F/||Σ||F，并另存平方版本。
因子模型固定 K=3、α=.5，不用真值调参，也不与实证的验证期最优设置混称。

下面列出每种情形平均相对平方损失最低的方法；完整均值和标准误见 simulation_summary.csv。
单个最低均值不代表统计显著优势。

{markdown_table(sim_winners)}

模拟中，等方差高斯情形的 OAS 平均误差最低，三因子高斯情形的 QIS 较优；
t5 情形中 LW 在这三种结构及两个窗口下均取得最低平均平方误差。
这些结果支持 OAS 的分布假设和 QIS 的谱调整动机，也显示 LW 的实证预测劣势
并不等于其静态矩阵估计能力差。这里比较的是静态已知真值 Frobenius 损失，
实证比较的是时变市场中持仓方向的下一月预测，两个任务不能混同。

![模拟结果](outputs/figures/simulation.png)

## 8. 窗口稳健性

逐月先取具备 120 月完整历史的股票子集，再在相同子集上比较 60/120 月。
两种窗口分别仅在验证期调参，参数与有效股票数均保存。
这样可在共同股票池内研究窗口影响；它与主实验的差异仍含股票池变化，不能直接归因于窗口。
收益预测仍使用原 ver7 得分，只在共同子集内重新排序选取 20 只。

{markdown_table(robust_ranks)}

## 9. VaR 与课程 L8/L9 的联系

正态损失 VaR_c=−μ̂_p+z_c√v；当实际损失 −r_p 大于 VaR 时记一次突破。
这同时检验均值、方差和正态分布假设，不能把所有失败归因于协方差方法。
95% 报告 Kupiec 无条件覆盖检验；99% 在 60 月中期望突破仅 0.6 次，只作描述。
Kupiec 是渐近检验，小样本解释需谨慎；本实验没有声称完成尾部独立性或 EVT 检验。

{markdown_table(tail)}

L8 的后续方向是给表现较好的结构模型加入动态波动缩放，但需要独立设计验证实验；
若厚尾或波动聚集导致尾部失败，L9 提示可考虑经验分位数、ES 或尾部模型。
这些是结果解释和后续建议，不属于本轮已实现方法。

## 10. 下游接口、局限与复现

运行入口：run_risk.py；交互入口：00_risk_modeling.ipynb；依赖见 requirements.txt。
outputs/covariances/YYYY-MM.npz 保存五方法矩阵、assets、month、cutoff、mean、
window、factor_k、factor_alpha。下游必须按照 assets 顺序对齐权重，不能假设每年股票相同。
estimate_covariance(returns_window, method, params) 返回矩阵和诊断；输入为 T×N 有限月收益。
当前输出是风险预测与诊断，不包含完整交易成本或优化组合回测。

ver7 已反复查看 2021–2025 测试期，所以本报告将其视为历史样本外诊断，
不能重新称作从未参与研究过程的最终 holdout。未来验证应预先冻结选择规则并使用新增数据。
股票池和价格处理继承上游约定；月度 e² 非真实条件方差；模拟的结构也不等于真实市场。

## 参考资料

- 课程：L7 样本协方差、线性收缩、因子目标、Bias Statistic；L8 风险动态；L9 尾部风险。
- Chen et al. (2010), [Shrinkage Algorithms for MMSE Covariance Estimation](https://arxiv.org/abs/0907.4698)。
- Ledoit & Wolf, [Quadratic shrinkage for large covariance matrices](https://www.econ.uzh.ch/dam/jcr%3A27e9ffa4-578e-4d6f-84d9-7707c98cedb0/bernoulli_2022.pdf)。
- [QIS 作者实现及许可证](https://github.com/oledoit/covShrinkage/blob/main/QIS.m)。
- [sklearn OAS 实现说明](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.OAS.html)。
"""
    (ROOT/"REPORT.md").write_text(text, encoding="utf-8")
    readme = f"""# Risk Modeling ver1

比较 SCM baseline、课内 LW/因子目标收缩、拓展 OAS/QIS，衔接 ver7 的 A/B/C/D。
主实验：100 股、60 月滚动历史；验证期 2015-01—2020-11，测试期 2021-01—2025-12。

## 主要结论

1. **验证期候选：{'、'.join(selected)}**，按验证期规则选出。
2. **测试期表现**：固定组合上 SCM 整体更好，因子模型 α=0 退化为 SCM；没有发现跨窗口稳定胜出的收缩法。
3. **后续使用**：OAS 作为可逆矩阵候选保留，不能宣称其预测全面胜出。详细方法、结果及限制见 [REPORT.md](REPORT.md)。

## 运行

在已安装项目依赖的 Python 环境中，从 `Final_Project` 目录执行：

```powershell
python .\\Risk_modeling_ver1\\run_risk.py
```

也可打开 [00_risk_modeling.ipynb](00_risk_modeling.ipynb) 查看已有结果，或选用同一 Python 环境顺序执行。
已验证的解释器和依赖版本见 [outputs/run_manifest.json](outputs/run_manifest.json)。

输入使用同级 `CUHKSZ_Course_Data/` 和 `Return_modeling_ver7/prediction_scores.csv`，请保持目录关系。
脚本内部按代码位置定位输入和输出；完整运行会更新 `outputs/`、README 和 REPORT。

## 文件说明

| 文件或目录 | 内容 |
|---|---|
| [00_risk_modeling.ipynb](00_risk_modeling.ipynb) | 已有结果的交互展示与读取示例 |
| [run_risk.py](run_risk.py) | 完整实验入口；`--report-only` 可根据已有结果更新图表、文档和运行记录 |
| [src/](src/) | 配置、数据、五种协方差估计器、评价、模拟和图表报告模块 |
| `src/__pycache__/` | 保留的 Python 字节码缓存 |
| [REPORT.md](REPORT.md) | 实验目标、方法、过程、结果解释与局限 |
| [AGENTS.md](AGENTS.md) | 项目约定与维护说明 |
| [QIS_LICENSE.txt](QIS_LICENSE.txt) | QIS 实现的许可证 |
| [outputs/](outputs/) | 全部实验结果，具体内容如下 |

## 结果输出位置

全部保存在本项目的 `outputs/` 中：

| 文件或目录 | 内容 |
|---|---|
| `summary.csv`、`method_ranks.csv` | 九组合验证/测试期风险预测汇总及方法排名 |
| `yearly_summary.csv` | 逐年风险预测汇总 |
| `forecasts.csv`、`matrix_diagnostics.csv` | 逐月预测与协方差矩阵诊断 |
| `last_spectrum.csv`、`variance_ratio_vs_scm.csv` | 最后一期特征值谱及相对 SCM 的方差比 |
| `factor_grid.csv`、`paired_delta_qlike.csv` | 因子模型验证网格及配对区块 bootstrap 结果 |
| `robust_summary.csv`、`robust_method_ranks.csv` | 共同股票池下 60/120 月窗口的汇总及排名 |
| `robust_forecasts.csv`、`robust_matrix_diagnostics.csv` | 稳健性分析的逐月预测与矩阵诊断 |
| `robust_factor_grid.csv`、`robust_coverage.csv` | 稳健性分析的验证网格及共同股票池覆盖情况 |
| `simulation_raw.csv`、`simulation_summary.csv` | 已知真值模拟的逐次结果及汇总 |
| `figures/` | 方法排名、累计 QLIKE、特征值与校准、模拟结果四组图 |
| `covariances/` | 带资产顺序的逐月协方差矩阵，供后续组合优化使用 |
| `run_manifest.json` | 实验生成时的环境、参数、数据对齐、输入与源码校验和及运行设置 |

`covariances/YYYY-MM.npz` 是后续组合优化的主要输入，读取方式见 Notebook 和 REPORT。

原 Diagonal Target 方法由 QIS 替换。SCM 保留奇异性，不加 jitter。
rank score 只用于组合排序，不作为收益均值。完整论证和课程对应见报告。
"""
    (ROOT/"README.md").write_text(readme, encoding="utf-8")
