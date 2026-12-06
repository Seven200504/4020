# Risk Modeling ver1

比较 SCM baseline、课内 LW/因子目标收缩、拓展 OAS/QIS，衔接 ver7 的 A/B/C/D。
主实验：100 股、60 月滚动历史；验证期 2015-01—2020-11，测试期 2021-01—2025-12。

## 主要结论

1. **验证期候选：OAS、SCM**，按验证期规则选出。
2. **测试期表现**：固定组合上 SCM 整体更好，因子模型 α=0 退化为 SCM；没有发现跨窗口稳定胜出的收缩法。
3. **后续使用**：OAS 作为可逆矩阵候选保留，不能宣称其预测全面胜出。详细方法、结果及限制见 [REPORT.md](REPORT.md)。

## 运行

在已安装项目依赖的 Python 环境中，从 `Final_Project` 目录执行：

```powershell
python .\Risk_modeling_ver1\run_risk.py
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
