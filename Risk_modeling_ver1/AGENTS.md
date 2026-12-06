# Risk Modeling

## Overiview

**Introduction:** 本项目在 Return Modeling → Risk Modeling → Portfolio Optimization → Evaluation 中负责第二部分。

**Target:** 用相同信息集来比较五种协方差估计，并检查结论能否在跨不同的收益模型时仍保持稳定。 

## Pipeline

## Settings

**Data:** 100 个股票，60 个月滚动历史，训练期 120个月，验证期 2015-01—2020-11，测试期 2021-01—2025-12。

## Output Required:

**README.md:** 描述各类各类文件夹、文件、回测结果等，说明主要内容和使用方法。

**REPORT.md:** 报告实验目标、方法、过程、结果及需注意的事项。方法：假设-简单演绎-预计结果-风险挑战；过程：讲清楚来龙去脉，前因后果。

**各类代码文件：** 命名上需要符合文件命名规范

## Tips
**Style Guide:** 代码风格不要乱、不要防御性编程，尽量简洁，注重实现；用于冒烟测试的文件，如果对复现没有帮助，应该删除；

**PIT原则：** 严防 Look-ahead Bias；核心方法，回测过程不准使用未来函数；
