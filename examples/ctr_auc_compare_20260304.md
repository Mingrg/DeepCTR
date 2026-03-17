# CTR 单目标离线对比（同一数据集）

## 评测设置
- 数据集：`examples/census-income.sample`
- 目标：仅 `CTR`
- 模型：`MMOE` / `PLE` / `AutoInt` / `DCN` / `DeepFM`
- 训练轮次：`epochs=5`
- 说明：`MMOE` 和 `PLE` 为多任务结构，评测时增加一个同标签辅助任务 `aux_ctr`，最终只统计主任务 `ctr` 的 AUC。

## 结果（按 AUC 排序）

| Rank | Model | AUC | LogLoss |
|---|---|---:|---:|
| 1 | DeepFM | 0.697368 | 0.518595 |
| 2 | DCN | 0.552632 | 0.412746 |
| 3 | AutoInt | 0.381579 | 0.326892 |
| 4 | PLE | 0.355263 | 0.476033 |
| 5 | MMOE | 0.223684 | 0.477580 |
