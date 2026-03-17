# DeepCTR 多目标离线评测报告（2026-03-04）

## 评测配置
- 脚本：`examples/run_mtl_3targets_benchmark.py`
- 数据：`examples/census-income.sample`
- 模型：`PLESFM`、`MMOE`、`PLE`
- 目标：`ctr`、`ctcvr_duration`、`ctcvr_retention`
- 训练轮次：`epochs=3`
- 评估指标：`AUC`、`LogLoss`

## 评测结果

| Model | Target | AUC | LogLoss |
|---|---|---:|---:|
| PLESFM | ctr | 0.0921 | 0.5930 |
| PLESFM | ctcvr_duration | NaN | 0.2153 |
| PLESFM | ctcvr_retention | NaN | 0.1999 |
| MMOE | ctr | 0.2632 | 0.6802 |
| MMOE | ctcvr_duration | NaN | 0.6137 |
| MMOE | ctcvr_retention | NaN | 0.6220 |
| PLE | ctr | 0.3026 | 0.5507 |
| PLE | ctcvr_duration | NaN | 0.5274 |
| PLE | ctcvr_retention | NaN | 0.5048 |

## 结果说明
- `ctcvr_duration` 和 `ctcvr_retention` 在测试集中出现单类标签（几乎全 0），因此 AUC 不可定义，显示 `NaN`。
- 当前样例数据适合验证训练链路和模型可运行性，不适合做最终模型优劣结论。
- 仅看 `ctr`：本次实验中 `PLE` 的 AUC/LogLoss 最优，`MMOE` 次之，`PLESFM` 最低。

## 后续建议
- 在真实业务多目标数据（如 Ali-CCP / KuaiRand）上复跑。
- 增加样本量和分层切分，确保 `ctcvr_*` 在验证集和测试集同时包含正负样本。
- 输出更多指标：`PR-AUC`、`Calibration`、`Group AUC`，便于做线上目标映射。
