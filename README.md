# Qwen-14B-SFT

Jigsaw – Agile Community Rules 比赛中，**最接近冠军单模**的 Qwen3-14B 微调版本：冠军配方复现 + compliance 措辞，版本 **v18**。

- Kaggle kernel：`a2019012410/jigsaw-qwen3-14b-champion-baseline`
- 结果（column-averaged AUC，late submission 口径）：**public 0.92002 / private 0.91607**
- 冠军单模 Qwen3-14B 参考线：public 0.9297 / private 0.9239

## 版本对比

| 版本 | 改动 | public | private |
|---|---|---:|---:|
| v16 | 冠军原配方（1,962 行、256 长度、无示例） | 0.91976 | 0.91430 |
| v17 | v16 + 跨规则负例（violation 措辞） | 0.91766 | 0.91182 |
| **v18** | **v16 + compliance 措辞（本仓库）** | **0.92002** | **0.91607** |
| v19 | v18 + 跨规则负例（compliance 措辞） | 0.91396 | 0.91014 |
| 冠军单模 | 冠军公开配方 | 0.9297 | 0.9239 |

v18 是目前所有已提交版本中最高的一版，距冠军单模 private 约 0.0078。此前的个人最好成绩是 DeBERTa 编码器 5 路融合的 0.91282。

## 代码内容

- `A_champion_baseline/notebook.ipynb`：训练 + 2×T4 一卡一进程推理 + 提交文件生成。
- `A_champion_baseline/kernel-metadata.json`：Kaggle kernel 元数据（离线、T4、固定镜像、模型/数据源）。

共同配置：

- 基座 `wowfattie/qwen3-14b-unsloth-bnb-4bit`（4bit），Unsloth QLoRA r=16 / α=32 / all-linear
- 1 epoch，lr 1.5e-4，linear，0 warmup，seed 1001
- 只对 assistant 的 Yes/No 单 token 算 loss
- 提示：`Comment: {body}` / `rule: {rule}`，**提示中不带示例**；训练数据沿用冠军配方（train + test 示例行，去重后再并入一次 test 行，共 1,962 行）
- 措辞：`Yes` = 合规；训练标签按 compliance 翻转，推理后再把 P(合规) 翻回 P(违规)
- 推理：forward-only，末位 logits → Yes/No 词簇 logsumexp；`logits_to_keep=1`、`use_cache=False`、显式 fp16
- 2×T4：单卡训练；推理一卡一进程，driver 合并 `part*.csv`，不用 DDP

## 运行

在 Kaggle 上推送该 kernel（`kernel-metadata.json` 已固定离线镜像与依赖源）：

```bash
# 会新建一个 kernel 版本并运行
kaggle kernels push -p A_champion_baseline

# 查看状态 / 取日志
kaggle kernels status a2019012410/jigsaw-qwen3-14b-champion-baseline
kaggle kernels output a2019012410/jigsaw-qwen3-14b-champion-baseline -p out_A18
```

提交到比赛（code competition 需要同时给 `-k`、`-v` 和 `-f`）：

```bash
kaggle competitions submit -c jigsaw-agile-community-rules \
  -k a2019012410/jigsaw-qwen3-14b-champion-baseline -v <version> \
  -f submission.csv -m "Qwen3-14B champion baseline v18"
```

## 数据与归档

- 比赛数据（Jigsaw 评论与标签）**不包含**在本仓库中；notebook 运行时从 Kaggle 比赛数据源挂载。
- 其余版本（v16/v17/v19、B 线极性增强、DeBERTa 基线）、训练日志、适配器、数据集、规划与复盘文档均已归档到本地工作区的 `old/`，该目录**不纳入 Git**。

## 版本来源说明

v18 的代码由归档前工作区中的 v19 notebook 还原：关闭跨规则负例（`CROSS_RULE_FRAC = 0.0`），保留 compliance 措辞；其余配置不变。v18 的实测日志、v19 原始 notebook 与原始构建脚本都在本地 `old/` 中。
