# 本地实验结果

| 记录 | 内容 |
| --- | --- |
| [历史 Llama 2 实验表](historical/%E6%95%B0%E6%8D%AE.docx) | Llama 2 7B 和 13B 的 1-shot、4-shot 准确率，以及 7B 的最大标签概率、概率间隔、预测熵和消融表。 |
| [Qwen 试跑指标](pilot/20261208T145248-b8f23016/summary.json) · [逐条预测](pilot/20261208T145248-b8f23016/predictions.csv) | Qwen3-8B-Base 负责评估，Qwen3-1.7B-Base 负责奖励评分。在 Financial PhraseBank 上运行了 1 个训练回合，以 2-shot 评估 2 条样本。 |
| [完整 Qwen 实验日志](full-qwen/console.log) | 运行在 ARC-Challenge 的首组实验期间中止，留存了启动日志。完整消融的汇总指标尚未生成。 |

历史 Llama 2 表使用原实验的模型名称，表中未记录当时的数据集 revision。[数据集版本表](../datasets/README.md#数据集版本)适用于当前项目的复现数据。

公开副本去掉了 Word 编辑者元数据，并将指标和日志中的电脑绝对路径改为相对路径。结果数值和逐条预测保持原样。
