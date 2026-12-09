# ICL · 跨任务上下文学习实验

这个项目研究低资源文本分类和多项选择问答中的跨任务示例选择。它从源任务检索候选示例，在相同候选预算下比较静态检索、奖励贪心、奖励 Beam Search 和 PPO，再用独立评估模型计算闭集标签概率。

## 快速开始

需要 Python 3.11 或 3.12。数据和模型路径以项目目录为基准。

```bash
git clone https://github.com/lowcurry/ICL.git
cd ICL
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# 准备数据并检查 SciQ 的划分，无需模型权重
python scripts/prepare_datasets.py
python rl_similarity_test.py --data-only --target sciq
```

仓库的 [`datasets/` 目录](datasets/) 提供 18 个数据文件及其许可说明。准备脚本按[数据来源与 SHA-256 清单](configs/datasets-manifest.json)校验已有文件，并从 Hugging Face 的固定版本补齐 RACE、QQP 和 SST-2。默认评估任务为 ARC-Challenge、Financial PhraseBank、MedMCQA、SciQ 和 Social-i-QA。

## 本地模型

| 用途 | 默认目录 | Hugging Face |
| --- | --- | --- |
| 最终评估 | `models/llama-2-7b` | [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf) |
| PPO 和奖励搜索 | `models/llama-3.2-1b` | [Llama 3.2 1B](https://huggingface.co/meta-llama/Llama-3.2-1B) |
| 密集和混合检索 | `models/all-MiniLM-L6-v2` | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |

Llama 权重需要先在对应页面获得访问权限，再用已登录的 Hugging Face CLI 下载。

```bash
hf download meta-llama/Llama-2-7b-hf --local-dir models/llama-2-7b --include '*.json' '*.safetensors' 'tokenizer.model' 'LICENSE.txt' 'USE_POLICY.md'
hf download meta-llama/Llama-3.2-1B --local-dir models/llama-3.2-1b --include '*.json' '*.safetensors' 'LICENSE.txt' 'USE_POLICY.md'
```

纯 TF-IDF 对照只加载评估模型。可用 `--model`、`--reward-model` 和 `--embedding-model` 指定本地 Hugging Face 模型目录。默认依次尝试 CUDA、MPS、CPU。为了复现实验，应记录实际使用的权重版本和设备。

## 运行实验

先在小样本上验证流程，再运行完整对照。

```bash
python rl_similarity_test.py --target sciq --selection-mode tfidf_topk \
  --k 4 --target-pool-size 32 --max-candidates 10

python cross_icl_test.py --suite configs/ablations.yaml --target sciq
python cross_icl_test.py --suite configs/ablations.yaml
python -m unittest discover -s tests -v
```

完整消融包含 5 个目标数据集、11 种方法和 5 个随机种子，共 275 组。Beam Search 会反复调用奖励模型，完整配置在 Mac 上耗时较长。显存或统一内存紧张时，可先用 `--scoring-batch-size 1` 试跑。其他实验配置包括[标注预算](configs/low-resource.yaml)、[检索策略](configs/retrieval.yaml)、[PPO 训练](configs/training.yaml)、[概率校准](configs/calibration.yaml)和[示例数量](configs/shots.yaml)。

## 输出与实验口径

- `summary.json` 记录模型、配置、样本 ID、准确率、Macro-F1、NLL、Brier Score 和 ECE。
- `predictions.csv` 保存逐题预测、选择的示例、标签概率和模型调用量。
- `suite-summary.json` 汇总多个种子的结果及按样本 ID 配对的准确率差值和 95% bootstrap 区间。

结果默认写入 `summary/`。[已归档的本地实验结果](summary/)包括历史 Llama 2 结果表、Qwen 小样本试跑和完整 Qwen 实验中止前的日志。用 `--save-training-artifacts` 保存最佳策略和训练日志，用 `--checkpoint 路径 --rl-episodes 0` 评估已有策略。分割规则、标签预算、奖励函数和结果解读见[实验说明](EXPERIMENTS.md)。

实现主要位于 `icl/`。检索、标签评分、搜索与 PPO 分别在 `retrieval.py`、`scoring.py`、`selection.py` 和 `ppo.py` 中。模型权重由原发布方提供。
