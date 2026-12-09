# 实验数据

[数据清单](huggingface-manifest.json)记录完整本地数据的 27 个文件、Hugging Face 版本、样本数及 SHA-256。仓库附有以下 18 个文件的实验用副本，各数据集适用原发布方的许可。

| 数据集 | 文件数 | 原作者 | 来源与许可 |
| --- | ---: | --- | --- |
| AI2 ARC（Easy、Challenge） | 6 | Peter Clark 等，Ai2 | [Hugging Face](https://huggingface.co/datasets/allenai/ai2_arc) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| CommonsenseQA | 3 | Alon Talmor、Jonathan Herzig、Nicholas Lourie、Jonathan Berant | [Hugging Face](https://huggingface.co/datasets/tau/commonsense_qa) · [作者许可说明](https://github.com/jonathanherzig/commonsenseqa/issues/5) · [MIT](commonsense_qa/LICENSE-MIT.txt) |
| MedMCQA | 3 | Ankit Pal、Logesh Kumar Umapathi、Maunendra Sankarasubbu | [Hugging Face](https://huggingface.co/datasets/openlifescienceai/medmcqa) · [Apache 2.0](medmcqa/LICENSE-APACHE-2.0.txt) |
| SciQ | 3 | Johannes Welbl、Nelson F. Liu、Matt Gardner | [Hugging Face](https://huggingface.co/datasets/allenai/sciq) · [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/) |
| Financial PhraseBank | 1 | Pekka Malo、Ankur Sinha、Pekka Korhonen、Jyrki Wallenius、Pyry Takala | [Hugging Face](https://huggingface.co/datasets/takala/financial_phrasebank) · [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) |
| Social-i-QA | 2 | Maarten Sap、Hannah Rashkin、Derek Chen、Ronan Le Bras、Yejin Choi | [Hugging Face](https://huggingface.co/datasets/allenai/social_i_qa#licensing-information) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Financial PhraseBank 提取了 `Sentences_AllAgree.txt` 并转码为 UTF-8。Social-i-QA 的训练集和验证集从 Parquet 转成 JSONL。其余已附数据文件保留了清单所列 Hugging Face 下载文件的字节内容。

RACE、QQP 和 SST-2 共 9 个文件由准备脚本从清单指定的上游版本下载。RACE 和 QQP 的发布方说明了研究或非商业使用条款，公开转载授权未确认。Stanford 的 SST-2 数据卡将许可标为未知。[RACE 使用条款](https://huggingface.co/datasets/ehovy/race#licensing-information) · [GLUE 使用说明](https://gluebenchmark.com/faq/) · [Quora 原发布说明](https://tollbit.forbes.com/sites/quora/2017/01/30/data-at-quora-first-quora-dataset-release-question-pairs/) · [Stanford SST-2 数据卡](https://huggingface.co/datasets/stanfordnlp/sst2)

在仓库根目录安装依赖后运行下列命令。脚本会验证已有文件，只下载缺失文件。

```bash
python scripts/prepare_datasets.py
```
