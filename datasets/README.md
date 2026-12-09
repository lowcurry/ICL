# 实验数据

## 数据集版本

当前项目按 Hugging Face 的 Git 提交锁定数据版本。表中的短 SHA 链接到对应的完整提交。[数据清单](huggingface-manifest.json)记录全部 27 个文件的完整 SHA、下载地址、样本数及 SHA-256。

| 数据集 | Hugging Face 仓库 | 数据配置或版本 | 固定 revision |
| --- | --- | --- | --- |
| AI2 ARC | `allenai/ai2_arc` | `ARC-Easy`、`ARC-Challenge` | [`210d026f`](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) |
| CommonsenseQA | `tau/commonsense_qa` | 默认配置 | [`94630fe3`](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155) |
| MedMCQA | `openlifescienceai/medmcqa` | 默认配置 | [`91c6572c`](https://huggingface.co/datasets/openlifescienceai/medmcqa/tree/91c6572c454088bf71b679ad90aa8dffcd0d5868) |
| SciQ | `allenai/sciq` | 默认配置 | [`2c94ad3e`](https://huggingface.co/datasets/allenai/sciq/tree/2c94ad3e1aafab77146f384e23536f97a4849815) |
| Financial PhraseBank | `takala/financial_phrasebank` | v1.0 的 `sentences_allagree` 子集 | [`8d3fe0c3`](https://huggingface.co/datasets/takala/financial_phrasebank/tree/8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964) |
| Social-i-QA | `allenai/social_i_qa` | 默认配置的训练集、验证集 | [`537a2ec8`](https://huggingface.co/datasets/allenai/social_i_qa/tree/537a2ec8ec565adc0b70b70752893e59e024df26) |
| RACE | `ehovy/race` | `all` | [`2fec9fd8`](https://huggingface.co/datasets/ehovy/race/tree/2fec9fd81f1dc971569a9b729c43f2f0e6436637) |
| QQP | `nyu-mll/glue` | `qqp` | [`bcdcba79`](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp) |
| SST-2 | `nyu-mll/glue` | `sst2` | [`bcdcba79`](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2) |

## 文件下载与许可

仓库附有以下 18 个文件的实验用副本，各数据集适用原发布方的许可。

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
