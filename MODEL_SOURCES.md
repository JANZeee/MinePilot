# MinePilot 的模型和算法来源

[项目首页](README.md) · [BibTeX](references.bib) · [实测记录](runs/real-advanced/summary.json)

## 视觉模型

本项目使用 [OpenAI CLIP ViT-B/32](https://github.com/openai/CLIP) 的图像和文本编码器。两者在训练与推理时都保持冻结。图像输入来自扫雷窗口中已经显示的格子，文本输入为各类格子的描述。编码和分词见 [clip.py](minepilot/clip.py)。

| 文件 | 来源与用途 | SHA-256 |
| --- | --- | --- |
| `open_clip_model.safetensors` | [timm 发布的 OpenCLIP 格式权重](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/a6f597a30f7b82c51704746581f9a4e41421e878)，真机识别和视觉适配时加载 | `e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31` |
| [BPE 词表](assets/bpe_simple_vocab_16e6.txt.gz) | [OpenAI CLIP 原始词表](https://github.com/openai/CLIP/blob/main/clip/bpe_simple_vocab_16e6.txt.gz)，用于编码文本提示 | `924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a` |

权重固定为修订版 `a6f597a30f7b82c51704746581f9a4e41421e878`。[该版本的模型卡](https://huggingface.co/timm/vit_base_patch32_clip_224.openai/blob/a6f597a30f7b82c51704746581f9a4e41421e878/README.md) 标注 Apache-2.0。仓库省略主干权重，运行 `.venv/bin/python -m minepilot.clip --fetch` 可下载或校验本地文件。仓库随词表保留 [OpenAI 的 MIT 许可](assets/LICENSE-CLIP.txt)。

## 在本项目中训练的部分

| 文件 | 训练数据与方法 |
| --- | --- |
| [vision.npz](weights/vision.npz) | [视觉模块](minepilot/vision.py) 从 CLIP 文本原型出发，用[真实格子截图样本](assets/observations.npz)做亮度增强，以岭回归拟合分类头的残差。 |
| [pretrained.npz](weights/pretrained.npz) | [策略模块](minepilot/policy.py) 从零开始，按初级、中级、高级依次训练 3,500、2,000、1,800 局，累计更新 7,300 次。 |
| [policy.npz](weights/policy.npz) | 接着在真实游戏中[在线训练 40 局](runs/live-learn/summary.json)，累计更新 7,340 次。这是独立评估和真机推理的默认策略。 |

[约束求解器](minepilot/solver.py) 根据可见数字和旗帜推断安全格与风险。策略依据这些结果和视觉特征，在首步、安全操作、猜测三个阶段分别学习 23 个权重。REINFORCE 按一局的折扣回报和分阶段基线估计梯度，Adam 更新这 69 个参数。模拟训练使用保存的视觉特征。

## 相关论文

- Radford 等，2021 年。[Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html)，介绍 CLIP 的图文对齐方法。
- Williams，1992 年。[Simple statistical gradient-following algorithms for connectionist reinforcement learning](https://link.springer.com/article/10.1007/BF00992696)，提出 REINFORCE。
- Kingma 和 Ba，2014 年。[Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)，介绍策略更新使用的优化算法。
