# E0.5

**Scalable World-Action Modeling on 3D Foundation Models through Future Geometry Prediction and Backbone Mixtures**

**基于未来几何预测与骨干混合的可扩展三维基础世界—动作模型**

**X-Era AI Lab**

[论文](https://arxiv.org/pdf/2610.36011) · [项目主页](https://www.x-era.ai/e05/index.html)

[English](README.md) | 简体中文

本仓库是 **E0.5** 的官方实现。E0.5 以三维基础模型为核心，在统一的几何表示上进行机器人世界建模与动作预测，联合预测机器人动作与未来三维几何，并通过 **Mixture-of-Geometry（MoG）**——按动作去噪噪声水平进行确定性硬路由的双三维基础骨干混合架构（`K=2`），在共享单一 ActionDiT 解码器的前提下扩展几何表示容量。

本仓库同时提供 **E0.5 MoG（`K=2`）**（核心模型实现、真机纯深度监督训练模板与独立推理流程）以及 **E0.5（`K=1`）**（v1 训练、推理与 RoboTwin 评测流程）。已公开的 v1 资源包括 RoboTwin `K=1` 策略权重、处理后的 RoboTwin 训练数据以及具身预训练 VGGT 骨干权重。Python 包与配置入口统一位于 `e05`。

## 研究团队

[E0.5 论文](https://arxiv.org/abs/2610.36011)署名为 **X-Era AI Lab Team**，以下作者名单与公开论文的顺序一致：

Jianhao Lai, Zhihao Zhan, Zhiquan Liao, Qichang Li, Shubin Chen, Zhiyuan Liu, Hongsen Lei, Jianman Lin, Xiaoxin Lin, Ke Gong, Baiyue Gu, Shiming Chen, Junlin He, Longqi Yang, Junrong Xiao, Haolin Luo, Xiaojuan Su, Jianfeng Li, Yu Luo, Xu Sun, Likui Zhang, [Jusheng Zhang](https://github.com/jushengzhang), Qinhan Lyu, Tianshui Chen, Liang Lin, Guangrun Wang.

## 模型概览

| 组成 | E0.5 MoG（`K=2`，真机 / 通用） | E0.5（`K=1`，RoboTwin v1 发布） |
|---|---|---|
| 公开接口 / Hydra 目标 | `E05MoG`, `create_e05_mog`（`e05.create_e05_mog`） | `E05`, `create_e05`（`e05.create_e05`） |
| 路由机制 | 按 $\sigma = 5/6$（$s=5$）确定性硬路由，阶段内复用几何 K/V Cache | 单骨干（`K=1`） |
| 视觉观测 | 可配置多路 RGB 相机（如头部 + 双腕，`224×288`） | 三路相机：`cam_high`、`cam_left_wrist`、`cam_right_wrist` |
| 语言输入 | 冻结 T5 文本特征 | 冻结 T5 文本特征 |
| 机器人状态与动作 | 可配置（如 Piper 14 维 / Zerith H1 23 维 → 32 步动作块） | 14 维状态 → `32 × 14` 动作序列 |
| 辅助几何目标 | 真机使用当前 + 未来深度（DA3，偏移 32 帧） | 偏移 32 帧的未来三维几何 |
| 训练初始化 | 公开 VGGT-Omega（`K=2` 独立专家；无需具身数据预训练） | RoboTwin：公开 VGGT-Omega；真机（v1）：具身预训练 VGGT |

几何真值仅用于训练时的重建损失，不是推理输入。公开 Python 接口为：

```python
from e05 import E05, E05MoG, create_e05, create_e05_mog
```

Hydra 配置使用 `e05.create_e05_mog`（`K=2`）与 `e05.create_e05`（`K=1`）；RoboTwin v1 评测使用 `task=e05` 和 `e05_policy`。实现与共享组件统一位于 `src/e05/`，加载器同时兼容新版 `e05`/`e05_mog` 格式与原始发布权重。详见[命名说明](docs/NAMING.md)和[模型卡](docs/MODEL_CARD.md)。

## 安装

在仓库根目录执行：

```bash
bash scripts/setup_env.sh
source scripts/env.sh
python scripts/check_env.py
python scripts/download_components.py
```

安装脚本在 `.envs/e05` 创建独立 Conda 环境。提供的环境检查面向具有 8 张可见 CUDA GPU 的 Linux 节点；独立模型推理使用单张 GPU。运行需要兼容的 NVIDIA 驱动和 CUDA Toolkit，RoboTwin 评测还需要 Vulkan 渲染支持。

依赖版本记录在 `requirements.lock.txt` 和 `environment.conda.lock.txt`。每次打开新的 shell 后，请先执行 `source scripts/env.sh`，以配置模块导入路径和项目内缓存。组件下载脚本根据[记录的摘要](configs/resources/component_manifest.json)校验公开 VGGT 初始化权重、文本编码器及 tokenizer；该脚本**不会**下载训练完成的 e05 109k checkpoint、具身预训练 VGGT checkpoint 或处理好的训练数据。

环境检查和仿真配置详见[安装说明](docs/INSTALL.md)。独立 checkout 中发现的安装问题、修复和验证范围记录在[独立复现说明](docs/INDEPENDENT_REPRODUCTION.md)。

## 数据与权重

根据需要运行的流程准备资源：

| 流程 | 所需资源 |
|---|---|
| RoboTwin 训练 | 处理好的 LeRobot 数据、重建缓存、文本 embedding 与 mask、归一化统计，以及公开 VGGT 初始化权重 |
| 真机训练 | 对应任务的处理后数据与统计、文本组件，以及 e05 具身预训练 VGGT 权重 |
| 独立推理 | 训练完成的 e05 checkpoint、对应归一化统计、文本组件，以及输入观测 |
| RoboTwin 评测 | 训练完成的 e05 checkpoint、对应归一化统计、文本组件，以及兼容的仿真资产 |

默认本地目录布局如下：

```text
data/
├── dataset_stats.json
├── robotwin_clean_xera_v21/
│   ├── data/
│   ├── meta/
│   └── videos/
├── reconstruction_cache/
│   ├── manifest.json
│   └── shards/
└── text_embeds_cache/robotwin/
    ├── manifest.json
    └── shards/
checkpoints/
├── release/
│   ├── step_109000.pt
│   └── dataset_stats.json
├── embodied-vggt/
│   └── e05_embodied_vggt_step_260000.pt
└── ...                         # 下载脚本放置的公开组件
third_party/RoboTwin/assets/    # 仿真评测所需资产
```

请使用与 checkpoint 对应的归一化统计。RoboTwin 参考训练数据包含 50 个机器人任务、2,500 个 episodes、549,787 帧，元信息标注为 15 FPS。请保留原有帧索引和缓存对应关系；本仓库不提供原始数据采集或标签重新生成流程。

参考数据准备完成后，可执行完整校验：

```bash
python scripts/validate_data.py --data-root ./data --full
```

如果数据位于其他路径，将 `E05_DATA_ROOT` 设置为包含 `dataset_stats.json` 及上述三个数据/缓存目录的根目录，并将该目录传入 `--data-root`。校验脚本检查的是参考数据集的完整覆盖关系。数据格式和来源详见[数据卡](docs/DATA_CARD.md)。

109k checkpoint 是原 70-epoch 训练预算中的中间权重，其状态记录为 epoch 50。权重标识见[模型卡](docs/MODEL_CARD.md)。开源 checkpoint 资源列于下表；运行相应流程前，需要先取得所需权重与数据。

| Checkpoint 资源 | 用途 |
|---|---|
| `release/step_109000.pt` | 完整 RoboTwin e05 模型，用于推理和评测 |
| `embodied-vggt/e05_embodied_vggt_step_260000.pt` | 用于真机训练的具身预训练 VGGT，从 step-260000 的 e05 完整模型中提取 |

上述路径均相对于 `checkpoints/`。具身预训练权重包含 aggregator、语言 projector、camera head 和 dense head，不包含 action expert、bridge 或 proprio encoder。摘要、来源和加载方式见 [checkpoint 资源清单](configs/resources/checkpoint_manifest.json)和[权重说明](docs/CHECKPOINTS.md)。权重作为独立 checkpoint 资源提供，不作为二进制文件提交至 Git；公开下载入口见下方。

### 下载已发布资源

- [RoboTwin 109k 完整策略](https://huggingface.co/X-EraAI/e05-robotwin)
- [具身预训练 VGGT](https://huggingface.co/X-EraAI/e05-embodied-vggt)
- [处理后的 RoboTwin 数据](https://huggingface.co/datasets/X-EraAI/e05-robotwin-data)

按所需流程选择下载。RoboTwin 训练仍从公开 VGGT 初始化；109k 用于推理和评测，具身预训练 VGGT 用于真机训练。处理后数据约 378 GiB；下载和安装副本并存时需要两份数据空间及解压开销。以下命令固定到已发布的 Hub 版本。

```bash
source scripts/env.sh
hf download X-EraAI/e05-robotwin --revision 886707967d97c0122e31426b6792799da1322fbd --local-dir checkpoints/release
hf download X-EraAI/e05-embodied-vggt --revision 2fdf396328d0c6808e2d8492fbd80b7f77bbe929 --local-dir checkpoints/embodied-vggt
(cd checkpoints/release && sha256sum -c SHA256SUMS)
(cd checkpoints/embodied-vggt && sha256sum -c SHA256SUMS)
hf download X-EraAI/e05-robotwin-data --repo-type dataset --revision 8c1b06a69506d2cb76dffb74529dfbc5ab894cd1 --local-dir downloads/robotwin-data
python scripts/install_data.py downloads/robotwin-data --output data
python scripts/validate_data.py --data-root data --full
```

## 训练

### RoboTwin

RoboTwin 训练从公开 VGGT-Omega 权重初始化：

```bash
bash scripts/train.sh
```

默认配置为 8 张 GPU、每卡 batch size 8、梯度累积 1、BF16 混合精度、seed 42。VGGT 与 ActionDiT、bridge 联合训练，开启图像增强及官方重建损失；重建损失权重为 `0.01`，两个分支的学习率均为 `1e-4`。W&B 默认关闭。

使用已验证的配置执行训练 smoke test：

```bash
bash scripts/smoke_train.sh batch_size=8 gradient_accumulation_steps=2
```

该命令以有效 batch size 128 完成 4 次 optimizer update，保存独立 smoke checkpoint，并重新加载以验证动作和几何推理。正式的 70-epoch scheduler 预算保持不变，仅通过 `stop_after_steps=4` 提前停止。

原始 RoboTwin 训练使用 32 张 GPU，有效 batch size 为 256。在 8 张 GPU 上执行 `bash scripts/train.sh gradient_accumulation_steps=4` 可获得相同的有效 batch 数量，但不代表精确复现原分布式训练。配置及输出说明见[训练与评测文档](docs/TRAIN_EVAL.md)。

### 真机训练

本仓库支持两套真机纯深度监督训练流程：

1. **E0.5 MoG（`K=2`，最新论文主结果，推荐）**：两路几何专家均直接从公开 **VGGT-Omega** 初始化（无需具身数据预训练），不启用视觉数据增强，采用 DA3 当前 + 未来双深度监督（`high=current`, `low=future`），8 卡有效 batch 128 多任务训练 5 个 epoch。论文中该方案在 Zerith H1 上达到 **100.0% EASY / 73.3% HARD**，在 AgileX Piper 上达到 **86.7% EASY / 66.7% HARD**。
   - 复制 [`configs/task/real_robot_mog_template.yaml`](configs/task/real_robot_mog_template.yaml) 为 `configs/task/<your_robot_mog>.yaml` 并填写 `robot` 字段，使用 `scripts/build_reconstruction_cache.py` 构建 DA3 深度缓存、使用 `scripts/precompute_text_embeds.py` 预计算 T5 文本缓存后启动：

```bash
bash scripts/train_mog_real_robot.sh +task=<your_robot_mog>
```

2. **E0.5（`K=1`，v1 具身预训练 VGGT 方案）**：使用从 step 260,000 完整 e05 模型提取的**具身预训练 VGGT** 初始化单路 VGGT（保留语言投影与几何预测头），配合未来深度监督：

```bash
export E05_EMBODIED_VGGT_CHECKPOINT=/path/to/e05_embodied_vggt_step_260000.pt
bash scripts/train.sh +task=<your_robot> +model_init=embodied_vggt
```

`K=1` 方案从 [`configs/task/real_robot_template.yaml`](configs/task/real_robot_template.yaml) 起步。[初始化配置](configs/model_init/embodied_vggt.yaml)通过 `model.vggt_backbone_pretrained_checkpoint_path` 加载该权重并关闭公开 VGGT 初始化，请勿将其传给 `resume` 或 `model.pretrained_checkpoint_path`。

两套真机方案的几何监督均**只使用深度**（Depth Anything 3 配合原厂内参估计的米制伪标签，关闭 `official.camera.weight` 和 `official.point.weight`）。深度按样本做了场景归一化（`normalize_gt: global`），预测深度为场景归一化单位而非米制。数据布局、深度归一化、缓存格式以及 AgileX Piper / Zerith H1 超参数见[真机配方](docs/REAL_ROBOT.md)。

## 独立推理

`scripts/infer.py` 同时支持 **`E05MoG`（`K=2`）** 与 **`E05`（`K=1`）** 权重。准备包含各相机 RGB 图像（`uint8[H, W, 3]`）、`state`（`float32[D_s]`）和 `instruction`（Unicode 字符串标量）的 NPZ 观测文件：

```bash
# 真机 E0.5 MoG (K=2) 权重（传入对应训练运行的 config.yaml 或填好的任务模板）
python scripts/infer.py \
  --config /path/to/run/config.yaml \
  --checkpoint /path/to/mog_checkpoint.pt \
  --input /path/to/observation.npz \
  --output runs/prediction_mog.npz \
  --reconstruction

# 已发布的 RoboTwin E0.5 (K=1) 109k 权重
python scripts/infer.py \
  --config configs/release.yaml \
  --checkpoint /path/to/step_109000.pt \
  --input /path/to/observation.npz \
  --output runs/prediction.npz \
  --reconstruction
```

将 `dataset_stats.json` 放在 checkpoint 同级目录（或通过 `--stats` 指定）。对 `E05MoG` 可追加 `--text-cfg-scale 1.2` 开启仅作用于 ActionDiT 的语言引导；不需要几何输出时可省略 `--reconstruction`。预测深度采用场景归一化尺度，不是米制深度。

如果参考数据已放在默认路径，可执行 `python scripts/make_example.py`，将一个观测提取至 `examples/observation.npz`。使用自己的观测进行推理时，不需要训练数据集或几何真值。

## RoboTwin 评测

将兼容的仿真资产放置在 `third_party/RoboTwin/assets/`，然后编译仿真依赖并运行评测 smoke test：

```bash
bash scripts/prepare_sim.sh
export E05_CHECKPOINT=/path/to/step_109000.pt
export E05_STATS_PATH=/path/to/dataset_stats.json
bash scripts/smoke_eval.sh
```

Smoke test 在 8 张 GPU 上调度 8 个任务，每卡最多一个 worker。每个任务分别执行 1 个 clean/seen episode 和 1 个 random/unseen episode，共 16 个 rollout。固定参数为 seed 42、动作预测长度 32、每 24 步重新规划、10 步去噪。

对全部 50 个任务、每种设置下每任务 100 个 episodes 进行评测：

```bash
bash scripts/evaluate.sh EVALUATION.eval_num_episodes=100 EVALUATION.phase=both
```

日志、解析后的配置及结果保存在 `runs/`。本次代码验收未重新执行上述全量评测。

## 引用

如果本工作对你的研究有所帮助，欢迎引用我们的论文：

```bibtex
@misc{eraailabteam2026e05scalableworldactionmodeling,
      title={E0.5: Scalable World-Action Modeling on 3D Foundation Models through Future Geometry Prediction and Backbone Mixtures}, 
      author={Era AI Lab Team and Jianhao Lai and Zhihao Zhan and Zhiquan Liao and Qichang Li and Shubin Chen and Zhiyuan Liu and Hongsen Lei and Jianman Lin and Zhihua Xu and Xiaoxin Lin and Ke Gong and Baiyue Gu and Shiming Chen and Junlin He and Longqi Yang and Junrong Xiao and Haolin Luo and Xiaojuan Su and Jianfeng Li and Yu Luo and Xu Sun and Likui Zhang and Jusheng Zhang and Qinhan Lyu and Tianshui Chen and Liang Lin and Guangrun Wang},
      year={2026},
      eprint={2610.36011},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2610.36011}, 
}
```

## 许可与致谢

仓库代码遵循 [LICENSE](LICENSE)，第三方材料保留各自适用条款。本项目基于 VGGT-Omega、FastWAM、RoboTwin、cuRobo 和 Wan/T5 组件构建。VGGT-Omega 包含非商业研究条款；本仓库的代码许可证不改变模型权重、处理后数据和仿真资产的许可。请参阅[第三方声明](THIRD_PARTY_NOTICES.md)及各材料附带的许可证。