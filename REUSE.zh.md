# H 组 Task 2：怎么复用 Pelle 上已有的东西

截至 2026-11-30。权重、数据、数据划分、代码和已经跑完的实验结果都在 Pelle 上，大家直接拿来用，不用自己再下载或重跑。这份文档按“拿什么、在哪、怎么用”来写。环境的细节见 Pelle 上的 `/proj/uppmax2026-1-299/groupH_sam3/README.md`；实验结果和结论见 GitHub 上的 [HANDOFF.zh.md](HANDOFF.zh.md)。

## 0. 总览

| 东西 | 位置（Pelle） | 你要做的 |
| --- | --- | --- |
| Python 环境 | `groupH_sam3/envs/sam3/` | `source .../groupH_sam3/env.sh` |
| SAM3 权重 | `groupH_sam3/weights/sam3/` | 什么都不用做，代码自动读取 `$SAM3_WEIGHTS` |
| COCO 2017 验证集 | `groupH_sam3/data/coco2017/` | 什么都不用做，代码自动读取 `$COCO_ROOT` |
| 数据划分 | `groupH_sam3/data/subset_ids.json`、`subset_occ.json` | 直接用，**不要重新生成** |
| 代码 | GitHub `HT2026_GroupH_SAM3` 的 `main` 分支 | clone 到自己的目录 |
| 已跑完的结果 | `jimcai/task2/runs/{prompts,occlusion}/` | 只读，拿来做离线分析 |

以上路径都在 `/proj/uppmax2026-1-299/` 下面。

## 1. 每次登录先加载环境

```bash
ssh pelle
source /proj/uppmax2026-1-299/groupH_sam3/env.sh
```

这一行会加载 Python 3.12，激活共享 venv，并设置三个变量：

- `$GROUPH` = `/proj/uppmax2026-1-299/groupH_sam3`
- `$SAM3_WEIGHTS` = 权重目录
- `$COCO_ROOT` = COCO 数据目录

sbatch 脚本里也要加这一行（repo 里现有的 sbatch 已经加好了）。共享环境对组员是只读的，要加包请在群里说。

## 2. 模型权重

- 路径：`$GROUPH/weights/sam3/`，来自 Hugging Face 的 `facebook/sam3`，约 6.5 GB。
- `model.safetensors`：给 transformers 的 `Sam3Model` 用，**repo 里的代码用的是这个**。
- `sam3.pt`：给官方 `facebookresearch/sam3` 代码用，环境里没有装官方代码。
- 不要自己再下载一份。共享环境设置了 `HF_HUB_OFFLINE=1`，不会连 Hugging Face。

自己写代码时这样加载：

```python
import os
from transformers import Sam3Model, Sam3Processor
model = Sam3Model.from_pretrained(os.environ["SAM3_WEIGHTS"]).to("cuda").eval()
processor = Sam3Processor.from_pretrained(os.environ["SAM3_WEIGHTS"])
```

## 3. 数据和数据划分

### COCO

- `$COCO_ROOT/val2017/`：5000 张图片。
- `$COCO_ROOT/annotations/instances_val2017.json`：实例标注，用 `pycocotools` 读取。

### 两份固定的划分（seed 0，已经生成好）

| 文件 | 内容 | 用在哪 |
| --- | --- | --- |
| `$GROUPH/data/subset_ids.json` | 102 张图（羊、车、人各 34 张），599 个 GT 实例 | 提示实验、阈值和计数实验，**默认就用它** |
| `$GROUPH/data/subset_occ.json` | 590 张图（人 300、车 256、羊 34），3368 个 GT 实例 | 遮挡实验 |

筛选规则：某张图里该类别有 3–15 个实例，并且没有 `iscrowd=1` 的实例。

每条记录对应一个“图片 + 类别”，里面已经定好了示例框：

- `exemplar_ann_ids` / `exemplar_boxes_xyxy`：最大的 3 个 GT 实例（像素坐标，xyxy，从大到小）。用 k 个正例框时取前 k 个。
- `prompt_ann_id` / `prompt_box_xyxy`：等于第 1 个。

**请不要重新生成或修改这两个文件。** 大家的实验用同一份划分，结果才能放在一起比。如果你需要别的划分，就用 `data/subset.py --out <你自己目录下的路径>` 另存一份，并在结果里写清楚用的是哪一份。

## 4. 代码：放到自己的目录

repo 是公开的，在 Pelle 上可以直接用 https clone，不需要 SSH key：

```bash
mkdir -p /proj/uppmax2026-1-299/$USER/task2/logs
cd /proj/uppmax2026-1-299/$USER/task2
git clone https://github.com/1MD049-Contemporary-Methods-Course/HT2026_GroupH_SAM3.git repo
cd repo
```

以后更新代码用 `git pull`。

注意：

- **用自己的 clone，不要去 import 别人目录里的代码**，否则别人一改代码，你的结果就会悄悄跟着变。
- Pelle 上用 https clone 只能拉代码，推不上去。想提交代码，就在自己电脑上 clone、改、commit、push，再到 Pelle 上 `git pull`。如果你想直接在 Pelle 上 push，需要在 Pelle 上配置自己的 GitHub SSH key。
- 自己的实验脚本放在自己的文件夹或者自己的分支里，比如 `<名字>/xxx`。改公共代码（`infer/`、`evaluation/`）之前请先在群里说一声。
- 有任务在排队或运行时，不要 `git pull` 或改代码：排队中的任务启动时才 import，会用到新代码。

## 5. 跑新的推理

在 repo 根目录提交，job 名就是这次运行的名字：

```bash
cd /proj/uppmax2026-1-299/$USER/task2/repo
sbatch -J smoke  infer/run_sam3.sbatch --limit 2 --n-pos 1                  # 先小批量测试：每类 2 张图
sbatch -J text   infer/run_sam3.sbatch --n-pos 0                            # 只用文字
sbatch -J people infer/run_sam3.sbatch --text-override person=people        # 换一种文字写法
sbatch -J neg1   infer/run_sam3.sbatch --n-pos 1 --neg-boxes neg.json       # 加负例框
```

- 结果写到 `/proj/uppmax2026-1-299/$USER/task2/runs/<job 名>/`，里面有 `config.json`、`preds.json`、`metrics.json`、`metrics_excl<k>.json`。
- 日志写到 `/proj/uppmax2026-1-299/$USER/task2/logs/`（这个目录要先建好，见第 4 节）。
- 默认用 `subset_ids.json`，换划分用 `--subset`。全部选项见 `python -m infer.run_sam3 --help`。
- L40S 上 102 张图跑一种设置不到 1 分钟。

## 6. 复用已经跑完的结果（不用重新推理）

这些设置已经跑过，**不要重复跑**，直接读结果：

| 路径 | 内容 |
| --- | --- |
| `/proj/uppmax2026-1-299/jimcai/task2/runs/prompts/p0` … `p3` | `subset_ids.json` 上 0–3 个正例框（`p0` = 只用文字） |
| `/proj/uppmax2026-1-299/jimcai/task2/runs/occlusion/<kind>_r<比例>_p<框数>_s<seed>/` | 126 组遮挡设置，例如 `blur_r050_p1_s0`；`none_r000_*` 是无遮挡基线 |

每个运行目录里都有 `preds.json`，**保存了分数 ≥ 0.1 的全部预测**。所以换分数阈值、换 IoU 阈值、去重、过滤小 mask 这类分析都可以离线做，不用 GPU。这些目录对你只读，输出请写到自己的目录。

### 6.1 换阈值重新评估

在自己的 repo 根目录运行，比如在 `p0` 上用分数阈值 0.3：

```bash
cd /proj/uppmax2026-1-299/$USER/task2/repo
mkdir -p /proj/uppmax2026-1-299/$USER/task2/reeval
python -m evaluation.metrics \
    --preds /proj/uppmax2026-1-299/jimcai/task2/runs/prompts/p0/preds.json \
    --out   /proj/uppmax2026-1-299/$USER/task2/reeval/p0_thr030.json \
    --score-thr 0.3
```

常用选项：

- `--score-thr`：分数阈值，默认 0.5。
- `--iou-thr`：匹配阈值，默认 0.5。
- `--subset $GROUPH/data/subset_ids.json --n-boxes 1`：把前 k 个示例框对应的 GT 从评估里去掉（“排除被框住的实例”那一列）。
- 遮挡结果默认按可见部分的 GT 评估，加 `--gt-mode full` 改为按完整 GT。

单次评估很轻，在登录节点上跑可以。如果要扫很多阈值、很多运行，请写成 sbatch 提交到 CPU 分区（`-p haswell`），参考 `analysis/analysis.sbatch`。

在 Python 里也可以直接调用，输出格式见 README 的 “Prediction format and evaluation” 一节：

```python
from evaluation.metrics import evaluate
```

### 6.2 重新跑分析脚本

`analysis/analysis.sbatch` 默认读的是**你自己的** runs 目录（`RUNS=/proj/uppmax2026-1-299/$USER/task2/runs`），你没跑过实验的话那里是空的。要分析我的结果，请先把这一行改成：

```bash
RUNS=/proj/uppmax2026-1-299/jimcai/task2/runs
```

然后在 repo 根目录运行 `sbatch analysis/analysis.sbatch`（CPU，约 7 分钟），结果写到你自己 repo 里的 `results/`。

### 6.3 已有的表格和图

不用跑任何东西，直接看 GitHub `main` 分支的 `results/`：

- `results/prompts/prompt_table.csv`、`prompt_f1.png`
- `results/occlusion/summary.csv`、`occ_recall.png`、`consistency.png`，每个类别的结果在 `car/`、`person/`、`sheep/` 子目录，示例图在 `examples/`

数字的含义和注意事项见 [HANDOFF.zh.md](HANDOFF.zh.md)。

## 7. 其他人正在做的

- `weixun/sheep-threshold` 分支（还没合并）：羊的置信度阈值和 mask 去重实验，说明在该分支的 `SHEEP_THRESHOLD.md`。做阈值或计数方向的同学请先看一下，避免重复。

## 8. 约定

- 共享目录 `groupH_sam3/` 里的东西（环境、权重、数据、划分）**只读不改**，有需要先在群里说。
- 自己的代码、日志、结果都放在 `/proj/uppmax2026-1-299/<你的用户名>/task2/` 下面。
- 不要在登录节点上跑模型，登录节点没有 GPU。
- GPU 配额是整门课共用的：先用 `--limit 2` 跑小批量测试，确认没问题再跑完整实验。
- 给任务开邮件提醒：`#SBATCH --mail-type=END,FAIL`。邮件只会发到你在 SUPR 注册的邮箱。
