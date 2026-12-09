# 数据集清单快照

记录每一代训练所用数据集的文件名级清单，供事后追溯与跨代对比。
数据集本体（图片、标签）不入库，本目录只存纯文本清单。

## 文件

| 文件 | 内容 | 来源 |
|---|---|---|
| `dataset_images.txt` | 当前数据集全量图片文件名，排序，一行一个 | `train/dump_manifest.py` 生成 |
| `dataset_index.tsv` | 逐图元信息：文件名、段、时段、宽高、标签有无、框数、每类框数 | 同上 |
| `dataset_images_v4_baseline.txt` | v4.0 数据集快照，4107 张 | 训练机 `dataset/birds/images/` 目录列表 |
| `dataset_added_629.txt` | 相对 v4.0 新增的 629 张 | 上两者差集 |
| `dataset_removed.txt` | 相对 v4.0 移除的文件（当前为空） | 上两者差集 |
| `split_v4_train.txt` | v4.0 训练集清单，3286 张 | 训练机 `dataset/split/train.txt` |
| `split_v4_val.txt` | v4.0 验证集清单，821 张 / 89 段 | 训练机 `dataset/split/val.txt` |
| `split_v4_val_clean557.txt` | v3/v4 干净交收集，557 张 / 57 段 | 训练机 `dataset/split/val_clean_557.txt` |
| `holdout_v5_hard.txt` | v5.0 难例留出清单（划分输入）：`night_20261206_180537` 整段 26 张 + `day_20261207_073016` 后 40 张 | 手工生成 |
| `split_v5_train.txt` | v5.0 训练集，3844 张 | `dataset/split_v5/train.txt` |
| `split_v5_val.txt` | v5.0 验证集（冻结 v4 val 段），826 张 / 89 段 | `dataset/split_v5/val.txt` |
| `split_v5_val_holdout.txt` | v5.0 难例留出集，66 张 / 2 段 | `dataset/split_v5/val_holdout.txt` |

v4 基线与 v4 划分三件套是从训练机 `/disk/.workspace/dataset/` 原样摘出的文件名部分
（原始清单是绝对路径，这里去掉了目录前缀，便于与本机清单直接 diff）。
训练机上对应原始路径：`dataset/birds/images/`、`dataset/split/{train,val,val_clean_557}.txt`。

## 当前快照（v5 起点）

| 项 | 值 |
|---|---|
| 图片 / 标签 | 4736 对，缺标签 0 |
| 标注框 | 6346 |
| 每类框 | green 2354 / blue 1765 / mixed 2227 |
| 空标签（负样本） | 88 |
| 每图目标数 | 0 只 88、1 只 3077、2 只 1444、3 只 127 |
| 视频段 | 597 |
| 时段 | day 3105 / night 1631 |
| 图片尺寸 | 1920×1080 = 4550、2592×1944 = 186 |
| 相对 v4.0 | 纯增量 +629 张（新段 594 + 老段补帧 35），移除 0 |

v5.0 划分（详见 `docs/phase1-training.md` §3.2）：训练 3844 / `val_nat` 826（冻结 v4 val 段）/ `val_hard` 66（独立难例留出，含 33 张 3 只同框）。

## 冻结划分的用法

v5.0 起不再每代随机重抽验证集，而是**冻结上一代的验证段**，否则每加一批数据 shuffle 就整体重排、跨代指标不可比（§5.4 的坑）。

```bash
python3 train/split_dataset.py --dataset ~/dataset/birds --out-dir dataset/split_v6 \
  --freeze-val-from train/manifests/split_v5_val.txt \
  --holdout-from <本代新增的难例留出清单>
```

`--freeze-val-from` 按**段**扩展（段内新增的图也进验证集，保持段级一致）；`--holdout-from` 按**文件**精确留出，产物另存 `val_holdout.txt`。

## 重新生成

```bash
python3 train/dump_manifest.py --dataset ~/dataset/birds
python3 train/dump_manifest.py --dataset ~/dataset/birds --md5   # 需要校验数据完整性时
```

## 跨代 diff

两份清单都按 Python 的字符串排序（与 locale 无关），可直接用脚本求差集：

```bash
python3 - <<'EOF'
from pathlib import Path
new = set(Path('train/manifests/dataset_images.txt').read_text().split())
old = set(Path('train/manifests/dataset_images_v4_baseline.txt').read_text().split())
print('新增', len(new - old), '移除', len(old - new))
EOF
```

注意不要用 `comm`：它要求 C locale 排序，与上面两份清单的顺序不一致，会报
`file is not in sorted order`。

## 生成新快照时

换代（增删数据）后按顺序做三件事：先重跑 `dump_manifest.py` 出新清单，再把上一代
清单改名留档为 `dataset_images_<代次>_baseline.txt`，最后生成差集供报告引用。
上一代的全量清单一旦被覆盖就无法再复现当时的 diff。
