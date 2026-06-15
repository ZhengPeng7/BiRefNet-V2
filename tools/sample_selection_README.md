# 论文配图样本「度量驱动筛选 + 视觉确认分类」流程

> 用途：从 N 个方法的预测里，自动找出 **我方（leader）在某 metric 上大幅碾压所有竞品** 的样本，
> 按 **结构挑战类型** 分桶，每类挑视觉最强 top-3，输出成可直接拖进论文/PPT 的分类目录
> （每个样本含 `im / gt / 各方法 pred / concat` 图）。
>
> 整条链 = **数值部分**（算分 → 按排序筛）+ **视觉感官部分**（几何打底 → 视觉确认 → 固化）。
> 5 个脚本全在 `BiRefNet2/tools/`，无需现写任何东西。本文档自包含，可整份转交他人/其他 agent 复刻。

## 设计哲学
- **确定性打底（可复现）+ 视觉收尾（纠错/排序/补不可计算类）**。读者用眼睛读论文 → 最终入选必须「一眼看出这类挑战 leader 明显赢」。
- **分类轴对任务自适应**：DIS5K 物体普遍大而复杂、几何特征严重重叠（50 个里 38 个有孔），**不能套** COD 的尺寸/拓扑分类（「镂空」会吞掉一切）。每个任务先看几何特征分布、再定有区分度的轴。

---

# ▌数值部分（Numerical）— 算分 + 按排序自动筛

## 阶段 1 — 全方法 × 全测试集 × 全样本 metric 缓存
**脚本** `build_per_sample_metrics.py` → `{scores_dir}/{TASK}/{metric}__{testset}.csv`（行=sample，列=method）。

**正确性铁律**：`maxFm`/`maxEm` 用 **数据集全局最优阈值 t\* 两遍法**（pass1 累加每图 256-bin F/E 曲线，pass2 在「平均曲线 argmax」处取每图值）→ 列平均严格 = 论文级 dataset 值（误差 ~1e-16）。其余 metric 每图独立标量。增量式，`--force` 只刷新指定方法列（连带它自己的 t\*）。

```bash
python BiRefNet2/tools/build_per_sample_metrics.py \
    --methods BiRefNet2,DiffDIS,MVANet,BiRefNet,GenPercept,InSPyReNet,IS-Net,BASNet \
    --task DIS5K --testsets DIS-VD,DIS-TE1,DIS-TE2,DIS-TE3,DIS-TE4 \
    --metrics maxFm,wFm,Sm,MAE,MSE,maxEm,meanEm,adpEm,adpFm,meanFm,HCE
```

## 阶段 2 — 按「你给的排序」自动筛过滤（凸显我方优势）
**脚本** `find_ranked_samples_from_table.py`（只读缓存，从不重算；缺列会报错并打印阶段 1 命令）。两种声明排序的方式：

- **`--methods L,A,B,...` + `--leader_vs_all`**：leader 须比 **每个** 其他方法都领先 ≥ `--gap_pct`%
  （相对优势 `adv_rel = (s_L − s_o) / max(|s_o|, ε)`，lower-better metric 自动翻向），其余方法不限顺序。
- **`--ranking "L >> A ~= B > C"`**：混合强弱排序
  （`>>`=强领先 ≥`strong_gap_pct`% | `>`/`~>`=持平或略胜 ≥−`soft_tol_pct`% | `~=`=约等 ≤`soft_tol_pct`%；符号按 metric 方向自动翻）。

再加 leader 绝对质量门槛 `--leader_min_quality`，**全 testset 池化** 按 gap 降序取 global `--top_k`。

**精确复刻命令**（生成 run 目录 `methods-leader_vs_all_gap3pct_lq0.95_top50/`，run-name 由参数自动拼成）：

```bash
python BiRefNet2/tools/find_ranked_samples_from_table.py \
    --methods BiRefNet2,DiffDIS,MVANet,BiRefNet,GenPercept,InSPyReNet,IS-Net,BASNet \
    --leader_vs_all --metric maxFm --gap_pct 3.0 --leader_min_quality 0.95 --top_k 50 \
    --task DIS5K --testsets DIS-VD,DIS-TE1,DIS-TE2,DIS-TE3,DIS-TE4
```

**输出**：
- `{run}/{testset}/individual/{stem}/{im,gt,<每个method>}.png`
- `{run}/{testset}/concat/{stem}.png`（横拼 `Image | GT | 各方法`，带列标签）
- `{run}/metric_table.txt`（ordering / filter / 排序键 / top-K 完整分数表 / 各 testset 分布）

---

# ▌视觉感官部分（Perceptual）— 几何打底 + 视觉确认 + 固化

## 阶段 3 — GT 几何特征「确定性分桶 + 出 montage」
**脚本** `bin_samples_by_gt_geometry.py`。对阶段 2 每个样本的 GT mask 算客观几何特征，按 taxonomy 阈值自动归桶（可复现），并把每类的 concat 竖拼成 montage 供视觉步一眼审。

```bash
python BiRefNet2/tools/bin_samples_by_gt_geometry.py \
    --run_dir BiRefNet2/tools/vis_res/ranked_samples/maxFm/methods-leader_vs_all_gap3pct_lq0.95_top50 \
    --taxonomy dis5k --montage
```

**特征**（OpenCV，GT 二值 mask）：`fg_ratio` / `n_cc`（前景连通域数）/ `n_holes`（孔洞=内轮廓数）/
`compactness = 外轮廓周长² / (4π·area)`（仅外轮廓——否则网孔类会爆炸；1=圆盘，越大越细长/破碎）/
`solidity = area / 凸包area`（越低越镂空）/ `aspect`（minAreaRect 长/短）。

**输出**：`{run}/geom_features.csv`（每样本特征 + `auto_category`）+ `{run}/montage_{NN_category}.png`。

**DIS5K taxonomy（阈值即 CLI flag，可重调；优先级 cascade 先到先得）**：
| 类别 | 判据 | 含义 |
|---|---|---|
| `thin_filament` | `compactness > 38` | 细丝/绳索 |
| `dense_lattice` | `n_holes ≥ 8` | 密集网孔/栅格 |
| `openwork_frame` | `solidity < 0.5` 且有孔 | 镂空机械骨架 |
| `large_solid` | `fg ≥ 0.15` 且 `solidity ≥ 0.55` 且 `holes ≤ 5` | 大型规整实心 |
| `unassigned` | 以上都不满足 | 留给视觉步判 |

**COD 用 `--taxonomy cod`**：`tiny_target`(fg 极小) / `multi_component`(n_cc≥3) / `openwork_frame`(低 solidity) /
`large_solid`(大 fg+高 solidity) / `compact_camouflage`(规整伪装体)。轴 = size + topology + shape；
DIS 因物体普遍偏大 **没有 tiny 类**。

> 实测：自动分桶 ~8/12 命中当年人工分类；其余为 meshy 边界 case（如孔多但主体是实心的 Scale），
> **这是设计内的** —— 阶段 4 视觉步纠正。

## 阶段 4 — 视觉在环确认（「通过视觉能力筛选」的核心）
看阶段 3 的 montage，用视觉能力做确定性脚本做不到的三件事：
1. **纠正自动归类**（meshy 边界 case）；
2. **补不可计算的类**（如「语义聚焦」——只有 1 个干净案例就不强凑成一类）；
3. **类内按「视觉冲击力」排序**（不只看 gap 数字，要看一眼是否震撼），每类挑 **top-3**。

**判据**：最终入选样本必须「读者一眼看出 leader 在这类结构挑战上明显赢」。

## 阶段 5 — 固化成分类目录
**脚本** `copy_selected_samples.py`：把阶段 4 敲定的精选写进脚本顶部 `SELECTION` list
（每条 = `(category, short_name, testset, stem, rank)`），重跑即按
`{NN}_{category}/{rank:02d}_{short}/` 复刻分类目录（类别名按首次出现顺序自动加 `01_/02_` 前缀；`--clean`）。

```bash
python BiRefNet2/tools/copy_selected_samples.py \
    --run_dir BiRefNet2/tools/vis_res/ranked_samples/maxFm/methods-leader_vs_all_gap3pct_lq0.95_top50 \
    --out_subdir selected --clean
```

**最终形态（DIS5K 实例，4 类 × 3）**：
```
selected/
├── 01_thin_filament/  {06_Tripod, 18_Rope, 41_Skeleton}      # 细丝/绳索
├── 02_dense_lattice/  {04_LaundryRack, 12_Racket, 26_Gate}   # 密集网孔/栅格
├── 03_large_solid/    {03_Trumpet, 09_Scale, 10_Hydrovalve}  # 大型规整实心
└── 04_openwork_frame/ {01_Scooter, 02_Tricycle, 13_Hammock}  # 镂空机械骨架
每样本目录：im.jpg, gt.png, <每个方法>.png, concat.png
```

---

## 一句话全链（5 脚本全存在）
**数值**：`build_per_sample_metrics`（全局 t\* 缓存）→ `find_ranked_samples_from_table`（按排序 + leader 硬约束筛 top-K + concat）
→ **视觉感官**：`bin_samples_by_gt_geometry`（几何确定性分桶 + montage）→ 视觉看 montage 纠错/排序/每类挑 top-3
→ `copy_selected_samples`（写 SELECTION list 固化）。

## 脚本清单
| 阶段 | 脚本 | 职责 |
|---|---|---|
| 1 | `build_per_sample_metrics.py` | 全样本 metric 缓存（maxFm/maxEm 全局 t\*） |
| 2 | `find_ranked_samples_from_table.py` | 按排序 + leader 硬约束筛 top-K，出 concat |
| 3 | `bin_samples_by_gt_geometry.py` | GT 几何特征确定性分桶 + montage |
| 4 | （视觉在环，无脚本） | 看 montage 纠错/补类/排序/挑 top-3 |
| 5 | `copy_selected_samples.py` | 把精选固化成分类目录 |
