# Seethrough-L2D-Quantized-Repair

这个脚本对 See-through 量化模型产物的一些bug做了后处理：包括部件缺失，散落像素，色差等情况，减少后期修补步骤。

使用示意图<img width="1400" height="880" alt="use the sign" src="https://github.com/user-attachments/assets/0499fb8e-b1ee-4e02-a851-3ce14432d94c" /># Seethrough-L2D-Quantized-Repair

效果示意图<img width="1536" height="768" alt="Effect display picture" src="https://github.com/user-attachments/assets/780b1532-05ee-4332-b8a5-d136d334cc1c" />

(使用了原神的角色立绘作为素材使用，如有侵权请联系我删除)

下载链接[Seethrough-L2D-Quantized-Repair.zip](https://github.com/user-attachments/files/36030400/Seethrough-L2D-Quantized-Repair.zip)



## 一、目录说明

```
Seethrough-L2D-Quantized-Repair/
├─ README.md
├─ use the sign.png             使用示意图
├─ script/
│   ├─ run_pipeline.py          ★ 一条命令跑完 Seethrough-L2D-Quantized-Repair
│   ├─ intersect_with_orig.py   ① 取交集
│   ├─ reorder_layers.py        ② 重排
│   ├─ similarity_split.py      ③ 缺件归属
│   ├─ fit_with_similarity_propagation.py  ④ 贴合（交界豁免 + 递归羽化写色）
│   ├─ binarize_alpha.py        ⑤ 二值化
│   ├─ feather_field.py         ⑥ 场羽化
│   ├─ patch_missing.py         补缺失（备用）
│   ├─ prune_islands.py         清理：层内浮岛（会删像素，输出 pruned.psd）
│   ├─ diff_against.py          诊断：取差（缺失/多余/色差）
│   └─ layer-identify/          诊断：逐层统计与五档分级
└─ Seethrough-L2D-Quantized-Repair/   ComfyUI 节点包（core.py / nodes.py / web / README）
```

产物不随包保存，跑流水线输出到 `--out` 指定的目录；节点输出到 `ComfyUI/output/live2d_post/`。

---

## 二、环境

| 项 | 值 |
|---|---|
| Python | ComfyUI 自带 venv（`<ComfyUI>/.venv/Scripts/python.exe`） |
| psd_tools | 自行安装（`pip install psd-tools`），或用独立目录加进 PYTHONPATH |
| opencv-python / numpy | 必装（`pip install opencv-python numpy`） |
| scipy | 只有 `patch_missing.py`、`diff_against.py` 需要 |
| ComfyUI | （仅See-through拆分步骤需要） |
| 拆分入口 | 任意能调用 See-through 节点的脚本或工作流 |

运行前必设：

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONPATH='<psd_tools 所在目录>'
```

---

## 三、完整流程（拆分 + ①–⑥）

```
前置  补方缩放 → See-through 拆分     23 层
① 取交集（层蒙版 ∩ 原图轮廓）        272,045 → 261,058（裁 4.0%）
② 贪心重排层序                      误差 15.38 → 14.77
③ 缺件归属（含孤立缺口回退）        真空缺 3,338，回退 864
④ 贴合（交界豁免 + 递归羽化写色）   色差 8.6~9.7 / 缺失 0
⑤ 二值化（0 容差）                  半透明 22,056 → 0
⑥ 场羽化（2px 二次滑落）            半透明约 16,000
```

### 前置：拆分

```powershell
$env:IMAGE='elf.png'; $env:RES='768'; $env:STEPS='20'
$env:ATTN='torch sdpa'; $env:SAM_SEED='123'; $env:PREFIX='elf_step'
python <拆分脚本>
```

- 补方：`sz=max(W,H)=1395`，paste(157,0)，LANCZOS 到 768
- 节点参数：`layerdiff=seethrough_layerdiff3d_bf16`、`depth=seethrough_marigold_bf16`、
  `lr_split=True`、`head_refine=True`、`hair_split=True`、`hair_inpaint=lama`
- 产物：`ComfyUI/output/elf_step_*.psd`

### Seethrough-L2D-Quantized-Repair 一条命令

```powershell
cd script
python run_pipeline.py `
  --split "<拆分 PSD>" `
  --orig  "<原图路径>" `
  --out   ".\out"
```

---

## 四、贴合算法

```bash
python fit_with_similarity_propagation.py \
  --psd <04_缺件归属.psd> --orig <原图> --out <dir> \
  --seam-skip 4 --seam-feather 5 \
  --similar 0.20 --w 0.2 --min-patch 200 --sim 0.90 \
  --island-protect 200 --prune-island 200 \
  --prune-skip eyelash-l,eyelash-r --prune-min-layer 500 \
  --edge-skip 0 --tie-top 0.05 --reach 3 --feather-px 2 \
  --patch-gap 1 --iters 20
```

内部顺序：

| 顺序 | 动作 | 参数 | 本次数值 |
|---|---|---|---|
| 1 | 同分取上层（差异<5% 时取 z 序最上） | `--tie-top 0.05` | 2,887 px |
| 2 | 代价函数归属，迭代 20 轮 | `--w 0.2` | — |
| 3 | 每轮就地清孤岛（被包围的小块归一） | `--prune-island 200` | 累计 11,450 px |
| 4 | 邻域直通（半径 3px，距离+颜色羽化权重） | `--reach 3 --feather-px 2 --similar 0.20` | 876 px |
| 5 | 几何补全（最近层） | — | 0 px |
| 6 | 孤立小块复核（相似度不足则拒） | `--min-patch 200 --sim 0.90` | 12 块 / 107 px 被拒 |
| 7 | 归属交界处豁免（两侧各 4px 不写色） | `--seam-skip 4` | 约 26,000 px |
| 8 | 写色：豁免带外沿递归羽化，混合层色与原图色 | `--seam-feather 5` | 约 144,000 px |
| 9 | 缺口补丁（谁都盖不到 → 相邻层） | `--patch-gap 1` | 少量 |

**孤岛（浮岛）的定义**：被其他区域包围的小区域。

```
块外扩 3px 得到环 ring
ring 上出现背景     → 不是孤岛（与外界相连）
ring 上只有其他标签 → 是孤岛，归给 ring 上占比最大的标签
```

### 参数含义速查

| 参数 | 含义 |
|---|---|
| `--similar 0.20` | 同色直通阈值 = 20% × 255 = 51 |
| `--w 0.2` | 代价函数里四邻域一致率的权重（色差占 0.8） |
| `--min-patch 200` | 孤立小块面积阈值 |
| `--sim 0.90` | 孤立小块相似度门槛 |
| `--island-protect 200` | 小岛（<200px 或 <主体1%）强制归宿主层 |
| `--prune-island 200` | 浮岛（<200px 且 <该层5%）归包围层 |
| `--prune-skip` | 不做浮岛归一的层（睫毛） |
| `--prune-min-layer 500` | 整层小于此值的细节层不参与浮岛归一 |
| `--seam-skip 4` | 归属交界两侧各 4px 豁免写色 |
| `--seam-feather 5` | 豁免带外沿写色的递归羽化宽度，w = 1-(1-x)³ |
| `--edge-skip` / `--edge-skip-outer` | 层边界内侧 / 外侧不贴合（默认 0，不用） |
| `--tie-top 0.05` | 多层同分时优先取上层 |
| `--reach 3` | 直通影响半径 |
| `--feather-px 2` | 直通权重的羽化宽度 |
| `--patch-gap 1` | 是否补缺口蒙版 |
| `--iters 20` | 归属迭代轮数 |

---

## 五、⑤⑥ 参数

```bash
# ⑤ 二值化（0 容差）
python binarize_alpha.py --psd <05_贴合.psd> --out <dir> --th 1 --skip eyelash-l,eyelash-r

# ⑥ 场羽化（全画布距离场 + 二次滑落 2px）
python feather_field.py --psd <hard_edge.psd> --out <dir> --px 2 --curve 2 --skip eyelash-l,eyelash-r
```

- ⑤ `--th 1`：alpha > 0 即 255（0 容差）
- ⑥ 全画布 distanceTransform，`alpha = clip(dist/2,0,1)² × 255`，外部严格 0
- 睫毛（`eyelash-l` / `eyelash-r`）全程跳过，保持 See-through 原始软边

---

## 六、23 层清单

```
eyebrow-l  ears-l  neck  objects  bottomwear  handwear-r  back hair
ears-r  face  mouth  nose  eyebrow-r  eyewhite-r  irides-r  headwear
eyewhite-l  eyelash-l  front hair  irides-l  eyelash-r  topwear
handwear-l  legwear
```

白名单（不二值化 / 不羽化）：`eyelash-l`、`eyelash-r`

---

## 七、验证结果

同一输入跑三次（分步手工 / 打包第一次 / 打包第二次），输出**字节级完全一致**：

```
层数 23，覆盖 170,603 px，alpha 0/127/255（睫毛保留软边）
```

---

## 八、已知限制

1. **缺失 0 px**；合成平均色差 8.6~9.7（alpha>127 口径），交界 4px 内保留层色
2. **交界处 4px 豁免 + 5px 递归羽化写色**：交界带内不写原图色，外沿 5px 内按 w=1-(1-x)³ 混合
3. **不做蒙版羽化**：层 alpha 保持 See-through 原始软边，⑤ 二值化后才统一为 3 档
4. **③ 只补真空缺**：`未分配 39,050 px` 是"覆盖了但颜色不符"的总量，交给④贴合处理，不是缺陷

---


### 命令行脚本

1. 重拆新图（①）
2. `python run_pipeline.py --split <新拆分.psd> --orig <新图> --out <目录>`
3. 命令行没有工作流上下文，拆分 PSD 里也不含原图，所以 `--orig` 必须显式传入
4. 若层数不是 23，检查 `--prune-skip` / `--prune-min-layer`

---

## 九、产物指标（健康范围）

| 步 | 指标 | 本次值 | 范围 |
|---|---|---|---|
| ① | 裁剪比例 | 4.0% | 3–5% |
| ② | 误差下降 | 15.38→14.77 | 任意下降 |
| ③ | 真空缺 | 3,338 px | — |
| ④ | 合成色差（alpha>127） | 8.6~9.7 | <12 |
| ④ | 缺失 | 0 px | 0 |
| ⑤ | 半透明残留 | 0 | 0 |
| ⑥ | 半透明像素 | 约 16,000 | — |

## 十、关于 AI 辅助开发的声明 (AI Disclosure)

本项目（以及仓库内的所有脚本）是在 AI 的深度辅助下 完成的。我没有任何系统性编程基础，我没有手敲过几行完整的 Python 代码，但这并不妨碍我构建出这套复杂的系统。

为了透明和开源的纯粹，我必须做出以下声明：

1. AI 扮演的角色：仓库中的绝大多数代码语法、API 调用、以及基础脚本框架，均由大语言模型（DeepSeek）及 AI Agent 工具生成。
2. 人类扮演的角色：系统的核心架构设计、流水线逻辑、痛点拆解，完全由我本人构思。我在与 AI 配合的过程中，通过极强的工程逻辑不断调整，最终跑通了这份修复脚本。
3. 关于代码质量：由于代码主要由 AI 生成，你可能会在里面看到冗余的代码、不那么优雅的实现方式，甚至偶尔的“屎山”。我接受所有的代码重构 PR 和 Issue 指正。

如果你对这个底层逻辑感兴趣，欢迎交流。如果它帮到了你，请给我点个 Star ⭐！
