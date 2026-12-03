# Live2D 分层拆分 · 交付包

把一张动漫插画拆成 Live2D 可用的分层 PSD：部件完整、互不粘连、遮挡区有补全、可见区颜色取自原图。

- 输入：See-through 拆分 PSD（ComfyUI output）
- 产物：`<out>/6feather/feathered_field.psd`（768×768，23 层）

---

## 一、目录说明

```
Live2D_精灵分层/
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
│   ├─ prune_islands.py         诊断：层内碎块分布
│   ├─ diff_against.py          诊断：取差（缺失/多余/色差）
│   └─ layer-identify/          诊断：逐层统计与五档分级
└─ node pack/
    └─ Seethrough-L2D-Quantized-Repair/   ComfyUI 节点包（core.py / nodes.py / web / README）
```

产物不随包保存，跑流水线输出到 `--out` 指定的目录；节点输出到 `ComfyUI/output/live2d_post/`。

---

## 二、环境

| 项 | 值 |
|---|---|
| Python | ComfyUI 自带 venv（`<ComfyUI>/.venv/Scripts/python.exe`） |
| psd_tools | 自行安装（`pip install psd-tools`），或用独立目录加进 PYTHONPATH |
| ComfyUI | 端口 8191（仅拆分步骤需要） |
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

### ① 拆分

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
cd 脚本
python run_pipeline.py `
  --split "<拆分 PSD>" `
  --orig  "<原图路径>" `
  --out   ".\out"
```

用时约 **102 秒**（②重排 78s 占大头，可加 `--skip-reorder` 跳过）。

---

## 四、贴合算法（核心，一步完成）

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

内部顺序（同一个算法的连续动作，不是独立步骤）：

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
5. **芙宁娜（`furina.png`）未解决**：See-through 1024 只覆盖 70.5%，缺 39%

---

## 九、已废弃方案（不要再试）

| 方案 | 废弃原因 |
|---|---|
| AI 放大（RealESRGAN x4 逐层） | 色差升到 21，过度锐化；颜色强制换原图后 AI 等于白算 |
| 按线条分解（flood fill） | 线条不闭合，整幅连成一块（实测最大区域 374,569 px） |
| Photoshop 内容识别填充自动化 | COM 可连，但 fill 命令持续报"当前不可用" |
| 生成式补全（FLUX Fill / Qwen-Image-Edit / Qwen-Layered） | 画出人脸、留白、整图重建，均不可用 |
| SAM 点选 / bodyseg 人像分割 | 只能粗分割，无部件语义 |
| 按序镂空 `sequential_carve.py` | 先到先得，前层吃光后层 |
| 补洞 `--fill-holes` | 已移除 |
| 内收带 `--band-inward`（D2 段） | 用层自身色替换原图色，色差 6.91→10.78，得不偿失 |
| 蒙版羽化 `--soft-edge` | 改动蒙版，被否 |
| 交界羽化 `--assign-feather` | 已被 `--seam-skip 4 --seam-feather 5` 取代 |
| 众数滤波 | 与代价函数互相拉扯（每轮 700px 振荡） |
| 外扩 alpha | 层变胖互相遮挡，眼周发黑 |
| `prune_islands.py` 当流程步骤 | 只是诊断工具 |

---

## 十、踩过的坑（改代码时注意）

| # | 现象 | 原因 | 修复 |
|---|---|---|---|
| 1 | 层变成不透明灰块 | 透明存在 `-1` alpha 或 `-2` 蒙版两处 | 读 `min(topil alpha, mask)`，写按 `has_mask()` 分支 |
| 2 | 取差图出现矩形块 | `diff_against.py` 只读 alpha 不读 mask | 合成时同样取 mask |
| 3 | 清孤岛"没生效" | 只改 `labels`，写 PSD 用 `alpha` | 直接改 alpha |
| 4 | 仍有 733 个碎点 | 连通判定阈值 `>16`，碎点是 1–16 弱值 | 先 `a[a<=16]=0` 再按 `>0` 判定 |
| 5 | 每轮 700px 振荡不收敛 | 滤波与代价函数互相覆盖 | 写入 `frozen` 掩码，后续迭代不改 |
| 6 | 补洞填出黑块 | 用原图色填，原图该处透明 → RGB=0 | 改用层自身颜色 inpaint |
| 7 | 内收带出现黑点 | 3×3 均值未做 alpha 加权 | `blur(rgb*m)/blur(m)` |
| 8 | 换图后交集裁掉 24.9% | `ORIG` 硬编码 `elf.png` | 三脚本加 `--orig` |
| 9 | 写回 PSD 全黑 | 用画布坐标切片层内 RGB | 按原 bbox 整块写回 |
| 10 | 广播错误 | 切片形状与邻域数组不一致 | 先构全图再按切片赋值 |

---

## 十一、换图怎么跑

### ComfyUI 工作流（推荐）

1. `LoadImage` 选新图
2. `LoadImage.IMAGE` 和 `LoadImage.MASK` 直接接进 `Live2D_PostProcess`，原图随工作流传入，不用填路径
3. 拆分 PSD 由 `JZL_SeeThrough_Output.psd_path` 自动接入
4. Run

### 命令行脚本

1. 重拆新图（①）
2. `python run_pipeline.py --split <新拆分.psd> --orig <新图> --out <目录>`
3. 命令行没有工作流上下文，拆分 PSD 里也不含原图，所以 `--orig` 必须显式传入
4. 若层数不是 23，检查 `--prune-skip` / `--prune-min-layer`

---

## 十二、产物指标（健康范围）

| 步 | 指标 | 本次值 | 范围 |
|---|---|---|---|
| ① | 裁剪比例 | 4.0% | 3–5% |
| ② | 误差下降 | 15.38→14.77 | 任意下降 |
| ③ | 真空缺 | 3,338 px | — |
| ④ | 合成色差（alpha>127） | 8.6~9.7 | <12 |
| ④ | 缺失 | 0 px | 0 |
| ⑤ | 半透明残留 | 0 | 0 |
| ⑥ | 半透明像素 | 约 16,000 | — |
