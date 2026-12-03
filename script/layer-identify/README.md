# 分层识别算法

对 Live2D 拆分后的 PSD 做逐层识别与颜色差异分级。两个脚本，输入同一份 PSD。

## 环境

```powershell
$env:PYTHONPATH='D:\tmp_psdtools'
$env:PYTHONIOENCODING='utf-8'
$py='D:\Comfy-Desktop\ComfyUI-Installs\live2d\ComfyUI\.venv\Scripts\python.exe'
```

依赖：`psd_tools`、`opencv-python`、`numpy`、`Pillow`。

## 1. layer_identify.py —— 逐层渲染 + 内容统计

```powershell
& $py layer_identify.py <psd> <输出目录>
```

输出：

- `layers/overview.png`：23 层拼版总览（每格：序号、层名、面积、被遮率）
- `layers/rgb_<层名>.png`：单层内容（白底）
- `layers/alpha_<层名>.png`：单层蒙版
- `layer_stats.json`：面积 / bbox / 平均色 / 连通块数 / 主块占比 / 被上层遮挡率

判定口径：面积 = alpha>16；被遮率 = 本层有内容且被任意更高 z 层 alpha>16 覆盖的比例。

## 2. layers_5bin.py —— 逐层等宽五档分级图（当前版本）

```powershell
& $py layers_5bin.py <psd> <输出目录>
```

每层单独计算颜色不连续度，并按等宽五档上色：

```
dev   = 与 5x5 邻域（mask 加权）平均色的最大通道差（0~255）
q     = 该层 dev 的 99.9 分位（记为 100%），每层独立归一化
score = clip(dev / q * 100, 0, 100)
五档  = 0-20 蓝 / 20-40 绿 / 40-60 黄 / 60-80 橙 / 80-100 红
```

输出：

- `layers/<序号>_<层名>.png`：每层一张卡片（层名+面积、放大内容、下方图例）
- `overview.png`：23 层拼版
- `layers_5bin.json`：每层 q 值 + 五档像素占比

小层自动放大（最多 6 倍，长边约 200px）；图例固定在图外下方，不遮挡内容。

## 参数

两个脚本都只用位置参数，无额外开关。若想改档位边界或归一化分位，改脚本顶部 `BINS` 或 `np.percentile(..., 99.9)`。

## 已知用途

- 逐层检查哪一层存在颜色断层（红/橙集中处）
- 检查死层（被遮 100%）、混装层（面积异常大）
- 对比拆分前后、不同参数版本的层质量
