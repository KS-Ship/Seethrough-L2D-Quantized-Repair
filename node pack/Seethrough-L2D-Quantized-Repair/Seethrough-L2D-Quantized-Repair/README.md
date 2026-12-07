# Live2D PostProcess 节点包

接在 See-through 拆分之后，自动完成 Seethrough-L2D-Quantized-Repair 后处理，输出最终 PSD。

## 安装

把整个 `Seethrough-L2D-Quantized-Repair` 文件夹放到：

```
<ComfyUI>/custom_nodes/Seethrough-L2D-Quantized-Repair/
```

重启 ComfyUI，节点出现在 `Live2D` 分类下。

依赖：`psd_tools`、`opencv-python`、`numpy`、`torch`（ComfyUI venv 里一般都有）。

## 节点

### Live2D PostProcess (Seethrough-L2D-Quantized-Repair)

| 输入 | 类型 | 说明 |
|---|---|---|
| `psd_path` | STRING | 接 `JZL_SeeThrough_Output.psd_path`，或 `SeeThrough_SavePSD.info_file`（`_layers.json` 会自动组装成 PSD） |
| `image` | IMAGE | 接 `LoadImage.IMAGE` |
| `mask` | MASK | 接 `LoadImage.MASK`，**必须接** |

参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `prefix` | live2d_final | 输出文件名 |
| `skip_reorder` | false | 跳过 ② 贪心重排（省约 80s） |
| `skip_simsplit` | false | 跳过 ③ 缺件归属 |
| `skip_fit` | false | 跳过 ④ 贴合 |
| `feather_px` | 2.0 | ⑥ 场羽化宽度 |
| `feather_curve` | 2.0 | ⑥ 幂次（2 = 二次滑落） |
| `skip_layers` | eyelash-l,eyelash-r | ⑤⑥ 不处理的层 |
| `bin_th` | 1 | ⑤ 二值化阈值 |
| `max_gap_ratio` | 0.30 | 拆分缺件超过此比例直接报错 |

输出：

| 输出 | 说明 |
|---|---|
| `psd_path` | 最终 PSD 路径 |
| `preview` | 合成图，接 `PreviewImage` / `SaveImage` |

PSD 直接保存到 `output/live2d_post/<prefix>.psd`，到该目录取文件即可，不经过浏览器下载。

### Live2D PSD Preview

输入 `psd_path`，输出合成 IMAGE，用于单独查看任意 PSD。

## 连线

```
LoadImage ──IMAGE──┐
          └─MASK───┤
                    ├─> Live2D PostProcess ─ preview ─> PreviewImage
JZL_Output.psd_path ┘
```

## 处理内容

节点内部按顺序执行：

1. ① 取交集：层蒙版与原图轮廓求交
2. ② 重排：贪心调整层序，使合成误差最小
3. ③ 缺件归属：种子 + 逐像素生长，孤立缺口按环投票回退
4. ④ 贴合：代价函数归属 + 直通 + 孤立块复核；交界两侧 4px 豁免，豁免带外沿 5px 递归羽化写色
5. ⑤ 二值化：alpha 0 容差，睫毛保留软边
6. ⑥ 场羽化：全画布距离场，`alpha = clip(dist/px, 0, 1)² × 255`

## 输出位置

```
<ComfyUI>/output/live2d_post/<prefix>.psd
```

## 常见问题

**缺件比例报错很大（比如 79.6%）**：`mask` 没接。ComfyUI 的 `IMAGE` 是 RGB，透明通道在 `MASK` 里；不接 MASK 会把整张画布当成原图可见区。

**缺件比例警告**：拆分覆盖不足时打印 `[warn]` 并继续处理（结果可能膨胀），不再中断工作流。

**原图没有透明通道**：直接抛 `ValueError` 并在节点上显示，请接 `MASK` 或换带 alpha 的 PNG。

**最终 PSD 有黑块**：已修复——补丁新增区会保留写入的原图色，不再被输入层色覆盖成 0。
