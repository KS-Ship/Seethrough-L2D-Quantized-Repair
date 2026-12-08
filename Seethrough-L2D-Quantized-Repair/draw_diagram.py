# -*- coding: utf-8 -*-
"""生成节点使用示意图。"""
import math
import os

from PIL import Image, ImageDraw, ImageFont

W, H = 1400, 880
BG = (248, 249, 251)
img = Image.new("RGB", (W, H), BG)
dr = ImageDraw.Draw(img)
FONT = "C:/Windows/Fonts/msyh.ttc"


def f(size):
    for p in ("C:/Windows/Fonts/msyh.ttc",
              "/System/Library/Fonts/PingFang.ttc",
              "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def box(x, y, w, h, title, sub, color):
    dr.rounded_rectangle([x, y, x + w, y + h], 10, fill=color, outline=(110, 110, 110), width=2)
    dr.text((x + 12, y + 10), title, font=f(17), fill=(20, 20, 20))
    yy = y + 36
    for line in sub:
        dr.text((x + 12, yy), line, font=f(12), fill=(80, 80, 80))
        yy += 17


def arrow(pts, label="", color=(70, 70, 70)):
    for i in range(len(pts) - 1):
        dr.line([pts[i], pts[i + 1]], fill=color, width=3)
    x1, y1 = pts[-2]
    x2, y2 = pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    for a in (ang + 2.7, ang - 2.7):
        dr.line([x2, y2, x2 + 12 * math.cos(a), y2 + 12 * math.sin(a)], fill=color, width=3)
    if label:
        mx = (x1 + x2) / 2
        my = (y1 + y2) / 2
        tw = dr.textlength(label, font=f(12))
        dr.rectangle([mx - tw / 2 - 3, my - 10, mx + tw / 2 + 3, my + 8], fill=BG)
        dr.text((mx - tw / 2, my - 10), label, font=f(12), fill=(30, 30, 30))


# 标题
dr.text((40, 22), "Seethrough-L2D-Quantized-Repair  使用示意", font=f(26), fill=(20, 20, 20))
dr.text((42, 60), "See-through 拆分 → Seethrough-L2D-Quantized-Repair 后处理 → 最终 PSD / 预览", font=f(14), fill=(100, 100, 100))

C1 = (224, 240, 255)
C2 = (255, 244, 224)
C3 = (228, 248, 230)
C4 = (245, 230, 250)
C5 = (255, 232, 232)

box(40, 120, 220, 110, "LoadImage", ["① 输入原图", "输出 IMAGE + MASK"], C1)
box(320, 120, 230, 110, "JZL_SeeThrough", ["② 拆分", "输出 parts"], C2)
box(320, 290, 230, 110, "JZL_SeeThrough_Output", ["③ 保存拆分 PSD", "输出 psd_path"], C2)
box(650, 120, 280, 200,
    "Live2D_PostProcess",
    ["④ 后处理 Seethrough-L2D-Quantized-Repair",
     "in: psd_path / image / mask",
     "out: psd_path / preview",
     "默认 seam 4px + 羽化 5px",
     "⑥ 场羽化 2px 二次"], C4)
box(1030, 120, 210, 110, "PreviewImage", ["⑤ 最终合成预览"], C5)

# 连线
arrow([(260, 170), (320, 170)], "IMAGE")
arrow([(435, 230), (435, 290)], "parts")
arrow([(550, 345), (610, 345), (610, 205), (650, 205)], "psd_path")
arrow([(150, 230), (150, 430), (610, 430), (610, 255), (650, 255)], "IMAGE / MASK")
arrow([(930, 220), (1030, 220)], "preview")

# 参数区
dr.rounded_rectangle([40, 470, 690, 840], 10, fill=(255, 255, 255), outline=(200, 200, 200))
dr.text((56, 484), "节点参数（默认值）", font=f(17), fill=(20, 20, 20))
rows = [
    ("prefix", "live2d_final", "输出文件名"),
    ("feather_px", "2.0", "⑥ 场羽化宽度"),
    ("feather_curve", "2.0", "⑥ 幂次（2=二次滑落）"),
    ("skip_layers", "eyelash-l,eyelash-r", "⑤⑥ 不处理的层"),
    ("bin_th", "1", "⑤ 二值化阈值"),
    ("max_gap_ratio", "0.30", "缺件超此比例警告（继续）"),
    ("skip_reorder", "false", "跳过 ② 重排（省 80s）"),
    ("skip_simsplit", "false", "跳过 ③ 缺件归属"),
    ("skip_fit", "false", "跳过 ④ 贴合"),
    ("out_subdir", "live2d_post", "输出子目录"),
]
yy = 516
for name, default, desc in rows:
    dr.text((62, yy), name, font=f(12), fill=(30, 30, 30))
    dr.text((230, yy), default, font=f(12), fill=(150, 60, 60))
    dr.text((390, yy), desc, font=f(12), fill=(90, 90, 90))
    yy += 22

# 输出与注意
dr.rounded_rectangle([720, 350, 1340, 840], 10, fill=(255, 255, 255), outline=(200, 200, 200))
dr.text((736, 364), "输出", font=f(17), fill=(20, 20, 20))
dr.text((736, 396), "ComfyUI/output/live2d_post/<prefix>.psd", font=f(13), fill=(30, 30, 30))
dr.text((736, 420), "点 Save PSD As... 另存到任意位置", font=f(12), fill=(90, 90, 90))

dr.text((736, 468), "必须接 MASK", font=f(17), fill=(180, 40, 40))
dr.text((736, 500), "ComfyUI 的 IMAGE 是 RGB，透明通道在 MASK 里。", font=f(12), fill=(60, 60, 60))
dr.text((736, 522), "不接 MASK 会把整张画布当成原图可见区，", font=f(12), fill=(60, 60, 60))
dr.text((736, 544), "缺件比例误报（曾出现 79.6%）。", font=f(12), fill=(60, 60, 60))

dr.text((736, 596), "处理顺序", font=f(17), fill=(20, 20, 20))
steps = ["① 取交集：层蒙版 ∩ 原图轮廓",
         "② 重排：贪心层序，合成误差最小",
         "③ 缺件归属：种子 + 生长 + 孤岛回退",
         "④ 贴合：代价归属 + 直通 + 交界 4px 豁免",
         "     + 外沿 5px 递归羽化写色",
         "⑤ 二值化：0 容差，睫毛软边保留",
         "⑥ 场羽化：距离场 + 二次滑落 2px"]
yy = 628
for s in steps:
    dr.text((736, yy), s, font=f(12), fill=(60, 60, 60))
    yy += 24

img.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "使用示意.png"))
print("ok", img.size)
