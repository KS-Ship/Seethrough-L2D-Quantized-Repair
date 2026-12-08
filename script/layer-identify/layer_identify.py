# -*- coding: utf-8 -*-
"""逐层渲染 + 统计，拼成总览。

输出：layers/rgb_*.png、alpha_*.png、overview.png、layer_stats.json
统计：面积（alpha>16）、bbox、平均色、连通块、主块占比、被上层遮挡率

用法：python layer_identify.py <psd> <out>
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage


def main():
    psd_path = sys.argv[1]
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "layers"), exist_ok=True)

    psd = PSDImage.open(psd_path)
    W, H = psd.width, psd.height
    layers = [l for l in psd.descendants() if not l.is_group()]
    print(f"[1] {os.path.basename(psd_path)}  {W}x{H}  {len(layers)} 层")

    infos = []
    for l in layers:
        _im = l.topil()
        if _im is None:
            continue
        arr = np.array(_im.convert("RGBA"))
        a = arr[:, :, 3].copy()
        if l.has_mask():
            m = np.array(l.mask.topil().convert("L"))
            if m.shape == a.shape:
                a = np.minimum(a, m)
        rgb = arr[:, :, :3]
        mask = a > 16
        if not mask.any():
            continue
        # 放到全画布（topil 只给 bbox 大小）
        rgb_full = np.zeros((H, W, 3), np.uint8)
        a_full = np.zeros((H, W), np.uint8)
        lx0, ly0, lx1, ly1 = l.bbox
        rgb_full[ly0:ly1, lx0:lx1] = rgb
        a_full[ly0:ly1, lx0:lx1] = a
        rgb = rgb_full
        a = a_full
        mask = a > 16
        ys, xs = np.where(mask)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        area = int(mask.sum())
        mean_rgb = [int(v) for v in rgb[mask & (a > 127)].mean(axis=0)] if (a > 127).any() else [0, 0, 0]
        nc, lab_c, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        areas = sorted([int(st[i, cv2.CC_STAT_AREA]) for i in range(1, nc)], reverse=True)
        main_ratio = areas[0] / max(area, 1)
        infos.append({"name": l.name, "alpha": a, "rgb": rgb, "bbox": bbox,
                      "area": area, "mean_rgb": mean_rgb,
                      "blocks": len(areas), "main_ratio": round(main_ratio, 3)})

    # 被遮挡率：本层有内容且被更高 z 的层覆盖
    for i, inf in enumerate(infos):
        mask = inf["alpha"] > 16
        covered = np.zeros((H, W), bool)
        for j in range(i + 1, len(infos)):
            covered |= infos[j]["alpha"] > 16
        inf["covered_pct"] = round(100.0 * float((mask & covered).sum()) / max(int(mask.sum()), 1), 1)

    # 单层图 + 拼版
    cell, gap, label_h = 150, 8, 20
    cols = 5
    rows = (len(infos) + cols - 1) // cols
    sheet_w = cols * (cell + gap) + gap
    sheet_h = rows * (cell + label_h + gap) + gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (238, 238, 238))
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 12)
    except Exception:
        font = ImageFont.load_default()

    for k, inf in enumerate(infos):
        a = inf["alpha"]
        rgb = inf["rgb"]
        x0, y0, x1, y1 = inf["bbox"]
        af = a[y0:y1, x0:x1].astype(np.float32)[:, :, None] / 255.0
        sub = rgb[y0:y1, x0:x1].astype(np.float32)
        white = sub * af + 255.0 * (1 - af)
        im = Image.fromarray(np.clip(white, 0, 255).astype(np.uint8))
        im.save(os.path.join(out, "layers", f"rgb_{inf['name'].replace(' ', '_')}.png"))
        Image.fromarray(a).save(os.path.join(out, "layers", f"alpha_{inf['name'].replace(' ', '_')}.png"))
        # 等比缩放进 cell
        ih, iw = im.size
        sc = min(cell / max(iw, 1), cell / max(ih, 1))
        nw, nh = max(1, int(iw * sc)), max(1, int(ih * sc))
        im2 = im.resize((nw, nh), Image.LANCZOS)
        cx = gap + (k % cols) * (cell + gap) + (cell - nw) // 2
        cy = gap + (k // cols) * (cell + label_h + gap) + label_h + (cell - nh) // 2
        sheet.paste(im2, (cx, cy))
        dr = ImageDraw.Draw(sheet)
        tx = gap + (k % cols) * (cell + gap)
        ty = gap + (k // cols) * (cell + label_h + gap)
        dr.text((tx + 2, ty + 2), f"{k + 1:02d} {inf['name']}", fill=(0, 0, 0), font=font)
        dr.text((tx + 2, ty + 2 + 13), f"{inf['area']:,}px 挡{inf['covered_pct']:.0f}%",
                fill=(90, 90, 90), font=font)

    sheet.save(os.path.join(out, "layers", "overview.png"))
    print(f"[2] 拼版 {sheet.size[0]}x{sheet.size[1]}  -> layers/overview.png")

    json.dump(infos, open(os.path.join(out, "layer_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=str)
    print("\n[3] 逐层统计")
    print(f"{'#':>2} {'层名':<14}{'面积':>7} {'bbox':<26}{'平均色':<15}{'块':>3} {'主块%':>6} {'被遮挡%':>7}")
    for i, inf in enumerate(infos, 1):
        m = inf["mean_rgb"]
        print(f"{i:>2} {inf['name']:<14}{inf['area']:>7,} "
              f"{str(inf['bbox']):<26}{str(tuple(m)):<15}{inf['blocks']:>3} "
              f"{inf['main_ratio'] * 100:>5.1f} {inf['covered_pct']:>7.1f}")


if __name__ == "__main__":
    main()
