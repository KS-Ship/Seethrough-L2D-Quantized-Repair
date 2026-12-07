# -*- coding: utf-8 -*-
"""逐层等宽五档分级（卡片式）。

dev = 5×5 邻域均值偏差；q = 该层 P99.9；score = dev / q × 100
五档：0-20 蓝 / 20-40 绿 / 40-60 黄 / 60-80 橙 / 80-100 红

用法：python layers_5bin.py <psd> <out>
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage

BINS = [
    ("蓝", (40, 100, 235), (0, 20)),
    ("绿", (40, 180, 80), (20, 40)),
    ("黄", (245, 210, 40), (40, 60)),
    ("橙", (245, 140, 30), (60, 80)),
    ("红", (230, 50, 45), (80, 100)),
]
FONT = "C:/Windows/Fonts/msyh.ttc"


def paint(score, mask):
    out = np.full((score.shape[0], score.shape[1], 3), 255, np.uint8)
    for _, col, (lo, hi) in BINS:
        sel = mask & (score >= lo) & (score < hi if hi < 100 else score <= 100)
        out[sel] = col
    return out


def card(content, name, area):
    cw, ch = content.size
    s = max(1, min(6, int(200 / max(cw, ch))))
    if s > 1:
        content = content.resize((cw * s, ch * s), Image.NEAREST)
        cw, ch = content.size
    pad = 8
    W = max(cw, 260) + pad * 2
    H = 26 + ch + 6 + 18 + 5 * 18 + pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(content, ((W - cw) // 2, 26))
    try:
        f1 = ImageFont.truetype(FONT, 15)
        f2 = ImageFont.truetype(FONT, 13)
    except Exception:
        f1 = f2 = ImageFont.load_default()
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 5), f"{name}  {area:,}px", fill=(0, 0, 0), font=f1)
    y0 = 26 + ch + 6
    dr.text((pad, y0), "0-100% 等宽五档", fill=(0, 0, 0), font=f2)
    for i, (nm, col, (lo, hi)) in enumerate(BINS):
        y = y0 + 20 + i * 18
        dr.rectangle([pad, y + 2, pad + 16, y + 14], fill=col, outline=(90, 90, 90))
        dr.text((pad + 22, y), f"{lo}-{hi}%  {nm}", fill=(0, 0, 0), font=f2)
    return canvas


def main():
    psd_path = sys.argv[1]
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    ld = os.path.join(out, "layers")
    os.makedirs(ld, exist_ok=True)

    psd = PSDImage.open(psd_path)
    W, H = psd.width, psd.height
    layers = [l for l in psd.descendants() if not l.is_group()]
    stats = []
    tiles = []

    for i, l in enumerate(layers, 1):
        arr = np.array(l.topil().convert("RGBA"))
        a = arr[:, :, 3].copy()
        if l.has_mask():
            m = np.array(l.mask.topil().convert("L"))
            if m.shape == a.shape:
                a = np.minimum(a, m)
        rgb = np.zeros((H, W, 3), np.float32)
        alpha = np.zeros((H, W), np.float32)
        x0, y0, x1, y1 = l.bbox
        rgb[y0:y1, x0:x1] = arr[:, :, :3]
        alpha[y0:y1, x0:x1] = a.astype(np.float32)
        mask = alpha > 16

        num = cv2.blur(rgb * mask[:, :, None].astype(np.float32), (5, 5))
        den = cv2.blur(mask.astype(np.float32), (5, 5))
        mean = num / np.maximum(den, 1e-6)[:, :, None]
        dev = np.abs(rgb - mean).max(axis=2)
        dev[~mask] = 0
        q = float(np.percentile(dev[mask], 99.9)) if mask.any() else 0.0
        score = np.clip(dev / max(q, 1e-6) * 100.0, 0, 100)

        content = Image.fromarray(paint(score[y0:y1, x0:x1], mask[y0:y1, x0:x1]))
        c = card(content, l.name, int(mask.sum()))
        c.save(os.path.join(ld, f"{i:02d}_{l.name.replace(' ', '_')}.png"))
        tiles.append(c)

        rows = []
        tot = int(mask.sum())
        for nm, col, (lo, hi) in BINS:
            sel = mask & (score >= lo) & (score < hi if hi < 100 else score <= 100)
            n = int(sel.sum())
            rows.append({"bin": f"{lo}-{hi}", "color": nm, "px": n,
                         "pct": round(100.0 * n / max(tot, 1), 2)})
        stats.append({"order": i, "name": l.name, "area": tot, "q": round(q, 2), "bins": rows})
        print(f"[{i:02d}] {l.name:<14} {tot:>7,}px  q={q:>5.1f}  "
              + "  ".join(f"{r['color']}{r['pct']:>5.1f}%" for r in rows))

    # 拼版
    cell, gap = 300, 10
    cols = 4
    rows_n = (len(tiles) + cols - 1) // cols
    row_h = max(t.height for t in tiles)
    sheet = Image.new("RGB", (cols * (cell + gap) + gap, rows_n * (row_h + gap) + gap),
                      (238, 238, 238))
    for k, t in enumerate(tiles):
        sc = min(cell / t.width, row_h / t.height)
        t2 = t.resize((max(1, int(t.width * sc)), max(1, int(t.height * sc))), Image.LANCZOS)
        cx = gap + (k % cols) * (cell + gap) + (cell - t2.width) // 2
        cy = gap + (k // cols) * (row_h + gap) + (row_h - t2.height) // 2
        sheet.paste(t2, (cx, cy))
    sheet.save(os.path.join(out, "overview.png"))

    json.dump({"psd": psd_path, "layers": stats},
              open(os.path.join(out, "layers_5bin.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n输出 {out}")


if __name__ == "__main__":
    main()
