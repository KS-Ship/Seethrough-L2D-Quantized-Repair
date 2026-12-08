# -*- coding: utf-8 -*-
"""⑥ 场羽化：全画布距离场 + 幂次滑落。

alpha = clip(distanceTransform(alpha>0) / px, 0, 1) ** curve × 255
外部 0；--skip 层原样保留。

用法：python feather_field.py --psd <psd> --out <dir> [--px 3] [--curve 2] [--skip a,b]
输出：<out>/feathered_field.psd、alpha_*.png、height_*.png
"""
import argparse
import os

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import Compression


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--px", type=float, default=2.0, help="过渡宽度（像素）")
    ap.add_argument("--curve", type=float, default=2.0, help="幂次：2=二次滑落")
    ap.add_argument("--skip", default="", help="原样保留的层（逗号分隔）")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    skip = {x.strip() for x in args.skip.split(",") if x.strip()}
    psd = PSDImage.open(args.psd)
    W, H = psd.width, psd.height
    print(f"[1] {os.path.basename(args.psd)}  {W}x{H}  px={args.px} curve={args.curve}")

    new = PSDImage.new("RGB", (W, H))
    semi = 0
    for l in psd.descendants():
        if l.is_group():
            continue
        _im = l.topil()
        if _im is None:
            continue
        arr = np.array(_im.convert("RGBA"))
        a = arr[:, :, 3].copy()
        if l.has_mask():
            m = np.array(l.mask.topil().convert("L"))
            if m.shape == a.shape:
                a = np.minimum(a, m)
        x0, y0, x1, y1 = l.bbox
        a_full = np.zeros((H, W), np.uint8)
        a_full[y0:y1, x0:x1] = a
        if int((a_full > 0).sum()) == 0:
            print(f"[warn] 空层 {l.name}：保留为 1x1 透明层")
            pl = PixelLayer.frompil(Image.new("RGB", (1, 1)), new, l.name,
                                    top=0, left=0, compression=Compression.RAW)
            new.append(pl)
            pl.create_mask(Image.new("L", (1, 1), 0), top=0, left=0)
            continue

        if l.name in skip:
            f_full = a_full
        else:
            solid = (a_full > 0).astype(np.uint8)
            dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
            r = np.clip(dist / args.px, 0.0, 1.0) ** args.curve
            f_full = np.clip(r * 255.0, 0, 255).astype(np.uint8)
            f_full[solid == 0] = 0
            semi += int(((f_full > 0) & (f_full < 255)).sum())

        sub_a = f_full[y0:y1, x0:x1]
        if not (sub_a > 0).any():
            print(f"[warn] 空层 {l.name}：保留为 1x1 透明层")
            pl = PixelLayer.frompil(Image.new("RGB", (1, 1)), new, l.name,
                                    top=0, left=0, compression=Compression.RAW)
            new.append(pl)
            pl.create_mask(Image.new("L", (1, 1), 0), top=0, left=0)
            continue
        pl = PixelLayer.frompil(Image.fromarray(arr[:, :, :3], "RGB"), new, l.name,
                                top=y0, left=x0, compression=Compression.RAW)
        new.append(pl)
        pl.create_mask(Image.fromarray(sub_a, "L"), top=y0, left=x0)
        Image.fromarray(sub_a).save(os.path.join(args.out, f"alpha_{l.name.replace(' ', '_')}.png"))

    dst = os.path.join(args.out, "feathered_field.psd")
    new.save(dst)
    print(f"[2] 半透明过渡像素 {semi:,}")
    print(f"[3] 写回 {dst}  {os.path.getsize(dst) / 1024 / 1024:.2f} MB")


if __name__ == "__main__":
    main()
