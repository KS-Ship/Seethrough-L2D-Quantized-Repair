"""⑤ 二值化：把软边蒙版修成硬边。

alpha >= th → 255，alpha < th → 0；RGB 不动。
--clean 时先闭后开清噪点。

用法：python binarize_alpha.py --psd <psd> --out <dir> [--th 128] [--clean]
"""
import argparse
import json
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
    ap.add_argument("--skip", default="", help="逗号分隔的层名，这些层不做处理，原样写回")
    ap.add_argument("--th", type=int, default=1, help="二值化阈值")
    ap.add_argument("--clean", action="store_true", help="闭运算+开运算清噪点")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    psd = PSDImage.open(args.psd)
    W, H = psd.width, psd.height
    print(f"[1] {os.path.basename(args.psd)}  {W}x{H}   阈值 {args.th}")

    skip_set = {x.strip() for x in args.skip.split(",") if x.strip()}
    rows = []
    new = PSDImage.new("RGB", (W, H))
    total_semi_before = 0
    total_semi_after = 0
    for l in psd.descendants():
        if l.is_group():
            continue
        im = l.topil()
        if im is None:
            continue
        im = im.convert("RGBA")
        arr = np.array(im)
        a = arr[:, :, 3].copy()
        mode = "alpha"
        if l.has_mask():
            m = np.array(l.mask.topil().convert("L"))
            if m.shape == a.shape:
                a = np.minimum(a, m)
            mode = "mask"
        semi_before = int(((a > 0) & (a < 250)).sum())
        total_semi_before += semi_before

        if l.name in skip_set:
            # 白名单：原样写回
            pl = PixelLayer.frompil(Image.fromarray(arr[:, :, :3], "RGB"), new, l.name,
                                    top=int(l.bbox[1]), left=int(l.bbox[0]),
                                    compression=Compression.RAW)
            new.append(pl)
            pl.create_mask(Image.fromarray(a, "L"), top=int(l.bbox[1]), left=int(l.bbox[0]))
            rows.append({"layer": l.name, "semi_before": semi_before, "semi_after": semi_before,
                         "skipped": True})
            continue

        if args.clean:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, k)
            a = cv2.morphologyEx(a, cv2.MORPH_OPEN, k)
        a = np.where(a >= args.th, 255, 0).astype(np.uint8)
        semi_after = int(((a > 0) & (a < 250)).sum())
        total_semi_after += semi_after

        rows.append({"layer": l.name, "semi_before": semi_before, "semi_after": semi_after,
                     "solid": int((a > 0).sum())})
        if semi_before:
            print(f"    {l.name:16} 半透明 {semi_before:>7,} → {semi_after}")

        if int((a > 0).sum()) == 0:
            continue
        x0, y0 = int(l.bbox[0]), int(l.bbox[1])
        rgb_local = arr[:, :, :3]
        pl = PixelLayer.frompil(Image.fromarray(rgb_local, "RGB"), new, l.name,
                                top=y0, left=x0, compression=Compression.RAW)
        new.append(pl)
        pl.create_mask(Image.fromarray(a, "L"), top=y0, left=x0)
        # 单层 alpha 图，便于核对边缘
        Image.fromarray(a).save(os.path.join(args.out, f"alpha_{l.name.replace(' ','_')}.png"))

    dst = os.path.join(args.out, "hard_edge.psd")
    new.save(dst)
    print(f"\n[2] 半透明像素合计 {total_semi_before:,} → {total_semi_after}")
    print(f"[3] 写回 {dst}  {os.path.getsize(dst)/1024/1024:.2f} MB")

    # 合成
    comp = np.zeros((H, W, 4), np.uint8)
    for l in new.descendants():
        if l.is_group():
            continue
        im = l.topil()
        if im is None:
            continue
        im = im.convert("RGBA")
        arr = np.array(im)
        a = arr[:, :, 3].copy()
        if l.has_mask():
            m = np.array(l.mask.topil().convert("L"))
            if m.shape == a.shape:
                a = np.minimum(a, m)
        x0, y0, x1, y1 = l.bbox
        sub = np.zeros((H, W), np.uint8)
        sub[y0:y1, x0:x1] = a
        rgb = np.zeros((H, W, 3), np.uint8)
        rgb[y0:y1, x0:x1] = arr[:, :, :3]
        sel = sub > 0
        comp[sel, :3] = rgb[sel]
        comp[sel, 3] = 255
    bg = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    bg.alpha_composite(Image.fromarray(comp, "RGBA"))
    bg.convert("RGB").save(os.path.join(args.out, "composite.png"))
    json.dump({"psd": os.path.basename(args.psd), "th": args.th,
               "semi_before": total_semi_before, "semi_after": total_semi_after,
               "rows": rows},
              open(os.path.join(args.out, "binarize.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"输出 {args.out}")


if __name__ == "__main__":
    main()
