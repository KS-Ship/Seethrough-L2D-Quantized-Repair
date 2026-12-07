"""清除浮岛：每层只保留主体连通块。

其余块：面积 < min_px 或距主体 > max_gap → 删除，否则保留为分叉。

用法：python prune_islands.py --psd <psd> --orig <原图> --out <dir>
        [--min-px 200] [--max-gap 12]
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


def load_orig(path, W, H):
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    sz = max(w, h)
    px, py = (sz - w) // 2, (sz - h) // 2
    c = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    c.paste(img, (px, py))
    return np.array(c.resize((W, H), Image.LANCZOS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psd", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-px", type=int, default=200)
    ap.add_argument("--max-gap", type=int, default=12)
    ap.add_argument("--alpha-th", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    psd = PSDImage.open(args.psd)
    W, H = psd.width, psd.height
    O = load_orig(args.orig, W, H)
    O_has = O[:, :, 3] > args.alpha_th
    print(f"[1] {os.path.basename(args.psd)}  {W}x{H}   浮岛判据：面积<{args.min_px} 或 距主体>{args.max_gap}px")

    rows = []
    new = PSDImage.new("RGB", (W, H))
    comp = np.zeros((H, W, 4), np.uint8)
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
        x0, y0, x1, y1 = l.bbox
        rgb = np.zeros((H, W, 3), np.uint8)
        alpha = np.zeros((H, W), np.uint8)
        rgb[y0:y1, x0:x1] = arr[:, :, :3]
        alpha[y0:y1, x0:x1] = a

        solid = alpha > args.alpha_th
        before = int(solid.sum())
        removed_blocks, removed_px = 0, 0
        if solid.sum() >= 20:
            n, lab, st, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8), 8)
            if n > 1:
                areas = [(int(st[i, cv2.CC_STAT_AREA]), i) for i in range(1, n)]
                areas.sort(reverse=True)
                main_area, main_idx = areas[0]
                # 主体到其余块的最近距离：用主体膨胀 max_gap 判断是否相连
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                              (args.max_gap * 2 + 1,) * 2)
                near_main = cv2.dilate((lab == main_idx).astype(np.uint8), k) > 0
                keep_mask = (lab == main_idx)
                for area, idx in areas[1:]:
                    blk = lab == idx
                    # 浮岛 = 面积小 且（远离主体 或 面积更小）
                    too_small = area < args.min_px
                    far_away = not (blk & near_main).any()
                    if too_small or (far_away and area < args.min_px * 3):
                        removed_blocks += 1
                        removed_px += area
                    else:
                        keep_mask |= blk
                alpha = np.where(keep_mask, alpha, 0).astype(np.uint8)
                rgb[~keep_mask] = 0
        after = int((alpha > args.alpha_th).sum())
        rows.append({"layer": l.name, "before": before, "after": after,
                     "removed_blocks": removed_blocks, "removed_px": removed_px})
        if removed_px:
            print(f"    {l.name:16} {before:>7,} → {after:>7,}   删 {removed_blocks:>2} 块 / {removed_px:>5,} px")

        m2 = alpha > 0
        ys, xs = np.where(m2)
        if len(ys) == 0:
            continue
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        pl = PixelLayer.frompil(Image.fromarray(rgb[by0:by1, bx0:bx1], "RGB"), new, l.name,
                                top=by0, left=bx0, compression=Compression.RAW)
        new.append(pl)
        pl.create_mask(Image.fromarray(alpha[by0:by1, bx0:bx1], "L"), top=by0, left=bx0)
        sub = comp[by0:by1, bx0:bx1]
        sel = alpha[by0:by1, bx0:bx1] > 0
        sub[sel, :3] = rgb[by0:by1, bx0:bx1][sel]
        sub[sel, 3] = 255
        comp[by0:by1, bx0:bx1] = sub

    dst = os.path.join(args.out, "pruned.psd")
    new.save(dst)
    tb = sum(r["before"] for r in rows)
    ta = sum(r["after"] for r in rows)
    tb_blocks = sum(r["removed_blocks"] for r in rows)
    tp = sum(r["removed_px"] for r in rows)
    print(f"\n[2] 合计 {tb:,} → {ta:,}   删除浮岛 {tb_blocks} 块 / {tp:,} px")
    C_has = comp[:, :, 3] > args.alpha_th
    both = O_has & C_has
    d = np.abs(O[:, :, :3].astype(np.int16) - comp[:, :, :3].astype(np.int16)).max(axis=2)
    print(f"[3] 合成：色差>0 {int((both&(d>0)).sum()):,}   缺失 {int((O_has&~C_has).sum()):,}")
    print(f"[4] 写回 {dst}  {os.path.getsize(dst)/1024/1024:.2f} MB")
    bg = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    bg.alpha_composite(Image.fromarray(comp, "RGBA"))
    bg.convert("RGB").save(os.path.join(args.out, "composite.png"))
    json.dump({"psd": os.path.basename(args.psd), "min_px": args.min_px,
               "max_gap": args.max_gap, "total_before": tb, "total_after": ta,
               "removed_blocks": tb_blocks, "removed_px": tp, "rows": rows},
              open(os.path.join(args.out, "prune.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"输出 {args.out}")


if __name__ == "__main__":
    main()
