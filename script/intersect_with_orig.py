"""① 取交集：层蒙版与原图轮廓求交，裁掉溢出原图的部分。

用法：python intersect_with_orig.py --psd <psd> --out <dir> [--alpha-th 16]
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import Compression




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alpha-th", type=int, default=16)
    ap.add_argument("--orig", required=True, help="原图 png")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    psd = PSDImage.open(args.psd)
    W, H = psd.width, psd.height
    img = Image.open(args.orig).convert("RGBA")
    w, h = img.size
    sz = max(w, h)
    px, py = (sz - w) // 2, (sz - h) // 2
    c = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    c.paste(img, (px, py))
    O_has = np.array(c.resize((W, H), Image.LANCZOS))[:, :, 3] > args.alpha_th
    print(f"[1] {os.path.basename(args.psd)}  {W}x{H}   原图轮廓 {int(O_has.sum()):,} px")

    rows = []
    new = PSDImage.new("RGB", (W, H))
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
        full = np.zeros((H, W), np.uint8)
        full[y0:y1, x0:x1] = a
        before = int((full > args.alpha_th).sum())
        full[~O_has] = 0
        after = int((full > args.alpha_th).sum())
        rows.append({"layer": l.name, "before": before, "after": after, "cut": before - after})
        ys, xs = np.where(full > 0)
        if len(ys) == 0:
            continue
        bx0, bx1 = int(xs.min()), int(xs.max()) + 1
        by0, by1 = int(ys.min()), int(ys.max()) + 1
        sub_rgb = arr[:, :, :3][by0 - y0:by1 - y0, bx0 - x0:bx1 - x0]
        sub_a = full[by0:by1, bx0:bx1]
        sub_rgb = np.where(sub_a[:, :, None] > 0, sub_rgb, 0).astype(np.uint8)
        pl = PixelLayer.frompil(Image.fromarray(sub_rgb, "RGB"), new, l.name,
                                top=by0, left=bx0, compression=Compression.RAW)
        new.append(pl)
        pl.create_mask(Image.fromarray(sub_a, "L"), top=by0, left=bx0)

    dst = os.path.join(args.out, os.path.splitext(os.path.basename(args.psd))[0] + "_isect.psd")
    new.save(dst)
    tb = sum(r["before"] for r in rows)
    ta = sum(r["after"] for r in rows)
    print(f"[2] 合计 {tb:,} → {ta:,}   裁掉 {tb-ta:,} px ({100*(tb-ta)/max(tb,1):.1f}%)")
    for r in sorted(rows, key=lambda x: -x["cut"])[:8]:
        print(f"    {r['layer']:16}{r['before']:>8,} → {r['after']:>8,}  -{r['cut']:,}")
    print(f"[3] 写回 {dst}  {os.path.getsize(dst)/1024/1024:.2f} MB")
    # 交集前后对比图
    def _comp(psd_obj):
        cc = np.zeros((H, W, 3), np.uint8)
        aa = np.zeros((H, W), np.uint8)
        for ll in psd_obj.descendants():
            if ll.is_group():
                continue
            im2 = ll.topil()
            if im2 is None:
                continue
            im2 = im2.convert("RGBA")
            ar2 = np.array(im2)
            a2 = ar2[:, :, 3].copy()
            if ll.has_mask():
                m2 = np.array(ll.mask.topil().convert("L"))
                if m2.shape == a2.shape:
                    a2 = np.minimum(a2, m2)
            x0_, y0_, x1_, y1_ = ll.bbox
            sub2 = np.zeros((H, W), np.uint8)
            sub2[y0_:y1_, x0_:x1_] = a2
            rgb2 = np.zeros((H, W, 3), np.uint8)
            rgb2[y0_:y1_, x0_:x1_] = ar2[:, :, :3]
            sel2 = sub2 > 0
            cc[sel2] = rgb2[sel2]
            aa[sel2] = 255
        return cc, aa
    cb, ab = _comp(psd)
    ca, aa2 = _comp(new)
    for tag, (ccx, aax) in (("02_intersect_before", (cb, ab)), ("03_intersect_after", (ca, aa2))):
        bgx = Image.new("RGBA", (W, H), (255, 255, 255, 255))
        bgx.alpha_composite(Image.fromarray(np.dstack([ccx, aax]), "RGBA"))
        bgx.convert("RGB").save(os.path.join(args.out, tag + ".png"))
    cut = (ab > 0) & (aa2 == 0)
    visx = np.dstack([cb, np.where(ab > 0, 255, 0).astype(np.uint8)])
    imx = Image.fromarray(visx, "RGBA")
    dra = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(dra)
    ov = np.zeros((H, W, 4), np.uint8)
    ov[cut] = (255, 0, 0, 255)
    imx = Image.alpha_composite(imx, Image.fromarray(ov, "RGBA"))
    bgx = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    bgx.alpha_composite(imx)
    bgx.convert("RGB").save(os.path.join(args.out, "02b_intersect_cut.png"))
    json.dump(rows, open(os.path.join(args.out, "isect.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
