"""原图与合成图求差：缺失、多余、色差。

原图按 max(W,H) 补方后 resize，与 PSD 画布对齐再逐像素比较。

输出：diff_missing.png（红）、diff_extra.png（蓝）、diff_all.png、summary.json
"""
import argparse
import glob
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage


def to_canvas(img: Image.Image, size: int) -> np.ndarray:
    W, H = img.size
    sz = max(W, H)
    px, py = (sz - W) // 2, (sz - H) // 2
    canvas = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    canvas.paste(img, (px, py))
    canvas = canvas.resize((size, size), Image.LANCZOS)
    return np.array(canvas)


def composite(psd_path: str) -> Image.Image:
    from psd_tools import PSDImage
    psd = PSDImage.open(psd_path)
    W, H = psd.width, psd.height
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for l in psd.descendants():
        if l.is_group():
            continue
        im = l.topil()
        if im is None:
            continue
        arr = np.array(im.convert("RGBA"))
        a = arr[:, :, 3]
        # 有 mask 时以 mask 作为透明度
        if l.has_mask():
            m = np.array(l.mask.topil().convert("L"))
            if m.shape == a.shape:
                a = np.minimum(a, m)
                arr[:, :, 3] = a
        out.alpha_composite(Image.fromarray(arr, "RGBA"), (l.bbox[0], l.bbox[1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--psd", required=True)
    ap.add_argument("--out", default=r"D:\tmp_psdpreview\diff081")
    ap.add_argument("--color-tol", type=int, default=12,
                    help="颜色差超过这个值才算不同")
    ap.add_argument("--min-blob", type=int, default=60,
                    help="小于该面积的差异块忽略")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    orig = Image.open(args.image).convert("RGBA")
    comp = composite(args.psd)
    size = comp.size[0]
    assert comp.size[0] == comp.size[1], "合成图应为正方形"
    o = to_canvas(orig, size)
    c = np.array(comp)

    # 存在性：alpha
    o_has = o[:, :, 3] > 16
    c_has = c[:, :, 3] > 16

    # 缺失 = 原图有、081 没有（或 alpha 差很大）
    missing = o_has & (~c_has)
    # 多余 = 081 有、原图没有
    extra = c_has & (~o_has)

    # 两边都有但颜色差很大
    both = o_has & c_has
    d = np.abs(o[:, :, :3].astype(np.int16) - c[:, :, :3].astype(np.int16)).max(axis=2)
    color_diff = both & (d > args.color_tol)

    def clean(mask):
        if mask.sum() == 0:
            return mask, []
        lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
        keep = np.zeros_like(mask)
        blobs = []
        for i in range(1, n + 1):
            sel = lab == i
            area = int(sel.sum())
            if area < args.min_blob:
                continue
            keep |= sel
            ys, xs = np.where(sel)
            blobs.append({"px": area, "bbox": [int(xs.min()), int(ys.min()),
                                               int(xs.max()) + 1, int(ys.max()) + 1]})
        blobs.sort(key=lambda x: -x["px"])
        return keep, blobs

    missing_c, missing_blobs = clean(missing)
    extra_c, extra_blobs = clean(extra)
    color_c, color_blobs = clean(color_diff)

    # 输出图
    def save_mask(mask, name, color):
        im = np.zeros((size, size, 4), dtype=np.uint8)
        im[mask] = (*color, 255)
        Image.fromarray(im, "RGBA").save(os.path.join(args.out, name))

    save_mask(missing_c, "diff_missing.png", (230, 40, 40))
    save_mask(extra_c, "diff_extra.png", (40, 90, 230))
    save_mask(color_c, "diff_color.png", (240, 200, 40))

    vis = (o[:, :, :3].astype(np.float32) * 0.35).astype(np.uint8)
    vis[missing_c] = (230, 40, 40)
    vis[extra_c] = (40, 90, 230)
    vis[color_c] = (240, 200, 40)
    Image.fromarray(vis).save(os.path.join(args.out, "diff_all.png"))

    summary = {
        "image": args.image, "psd": args.psd, "canvas": size,
        "orig_px": int(o_has.sum()),
        "comp_px": int(c_has.sum()),
        "missing_px": int(missing_c.sum()),
        "missing_pct": round(100 * missing_c.sum() / max(o_has.sum(), 1), 2),
        "extra_px": int(extra_c.sum()),
        "color_diff_px": int(color_c.sum()),
        "missing_blobs": missing_blobs[:10],
        "extra_blobs": extra_blobs[:10],
        "color_blobs": color_blobs[:10],
    }
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"画布 {size}x{size}")
    print(f"原图覆盖 {int(o_has.sum()):,} px   081 覆盖 {int(c_has.sum()):,} px")
    print(f"缺失 {int(missing_c.sum()):,} px ({summary['missing_pct']}%)")
    print(f"多余 {int(extra_c.sum()):,} px")
    print(f"颜色差 {int(color_c.sum()):,} px")
    print("\n缺失块（最大 5 个）:")
    for b in missing_blobs[:5]:
        print(f"  {b['px']:6} px  bbox {b['bbox']}")
    print(f"\n输出目录 {args.out}")


if __name__ == "__main__":
    main()
