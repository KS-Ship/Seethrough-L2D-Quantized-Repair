# -*- coding: utf-8 -*-
"""补缺失像素：原图有、合成无。

缺失块按环上接触最多的层归属，补 alpha=255 + 原图色。
输出：新 PSD + 合成图 + 可视化 + json
"""
import argparse
import json
import os
import shutil

import numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import Compression
from scipy import ndimage


def load_orig(W, H, path):
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    sz = max(w, h)
    c = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    c.paste(img, ((sz - w) // 2, (sz - h) // 2))
    return np.array(c.resize((W, H), Image.LANCZOS))


def read_layers(psd, W, H, alpha_th=16):
    out = []
    for l in psd.descendants():
        if l.is_group():
            continue
        _im = l.topil()
        if _im is None:
            continue
        arr = np.array(_im.convert("RGBA"))
        a = arr[:, :, 3].copy()
        mode = "alpha"
        if l.has_mask():
            m = np.array(l.mask.topil().convert("L"))
            if m.shape == a.shape:
                a = np.minimum(a, m)
            mode = "mask"
        rgb = np.zeros((H, W, 3), np.uint8)
        alpha = np.zeros((H, W), np.uint8)
        x0, y0, x1, y1 = l.bbox
        rgb[y0:y1, x0:x1] = arr[:, :, :3]
        alpha[y0:y1, x0:x1] = a
        out.append({"name": l.name, "rgb": rgb, "alpha": alpha, "mode": mode})
    return out


def write_psd(layers, W, H, dst):
    newpsd = PSDImage.new("RGB", (W, H))
    for l in layers:
        m = l["alpha"] > 0
        if not m.any():
            continue
        ys, xs = np.where(m)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        sub_rgb = l["rgb"][y0:y1, x0:x1]
        sub_a = l["alpha"][y0:y1, x0:x1]
        if l["mode"] == "mask":
            pl = PixelLayer.frompil(Image.fromarray(sub_rgb, "RGB"), newpsd, l["name"],
                                    top=y0, left=x0, compression=Compression.RAW)
            newpsd.append(pl)
            pl.create_mask(Image.fromarray(sub_a, "L"), top=y0, left=x0)
        else:
            rgba = np.dstack([sub_rgb, sub_a])
            pl = PixelLayer.frompil(Image.fromarray(rgba, "RGBA"), newpsd, l["name"],
                                    top=y0, left=x0, compression=Compression.RAW)
            newpsd.append(pl)
    newpsd.save(dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psd", required=True)
    ap.add_argument("--orig", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="patched")
    ap.add_argument("--force-layer", default="", help="逗号分隔 面积>=block-large 的块强制归该层")
    ap.add_argument("--block-large", type=int, default=100)
    ap.add_argument("--feather", type=int, default=2, help="补丁边缘羽化 px（硬边模式用；与⑥一致；0=不羽化）")
    ap.add_argument("--alpha-source", choices=["orig", "hard"], default="orig",
                    help="补丁 alpha 来源：orig=直接用原图 alpha（保留抗锯齿）；hard=255+羽化")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    psd = PSDImage.open(args.psd)
    W, H = psd.width, psd.height
    layers = read_layers(psd, W, H)
    O = load_orig(W, H, args.orig)
    O_has = O[:, :, 3] > 16
    names = [l["name"] for l in layers]
    force = [s.strip() for s in args.force_layer.split(",") if s.strip()]

    comp_a = np.zeros((H, W), np.uint8)
    for l in layers:
        comp_a[l["alpha"] > 0] = 255
    missing = O_has & ~(comp_a > 16)
    lab, n = ndimage.label(missing, structure=np.ones((3, 3)))
    print(f"[1] {os.path.basename(args.psd)}  {W}x{H}  {len(layers)} 层   缺失 {int(missing.sum())} px / {n} 块")

    plan = []
    for i in range(1, n + 1):
        blk = lab == i
        area = int(blk.sum())
        if area == 0:
            continue
        ring = ndimage.binary_dilation(blk, np.ones((3, 3))) & ~blk
        hits = []
        for idx, l in enumerate(layers):
            c = int(((l["alpha"] > 16) & ring).sum())
            if c:
                hits.append((c, idx))
        hits.sort(reverse=True)
        target = None
        if area >= args.block_large and force:
            for fn in force:
                if fn in names:
                    target = names.index(fn)
                    break
        if target is None:
            if not hits:
                print(f"  块#{i} {area}px 悬空（环上无层），跳过")
                continue
            target = hits[0][1]
        plan.append({"id": i, "area": area, "target": names[target],
                     "hits": [(c, names[k]) for c, k in hits[:4]]})

    print("[2] 归属计划：")
    for p in plan:
        print(f"    #{p['id']:3d} {p['area']:5d}px -> {p['target']:16} 接触 {p['hits']}")

    if args.dry:
        print("dry-run，不写文件")
        return

    annot = O.copy()
    for p in plan:
        blk = lab == p["id"]
        idx = names.index(p["target"])
        l = layers[idx]
        l["rgb"][blk] = O[blk, :3]
        if args.alpha_source == "orig":
            l["alpha"][blk] = O[blk, 3]
        elif args.feather > 0 and p["area"] >= 20:
            # 与已有内容合并后按 2px 线性羽化
            mask = blk | (l["alpha"] > 16)
            dist = ndimage.distance_transform_edt(mask)
            ramp = np.clip(dist / float(args.feather), 0.0, 1.0)
            l["alpha"][blk] = np.round(ramp[blk] * 255).astype(np.uint8)
        else:
            l["alpha"][blk] = 255
        annot[blk] = (255, 0, 255, 255)

    dst = os.path.join(args.out, f"{args.tag}.psd")
    write_psd(layers, W, H, dst)
    print(f"[3] 写回 {dst}  {os.path.getsize(dst)/1024/1024:.2f} MB")

    # 验证
    comp_a2 = np.zeros((H, W), np.uint8)
    comp_rgb = np.zeros((H, W, 3), np.uint8)
    for l in layers:
        m = l["alpha"] > 0
        comp_a2[m] = 255
        comp_rgb[m] = l["rgb"][m]
    C2 = comp_a2 > 16
    miss2 = O_has & ~C2
    both = O_has & C2
    d = np.abs(O[:, :, :3].astype(np.int16) - comp_rgb.astype(np.int16)).max(axis=2)
    print(f"[4] 补后：缺失 {int(miss2.sum())}  多余 {int((C2 & ~O_has).sum())}  "
          f"平均色差 {float(d[both].mean()):.2f}  >0 {int((both & (d > 0)).sum()):,}")

    bg = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    bg.alpha_composite(Image.fromarray(np.dstack([comp_rgb, comp_a2]), "RGBA"))
    bg.convert("RGB").save(os.path.join(args.out, "composite_patched.png"))
    Image.fromarray(annot, "RGBA").convert("RGB").save(os.path.join(args.out, "patch_where.png"))

    # 前后对比：原定版合成 vs 补后合成
    old = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    old.alpha_composite(Image.fromarray(np.dstack([comp_rgb, comp_a2]), "RGBA"))
    json.dump({"src": args.psd, "out": dst, "missing_before": int(missing.sum()),
               "missing_after": int(miss2.sum()), "blocks": len(plan),
               "plan": [{"id": p["id"], "area": p["area"], "target": p["target"]} for p in plan],
               "mean_diff": round(float(d[both].mean()), 2),
               "max_diff": int(d[both].max())},
              open(os.path.join(args.out, "patch.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[5] 输出 {args.out}")


if __name__ == "__main__":
    main()
