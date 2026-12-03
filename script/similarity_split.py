"""③ 缺件归属：种子 + 逐像素生长，补真空缺。

种子   = 每层与原图色差 <= tol 的核心区
生长   = 残差像素按 8 邻域扩散，取均值色最接近的层；每轮更新均值色
回退   = 生长后仍未分配的缺口块按环投票归属

用法：python similarity_split.py --psd <psd> --out <dir> [--tol 20] [--iters 400]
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


OUT_DEFAULT = r"D:\Comfy-Desktop\ComfyUI-Installs\live2d\simsplit"


def load_orig(size, path=None):
    img = Image.open(path).convert("RGBA")
    W, H = img.size
    sz = max(W, H)
    px, py = (sz - W) // 2, (sz - H) // 2
    c = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    c.paste(img, (px, py))
    return np.array(c.resize((size, size), Image.LANCZOS))


def read_layers(psd, W, H):
    out = []
    for l in psd.descendants():
        if l.is_group():
            continue
        im = l.topil().convert("RGBA")
        arr = np.array(im)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psd", required=True)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--tol", type=int, default=20)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--alpha-th", type=int, default=16)
    ap.add_argument("--orig", required=True, help="原图 png")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    psd = PSDImage.open(args.psd)
    W, H = psd.width, psd.height
    layers = read_layers(psd, W, H)
    O_rgb = load_orig(W, args.orig)[:, :, :3].astype(np.float32)
    O_full = load_orig(W, args.orig)
    O_has = O_full[:, :, 3] > args.alpha_th
    print(f"[1] 层 {len(layers)}   原图内容 {int(O_has.sum()):,} px")

    # 核心种子
    labels = np.full((H, W), -1, np.int16)
    for idx, l in enumerate(layers):
        m = l["alpha"] > args.alpha_th
        common = m & O_has
        d = np.abs(l["rgb"].astype(np.int16) - O_rgb.astype(np.int16)).max(axis=2)
        core = common & (d <= args.tol)
        labels[core & (labels < 0)] = idx
    union = np.zeros((H, W), bool)
    for l in layers:
        union |= (l["alpha"] > args.alpha_th)
    seeded = int((labels >= 0).sum())
    # 残差只取完全未覆盖的像素
    gap = O_has & ~union
    residual = gap & (labels < 0)
    print(f"[2] 种子(核心) {seeded:,} px   真空缺 {int(gap.sum()):,} px   "
          f"其中待归属 {int(residual.sum()):,} px")

    # 各层均值色（用于相似性比较）
    mean_col = np.zeros((len(layers), 3), np.float32)
    for idx in range(len(layers)):
        sel = labels == idx
        if sel.any():
            mean_col[idx] = O_rgb[sel].mean(axis=0)
        else:
            mean_col[idx] = 128.0

    # 迭代生长
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    prev = -1
    for it in range(args.iters):
        changed = 0
        # 按已标记邻居的层均值色取最近
        for dy, dx in offsets:
            src = labels.copy()
            shifted = np.full((H, W), -1, np.int16)
            ys0, ys1 = max(0, dy), H + min(0, dy)
            xs0, xs1 = max(0, dx), W + min(0, dx)
            shifted[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] = src[ys0:ys1, xs0:xs1]
            cand = residual & (labels < 0) & (shifted >= 0)
            if not cand.any():
                continue
            ys, xs = np.where(cand)
            neigh = shifted[ys, xs]
            dist = np.linalg.norm(O_rgb[ys, xs] - mean_col[neigh], axis=1)
            # 同一像素多方向写入时取最优
            order = np.argsort(dist)[::-1]
            labels[ys[order], xs[order]] = neigh[order]
            changed += int(cand.sum())
        residual = gap & (labels < 0)
        if changed == 0 or not residual.any():
            print(f"[3] 生长结束，迭代 {it+1} 轮")
            break
        # 更新均值色
        for idx in range(len(layers)):
            sel = labels == idx
            if sel.any():
                mean_col[idx] = O_rgb[sel].mean(axis=0)
        if it == args.iters - 1:
            print(f"[3] 达到迭代上限 {args.iters}，残差剩 {int(residual.sum()):,} px")
        if changed == prev:
            print(f"[3] 收敛，迭代 {it+1} 轮")
            break
        prev = changed

    # 回退：未分配的缺口块按环投票归属
    fallback_px, fallback_blocks = 0, 0
    left_gap = gap & (labels < 0)
    if left_gap.any():
        nc_f, lab_f, st_f, _ = cv2.connectedComponentsWithStats(left_gap.astype(np.uint8), 8)
        kk_f = np.ones((3, 3), np.uint8)
        for ci in range(1, nc_f):
            blk = lab_f == ci
            area = int(blk.sum())
            if area < 1:
                continue
            ring = (cv2.dilate(blk.astype(np.uint8), kk_f) > 0) & ~blk
            votes = {}
            for idx, l in enumerate(layers):
                cnt = int((l["alpha"][ring] > args.alpha_th).sum()) + int((labels[ring] == idx).sum())
                if cnt:
                    votes[idx] = cnt
            if not votes:
                # 环上没有已覆盖层（被另一片缺口包住）：扩到 9px 环再投票
                ring2 = (cv2.dilate(blk.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~blk
                for idx, l in enumerate(layers):
                    cnt = int((l["alpha"][ring2] > args.alpha_th).sum()) + int((labels[ring2] == idx).sum())
                    if cnt:
                        votes[idx] = cnt
            if not votes:
                continue
            tgt = max(votes, key=votes.get)
            labels[blk] = tgt
            fallback_px += area
            fallback_blocks += 1
        print(f"[4b] 孤立缺口回退：{fallback_blocks} 块 / {fallback_px:,} px 按环上接触最多的层归属")

    left = int((O_has & (labels < 0)).sum())
    print(f"[4] 未分配 {left:,} px")

    # 统计每层新增
    added = {}
    for idx, l in enumerate(layers):
        sel = (labels == idx) & (l["alpha"] <= args.alpha_th)
        n = int(sel.sum())
        if n:
            added[l["name"]] = n
    print("[5] 各层新增：")
    for name, n in sorted(added.items(), key=lambda kv: -kv[1]):
        print(f"    {name:16}{n:>7,} px")

    # 写回层
    for idx, l in enumerate(layers):
        sel = (labels == idx) & O_has & (l["alpha"] <= args.alpha_th)
        if sel.any():
            l["rgb"][sel] = O_rgb[sel].astype(np.uint8)
            l["alpha"][sel] = 255

    dst = os.path.join(args.out, os.path.splitext(os.path.basename(args.psd))[0] + "_simsplit.psd")
    new = PSDImage.new("RGB", (W, H))
    for l in layers:
        m = l["alpha"] > 0
        if m.sum() == 0:
            continue
        ys, xs = np.where(m)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        sub_rgb = l["rgb"][y0:y1, x0:x1]
        sub_a = l["alpha"][y0:y1, x0:x1]
        if l["mode"] == "mask":
            pl = PixelLayer.frompil(Image.fromarray(sub_rgb, "RGB"), new, l["name"],
                                    top=y0, left=x0, compression=Compression.RAW)
            new.append(pl)
            pl.create_mask(Image.fromarray(sub_a, "L"), top=y0, left=x0)
        else:
            rgba = np.dstack([sub_rgb, sub_a])
            pl = PixelLayer.frompil(Image.fromarray(rgba, "RGBA"), new, l["name"],
                                    top=y0, left=x0, compression=Compression.RAW)
            new.append(pl)
    new.save(dst)
    print(f"[6] 写回 {dst}  {os.path.getsize(dst)/1024/1024:.2f} MB")

    # 可视化：按层着色
    palette = [(230, 60, 60), (60, 160, 230), (60, 180, 90), (230, 170, 40),
               (170, 80, 200), (40, 200, 200), (200, 100, 160), (120, 120, 220),
               (200, 200, 60), (60, 200, 160), (160, 60, 200), (200, 120, 60)]
    vis = np.zeros((H, W, 3), np.uint8)
    for idx in range(len(layers)):
        sel = labels == idx
        if sel.any():
            vis[sel] = palette[idx % len(palette)]
    Image.fromarray(vis).save(os.path.join(args.out, "labels.png"))
    json.dump({"tol": args.tol, "seeded": seeded, "added": added, "left": left,
               "layers": [l["name"] for l in layers]},
              open(os.path.join(args.out, "simsplit.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"    标签图 labels.png")
    print(f"输出 {args.out}")


if __name__ == "__main__":
    main()
