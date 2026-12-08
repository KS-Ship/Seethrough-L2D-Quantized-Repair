"""② 重排：贪心调整层序，使合成误差最小。

按面积从大到小插入，每个位置枚举并取误差最小者；评估在画布边长 / 2 上做。

用法：python reorder_layers.py --psd <psd> --orig <原图> --out <dir>
"""
import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import Compression


SCALE = 2          # 评估降采样倍数


def load_orig(H, W, path=None):
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    sz = max(w, h)
    px, py = (sz - w) // 2, (sz - h) // 2
    c = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    c.paste(img, (px, py))
    return np.array(c.resize((W, H), Image.LANCZOS))


def read_layers(psd, W, H, alpha_th=16):
    out = []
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
        rgb = np.zeros((H, W, 3), np.float32)
        alpha = np.zeros((H, W), np.float32)
        x0, y0, x1, y1 = l.bbox
        rgb[y0:y1, x0:x1] = arr[:, :, :3].astype(np.float32)
        alpha[y0:y1, x0:x1] = a.astype(np.float32) / 255.0
        if (alpha > 0).sum() == 0:
            continue
        out.append({"name": l.name, "rgb": rgb, "alpha": alpha, "mode": mode,
                    "area": int((a > alpha_th).sum())})
    return out


def composite(stack):
    H, W = stack[0]["alpha"].shape
    out = np.zeros((H, W, 3), np.float32)
    a_acc = np.zeros((H, W, 1), np.float32)
    for l in stack:                      # 自下而上
        a = l["alpha"][:, :, None]
        out = l["rgb"] * a + out * (1 - a)
        a_acc = a + a_acc * (1 - a)
    out = out / np.maximum(a_acc, 1e-6)
    return out, a_acc


def error(stack, ref, ref_mask):
    rgb, a = composite(stack)
    sub = (slice(None, None, SCALE), slice(None, None, SCALE))
    m = ref_mask[sub] & (a[:, :, 0][sub] > 0.5)
    if not m.any():
        return 1e9
    d = np.abs(rgb[sub] - ref[sub])[m].mean()
    miss = (~m & ref_mask[sub]).sum() / max(ref_mask[sub].sum(), 1)
    return float(d + 1000.0 * miss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--orig", required=True, help="原图 png")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    psd = PSDImage.open(args.psd)
    W, H = psd.width, psd.height
    layers = read_layers(psd, W, H)
    O = load_orig(H, W, args.orig)
    ref = O[:, :, :3].astype(np.float32)
    ref_mask = O[:, :, 3] > 16
    print(f"[1] {os.path.basename(args.psd)}  {len(layers)} 层")

    cur, cur_a = composite(layers)
    sub = (slice(None, None, SCALE), slice(None, None, SCALE))
    m = ref_mask[sub] & (cur_a[:, :, 0][sub] > 0.5)
    e0 = float(np.abs(cur[sub] - ref[sub])[m].mean())
    print(f"[2] 当前顺序误差 {e0:.2f}")

    order = sorted(layers, key=lambda l: -l["area"])
    stack = []
    for k, l in enumerate(order, 1):
        best_i, best_e = 0, None
        for i in range(len(stack) + 1):
            cand = stack[:i] + [l] + stack[i:]
            e = error(cand, ref, ref_mask)
            if best_e is None or e < best_e:
                best_i, best_e = i, e
        stack.insert(best_i, l)
        print(f"    插入 {l['name']:16} → 位置 {best_i}/{len(stack)-1}  误差 {best_e:.2f}")

    cur2, cur2_a = composite(stack)
    m2 = ref_mask[sub] & (cur2_a[:, :, 0][sub] > 0.5)
    e1 = float(np.abs(cur2[sub] - ref[sub])[m2].mean())
    print(f"[3] 重排后误差 {e1:.2f}   （降低 {e0-e1:.2f}）")

    dst = os.path.join(args.out, os.path.splitext(os.path.basename(args.psd))[0] + "_reordered.psd")
    new = PSDImage.new("RGB", (W, H))
    for l in stack:
        a_u8 = np.clip(l["alpha"] * 255, 0, 255).astype(np.uint8)
        ys, xs = np.where(a_u8 > 0)
        if len(ys) == 0:
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        sub_rgb = np.clip(l["rgb"][y0:y1, x0:x1], 0, 255).astype(np.uint8)
        sub_a = a_u8[y0:y1, x0:x1]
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
    print(f"[4] 写回 {dst}  {os.path.getsize(dst)/1024/1024:.2f} MB")

    bg = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    rgb2 = np.clip(cur2, 0, 255).astype(np.uint8)
    a2 = np.clip(cur2_a[:, :, 0], 0, 1)
    rgba2 = np.dstack([rgb2, (a2 * 255).astype(np.uint8)])
    bg.alpha_composite(Image.fromarray(rgba2, "RGBA"))
    bg.convert("RGB").save(os.path.join(args.out, "05_reorder_after.png"))
    # 重排前后的层序对照条
    def _order_strip(psd_obj, tag):
        names = [l.name for l in psd_obj.descendants() if not l.is_group()]
        hh = max(18, int(700 / max(len(names), 1)))
        img2 = Image.new("RGB", (360, hh * len(names) + 4), (255, 255, 255))
        dr2 = ImageDraw.Draw(img2)
        for i2, nm in enumerate(names):
            y2 = i2 * hh
            dr2.rectangle([0, y2, 359, y2 + hh - 1], outline=(200, 200, 200))
            dr2.text((6, y2 + 3), f"{i2 + 1:2}. {nm}", fill=(0, 0, 0))
        img2.save(os.path.join(args.out, tag))
    _order_strip(PSDImage.open(args.psd), "04_reorder_before_order.png")
    _order_strip(PSDImage.open(dst), "05_reorder_after_order.png")

    json.dump({"error_before": round(e0, 2), "error_after": round(e1, 2),
               "order": [l["name"] for l in stack]},
              open(os.path.join(args.out, "reorder.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("[5] 新顺序（自下而上）:")
    for i, l in enumerate(stack, 1):
        print(f"    {i:2}. {l['name']}")
    print(f"\n输出 {args.out}")


if __name__ == "__main__":
    main()
