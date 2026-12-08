# -*- coding: utf-8 -*-
"""Live2D 后处理核心：Seethrough-L2D-Quantized-Repair 全流程，纯内存实现。

① 取交集   intersect
② 重排     reorder
③ 缺件归属 simsplit
④ 贴合     fit_mask（交界 seam_skip 豁免，外沿 seam_feather 递归羽化写色）
⑤ 二值化   binarize
⑥ 场羽化   feather_field（全画布距离场 + 幂次滑落）

入口：postprocess(psd_path, orig_rgba, ...) -> (final_psd_path, composite_rgba)
"""
import os

import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import Compression


# ---------- 基础 ----------

def load_psd_layers(psd_path):
    psd = PSDImage.open(psd_path)
    if getattr(psd, "depth", 8) != 8:
        raise ValueError(f"仅支持 8bit PSD（当前 {getattr(psd, 'depth', '?')}bit）")
    W, H = psd.width, psd.height
    if W != H:
        print(f"[warn] 非方形画布 {W}x{H}：原图会补方后拉伸，像素可能错位")
    layers = []
    hidden, groups, flat = 0, 0, 0
    for l in psd.descendants():
        if l.is_group():
            groups += 1
            continue
        if getattr(l, "visible", True) is False:
            hidden += 1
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
        al = np.zeros((H, W), np.uint8)
        x0, y0, x1, y1 = l.bbox
        if arr.shape[1] != (x1 - x0) or arr.shape[0] != (y1 - y0):
            w2 = min(x1 - x0, arr.shape[1])
            h2 = min(y1 - y0, arr.shape[0])
            print(f"[warn] 层 {l.name} 像素 {arr.shape[1]}x{arr.shape[0]} 与 bbox 不符，按 {w2}x{h2} 裁剪")
            x1, y1 = x0 + w2, y0 + h2
        rgb[y0:y1, x0:x1] = arr[:, :, :3]
        al[y0:y1, x0:x1] = a
        layers.append({"name": l.name, "rgb": rgb, "alpha": al, "mode": mode,
                       "bbox": l.bbox, "self_rgb": rgb.copy(), "self_alpha": al.copy()})
        if getattr(l, "opacity", 255) != 255 or getattr(l, "clipping", False):
            flat += 1
    if hidden or groups:
        print(f"[warn] 跳过 {hidden} 个隐藏层 / {groups} 个组（只处理可见扁平像素层）")
    if flat:
        print(f"[warn] {flat} 层带不透明度/剪贴，按 100% 正常模式展平")
    return layers, W, H


def load_orig(orig_rgba, W, H):
    img = Image.fromarray(orig_rgba, "RGBA")
    w, h = img.size
    sz = max(w, h)
    c = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    c.paste(img, ((sz - w) // 2, (sz - h) // 2))
    arr = np.array(c).astype(np.float32)
    af = arr[:, :, 3:4] / 255.0
    arr[:, :, :3] *= af
    pm = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")
    out = np.array(pm.resize((W, H), Image.LANCZOS)).astype(np.float32)
    oa = out[:, :, 3:4] / 255.0
    out[:, :, :3] = np.where(oa > 0, out[:, :, :3] / np.maximum(oa, 1e-6), 0.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def composite(layers, W, H):
    rgb = np.zeros((H, W, 3), np.float32)
    a = np.zeros((H, W, 1), np.float32)
    for l in layers:
        af = l["alpha"].astype(np.float32)[:, :, None] / 255.0
        rgb = l["rgb"].astype(np.float32) * af + rgb * (1 - af)
        a = af + a * (1 - af)
    safe = np.maximum(a, 1e-6)
    rgb = rgb / safe
    out = np.zeros((H, W, 4), np.uint8)
    out[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    out[:, :, 3] = np.clip(a[:, :, 0] * 255, 0, 255).astype(np.uint8)
    return out


def write_psd(layers, W, H, dst):
    newpsd = PSDImage.new("RGB", (W, H))
    for l in layers:
        m = l["alpha"] > 0
        if not m.any():
            print(f"[warn] 空层 {l['name']}：保留为 1x1 透明层")
            pl = PixelLayer.frompil(Image.new("RGB", (1, 1)), newpsd, l["name"],
                                    top=0, left=0, compression=Compression.RAW)
            newpsd.append(pl)
            pl.create_mask(Image.new("L", (1, 1), 0), top=0, left=0)
            continue
        ys, xs = np.where(m)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        sub_rgb = l["rgb"][y0:y1, x0:x1]
        sub_a = l["alpha"][y0:y1, x0:x1]
        pl = PixelLayer.frompil(Image.fromarray(sub_rgb, "RGB"), newpsd, l["name"],
                                top=y0, left=x0, compression=Compression.RAW)
        newpsd.append(pl)
        pl.create_mask(Image.fromarray(sub_a, "L"), top=y0, left=x0)
    newpsd.save(dst)


def build_psd_from_info(info_json, out_dir, prefix="split"):
    """把 SeeThrough_SavePSD 的 _layers.json + 层 PNG 组装成磁盘 PSD。"""
    import json

    with open(info_json, encoding="utf-8") as fh:
        info = json.load(fh)
    W, H = int(info["width"]), int(info["height"])
    base = os.path.dirname(os.path.abspath(info_json))
    layers = []
    for L in info.get("layers", []):
        fp = os.path.join(base, L["filename"])
        if not os.path.exists(fp):
            continue
        arr = np.array(Image.open(fp).convert("RGBA"))
        h, w = arr.shape[:2]
        x0, y0 = int(L["left"]), int(L["top"])
        x1, y1 = min(x0 + w, W), min(y0 + h, H)
        if x1 <= x0 or y1 <= y0:
            continue
        rgb = np.zeros((H, W, 3), np.uint8)
        alpha = np.zeros((H, W), np.uint8)
        rgb[y0:y1, x0:x1] = arr[: y1 - y0, : x1 - x0, :3]
        alpha[y0:y1, x0:x1] = arr[: y1 - y0, : x1 - x0, 3]
        layers.append({"name": L["name"], "rgb": rgb, "alpha": alpha})
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, f"{prefix}.psd")
    write_psd(layers, W, H, dst)
    return dst


# ---------- ① 取交集 ----------

def intersect(layers, O_has):
    for l in layers:
        l["alpha"][~O_has] = 0


# ---------- ② 重排 ----------

def _stack_error(stack, ref, ref_mask, scale=2):
    H, W = stack[0]["alpha"].shape
    rgb = np.zeros((H, W, 3), np.float32)
    aacc = np.zeros((H, W, 1), np.float32)
    for l in stack:
        a = l["alpha_f"][:, :, None]
        rgb = l["rgb_f"] * a + rgb * (1 - a)
        aacc = a + aacc * (1 - a)
    sub = (slice(None, None, scale), slice(None, None, scale))
    rgb = rgb / np.maximum(aacc, 1e-6)
    m = ref_mask[sub] & (aacc[:, :, 0][sub] > 0.5)
    if not m.any():
        return 1e9
    d = np.abs(rgb[sub] - ref[sub])[m].mean()
    miss = (~m & ref_mask[sub]).sum() / max(ref_mask[sub].sum(), 1)
    return float(d + 1000.0 * miss)


def reorder(layers, O, O_has):
    H, W = layers[0]["alpha"].shape
    ref = O[:, :, :3].astype(np.float32)
    for l in layers:
        l["alpha_f"] = l["alpha"].astype(np.float32) / 255.0
        l["rgb_f"] = l["rgb"].astype(np.float32)
        l["area"] = int((l["alpha"] > 1).sum())
    order = sorted(layers, key=lambda x: -x["area"])
    stack = []
    for l in order:
        best_i, best_e = 0, None
        for i in range(len(stack) + 1):
            e = _stack_error(stack[:i] + [l] + stack[i:], ref, O_has)
            if best_e is None or e < best_e:
                best_i, best_e = i, e
        stack.insert(best_i, l)
    return stack


# ---------- ③ 缺件归属 ----------

def simsplit(layers, O, O_has, tol=20, iters=200):
    H, W = O_has.shape
    O_rgb = O[:, :, :3].astype(np.float32)
    n = len(layers)
    labels = np.full((H, W), -1, np.int16)
    for idx, l in enumerate(layers):
        m = l["alpha"] > 16
        common = m & O_has
        d = np.abs(l["rgb"].astype(np.int16) - O_rgb.astype(np.int16)).max(axis=2)
        core = common & (d <= tol)
        labels[core & (labels < 0)] = idx
    union = np.zeros((H, W), bool)
    for l in layers:
        union |= l["alpha"] > 16
    gap = O_has & ~union
    residual = gap & (labels < 0)

    mean_col = np.zeros((n, 3), np.float32)
    for idx in range(n):
        sel = labels == idx
        mean_col[idx] = O_rgb[sel].mean(axis=0) if sel.any() else 128.0

    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for it in range(iters):
        changed = 0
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
            order = np.argsort(dist)[::-1]
            labels[ys[order], xs[order]] = neigh[order]
            changed += int(cand.sum())
        residual = gap & (labels < 0)
        if changed == 0 or not residual.any():
            break
        for idx in range(n):
            sel = labels == idx
            if sel.any():
                mean_col[idx] = O_rgb[sel].mean(axis=0)

    # 回退
    left_gap = gap & (labels < 0)
    if left_gap.any():
        nc, lab_f, st_f, _ = cv2.connectedComponentsWithStats(left_gap.astype(np.uint8), 8)
        kk = np.ones((3, 3), np.uint8)
        for ci in range(1, nc):
            blk = lab_f == ci
            area = int(blk.sum())
            if area < 1:
                continue
            ring = (cv2.dilate(blk.astype(np.uint8), kk) > 0) & ~blk
            votes = {}
            for idx, l in enumerate(layers):
                cnt = int((l["alpha"][ring] > 16).sum()) + int((labels[ring] == idx).sum())
                if cnt:
                    votes[idx] = cnt
            if not votes:
                ring2 = (cv2.dilate(blk.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & ~blk
                for idx, l in enumerate(layers):
                    cnt = int((l["alpha"][ring2] > 16).sum()) + int((labels[ring2] == idx).sum())
                    if cnt:
                        votes[idx] = cnt
            if not votes:
                continue
            labels[blk] = max(votes, key=votes.get)

    for idx, l in enumerate(layers):
        sel = (labels == idx) & O_has & (l["alpha"] <= 16)
        if sel.any():
            l["rgb"][sel] = O[sel][:, :3]
            l["alpha"][sel] = 255
    return labels


# ---------- ④ 贴合（仅蒙版） ----------

def _neighbours(labels):
    H, W = labels.shape
    res = []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        v = np.full_like(labels, -1)
        ys0, ys1 = max(0, dy), H + min(0, dy)
        xs0, xs1 = max(0, dx), W + min(0, dx)
        v[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] = labels[ys0:ys1, xs0:xs1]
        res.append(v)
    return res


def fit_mask(layers, O, O_has, args):
    H, W = O_has.shape
    O_rgb = O[:, :, :3].astype(np.int16)
    n = len(layers)
    alpha_th = 16

    islands = []
    if args["island_protect"] > 0:
        for l in layers:
            solid = l["alpha"] > alpha_th
            if solid.sum() < 20:
                continue
            n_, lab_, st_, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8), 8)
            if n_ <= 1:
                continue
            areas = sorted([(int(st_[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_)], reverse=True)
            big = areas[0][0]
            m = np.zeros(solid.shape, bool)
            for area, idx in areas[1:]:
                if area < args["island_protect"] or area < 0.01 * big:
                    m |= (lab_ == idx)
            if m.any():
                islands.append((l["name"], m))

    diff = np.full((n, H, W), 1e6, np.float32)
    for idx, l in enumerate(layers):
        m = (l["alpha"] > alpha_th) & O_has
        if m.any():
            d = np.abs(l["rgb"].astype(np.int16) - O_rgb).max(axis=2).astype(np.float32) / 255.0
            diff[idx][m] = d[m]
    for name, m in islands:
        idx_ = next(i for i, l in enumerate(layers) if l["name"] == name)
        diff[idx_][m] = 0.0

    prune_skip = {x.strip() for x in args["prune_skip"].split(",") if x.strip()}
    frozen = np.zeros((H, W), bool)
    labels = np.full((H, W), -1, np.int16)

    def prune_now():
        if args["prune_island"] <= 0:
            return
        k = np.ones((3, 3), np.uint8)
        for idx in range(n):
            sel = (labels == idx).astype(np.uint8)
            if sel.sum() < 5:
                continue
            nc, lab_c, st, _ = cv2.connectedComponentsWithStats(sel, 4)
            if nc <= 1:
                continue
            for ci in range(1, nc):
                area = int(st[ci, cv2.CC_STAT_AREA])
                if area >= args["prune_island"]:
                    continue
                blk = lab_c == ci
                ring = (cv2.dilate(blk.astype(np.uint8), k) > 0) & ~blk
                if not ring.any():
                    continue
                vals = labels[ring]
                if (vals < 0).any():
                    continue
                others = vals[vals != idx]
                if others.size == 0:
                    continue
                vals_u, cnt_u = np.unique(others, return_counts=True)
                labels[blk] = int(vals_u[int(np.argmax(cnt_u))])

    labels = np.argmin(diff, axis=0).astype(np.int16)
    labels[~O_has] = -1
    labels[diff.min(axis=0) > 1e5] = -1

    if args["tie_top"] > 0:
        cand = diff <= args["tie_top"]
        cnt = cand.sum(axis=0)
        multi = (cnt >= 2) & O_has
        if multi.any():
            top_idx = np.where(cand, np.arange(n)[:, None, None], -1).max(axis=0)
            labels[multi] = top_idx[multi].astype(np.int16)

    for _ in range(args["iters"]):
        nbs = _neighbours(labels)
        best_cost = np.full((H, W), 1e9, np.float32)
        best_lab = np.full((H, W), -1, np.int16)
        for idx in range(n):
            c = diff[idx]
            solid = c < 1e5
            agree = np.zeros((H, W), np.float32)
            valid = np.zeros((H, W), np.float32)
            for v in nbs:
                agree += (v == idx)
                valid += (v >= 0)
            rate = np.where(valid > 0, agree / np.maximum(valid, 1), 0.5)
            cost = (1 - args["w"]) * c + args["w"] * (1.0 - rate)
            cost[~solid] = 1e9
            better = cost < best_cost
            best_cost[better] = cost[better]
            best_lab[better] = idx
        new = np.where(O_has, best_lab, -1).astype(np.int16)
        new[frozen] = labels[frozen]
        labels = new
        prune_now()

    # 直通
    forced = np.zeros((H, W), bool)
    radius = max(int(args["reach"]), 1)
    pairs = []
    feather_px = max(float(args["feather_px"]), 0.5)
    thresh = args["similar"] * 255.0
    for d in range(1, radius + 1):
        wgt = max(0.0, 1.0 - (d - 1) / (2.0 * feather_px))
        if wgt <= 0:
            continue
        for dy in (-d, 0, d):
            for dx in (-d, 0, d):
                if dy == 0 and dx == 0:
                    continue
                pairs.append((dy, dx, wgt))
    W_score = np.zeros((n, H, W), np.float32)
    for _ in range(64):
        todo0 = O_has & (labels < 0)
        if not todo0.any():
            break
        W_score.fill(0.0)
        for dy, dx, wgt in pairs:
            ys2 = slice(max(0, -dy), H - max(0, dy))
            xs2 = slice(max(0, -dx), W - max(0, dx))
            ys_n = slice(max(0, dy), H - max(0, -dy))
            xs_n = slice(max(0, dx), W - max(0, -dx))
            lab_n = labels[ys_n, xs_n]
            cand = todo0[ys2, xs2] & (lab_n >= 0)
            if not cand.any():
                continue
            dd = np.abs(O_rgb[ys2, xs2] - O_rgb[ys_n, xs_n]).max(axis=2)
            cw = np.clip(1.0 - dd / max(2.0 * thresh, 1.0), 0.0, 1.0)
            hit = cand & (cw > 0)
            if not hit.any():
                continue
            nb_h = lab_n[hit]
            cw_h = cw[hit].astype(np.float32)
            for idx in np.unique(nb_h):
                m = nb_h == idx
                wg = np.zeros(lab_n.shape, np.float32)
                wg[hit] = (cw_h * m).astype(np.float32)
                full = np.zeros((H, W), np.float32)
                full[ys2, xs2] = wg
                W_score[idx] += full * wgt
        best = W_score.argmax(axis=0).astype(np.int16)
        bestw = W_score.max(axis=0)
        take = todo0 & (bestw > 0)
        if not take.any():
            break
        labels[take] = best[take]
        forced |= take

    # 几何补全
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(min(int((O_has & (labels < 0)).sum()) + 2, 512)):
        todo = O_has & (labels < 0)
        if not todo.any():
            break
        moved = 0
        for idx in range(n):
            m = (labels == idx).astype(np.uint8)
            if m.sum() == 0:
                continue
            grown = cv2.dilate(m, k3) > 0
            hit = todo & grown & (labels < 0)
            if hit.any():
                labels[hit] = idx
                moved += int(hit.sum())
        if moved == 0:
            break

    # 孤立小块复核
    accepted = np.zeros((H, W), bool)
    for idx in range(n):
        sel = (labels == idx).astype(np.uint8)
        if not sel.any():
            continue
        nc, lab_c, st, _ = cv2.connectedComponentsWithStats(sel, 8)
        for ci in range(1, nc):
            area = int(st[ci, cv2.CC_STAT_AREA])
            blk = lab_c == ci
            isolated = area < args["min_patch"] and area < 0.5 * int(sel.sum())
            if not isolated or forced[blk].any():
                accepted |= blk
                continue
            d = np.abs(layers[idx]["rgb"][blk].astype(np.int16) - O_rgb[blk]).max(axis=1)
            sim = 1.0 - float(d.mean()) / 255.0
            if sim >= args["sim"]:
                accepted |= blk

    # 边缘带 + 归属交界带：不参与贴合
    edge_band = np.zeros((H, W), bool)
    if args["edge_skip"] > 0:
        n_out = args["edge_skip_outer"] if args["edge_skip_outer"] >= 0 else args["edge_skip"]
        kk_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args["edge_skip"] * 2 + 1,) * 2)
        kk_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n_out * 2 + 1,) * 2)
        for l in layers:
            sd = (l["alpha"] > 0).astype(np.uint8)
            if sd.sum() == 0:
                continue
            edge_band |= (sd > 0) & ~(cv2.erode(sd, kk_in) > 0)
            edge_band |= (cv2.dilate(sd, kk_out) > 0) & ~(sd > 0)
    if args["seam_skip"] > 0:
        b = np.zeros((H, W), bool)
        for v in _neighbours(labels):
            valid = (labels >= 0) & (v >= 0)
            b |= valid & (labels != v)
        kk_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args["seam_skip"] * 2 + 1,) * 2)
        edge_band |= (cv2.dilate(b.astype(np.uint8), kk_s) > 0) & O_has
    accepted &= ~edge_band

    if accepted.any():
        dist = cv2.distanceTransform(accepted.astype(np.uint8), cv2.DIST_L2, 5)
        x = np.clip((dist - 1.0) / max(args["seam_feather"], 1.0), 0.0, 1.0)
        w = (1.0 - (1.0 - x) ** 3).astype(np.float32)
        for idx, l in enumerate(layers):
            sel = (labels == idx) & accepted
            if not sel.any():
                continue
            a = w[sel][:, None]
            selfc = l["self_rgb"][sel].astype(np.float32)
            oc = O[sel][:, :3].astype(np.float32)
            a[(l["self_alpha"][sel] == 0)] = 1.0
            l["rgb"][sel] = (selfc * (1 - a) + oc * a).astype(np.uint8)

    # 二轮清浮岛
    if args["prune_island"] > 0:
        for _ in range(8):
            moved = 0
            for idx in range(n):
                L = layers[idx]
                if L["name"] in prune_skip:
                    continue
                a = L["alpha"]
                a[a <= alpha_th] = 0
                solid = (a > 0).astype(np.uint8)
                l_total = int(solid.sum())
                if l_total < args["prune_min_layer"] or l_total == 0:
                    continue
                nc, lab_c, st, _ = cv2.connectedComponentsWithStats(solid, 8)
                if nc <= 1:
                    continue
                areas = sorted([(int(st[c, cv2.CC_STAT_AREA]), c) for c in range(1, nc)], reverse=True)
                for area, ci in areas[1:]:
                    if area >= args["prune_island"] or area >= 0.05 * l_total:
                        continue
                    blk = lab_c == ci
                    # 位移 blk 得到环，邻居层用原坐标
                    ring = np.zeros((H, W), bool)
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ys2 = slice(max(0, dy), H + min(0, dy))
                        xs2 = slice(max(0, dx), W + min(0, dx))
                        ys_n = slice(max(0, -dy), H - max(0, dy))
                        xs_n = slice(max(0, -dx), W - max(0, dx))
                        ring[ys2, xs2] |= blk[ys_n, xs_n]
                    ring &= ~blk
                    votes = {}
                    for jdx in range(n):
                        if jdx == idx:
                            continue
                        cnt = int((layers[jdx]["alpha"][ring] > 0).sum())
                        if cnt:
                            votes[jdx] = votes.get(jdx, 0) + cnt
                    if not votes:
                        continue
                    a[blk] = 0
                    tgt = max(votes, key=votes.get)
                    layers[tgt]["alpha"][blk] = 255
                    layers[tgt]["rgb"][blk] = O[blk][:, :3]
                    moved += int(area)
            if moved == 0:
                break

    # 缺口补丁
    if args["patch_gap"]:
        comp = np.zeros((H, W), bool)
        for l in layers:
            comp |= l["alpha"] > 0
        gap = O_has & ~comp
        if gap.any():
            nc, lab_c, st, _ = cv2.connectedComponentsWithStats(gap.astype(np.uint8), 8)
            for ci in range(1, nc):
                area = int(st[ci, cv2.CC_STAT_AREA])
                blk = lab_c == ci
                ring = (cv2.dilate(blk.astype(np.uint8), k3) > 0) & ~blk
                votes = {}
                for jdx in range(n):
                    cnt = int((layers[jdx]["alpha"][ring] > 0).sum())
                    if cnt:
                        votes[jdx] = cnt
                if not votes:
                    continue
                tgt = max(votes, key=votes.get)
                layers[tgt]["alpha"][blk] = 255
                layers[tgt]["rgb"][blk] = O[blk][:, :3]

    return labels


# ---------- ⑤ 二值化 ----------

def binarize(layers, th=1, skip=()):
    for l in layers:
        if l["name"] in skip:
            continue
        l["alpha"] = np.where(l["alpha"] >= th, 255, 0).astype(np.uint8)


# ---------- ⑥ 场羽化 ----------

def feather_field(layers, W, H, px=3.0, curve=2.0, skip=()):
    for l in layers:
        if l["name"] in skip:
            continue
        a_full = l["alpha"]
        solid = (a_full > 0).astype(np.uint8)
        if solid.sum() == 0:
            continue
        dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
        r = np.clip(dist / max(px, 1e-6), 0.0, 1.0) ** curve
        f = np.clip(r * 255.0, 0, 255).astype(np.uint8)
        f[solid == 0] = 0
        l["alpha"] = f


# ---------- 入口 ----------

def postprocess(psd_path, orig_rgba, out_dir, prefix="live2d", skip_reorder=False,
                skip_simsplit=False, skip_fit=False,
                feather_px=3.0, feather_curve=2.0,
                skip_layers=("eyelash-l", "eyelash-r"),
                bin_th=1, max_gap_ratio=0.30):
    prefix = os.path.basename(str(prefix).strip().replace("..", "")) or "live2d"
    os.makedirs(out_dir, exist_ok=True)
    layers, W, H = load_psd_layers(psd_path)
    names = {l["name"] for l in layers}
    miss = [x for x in skip_layers if x not in names]
    if miss:
        print(f"[warn] skip_layers 未匹配层名: {miss}；实际层名: {sorted(names)}")
    O = load_orig(orig_rgba, W, H)
    if int((O[:, :, 3] < 255).sum()) == 0:
        raise ValueError("原图没有透明通道：请在节点上接 MASK，或换用带 alpha 的 PNG")
    O_has = O[:, :, 3] > 16

    union = np.zeros((H, W), bool)
    for l in layers:
        union |= l["alpha"] > 16
    gap_ratio = float((O_has & ~union).sum()) / max(int(O_has.sum()), 1)
    if gap_ratio > max_gap_ratio:
        print(f"[warn] 拆分覆盖不足：缺件 {gap_ratio * 100:.1f}% > 上限 {max_gap_ratio * 100:.0f}%，继续处理（结果可能膨胀）")

    intersect(layers, O_has)
    if not skip_reorder:
        layers = reorder(layers, O, O_has)
    if not skip_simsplit:
        simsplit(layers, O, O_has)
    if not skip_fit:
        fit_args = {
            "island_protect": 200, "w": 0.2, "min_patch": 200, "sim": 0.90,
            "prune_island": 200, "prune_skip": ",".join(skip_layers),
            "prune_min_layer": 500, "tie_top": 0.05, "reach": 3,
            "feather_px": 2.0, "similar": 0.20, "patch_gap": 1, "iters": 20,
            "edge_skip": 0, "edge_skip_outer": 0, "seam_skip": 4, "seam_feather": 5.0,
        }
        fit_mask(layers, O, O_has, fit_args)
    binarize(layers, bin_th, skip_layers)
    feather_field(layers, W, H, feather_px, feather_curve, skip_layers)

    dst = os.path.join(out_dir, f"{prefix}.psd")
    write_psd(layers, W, H, dst)
    comp = composite(layers, W, H)
    return dst, comp
