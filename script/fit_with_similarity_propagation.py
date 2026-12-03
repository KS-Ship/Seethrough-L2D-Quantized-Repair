"""④ 贴合：代价函数归属 + 直通 + 孤立块复核 + 交界豁免写色。

cost = 0.8 × 色差 + 0.2 × (1 - 四邻域一致率)，在覆盖该点的层里取最小。
同分取上层；邻居同色直通；孤立小块按相似度复核。
写色：归属交界两侧 seam_skip px 豁免；豁免带外沿 seam_feather px 递归羽化，
    权重 w = 1 - (1 - x)^3，rgb = 层色 × (1 - w) + 原图色 × w。

用法：python fit_with_similarity_propagation.py --psd <psd> --orig <原图> --out <dir>
        [--seam-skip 4] [--seam-feather 5] [--w 0.2] [--sim 0.90]
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
from psd_tools.constants import Compression




def load_orig(W, H, path=None):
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
        solid = alpha > alpha_th
        cover = solid
        out.append({"name": l.name, "rgb": rgb, "alpha": alpha, "mode": mode,
                    "cover": cover, "solid": solid, "self_rgb": rgb.copy()})
    return out


def neighbours(labels):
    H, W = labels.shape
    res = []
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        v = np.full_like(labels, -1)
        ys0, ys1 = max(0, dy), H + min(0, dy)
        xs0, xs1 = max(0, dx), W + min(0, dx)
        v[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] = labels[ys0:ys1, xs0:xs1]
        res.append(v)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--psd", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--similar", type=float, default=0.10, help="邻居同色阈值（比例）")
    ap.add_argument("--min-patch", type=int, default=200)
    ap.add_argument("--sim", type=float, default=0.90)
    ap.add_argument("--w", type=float, default=0.2)
    ap.add_argument("--feather-px", type=float, default=2.0, help="归属过渡的羽化宽度（像素）")
    ap.add_argument("--reach", type=int, default=3, help="直通影响半径 px，权重随距离递减到 0")
    ap.add_argument("--patch-gap", type=int, default=1, help="1=把原图有、所有层都没覆盖的缺口并进相邻层（写 PSD 前）")
    ap.add_argument("--patch-max", type=int, default=0, help="缺口块面积上限，0=不限")
    ap.add_argument("--tie-top", type=float, default=0.0, help="多图层同时相似（差异小于该比例）时优先取上层；0 关闭")
    ap.add_argument("--edge-skip", type=int, default=0, help="每层最外 N px 的边缘带不参与贴合（保持层原色）")
    ap.add_argument("--edge-skip-outer", type=int, default=-1, help="层边界外侧再扩 N px 也不参与（-1 表示与 --edge-skip 相同）")
    ap.add_argument("--seam-skip", type=int, default=4, help="贴合归属交界两侧各 N px 不参与贴合（不同层标签相邻处的边界带）")
    ap.add_argument("--seam-feather", type=float, default=5.0, help="交界豁免带外沿写色的递归羽化宽度（px）")
    ap.add_argument("--face-restore", type=int, default=0, help="1=face 贴合后不连续率若高于贴合前则还原该层")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--alpha-th", type=int, default=16)
    ap.add_argument("--orig", required=True, help="原图 png")
    ap.add_argument("--island-protect", type=int, default=0, help="面积小于该值的孤立小岛强制归属宿主层")
    ap.add_argument("--prune-island", type=int, default=0, help="贴合后清除浮岛：面积小于该值的块，改派给相邻层")
    ap.add_argument("--prune-skip", default="", help="跳过的层名（逗号分隔），这些层不做浮岛清除")
    ap.add_argument("--prune-min-layer", type=int, default=500, help="该层总像素小于此值时不做浮岛清除（细节层）")
    ap.add_argument("--band-inward", type=int, default=0, help="层边界内侧 N px：上层用自己的颜色，下层取 3x3 平均色")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    psd = PSDImage.open(args.psd)
    W, H = psd.width, psd.height
    layers = read_layers(psd, W, H, args.alpha_th)
    O = load_orig(W, H, args.orig)
    O_rgb = O[:, :, :3].astype(np.int16)
    O_has = O[:, :, 3] > args.alpha_th
    n = len(layers)
    print(f"[1] {os.path.basename(args.psd)}  {n} 层   原图 {int(O_has.sum()):,} px")

    # 孤立小岛保护
    islands = []
    if args.island_protect > 0:
        for l in layers:
            solid = l["alpha"] > args.alpha_th
            if solid.sum() < 20:
                continue
            n_, lab_, st_, _ = cv2.connectedComponentsWithStats(solid.astype(np.uint8), 8)
            if n_ <= 1:
                continue
            areas = [(int(st_[i, cv2.CC_STAT_AREA]), i) for i in range(1, n_)]
            areas.sort(reverse=True)
            big = areas[0][0]
            m = np.zeros(solid.shape, bool)
            for area, idx in areas[1:]:
                if area < args.island_protect or area < 0.01 * big:
                    m |= (lab_ == idx)
            if m.any():
                islands.append((l["name"], m))
        if islands:
            print(f"[2b] 孤立小岛 {len(islands)} 层 / {sum(int(m.sum()) for _, m in islands):,} px")

    # A. 代价函数
    diff = np.full((n, H, W), 1e6, np.float32)
    for idx, l in enumerate(layers):
        m = l["cover"] & O_has
        if m.any():
            d = np.abs(l["rgb"].astype(np.int16) - O_rgb).max(axis=2).astype(np.float32) / 255.0
            diff[idx][m] = d[m]
    for name, m in islands:
        idx_ = next(i for i, l in enumerate(layers) if l["name"] == name)
        diff[idx_][m] = 0.0

    _rng = np.random.default_rng(11)
    _pal_all = _rng.integers(40, 235, size=(n + 1, 3)).astype(np.uint8)

    # 浮岛即时清理：每次归属变化后立刻处理，避免影响后续轮次
    _prune_skip = {x.strip() for x in args.prune_skip.split(",") if x.strip()}
    _island_vis = [np.zeros((H, W), np.uint8)]
    _island_now = [np.zeros((H, W), np.uint8)]
    _prune_stat = [0, 0, 0]          # 块数 / 并入px / 删除px
    _lab_stat = [0, 0]               # 标签层碎块：块数 / px
    _alp_stat = [0, 0]               # 蒙版层碎块：块数 / px
    frozen = np.zeros((H, W), bool)   # 众数滤波改过的像素，后续迭代不再变

    def prune_islands_now():
        """孤岛 = 被另一个区域完全包围的小区域（环上只有一种其他标签，不接触背景）"""
        _island_now[0][:] = 0
        if args.prune_island <= 0:
            return 0
        moved_now = 0
        k = np.ones((3, 3), np.uint8)

        # ---- 标签层：被包围的标签块 ----
        for idx in range(n):
            sel = (labels == idx).astype(np.uint8)
            if sel.sum() < 5:
                continue
            nc, lab_c, st, _ = cv2.connectedComponentsWithStats(sel, 4)
            if nc <= 1:
                continue
            for ci in range(1, nc):
                area = int(st[ci, cv2.CC_STAT_AREA])
                if area >= args.prune_island:
                    continue
                blk = lab_c == ci
                ring = (cv2.dilate(blk.astype(np.uint8), k) > 0) & ~blk
                if not ring.any():
                    continue
                vals = labels[ring]
                if (vals < 0).any():                  # 接触背景 → 不是孤岛
                    continue
                others = vals[vals != idx]
                if others.size == 0:
                    continue
                # 被一个或多个区域包围都算孤岛；归给环上占比最大的那个
                vals_u, cnt_u = np.unique(others, return_counts=True)
                tgt = int(vals_u[int(np.argmax(cnt_u))])
                labels[blk] = tgt
                _island_now[0][blk] = 255
                _island_vis[0][blk] = 255
                _lab_stat[0] += 1
                _lab_stat[1] += area
                moved_now += area

        # ---- 蒙版层：被本层其它区域或相邻层包围的碎块 ----
        for idx in range(n):
            L = layers[idx]
            if L["name"] in _prune_skip:
                continue
            a = L["alpha"]
            a[a <= args.alpha_th] = 0
            solid = (a > 0).astype(np.uint8)
            l_total = int(solid.sum())
            if l_total < args.prune_min_layer or l_total == 0:
                continue
            nc, lab_c, st, _ = cv2.connectedComponentsWithStats(solid, 4)
            if nc <= 1:
                continue
            areas = [(int(st[c, cv2.CC_STAT_AREA]), c) for c in range(1, nc)]
            areas.sort(reverse=True)
            for area, ci in areas[1:]:
                if area >= args.prune_island or area >= 0.05 * l_total:
                    continue
                blk = lab_c == ci
                ring = (cv2.dilate(blk.astype(np.uint8), k) > 0) & ~blk
                votes = {}
                for jdx in range(n):
                    if jdx == idx:
                        continue
                    cnt = int((layers[jdx]["alpha"][ring] > 0).sum())
                    if cnt:
                        votes[jdx] = cnt
                a[blk] = 0
                if votes:
                    tgt = max(votes, key=votes.get)
                    layers[tgt]["alpha"][blk] = 255
                    layers[tgt]["rgb"][blk] = O[blk][:, :3]
                    _prune_stat[1] += area
                else:
                    _prune_stat[2] += area
                _prune_stat[0] += 1
                _alp_stat[0] += 1
                _alp_stat[1] += area
                _island_now[0][blk] = 255
                _island_vis[0][blk] = 255
                moved_now += area
        return moved_now


    labels = np.argmin(diff, axis=0).astype(np.int16)
    labels[~O_has] = -1

    # 同分取上层：多层差异都 < 阈值时取 z 序最上者
    if args.tie_top > 0:
        cand = (diff <= args.tie_top)                     # (n, H, W) 各层是否够相似
        cnt = cand.sum(axis=0)
        multi = (cnt >= 2) & O_has
        if multi.any():
            top_idx = np.where(cand, np.arange(n)[:, None, None], -1).max(axis=0)
            labels[multi] = top_idx[multi].astype(np.int16)
            print(f"[1b] 同分取上层（差异<{args.tie_top:.0%}）：{int(multi.sum()):,} px "
                  f"（涉及 {int(cnt[multi].max())} 层重叠）")
    labels[diff.min(axis=0) > 1e5] = -1
    for _round in range(args.iters):
        nbs = neighbours(labels)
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
            cost = (1 - args.w) * c + args.w * (1.0 - rate)
            cost[~solid] = 1e9
            better = cost < best_cost
            best_cost[better] = cost[better]
            best_lab[better] = idx
        new = np.where(O_has, best_lab, -1).astype(np.int16)
        new[frozen] = labels[frozen]      # 冻结已定的像素
        changed = int((new != labels).sum())
        labels = new
        mv = prune_islands_now()          # 每轮归属变化后立刻清浮岛
        if args.prune_island > 0:
            print(f"    第 {_round + 1} 轮：归属变化 {changed:,} px，清浮岛 {mv:,} px"
                  f"（标签 {_lab_stat[0]} 块/{_lab_stat[1]:,} px，蒙版 {_alp_stat[0]} 块/{_alp_stat[1]:,} px）")
        # 每轮可视化
        _rv = np.zeros((H, W, 3), np.uint8)
        for _i in range(n):
            _rv[labels == _i] = _pal_all[_i]
        # 本轮浮岛用红色标出
        _rv[_island_now[0] > 0] = (255, 0, 0)
        Image.fromarray(_rv).save(os.path.join(args.out, f"round{_round + 1:02d}_assign.png"))
        if _island_now[0].any():
            Image.fromarray(_island_now[0]).save(
                os.path.join(args.out, f"round{_round + 1:02d}_islands.png"))
        if changed == 0 and mv == 0:
            break
    print(f"[2] 代价函数归属完成，未归属 {int((O_has & (labels < 0)).sum()):,} px")
    _pal = _pal_all
    _vis = np.zeros((H, W, 3), np.float32)
    for _i in range(n):
        sel = labels == _i
        if not sel.any():
            continue
        # 按该层到边界的距离做权重，交界处与邻居混合 → 图上出现过渡色
        sd = sel.astype(np.uint8)
        dist_i = cv2.distanceTransform(sd, cv2.DIST_L2, 5)
        wgt = np.where(sel, np.clip(dist_i / 2.0, 0.25, 1.0), 0.0).astype(np.float32)
        _vis += wgt[:, :, None] * _pal[_i][None, None, :].astype(np.float32)
    _mx = _vis.max()
    if _mx > 0:
        _vis = np.clip(_vis / max(_mx / 240.0, 1e-6), 0, 255)
    _vis = _vis.astype(np.uint8)
    _img = Image.fromarray(_vis)
    _dr = ImageDraw.Draw(_img)
    try:
        _font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
    except Exception:
        _font = ImageFont.load_default()
    for _i in range(n):
        _ys, _xs = np.where(labels == _i)
        if len(_ys) < 30:
            continue
        _tx, _ty = int(_xs.mean()), int(_ys.mean())
        _lum = int(_pal[_i].astype(np.int16).dot([0.299, 0.587, 0.114]))
        _col = (0, 0, 0) if _lum > 128 else (255, 255, 255)
        _dr.text((_tx, _ty), layers[_i]["name"], fill=_col, font=_font, anchor="mm")
    _img.save(os.path.join(args.out, "A_assign.png"))


    # B. 邻居同色直通（radius 内按距离衰减）
    forced = np.zeros((H, W), bool)
    thresh = args.similar * 255.0
    radius = max(int(args.reach), 1)

    W_score = np.zeros((n, H, W), np.float32)
    weight_map = np.zeros((H, W), np.float32)
    pairs = []
    feather_px = max(float(args.feather_px), 0.5)
    for d in range(1, radius + 1):
        # 2px 羽化过渡：距离 1→1.0，2→0.5，3→0.25，越远越弱
        wgt = max(0.0, 1.0 - (d - 1) / (2.0 * feather_px))
        if wgt <= 0:
            continue
        for dy in (-d, 0, d):
            for dx in (-d, 0, d):
                if dy == 0 and dx == 0:
                    continue
                pairs.append((dy, dx, wgt))

    for _round_reach in range(64):
      todo0 = O_has & (labels < 0)
      if not todo0.any():
          break
      W_score[:] = 0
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
        cw = np.clip(1.0 - dd / max(2.0 * thresh, 1.0), 0.0, 1.0)   # 颜色羽化，无硬阈值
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
      weight_map[take] = bestw[take]
      forced |= take
      _reach_total = int(forced.sum())
      print(f"    邻域直通 第 {_round_reach + 1} 轮：{int(take.sum()):,} px（累计 {_reach_total:,} px）")

    left = int((O_has & (labels < 0)).sum())
    print(f"[3] 直通后未归属 {left:,} px   直通像素 {int(forced.sum()):,} px")

    # 权重图：每个被直通归属的像素，其最终得分归一化到 0-255
    wmax = float(weight_map.max()) if weight_map.max() > 0 else 1.0
    wvis = np.clip(weight_map / wmax * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(wvis).save(os.path.join(args.out, "B_weight.png"))
    if forced.any():
        vals = weight_map[forced]
        print(f"[3d] 权重图已出：直通像素权重 min {vals.min():.3f} / mean {vals.mean():.3f} / max {vals.max():.3f}")

    # B2. 几何补全：仍未归属的像素按「最近的已归属层」归属（不受颜色限制）
    left = int((O_has & (labels < 0)).sum())
    print(f"[3] 直通后未归属 {left:,} px   直通像素 {int(forced.sum()):,} px")

    if left > 0:
        k3 = np.ones((3, 3), np.uint8)
        filled_geo = 0
        for _r2 in range(left + 2):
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
            filled_geo += moved
        print(f"[3b] 几何补全：{filled_geo:,} px 归给最近的层   剩余未归属 "
              f"{int((O_has & (labels < 0)).sum()):,} px")

    # 未归属可视化（此处归属已全部完成，红点应为 0）
    _un = np.dstack([O[:, :, :3].copy(),
                     np.where(O_has, 90, 0).astype(np.uint8)])
    _uu = O_has & (labels < 0)
    _un[_uu] = (255, 0, 0, 255)
    Image.fromarray(_un, "RGBA").save(os.path.join(args.out, "A_unassigned.png"))
    print(f"[3c] 未归属可视化已出：红点 {int(_uu.sum()):,} px")
    Image.fromarray((forced.astype(np.uint8) * 255)).save(
        os.path.join(args.out, "B_forced.png"))

    # C. 孤立小块规则（跳过 forced）
    accepted = np.zeros((H, W), bool)
    rejected_px, rejected_blocks = 0, []
    for idx in range(n):
        sel = (labels == idx).astype(np.uint8)
        if not sel.any():
            continue
        nc, lab_c, st, _ = cv2.connectedComponentsWithStats(sel, 8)
        for ci in range(1, nc):
            area = int(st[ci, cv2.CC_STAT_AREA])
            blk = lab_c == ci
            isolated = area < args.min_patch and area < 0.5 * int(sel.sum())
            if not isolated or forced[blk].all() or forced[blk].any():
                accepted |= blk
                continue
            d = np.abs(layers[idx]["rgb"][blk].astype(np.int16) - O_rgb[blk]).max(axis=1)
            sim = 1.0 - float(d.mean()) / 255.0
            if sim >= args.sim:
                accepted |= blk
            else:
                rejected_px += area
                x, y, w_, h_ = [int(st[ci, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                         cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
                rejected_blocks.append({"layer": layers[idx]["name"], "px": area,
                                        "sim": round(sim, 3), "bbox": [x, y, x + w_, y + h_]})
    print(f"[4] 拒绝孤立小块 {len(rejected_blocks)} 个 / {rejected_px:,} px")
    Image.fromarray((accepted.astype(np.uint8) * 255)).save(
        os.path.join(args.out, "C_accepted.png"))
    _rej = np.zeros((H, W), np.uint8)
    for _r in rejected_blocks:
        _x0, _y0, _x1, _y1 = _r["bbox"]
        _rej[_y0:_y1, _x0:_x1] = 255
    Image.fromarray(_rej).save(os.path.join(args.out, "C_rejected.png"))

    # 边缘带 + 归属交界带：不参与贴合
    edge_band = np.zeros((H, W), bool)
    if args.edge_skip > 0:
        n_out = args.edge_skip_outer if args.edge_skip_outer >= 0 else args.edge_skip
        kk_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.edge_skip * 2 + 1,) * 2)
        kk_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n_out * 2 + 1,) * 2)
        for l in layers:
            sd = (l["alpha"] > 0).astype(np.uint8)
            if sd.sum() == 0:
                continue
            edge_band |= (sd > 0) & ~(cv2.erode(sd, kk_in) > 0)
            edge_band |= (cv2.dilate(sd, kk_out) > 0) & ~(sd > 0)
    if args.seam_skip > 0:
        b = np.zeros((H, W), bool)
        for v in neighbours(labels):
            valid = (labels >= 0) & (v >= 0)
            b |= valid & (labels != v)
        kk_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.seam_skip * 2 + 1,) * 2)
        edge_band |= (cv2.dilate(b.astype(np.uint8), kk_s) > 0) & O_has
    accepted &= ~edge_band
    print(f"[4b] 边缘/交界带豁免 {int(edge_band.sum()):,} px")

    if accepted.any():
        dist = cv2.distanceTransform(accepted.astype(np.uint8), cv2.DIST_L2, 5)
        x = np.clip((dist - 1.0) / max(args.seam_feather, 1.0), 0.0, 1.0)
        w = (1.0 - (1.0 - x) ** 3).astype(np.float32)
        for idx, l in enumerate(layers):
            sel = (labels == idx) & accepted
            if not sel.any():
                continue
            a = w[sel][:, None]
            selfc = l["self_rgb"][sel].astype(np.float32)
            oc = O[sel][:, :3].astype(np.float32)
            a[(selfc.sum(axis=1) == 0)] = 1.0
            l["rgb"][sel] = (selfc * (1 - a) + oc * a).astype(np.uint8)
    print(f"[5] 接受贴合 {int(accepted.sum()):,} px")

    _comp = np.zeros((H, W, 4), np.uint8)
    for _l in layers:
        _m = _l["alpha"] > 0
        _comp[_m, :3] = _l["rgb"][_m]
        _comp[_m, 3] = 255
    _bg = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    _bg.alpha_composite(Image.fromarray(_comp, "RGBA"))
    _bg.convert("RGB").save(os.path.join(args.out, "D_colors.png"))

    # D2. 边界内收带：上层贴合自身色，下层贴合 3x3 平均色
    if args.band_inward > 0:
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (args.band_inward * 2 + 1,) * 2)
        band_px = 0
        band_all = np.zeros((H, W), bool)
        changed_all = np.zeros((H, W), bool)
        for idx in range(n):
            A = layers[idx]
            solidA = A["alpha"] > 0
            if solidA.sum() < 50:
                continue
            band = solidA & ~(cv2.erode(solidA.astype(np.uint8), kk) > 0)
            if not band.any():
                continue
            # 上层：边缘内收带贴自身的颜色
            _pre = A["rgb"].copy()
            A["rgb"][band] = A["self_rgb"][band]
            _dA = np.abs(_pre.astype(np.int16) - A["rgb"].astype(np.int16)).max(axis=2) > 0
            changed_all |= band & _dA
            band_all |= band
            # 下层：在该带位置有内容的层，颜色改为自己的 3x3 平均色
            for j in range(idx + 1, n):
                B = layers[j]
                ov = band & (B["alpha"] > 0)
                if not ov.any():
                    continue
                # 3x3 均值只统计层内像素
                mB = (B["alpha"] > 0).astype(np.float32)
                num = cv2.blur(B["rgb"].astype(np.float32) * mB[:, :, None], (3, 3))
                den = cv2.blur(mB, (3, 3))
                avgB = (num / np.maximum(den, 1e-6)[:, :, None]).astype(np.uint8)
                _preB = B["rgb"].copy()
                B["rgb"][ov] = avgB[ov]
                _dB = np.abs(_preB.astype(np.int16) - B["rgb"].astype(np.int16)).max(axis=2) > 0
                changed_all |= ov & _dB
            band_px += int(band.sum())
        print(f"[5d] 边界内收带 {args.band_inward}px：{band_px:,} px（上层自身色 / 下层 3x3 均值）")
        Image.fromarray((band_all.astype(np.uint8) * 255)).save(
            os.path.join(args.out, "D2_band.png"))
        Image.fromarray((changed_all.astype(np.uint8) * 255)).save(
            os.path.join(args.out, "D2_changed.png"))

    # E. 清除浮岛（贴合算法内部）：对每层蒙版做连通域过滤，小碎块归入相邻大部
    if args.prune_island > 0:
        prune_skip = {x.strip() for x in args.prune_skip.split(",") if x.strip()}
        moved_total, deleted_total, blobs_total = 0, 0, 0
        island_vis = np.zeros((H, W), np.uint8)
        for _round in range(8):
            moved = 0
            for idx in range(n):
                L = layers[idx]
                if L["name"] in prune_skip:
                    continue
                a = L["alpha"]
                a[a <= args.alpha_th] = 0          # 弱透明点先归零，避免残留在蒙版里
                solid = (a > 0).astype(np.uint8)
                l_total = int(solid.sum())
                if l_total < args.prune_min_layer or l_total == 0:
                    continue
                nc, lab_c, st, _ = cv2.connectedComponentsWithStats(solid, 8)
                if nc <= 1:
                    continue
                areas = [(int(st[c, cv2.CC_STAT_AREA]), c) for c in range(1, nc)]
                areas.sort(reverse=True)
                for area, ci in areas[1:]:
                    if area >= args.prune_island or area >= 0.05 * l_total:
                        continue
                    blk = lab_c == ci
                    # 四邻看谁在包围它
                    votes = {}
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ys2 = slice(max(0, -dy), H - max(0, dy))
                        xs2 = slice(max(0, -dx), W - max(0, dx))
                        b = blk[ys2, xs2]
                        for jdx in range(n):
                            if jdx == idx:
                                continue
                            nb = layers[jdx]["alpha"][ys2, xs2][b]
                            cnt = int((nb > 0).sum())
                            if cnt:
                                votes[jdx] = votes.get(jdx, 0) + cnt
                    island_vis[blk] = 255
                    a[blk] = 0
                    if votes:
                        tgt = max(votes, key=votes.get)
                        layers[tgt]["alpha"][blk] = 255
                        layers[tgt]["rgb"][blk] = O[blk][:, :3]
                        moved += int(area)
                    else:
                        deleted_total += int(area)
                    blobs_total += 1
            moved_total += moved
            if moved == 0:
                break
        Image.fromarray(island_vis).save(os.path.join(args.out, "E_islands.png"))
        if blobs_total:
            print(f"[5b] 清除浮岛 {blobs_total} 块：并入相邻层 {moved_total:,} px / 删除噪声 {deleted_total:,} px")


    # G. 缺口补丁：原图有内容但所有层都没覆盖 → 并按环上接触最多的层
    if args.patch_gap:
        comp = np.zeros((H, W), bool)
        for l in layers:
            comp |= (l["alpha"] > 0)
        gap = O_has & ~comp
        if gap.any():
            nc, lab_c, st, _ = cv2.connectedComponentsWithStats(gap.astype(np.uint8), 8)
            kk3 = np.ones((3, 3), np.uint8)
            patched_px, patched_blk = 0, 0
            for ci in range(1, nc):
                area = int(st[ci, cv2.CC_STAT_AREA])
                if args.patch_max > 0 and area > args.patch_max:
                    continue
                blk = lab_c == ci
                ring = (cv2.dilate(blk.astype(np.uint8), kk3) > 0) & ~blk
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
                patched_px += area
                patched_blk += 1
            print(f"[6b] 缺口补丁：{patched_blk} 块 / {patched_px:,} px 并入相邻层")

    dst = os.path.join(args.out, os.path.splitext(os.path.basename(args.psd))[0] + "_fitv2.psd")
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
    print(f"[6] 写回 {dst}  {os.path.getsize(dst)/1024/1024:.2f} MB")

    comp = np.zeros((H, W, 4), np.uint8)
    for l in layers:
        m = l["alpha"] > 0
        comp[m, :3] = l["self_rgb"][m]
        comp[m, 3] = 255
    C_has = comp[:, :, 3] > args.alpha_th
    both = O_has & C_has
    d = np.abs(O[:, :, :3].astype(np.int16) - comp[:, :, :3].astype(np.int16)).max(axis=2)
    print(f"[7] 合成：平均色差 {float(d[both].mean()):.2f}  色差>0 {int((both&(d>0)).sum()):,}  "
          f"缺失 {int((O_has&~C_has).sum()):,}")

    bg = Image.new("RGBA", (W, H), (255, 255, 255, 255))
    bg.alpha_composite(Image.fromarray(comp, "RGBA"))
    bg.convert("RGB").save(os.path.join(args.out, "composite_fitv2.png"))
    Image.fromarray((accepted.astype(np.uint8) * 255)).save(os.path.join(args.out, "accepted.png"))
    Image.fromarray((forced.astype(np.uint8) * 255)).save(os.path.join(args.out, "forced.png"))
    json.dump({"edge_skip": args.edge_skip, "similar": args.similar, "w": args.w, "min_patch": args.min_patch,
               "sim": args.sim, "forced": int(forced.sum()), "accepted": int(accepted.sum()),
               "unassigned": left, "rejected_px": rejected_px,
               "rejected_blocks": rejected_blocks,
               "mean_diff": round(float(d[both].mean()), 2),
               "color_diff_px": int((both & (d > 0)).sum())},
              open(os.path.join(args.out, "fitv2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"\n输出 {args.out}")


if __name__ == "__main__":
    main()
