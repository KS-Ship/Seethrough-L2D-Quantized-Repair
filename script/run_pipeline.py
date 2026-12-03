# -*- coding: utf-8 -*-
"""跑 Seethrough-L2D-Quantized-Repair：取交集 → 重排 → 缺件归属 → 贴合（交界豁免 + 递归羽化写色）→ 二值化 → 场羽化。

用法：python run_pipeline.py --split <拆分 psd> --orig <原图> --out <目录>

产物：<out>/1isect、2reorder、3simsplit、4fit、5bin、6feather
"""
import argparse
import glob
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def find_psd(d, prefer=""):
    files = sorted(glob.glob(os.path.join(d, "*.psd")), key=os.path.getmtime)
    if prefer:
        hit = [f for f in files if prefer in os.path.basename(f)]
        if hit:
            return hit[-1]
    if not files:
        raise SystemExit(f"目录里没有 psd: {d}")
    return files[-1]


def run(title, script, args, quiet_filter=None):
    cmd = [PY, os.path.join(HERE, script)] + args
    print(f"\n{'=' * 62}\n{title}\n{'=' * 62}")
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    for line in out.splitlines():
        if not line.strip():
            continue
        if quiet_filter and not any(k in line for k in quiet_filter):
            continue
        print("  " + line)
    if proc.returncode != 0:
        print(out[-3000:])
        raise SystemExit(f"{title} 失败（exit {proc.returncode}）")
    print(f"  —— 用时 {time.time() - t0:.1f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, help="See-through 拆分出来的 psd")
    ap.add_argument("--orig", required=True, help="原图 png")
    ap.add_argument("--out", required=True, help="输出根目录")
    ap.add_argument("--skip-reorder", action="store_true")
    ap.add_argument("--skip-simsplit", action="store_true")
    ap.add_argument("--skip-fit", action="store_true")

    ap.add_argument("--similar", default="0.20")
    ap.add_argument("--w", default="0.2")
    ap.add_argument("--min-patch", default="200")
    ap.add_argument("--sim", default="0.90")
    ap.add_argument("--island-protect", default="200")
    ap.add_argument("--prune-island", default="200")
    ap.add_argument("--prune-skip", default="eyelash-l,eyelash-r")
    ap.add_argument("--prune-min-layer", default="500")
    ap.add_argument("--edge-skip", default="0")
    ap.add_argument("--edge-skip-outer", default="0")
    ap.add_argument("--seam-skip", default="4")
    ap.add_argument("--seam-feather", default="5")
    ap.add_argument("--face-restore", default="0")
    ap.add_argument("--tie-top", default="0.05")
    ap.add_argument("--reach", default="3")
    ap.add_argument("--feather-px", default="2")
    ap.add_argument("--patch-gap", default="1")
    ap.add_argument("--iters", default="20")

    ap.add_argument("--bin-th", default="1")
    ap.add_argument("--feather-px-final", default="2")
    ap.add_argument("--feather-curve", default="2")
    ap.add_argument("--curve", default="1")
    ap.add_argument("--agg", default="min")
    ap.add_argument("--skip-layers", default="eyelash-l,eyelash-r")
    ap.add_argument("--simsplit-tol", default="20")
    ap.add_argument("--simsplit-iters", default="200")
    args = ap.parse_args()

    root = os.path.abspath(args.out)
    os.makedirs(root, exist_ok=True)
    d1 = os.path.join(root, "1isect")
    d2 = os.path.join(root, "2reorder")
    d3 = os.path.join(root, "3simsplit")
    d4 = os.path.join(root, "4fit")
    d5 = os.path.join(root, "5bin")
    d6 = os.path.join(root, "6feather")
    for d in (d1, d2, d3, d4, d5, d6):
        os.makedirs(d, exist_ok=True)

    print(f"拆分输入 : {args.split}")
    print(f"原图     : {args.orig}")
    print(f"输出根目录: {root}")
    t_all = time.time()

    # ① 取交集
    run("① 取交集", "intersect_with_orig.py",
        ["--psd", args.split, "--orig", args.orig, "--out", d1],
        quiet_filter=["合计", "写回"])
    cur = find_psd(d1, "_isect")

    # ② 重排
    if not args.skip_reorder:
        run("② 贪心重排", "reorder_layers.py",
            ["--psd", cur, "--orig", args.orig, "--out", d2],
            quiet_filter=["当前顺序误差", "重排后误差", "写回"])
        cur = find_psd(d2, "_reordered")
    else:
        print("\n[跳过] ② 重排")

    # ③ 缺件归属
    if not args.skip_simsplit:
        run("③ 缺件归属（只补真空缺）", "similarity_split.py",
            ["--psd", cur, "--orig", args.orig, "--out", d3,
             "--tol", args.simsplit_tol, "--iters", args.simsplit_iters],
            quiet_filter=["种子", "生长结束", "未分配", "写回", "新增"])
        cur = find_psd(d3, "_simsplit")
    else:
        print("\n[跳过] ③ 缺件归属")

    # ④ 贴合
    if args.skip_fit:
        print("\n[跳过] ④ 贴合")
    else:
        run("④ 贴合", "fit_with_similarity_propagation.py",
            ["--psd", cur, "--orig", args.orig, "--out", d4,
             "--similar", args.similar, "--w", args.w,
             "--min-patch", args.min_patch, "--sim", args.sim,
             "--island-protect", args.island_protect,
             "--prune-island", args.prune_island,
             "--prune-skip", args.prune_skip,
             "--prune-min-layer", args.prune_min_layer,
             "--edge-skip", args.edge_skip,
             "--edge-skip-outer", args.edge_skip_outer,
             "--seam-skip", args.seam_skip,
             "--seam-feather", args.seam_feather,
             "--face-restore", args.face_restore,
             "--tie-top", args.tie_top,
             "--reach", args.reach, "--feather-px", args.feather_px,
             "--patch-gap", args.patch_gap, "--iters", args.iters],
            quiet_filter=["同分取上层", "直通后", "几何补全", "未归属可视化",
                          "拒绝孤立", "边缘带", "交界带", "face", "接受贴合", "缺口补丁", "写回", "合成"])
        cur = find_psd(d4, "_fitv2")

    # ⑤ 二值化
    run("⑤ 二值化（0 容差，睫毛白名单）", "binarize_alpha.py",
        ["--psd", cur, "--out", d5, "--th", args.bin_th, "--skip", args.skip_layers],
        quiet_filter=["半透明像素合计", "写回"])
    cur = find_psd(d5, "hard_edge")

    # ⑥ 场羽化（场运算 + 幂次滑落）
    run("⑥ 场羽化（全画布距离场 + 二次滑落）", "feather_field.py",
        ["--psd", cur, "--out", d6, "--px", args.feather_px_final,
         "--curve", args.feather_curve, "--skip", args.skip_layers],
        quiet_filter=["半透明过渡像素", "写回"])

    final = find_psd(d6)
    print(f"\n{'=' * 62}")
    print(f"全部完成，用时 {time.time() - t_all:.1f}s")
    print(f"最终 PSD: {final}")
    print(f"合成图  : {os.path.join(d6, 'composite.png')}")
    print("=" * 62)


if __name__ == "__main__":
    main()
