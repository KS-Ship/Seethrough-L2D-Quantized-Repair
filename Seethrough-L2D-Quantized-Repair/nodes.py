# -*- coding: utf-8 -*-
"""Live2D 后处理节点：接在 See-through 拆分的 psd_path 后面，跑 Seethrough-L2D-Quantized-Repair。"""
import os

import numpy as np
import torch

try:
    import folder_paths
except ImportError:
    folder_paths = None

from .core import postprocess, load_psd_layers, composite, build_psd_from_info


def _output_dir(subdir="live2d_post"):
    if folder_paths is None:
        raise RuntimeError("本节点需在 ComfyUI 内运行（folder_paths 不可用）")
    sub = os.path.basename(str(subdir).strip().replace("..", "")) or "live2d_post"
    return os.path.join(folder_paths.get_output_directory(), sub)


class Live2D_PostProcess:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "psd_path": ("STRING", {"forceInput": True}),
                "image": ("IMAGE",),
            },
            "optional": {
                "mask": ("MASK",),
                "prefix": ("STRING", {"default": "live2d_final"}),
                "skip_reorder": ("BOOLEAN", {"default": False}),
                "skip_simsplit": ("BOOLEAN", {"default": False}),
                "skip_fit": ("BOOLEAN", {"default": False}),
                "feather_px": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 30.0, "step": 0.5}),
                "feather_curve": ("FLOAT", {"default": 2.0, "min": 0.5, "max": 6.0, "step": 0.5}),
                "skip_layers": ("STRING", {"default": "eyelash-l,eyelash-r"}),
                "bin_th": ("INT", {"default": 1, "min": 1, "max": 255}),
                "max_gap_ratio": ("FLOAT", {"default": 0.30, "min": 0.05, "max": 1.0, "step": 0.05}),
                "out_subdir": ("STRING", {"default": "live2d_post"}),
            },
        }

    RETURN_TYPES = ("STRING", "IMAGE")
    RETURN_NAMES = ("psd_path", "preview")
    FUNCTION = "run"
    CATEGORY = "Live2D"

    @classmethod
    def IS_CHANGED(cls, psd_path, image, mask=None, **kwargs):
        parts = [str(psd_path), str(kwargs.get("prefix", "")),
                 str(kwargs.get("out_subdir", "")), str(kwargs.get("feather_px", "")),
                 str(kwargs.get("skip_layers", "")), str(kwargs.get("max_gap_ratio", ""))]
        try:
            parts.append(str(os.path.getmtime(psd_path)))
        except OSError:
            pass
        return "|".join(parts)

    def run(self, psd_path, image, mask=None, prefix="live2d_final", skip_reorder=False,
            skip_simsplit=False, skip_fit=False, feather_px=2.0, feather_curve=2.0,
            skip_layers="eyelash-l,eyelash-r", bin_th=1, max_gap_ratio=0.30,
            out_subdir="live2d_post"):
        if int(image.shape[0]) > 1:
            print(f"[warn] 输入为 {int(image.shape[0])} 张，只处理第一张")
        img = (image[0].cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        if mask is not None:
            m = mask[0].cpu().numpy()
            alpha = ((1.0 - m) * 255.0).clip(0, 255).astype(np.uint8)
            rgba = np.dstack([img[:, :, :3], alpha])
        else:
            rgba = np.dstack([img[:, :, :3], np.full(img.shape[:2], 255, np.uint8)])
        skip = tuple(x.strip() for x in skip_layers.split(",") if x.strip())
        if str(psd_path).lower().endswith(".json"):
            psd_path = build_psd_from_info(psd_path, _output_dir(out_subdir), prefix=f"{prefix}_split")
        if not os.path.exists(psd_path):
            raise RuntimeError(f"PSD 不存在：{psd_path}（info_file 是 JSON 时需同目录存在层 PNG）")
        dst, comp = postprocess(
            psd_path, rgba, _output_dir(out_subdir), prefix=prefix,
            skip_reorder=bool(skip_reorder), skip_simsplit=bool(skip_simsplit),
            skip_fit=bool(skip_fit), feather_px=float(feather_px),
            feather_curve=float(feather_curve), skip_layers=skip, bin_th=int(bin_th),
            max_gap_ratio=float(max_gap_ratio),
        )
        t = torch.from_numpy(comp[:, :, :3].astype(np.float32) / 255.0).unsqueeze(0)
        return (dst, t)


class Live2D_PSDPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"psd_path": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "Live2D"

    def run(self, psd_path):
        layers, W, H = load_psd_layers(psd_path)
        comp = composite(layers, W, H)
        t = torch.from_numpy(comp[:, :, :3].astype(np.float32) / 255.0).unsqueeze(0)
        return (t,)


NODE_CLASS_MAPPINGS = {
    "Live2D_PostProcess": Live2D_PostProcess,
    "Live2D_PSDPreview": Live2D_PSDPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Live2D_PostProcess": "Live2D PostProcess (Seethrough-L2D-Quantized-Repair)",
    "Live2D_PSDPreview": "Live2D PSD Preview",
}
