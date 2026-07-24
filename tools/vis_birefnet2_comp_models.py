"""Generate reproducible visual assets for the BiRefNet model-comparison figure.

The default invocation reproduces the paper-candidate racket example. Custom
images are accepted as a 1+N list, with optional one-to-one GT and ROI lists.
"""

import argparse
import hashlib
import re
import sys
from contextlib import nullcontext
from pathlib import Path

import cv2
import matplotlib as mpl
import numpy as np
import torch
from PIL import Image, ImageDraw


SERIES_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERIES_ROOT / "tools"))

from vis_mech_common import (  # noqa: E402
    BiRefNet2,
    check_state_dict,
    config,
    prepare_input,
)


DEFAULT_IMAGE = Path(
    "/workspace/datasets/others/dis/DIS5K/DIS-TE4/im/"
    "20#Sports#8#Racket#32593233797_f9a07ba7f1_o.jpg"
)
DEFAULT_GT = Path(
    "/workspace/datasets/others/dis/DIS5K/DIS-TE4/gt/"
    "20#Sports#8#Racket#32593233797_f9a07ba7f1_o.png"
)
DEFAULT_CKPT = Path(
    "/workspace/BiRefNet-series/final_results-BiRefNet2/"
    "BiRefNet2-DIS-epoch_32/BiRefNet2-DIS-epoch_32.pth"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "tools" / "vis_res" / "birefnet2_comp_models"
DEFAULT_ROI = (2600, 0, 3400, 800)
GRID_COLORS = ((202, 77, 73), (54, 116, 166), (50, 142, 112), (210, 153, 45))


def _parse_roi(value):
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("ROI must be x0,y0,x1,y1")
    return tuple(parts)


def _slug(path):
    stem = path.stem
    fields = stem.split("#")
    if len(fields) >= 5:
        stem = f"{fields[-2]}_{fields[-1].split('_')[0]}"
    return re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()


def _sha256(path, chunk_size=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_gt(path, shape):
    gt = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gt is None:
        raise FileNotFoundError(path)
    if gt.shape != shape:
        gt = cv2.resize(gt, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return gt


def _save_rgb(path, array, quality=95):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.asarray(array, dtype=np.uint8), mode="RGB")
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(path, quality=quality, subsampling=0)
    else:
        image.save(path)


def _save_gray(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8), mode="L").save(path)


def _fit_long_side(array, max_side=1600, interpolation=cv2.INTER_AREA):
    height, width = array.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return array
    return cv2.resize(array, (round(width * scale), round(height * scale)), interpolation=interpolation)


def _validate_roi(roi, shape):
    x0, y0, x1, y1 = roi
    height, width = shape
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"ROI {roi} is outside image bounds {(width, height)}")
    return roi


def _auto_roi(image, gt=None):
    height, width = image.shape[:2]
    side = max(64, min(height, width) // 4)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    score = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    if gt is not None:
        mask = (gt > 127).astype(np.uint8)
        boundary = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((9, 9), np.uint8))
        score *= 0.35 + 0.65 * cv2.GaussianBlur(boundary.astype(np.float32), (0, 0), 9)
    pooled = cv2.boxFilter(score, -1, (side, side), normalize=True)
    _, _, _, center = cv2.minMaxLoc(pooled)
    x0 = min(max(center[0] - side // 2, 0), width - side)
    y0 = min(max(center[1] - side // 2, 0), height - side)
    return x0, y0, x0 + side, y0 + side


def _normalize_map(array, low=2.0, high=98.0):
    finite = np.asarray(array, dtype=np.float32)
    lo, hi = np.percentile(finite[np.isfinite(finite)], [low, high])
    if hi <= lo:
        hi = lo + 1e-6
    return np.clip((finite - lo) / (hi - lo), 0.0, 1.0), float(lo), float(hi)


def _colorize(array, cmap):
    normalized, lo, hi = _normalize_map(array)
    rgb = mpl.colormaps[cmap](normalized)[..., :3]
    return (rgb * 255).astype(np.uint8), lo, hi


def _overlay(image, response, cmap, alpha=0.58):
    color, lo, hi = _colorize(response, cmap)
    if color.shape[:2] != image.shape[:2]:
        color = cv2.resize(color, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
    blended = image.astype(np.float32) * (1.0 - alpha) + color.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8), lo, hi


def _load_model(ckpt, device):
    model = BiRefNet2(bb_pretrained=False)
    state = check_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


class ResponseCapture:
    """Reduce mechanism tensors inside hooks before transferring them to CPU."""

    def __init__(self, model, top_k):
        self.top_k = top_k
        self.gate_mean = {}
        self.gate_topk = {}
        self.gate_indices = {}
        self.raw_ir = {}
        self.selected_ir = {}
        self.or_attention = {}
        self.handles = []

        for stage_name, module in model.decoder.inward_refs.items():
            stage = int(stage_name)
            target = module.gate.gate_proj if hasattr(module.gate, "gate_proj") else module.gate.conv_out
            self.handles.append(target.register_forward_hook(self._gate_hook(stage)))
            self.handles.append(module.ipt_blk.register_forward_hook(self._rms_hook(self.raw_ir, stage)))
            self.handles.append(module.gate.register_forward_hook(self._rms_hook(self.selected_ir, stage)))

        or_module = model.decoder.or_module
        if or_module is not None and len(or_module.stages) > 2:
            target = or_module.stages[2].gdt_convs_attn[0]
            self.handles.append(target.register_forward_hook(self._or_hook(2)))

    def _gate_hook(self, stage):
        def hook(_module, _inputs, output):
            gate = torch.sigmoid(output.detach().float())
            self.gate_mean[stage] = gate.mean(dim=1).squeeze(0).cpu().numpy()
            scores = gate[0].flatten(1).std(dim=1)
            count = min(self.top_k, gate.shape[1])
            indices = scores.topk(count).indices
            self.gate_topk[stage] = gate[0, indices].mean(dim=0).cpu().numpy()
            self.gate_indices[stage] = indices.cpu().tolist()
        return hook

    @staticmethod
    def _rms_hook(store, stage):
        def hook(_module, _inputs, output):
            rms = output.detach().float().square().mean(dim=1).sqrt()
            store[stage] = rms.squeeze(0).cpu().numpy()
        return hook

    def _or_hook(self, stage):
        def hook(_module, _inputs, output):
            attention = torch.sigmoid(output.detach().float()).mean(dim=1)
            self.or_attention[stage] = attention.squeeze(0).cpu().numpy()
        return hook

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def _forward(model, tensor, device):
    autocast = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), autocast:
        outputs = model(tensor)
    return outputs[-1].detach().float().cpu()


def _make_challenge_assets(image, roi, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = roi
    patch = image[y0:y1, x0:x1]
    _save_rgb(output_dir / "patch_original.png", patch)

    reconstructions = {}
    for factor in (4, 16, 32):
        width = max(1, patch.shape[1] // factor)
        height = max(1, patch.shape[0] // factor)
        small = cv2.resize(patch, (width, height), interpolation=cv2.INTER_AREA)
        restored = cv2.resize(small, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_LINEAR)
        reconstructions[factor] = restored
        _save_rgb(output_dir / f"patch_down{factor}_up.png", restored)

    difference = np.linalg.norm(patch.astype(np.float32) - reconstructions[32].astype(np.float32), axis=2)
    normalized, _, _ = _normalize_map(difference)
    _save_gray(output_dir / "lost_detail.png", normalized * 255)
    red = np.array((197, 65, 65), dtype=np.float32)
    weight = (0.12 + 0.72 * normalized)[..., None]
    overlay = patch.astype(np.float32) * (1.0 - weight) + red * weight
    _save_rgb(output_dir / "lost_detail_overlay.png", np.clip(overlay, 0, 255))


def _draw_roi_source(image, roi, output_path):
    preview = _fit_long_side(image.copy())
    scale_x = preview.shape[1] / image.shape[1]
    scale_y = preview.shape[0] / image.shape[0]
    box = tuple(round(value * scale_x if index % 2 == 0 else value * scale_y) for index, value in enumerate(roi))
    canvas = Image.fromarray(preview)
    ImageDraw.Draw(canvas).rectangle(box, outline=(0, 127, 115), width=7)
    canvas.save(output_path)


def _make_channel_stack(patches, colors, output_path):
    tile = 190
    offset = 34
    canvas = Image.new("RGBA", (tile + offset * (len(patches) - 1) + 8, tile + offset * (len(patches) - 1) + 8), (255, 255, 255, 0))
    for index, (patch, color) in enumerate(zip(patches, colors)):
        card = Image.fromarray(cv2.resize(patch, (tile, tile), interpolation=cv2.INTER_AREA)).convert("RGBA")
        draw = ImageDraw.Draw(card)
        draw.rectangle((1, 1, tile - 2, tile - 2), outline=tuple(color) + (255,), width=6)
        canvas.alpha_composite(card, (index * offset + 4, index * offset + 4))
    canvas.save(output_path)


def _make_grid_split_assets(image, roi, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    tile_h, tile_w = height // 2, width // 2
    x0, y0, x1, y1 = roi
    patch_w = min(x1 - x0, tile_w)
    patch_h = min(y1 - y0, tile_h)
    offset_x = min(x0 % tile_w, tile_w - patch_w)
    offset_y = min(y0 % tile_h, tile_h - patch_h)

    patches = []
    boxes = []
    for row in range(2):
        for col in range(2):
            left = col * tile_w + offset_x
            top = row * tile_h + offset_y
            box = (left, top, left + patch_w, top + patch_h)
            boxes.append(box)
            patches.append(image[top:top + patch_h, left:left + patch_w])

    preview = _fit_long_side(image.copy())
    sx, sy = preview.shape[1] / width, preview.shape[0] / height
    canvas = Image.fromarray(preview)
    draw = ImageDraw.Draw(canvas)
    draw.line((round(tile_w * sx), 0, round(tile_w * sx), preview.shape[0]), fill=(235, 235, 235), width=7)
    draw.line((0, round(tile_h * sy), preview.shape[1], round(tile_h * sy)), fill=(235, 235, 235), width=7)
    for box, color in zip(boxes, GRID_COLORS):
        scaled = (round(box[0] * sx), round(box[1] * sy), round(box[2] * sx), round(box[3] * sy))
        draw.rectangle(scaled, outline=color, width=8)
    canvas.save(output_dir / "grid_split_source.png")

    for index, patch in enumerate(patches):
        _save_rgb(output_dir / f"grid_patch_{index:02d}.png", patch)
    _make_channel_stack(patches, GRID_COLORS, output_dir / "grid_split_stack.png")

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    lap_color, _, _ = _colorize(laplacian, "inferno")
    _save_rgb(output_dir / "v1_laplacian_full.png", _fit_long_side(lap_color))
    _save_rgb(output_dir / "v1_laplacian_roi.png", lap_color[y0:y1, x0:x1])


def _make_s2d_assets(image, roi, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = roi
    patch = image[y0:y1, x0:x1]
    height, width = patch.shape[:2]
    half_h, half_w = height // 2, width // 2
    quadrants = (
        patch[:half_h, :half_w],
        patch[:half_h, half_w:2 * half_w],
        patch[half_h:2 * half_h, :half_w],
        patch[half_h:2 * half_h, half_w:2 * half_w],
    )
    _save_rgb(output_dir / "s2d_local_patch.png", patch)
    source = Image.fromarray(patch.copy())
    draw = ImageDraw.Draw(source)
    draw.line((half_w, 0, half_w, height), fill=(255, 255, 255), width=6)
    draw.line((0, half_h, width, half_h), fill=(255, 255, 255), width=6)
    source.save(output_dir / "s2d_source.png")
    for index, quadrant in enumerate(quadrants):
        _save_rgb(output_dir / f"s2d_patch_{index:02d}.png", quadrant)
    _make_channel_stack(quadrants, GRID_COLORS, output_dir / "s2d_stack.png")


def _response_assets(image, roi, capture, prediction, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    x0, y0, x1, y1 = roi
    stats = {}

    def save_response(name, response, cmap, save_overlay=False):
        full = cv2.resize(response, (width, height), interpolation=cv2.INTER_LINEAR)
        crop = full[y0:y1, x0:x1]
        color, lo, hi = _colorize(crop, cmap)
        _save_rgb(output_dir / f"{name}_response_roi.png", color)
        stats[name] = {"min": float(response.min()), "max": float(response.max()), "p02": lo, "p98": hi}
        if save_overlay:
            crop_overlay, _, _ = _overlay(image[y0:y1, x0:x1], crop, cmap)
            _save_rgb(output_dir / f"{name}_overlay_roi.png", crop_overlay)
            preview = _fit_long_side(image)
            full_preview = cv2.resize(full, (preview.shape[1], preview.shape[0]), interpolation=cv2.INTER_LINEAR)
            full_overlay, _, _ = _overlay(preview, full_preview, cmap)
            _save_rgb(output_dir / f"{name}_overlay_full.png", full_overlay)

    for stage in sorted(capture.gate_mean):
        save_response(f"sgg_s{stage}_mean", capture.gate_mean[stage], "magma", stage in {2, 4})
        save_response(f"sgg_s{stage}_top12", capture.gate_topk[stage], "magma", stage in {2, 4})
    for stage in sorted(capture.raw_ir):
        save_response(f"raw_ir_s{stage}", capture.raw_ir[stage], "viridis", False)
        save_response(f"selected_ir_s{stage}", capture.selected_ir[stage], "viridis", stage == 4)
    for stage, response in sorted(capture.or_attention.items()):
        save_response(f"or_s{stage}_mean", response, "inferno", True)

    pred = torch.sigmoid(prediction).squeeze().numpy()
    pred_full = cv2.resize(pred, (width, height), interpolation=cv2.INTER_LINEAR)
    _save_gray(output_dir / "prediction_full.png", _fit_long_side(pred_full) * 255)
    _save_gray(output_dir / "prediction_roi.png", pred_full[y0:y1, x0:x1] * 255)
    return stats


def _write_info(path, image_path, gt_path, ckpt, ckpt_hash, roi, capture, hook_diff, stats):
    lines = [
        f"# Mechanism assets: {image_path.stem}",
        "",
        f"- Input: {image_path}",
        f"- GT: {gt_path if gt_path is not None else 'not provided'}",
        f"- Checkpoint: {ckpt}",
        f"- Checkpoint SHA256: `{ckpt_hash}`",
        f"- Native ROI `(x0, y0, x1, y1)`: `{roi}`",
        f"- Model input: `{tuple(config.size)}`",
        f"- Hooked vs unhooked final-logit max absolute difference: `{hook_diff:.9g}`",
        "",
        "## Exact visualization definitions",
        "",
        "- SGG mean: channel mean of `sigmoid(gate_logits)`.",
        f"- SGG top-{capture.top_k}: mean of the {capture.top_k} gate channels with highest spatial standard deviation.",
        "- Raw/selected IR: channel RMS before/after SGG multiplication.",
        "- OR s2: channel mean of `sigmoid(gdt_convs_attn[0] logits)`; inference injects `1 + attention`.",
        "- Response PNGs use per-map 2nd--98th percentile normalization; raw min/max are listed below.",
        "- Challenge tiles are deterministic RGB downsample-and-upsample illustrations, not learned feature maps.",
        "- The v1 Laplacian is an image-derived raw-edge reference, not a v1 checkpoint response.",
        "",
        "## Selected SGG channels",
        "",
    ]
    for stage, indices in sorted(capture.gate_indices.items()):
        lines.append(f"- s{stage}: `{indices}`")
    lines.extend(["", "## Response statistics", ""])
    for name, values in sorted(stats.items()):
        lines.append(
            f"- {name}: min={values['min']:.6g}, max={values['max']:.6g}, "
            f"roi-p02={values['p02']:.6g}, roi-p98={values['p98']:.6g}"
        )
    path.write_text("\n".join(lines) + "\n")


def _resolve_inputs(args, parser):
    default_run = args.image is None
    images = [DEFAULT_IMAGE] if default_run else [Path(path) for path in args.image]
    if args.gt is None:
        gts = [DEFAULT_GT] if default_run else [None] * len(images)
    else:
        if len(args.gt) != len(images):
            parser.error("--gt must contain exactly one path per --image")
        gts = [Path(path) for path in args.gt]
    if args.roi is None:
        rois = [DEFAULT_ROI] if default_run else [None] * len(images)
    else:
        if len(args.roi) != len(images):
            parser.error("repeat --roi exactly once per --image")
        rois = args.roi
    return images, gts, rois


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", nargs="+", help="one or more input images; omit for the paper sample")
    parser.add_argument("--gt", nargs="+", help="optional one-to-one GT paths")
    parser.add_argument("--roi", action="append", type=_parse_roi, help="repeat x0,y0,x1,y1 once per image")
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--top-k", type=int, default=12)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-hook-check", action="store_true", help="skip the second unhooked forward")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    images, gts, rois = _resolve_inputs(args, parser)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if args.top_k < 1:
        parser.error("--top-k must be positive")

    ckpt = args.ckpt.resolve()
    ckpt_hash = _sha256(ckpt)
    print(f"Loading strict checkpoint: {ckpt}")
    print(f"SHA256: {ckpt_hash}")
    model = _load_model(ckpt, device)

    for index, (image_path, gt_path, requested_roi) in enumerate(zip(images, gts, rois), start=1):
        image_path = image_path.resolve()
        gt_path = gt_path.resolve() if gt_path is not None else None
        image = _read_rgb(image_path)
        gt = _read_gt(gt_path, image.shape[:2]) if gt_path is not None else None
        roi = _validate_roi(requested_roi or _auto_roi(image, gt), image.shape[:2])
        sample_dir = args.output_dir.resolve() / _slug(image_path)
        challenge_dir = sample_dir / "01_challenge"
        v1_dir = sample_dir / "02_birefnet"
        v2_dir = sample_dir / "03_birefnet2"
        sample_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{index}/{len(images)}] {image_path.name}")
        print(f"  ROI: {roi}")
        _save_rgb(sample_dir / "input.jpg", image)
        _draw_roi_source(image, roi, sample_dir / "roi_overlay.png")
        if gt is not None:
            _save_gray(sample_dir / "gt.png", gt)
            x0, y0, x1, y1 = roi
            _save_gray(sample_dir / "gt_roi.png", gt[y0:y1, x0:x1])

        _make_challenge_assets(image, roi, challenge_dir)
        _make_grid_split_assets(image, roi, v1_dir)
        _make_s2d_assets(image, roi, v2_dir)

        model_rgb = cv2.resize(image, tuple(config.size), interpolation=cv2.INTER_LINEAR)
        tensor = prepare_input(model_rgb, device)
        capture = ResponseCapture(model, args.top_k)
        try:
            hooked_logits = _forward(model, tensor, device)
        finally:
            capture.remove()
        hook_diff = 0.0
        if not args.skip_hook_check:
            plain_logits = _forward(model, tensor, device)
            hook_diff = float((hooked_logits - plain_logits).abs().max())
            if hook_diff != 0.0:
                raise RuntimeError(f"Hooks changed final logits: max_abs_diff={hook_diff}")

        stats = _response_assets(image, roi, capture, hooked_logits, v2_dir)
        _write_info(sample_dir / "INFO.md", image_path, gt_path, ckpt, ckpt_hash, roi, capture, hook_diff, stats)
        print(f"  Hook check max_abs_diff: {hook_diff:.9g}")
        print(f"  Saved: {sample_dir}")


if __name__ == "__main__":
    main()
