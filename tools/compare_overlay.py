"""
Generate contour-overlay comparison figures (parallel to compare_masks.py).

Instead of showing the raw binary masks side by side, each model column renders
the ORIGINAL image with that column's mask region filled in semi-transparent
red. The first column is the plain original; the GT column is the original with
the ground-truth region filled.

Faithfulness first: the fill comes directly from the raw binary mask with NO
post-processing (no morphological smoothing, no speckle filtering), so each
model's true region — jagged edges, grainy specks and all — is shown as-is.

The comparison groups and the side-by-side layout are imported from
compare_masks.py to stay in sync.

Group 1 — single backbones (1 output folder):
  原图 | GT | Res2Net | Swin-T | MambaVision
...same groups as compare_masks.py...

Usage:
    python tools/compare_overlay.py [--vis_root visualization] \
                                    [--image_dir bamboo/images] \
                                    [--gt_dir bamboo/labels]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import rasterio
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# Shared group definitions, layout constants and helpers (single source of truth).
from compare_masks import (
    GROUPS,
    ALL_GROUP_IDS,
    _mask_stem,
    _read_gt_mask,
    IMG_W,
    IMG_H,
    GAP,
    MARGIN_L,
    MARGIN_T,
    MARGIN_B,
    LABEL_FONTSIZE,
    TITLE_FONTSIZE,
    LABEL_COLOR,
    TITLE_COLOR,
    SPINE_COLOR,
    SPINE_LW,
    FONT,
)

# ── Fill style ────────────────────────────────────────────────────────────────
# Crimson (绯红) instead of pure (255,0,0): a deeper, slightly desaturated red
# that reads cleanly on remote-sensing imagery and matches a publication look.
FILL_COLOR = (211, 47, 47)  # RGB crimson red (Material Red 700)
FILL_ALPHA = 0.5  # 0 = invisible, 1 = opaque solid fill


# ── Helpers ───────────────────────────────────────────────────────────────────


def _read_tif_rgb(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read()
    arr = np.moveaxis(arr, 0, -1).astype(np.uint8)
    if arr.shape[2] > 3:
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr)


def _read_pred_mask(path: Path) -> np.ndarray:
    """Read a predicted mask PNG → H×W uint8 (0/1), no smoothing."""
    arr = mpimg.imread(path)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return (arr > 0.5).astype(np.uint8)


def _overlay_fill(img_rgb: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    """
    Fill the `mask_bin` region on a copy of `img_rgb` with a semi-transparent
    red. Raw mask, no post-processing (faithful boundary, jagged edges as-is).
    """
    base = img_rgb.copy()
    if mask_bin.shape[:2] != base.shape[:2]:
        # Nearest-neighbour keeps the mask binary / faithful if sizes differ.
        mask_bin = cv2.resize(mask_bin, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = mask_bin > 0

    overlay = base.copy()
    overlay[m] = FILL_COLOR
    # Blend only affects the filled region; everywhere else overlay == base.
    return cv2.addWeighted(overlay, FILL_ALPHA, base, 1 - FILL_ALPHA, 0)


def _build_fig(stem: str, all_panels: list) -> plt.Figure:
    """all_panels: list of (label, rgb_image). One row, side by side."""
    n_cols = len(all_panels)
    fig_w = MARGIN_L * 2 + n_cols * IMG_W + (n_cols - 1) * GAP
    fig_h = MARGIN_T + IMG_H + MARGIN_B

    def panel_x(col: int) -> float:
        return (MARGIN_L + col * (IMG_W + GAP)) / fig_w

    panel_y = MARGIN_B / fig_h
    panel_w = IMG_W / fig_w
    panel_h = IMG_H / fig_h

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)
    fig.patch.set_facecolor("white")

    for col, (label, img) in enumerate(all_panels):
        ax = fig.add_axes([panel_x(col), panel_y, panel_w, panel_h])
        ax.imshow(img, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor(SPINE_COLOR)
            spine.set_linewidth(SPINE_LW)

        fig.text(
            panel_x(col) + panel_w / 2,
            panel_y - 0.025,
            label,
            ha="center",
            va="top",
            fontsize=LABEL_FONTSIZE,
            fontfamily=FONT,
            color=LABEL_COLOR,
        )

    fig.text(
        0.5,
        1 - (MARGIN_T * 0.28) / fig_h,
        stem,
        ha="center",
        va="top",
        fontsize=TITLE_FONTSIZE,
        fontfamily=FONT,
        color=TITLE_COLOR,
    )

    return fig


# ── Per-group runner ──────────────────────────────────────────────────────────


def _run_group(
    group_id: str, out_subdir: str, model_panels: list, vis_root: Path, image_dir: Path, gt_dir: Path, output_root: Path
):
    out_dir = output_root / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_dirs = [(label, vis_root / rel / "masks") for label, rel in model_panels]

    name_sets = [set(p.name for p in d.iterdir() if p.suffix == ".png") for _, d in mask_dirs]
    common = sorted(name_sets[0].intersection(*name_sets[1:]))

    if not common:
        print(f"[{group_id}] No common mask files found — skipping.")
        return

    saved = 0
    for fname in tqdm(common, desc=group_id, unit="img"):
        stem = _mask_stem(fname)
        orig_path = image_dir / f"{stem}.tif"
        gt_path = gt_dir / f"{stem}_mask.tif"

        if not orig_path.exists():
            tqdm.write(f"  [skip] original not found: {orig_path}")
            continue
        if not gt_path.exists():
            tqdm.write(f"  [skip] GT not found: {gt_path}")
            continue

        orig_rgb = _read_tif_rgb(orig_path)
        gt_bin = _read_gt_mask(gt_path)

        all_panels = [
            ("原图", orig_rgb),
            ("GT", _overlay_fill(orig_rgb, gt_bin)),
        ]
        ok = True
        for label, mask_dir in mask_dirs:
            p = mask_dir / fname
            if not p.exists():
                tqdm.write(f"  [skip] mask not found: {p}")
                ok = False
                break
            pred_bin = _read_pred_mask(p)
            all_panels.append((label, _overlay_fill(orig_rgb, pred_bin)))
        if not ok:
            continue

        fig = _build_fig(stem, all_panels)
        out_path = out_dir / fname.replace("_pred_mask.png", "_overlay.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none")
        plt.close(fig)
        saved += 1

    print(f"[{group_id}] {saved}/{len(common)} saved → {out_dir}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main(vis_root: Path, image_dir: Path, gt_dir: Path, output_root: Path, selected: list):
    for group_id, out_subdir, model_panels in GROUPS:
        if group_id not in selected:
            continue
        _run_group(group_id, out_subdir, model_panels, vis_root, image_dir, gt_dir, output_root)
    print("\nAll selected groups done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate contour-overlay comparison figures.")
    parser.add_argument("--vis_root", default="visualization", help="Root of per-model visualization dirs")
    parser.add_argument("--image_dir", default="bamboo/images", help="Original TIF images directory")
    parser.add_argument("--gt_dir", default="bamboo/labels", help="Ground-truth label TIF directory")
    parser.add_argument(
        "--output_root", default="visualization/Overlay_Compare", help="Root directory for all output subfolders"
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        default=ALL_GROUP_IDS,
        metavar="GROUP_ID",
        help=("Which groups to run. Default: all. " f"Choices: {ALL_GROUP_IDS}"),
    )
    args = parser.parse_args()

    invalid = set(args.groups) - set(ALL_GROUP_IDS)
    if invalid:
        parser.error(f"Unknown group(s): {invalid}. Valid: {ALL_GROUP_IDS}")

    main(
        Path(args.vis_root),
        Path(args.image_dir),
        Path(args.gt_dir),
        Path(args.output_root),
        selected=args.groups,
    )
