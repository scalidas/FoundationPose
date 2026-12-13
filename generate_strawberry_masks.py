#!/usr/bin/env python3
"""
Automated segmentation script using Lang-SAM (GroundingDINO + SAM 2).
Processes all RGB images in demo_data/strawberry1/rgb/, extracts clean strawberry masks,
saves them to demo_data/strawberry1/masks/, creates verification overlays,
and converts depth .npy files to 16-bit PNGs.
"""

import os
import glob
import shutil
import argparse
import numpy as np
from PIL import Image
import cv2
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Generate strawberry segmentation masks using Lang-SAM.")
    parser.add_argument("--data_dir", type=str, default="demo_data/strawberry1",
                        help="Path to strawberry dataset directory.")
    parser.add_argument("--text_prompt", type=str, default="strawberry",
                        help="Text prompt for Lang-SAM detection.")
    parser.add_argument("--box_threshold", type=float, default=0.25,
                        help="Box detection threshold.")
    parser.add_argument("--text_threshold", type=float, default=0.20,
                        help="Text detection threshold.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to run inference on ('cuda' or 'cpu').")
    parser.add_argument("--sam_type", type=str, default="sam2.1_hiera_small",
                        help="SAM model type (e.g. sam2.1_hiera_small, sam2.1_hiera_base_plus, etc.).")
    parser.add_argument("--convert_depth", action="store_true", default=True,
                        help="Also convert depth .npy files into 16-bit uint PNGs.")
    return parser.parse_args()


def prepare_intrinsics(data_dir):
    """Ensure cam_K.txt exists in the target dataset directory."""
    cam_k_dst = os.path.join(data_dir, "cam_K.txt")
    if not os.path.exists(cam_k_dst):
        cam_k_src = os.path.join(os.path.dirname(data_dir), "strawberry0", "cam_K.txt")
        if os.path.exists(cam_k_src):
            shutil.copyfile(cam_k_src, cam_k_dst)
            print(f"Copied camera intrinsics from {cam_k_src} -> {cam_k_dst}")
        else:
            # RealSense D435i 640x480 default
            K = np.array([
                [615.60000000, 0.00000000, 320.00000000],
                [0.00000000, 615.60000000, 240.00000000],
                [0.00000000, 0.00000000, 1.00000000]
            ], dtype=np.float64)
            np.savetxt(cam_k_dst, K, fmt="%.8e")
            print(f"Generated default camera intrinsics at {cam_k_dst}")


def convert_depth_files(data_dir):
    """Convert raw depth .npy files to 16-bit uint PNGs (in millimeters) if needed."""
    depth_dir = os.path.join(data_dir, "depth")
    npy_files = sorted(glob.glob(os.path.join(depth_dir, "*.npy")))
    print(f"Found {len(npy_files)} depth .npy files in {depth_dir}")

    for npy_path in npy_files:
        base_name = os.path.splitext(os.path.basename(npy_path))[0]
        png_path = os.path.join(depth_dir, f"{base_name}.png")

        if not os.path.exists(png_path):
            raw = np.load(npy_path)
            if raw.dtype == np.uint16:
                depth_uint16 = raw
            else:
                if raw.max() < 20.0:  # float in meters
                    depth_uint16 = (raw * 1000.0).astype(np.uint16)
                else:
                    depth_uint16 = raw.astype(np.uint16)
            cv2.imwrite(png_path, depth_uint16)

    print("Depth files verified / converted to 16-bit PNG.")


def clean_mask(mask_2d):
    """Post-process binary mask: fill small holes, smooth edges, keep largest component."""
    mask_uint8 = (mask_2d > 0).astype(np.uint8) * 255

    # Connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((mask_uint8 > 0).astype(np.uint8))
    if num_labels > 2:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask_uint8 = (labels == largest_label).astype(np.uint8) * 255

    # Morphological close to fill small holes and smooth edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)

    return mask_uint8


def main():
    args = parse_args()

    print("==========================================================")
    print("  Lang-SAM Strawberry Segmentation Pipeline")
    print(f"  Target directory: {args.data_dir}")
    print(f"  Text prompt:      '{args.text_prompt}'")
    print(f"  Device:           {args.device}")
    print("==========================================================")

    # 1. Ensure cam_K and depth PNGs exist
    prepare_intrinsics(args.data_dir)
    if args.convert_depth:
        convert_depth_files(args.data_dir)

    # 2. Setup directories
    rgb_dir = os.path.join(args.data_dir, "rgb")
    masks_dir = os.path.join(args.data_dir, "masks")
    vis_dir = os.path.join(masks_dir, "vis")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")) +
                       glob.glob(os.path.join(rgb_dir, "*.jpg")))
    print(f"Found {len(rgb_files)} images to segment in {rgb_dir}")
    if not rgb_files:
        raise FileNotFoundError(f"No RGB images found in {rgb_dir}")

    # 3. Load Lang-SAM model
    print(f"Loading LangSAM model (sam_type={args.sam_type}) on {args.device}...")
    from lang_sam import LangSAM
    model = LangSAM(sam_type=args.sam_type, device=args.device)
    print("LangSAM model loaded successfully!")

    # 4. Run segmentation for all images
    for i, rgb_path in enumerate(rgb_files):
        frame_id = os.path.splitext(os.path.basename(rgb_path))[0]
        print(f"[{i + 1}/{len(rgb_files)}] Segmenting {frame_id}...")

        img_pil = Image.open(rgb_path).convert("RGB")
        results = model.predict(
            [img_pil],
            [args.text_prompt],
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold
        )

        res = results[0]
        masks = res.get("masks", [])
        scores = res.get("scores", [])
        boxes = res.get("boxes", [])

        H, W = img_pil.height, img_pil.width
        final_mask = np.zeros((H, W), dtype=np.uint8)

        if len(masks) > 0:
            # If multiple detections, select the one with highest score
            if len(scores) > 1:
                best_idx = int(np.argmax(scores))
                best_mask = masks[best_idx]
                score_val = scores[best_idx]
                print(f"  Detected {len(masks)} candidates. Best candidate score: {score_val:.3f}")
            else:
                best_mask = masks[0]
                score_val = scores[0] if len(scores) > 0 else 1.0
                print(f"  Detected 1 candidate with score: {score_val:.3f}")

            # Ensure 2D
            if best_mask.ndim == 3:
                best_mask = best_mask.squeeze()

            final_mask = clean_mask(best_mask)
            pixel_count = (final_mask > 0).sum()
            print(f"  Mask generated: {pixel_count} pixels.")
        else:
            print(f"  ⚠️ Warning: No strawberry detected for {frame_id} with prompt '{args.text_prompt}'.")

        # Save mask image (8-bit binary uint8: 255 for strawberry, 0 for background)
        mask_out_path = os.path.join(masks_dir, f"{frame_id}.png")
        cv2.imwrite(mask_out_path, final_mask)

        # Save visual overlay
        rgb_np = np.array(img_pil)
        overlay = rgb_np.copy()
        if (final_mask > 0).any():
            # Green overlay with red boundary contour
            overlay[final_mask > 0] = (overlay[final_mask > 0] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
            contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)

        vis_out_path = os.path.join(vis_dir, f"{frame_id}_overlay.png")
        cv2.imwrite(vis_out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print("==========================================================")
    print(f"✅ Successfully generated {len(rgb_files)} masks!")
    print(f"   Masks saved to:        {masks_dir}")
    print(f"   Visual overlays saved to: {vis_dir}")
    print("==========================================================")


if __name__ == "__main__":
    main()
