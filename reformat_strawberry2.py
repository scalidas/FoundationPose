#!/usr/bin/env python3
"""
Automated conversion and segmentation script for strawberry2 raw dataset.
1. Reads camera intrinsics from raw metadata CSV and writes target cam_K.txt
2. Sets up textured 3D mesh in target mesh/ directory
3. Converts raw 16-bit depth (.raw, Z16 format) into metric 16-bit PNG and .npy
4. Formats RGB color images into target rgb/
5. Runs Lang-SAM (GroundingDINO + SAM 2) to generate clean binary instance masks
6. Generates visual mask overlays in masks/vis/ for quality verification
"""

import os
import glob
import csv
import shutil
import argparse
import numpy as np
from PIL import Image
import cv2
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="Convert strawberry2 raw data and generate Lang-SAM masks.")
    parser.add_argument("--raw_dir", type=str, default="demo_data/strawberry2/raw",
                        help="Path to raw strawberry2 directory containing Color.png, Depth.raw, Depth_metadata.csv")
    parser.add_argument("--target_dir", type=str, default="demo_data/strawberry2",
                        help="Target directory formatted for FoundationPose")
    parser.add_argument("--mesh_src", type=str, default="demo_data/strawberry1/mesh",
                        help="Path to source 3D mesh directory")
    parser.add_argument("--text_prompt", type=str, default="strawberry",
                        help="Text prompt for Lang-SAM detection")
    parser.add_argument("--box_threshold", type=float, default=0.25,
                        help="GroundingDINO box threshold")
    parser.add_argument("--text_threshold", type=float, default=0.20,
                        help="GroundingDINO text threshold")
    parser.add_argument("--sam_type", type=str, default="sam2.1_hiera_small",
                        help="SAM model architecture (e.g. sam2.1_hiera_small, sam2.1_hiera_base_plus)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device for Lang-SAM inference ('cuda' or 'cpu')")
    return parser.parse_args()


def parse_camera_metadata(csv_path):
    """
    Parse Intel RealSense metadata CSV to extract camera intrinsics.
    Expected keys: Fx, Fy, PPx, PPy, Resolution x, Resolution y.
    """
    params = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            key = row[0].strip()
            if len(row) > 1 and row[1].strip():
                val = row[1].strip()
                try:
                    params[key] = float(val)
                except ValueError:
                    params[key] = val

    fx = params.get("Fx", 597.742371)
    fy = params.get("Fy", 597.742371)
    cx = params.get("PPx", 314.510773)
    cy = params.get("PPy", 245.596130)
    width = int(params.get("Resolution x", 640))
    height = int(params.get("Resolution y", 480))

    K = np.array([
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    return K, (width, height)


def clean_mask(mask_2d):
    """
    Post-process binary mask:
    - Keep largest connected component (strawberry body)
    - Apply morphological close to smooth boundaries and fill holes
    """
    mask_uint8 = (mask_2d > 0).astype(np.uint8) * 255

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((mask_uint8 > 0).astype(np.uint8))
    if num_labels > 2:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask_uint8 = (labels == largest_label).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)

    return mask_uint8


def main():
    args = parse_args()

    print("==================================================================")
    print("🍓 Strawberry2 Raw Data Converter & Lang-SAM Segmentation Pipeline")
    print("==================================================================")
    print(f"Raw source directory:   {args.raw_dir}")
    print(f"Target dataset dir:     {args.target_dir}")
    print(f"Device:                 {args.device}")
    print(f"Text prompt:            '{args.text_prompt}'")
    print(f"SAM type:               {args.sam_type}")
    print("------------------------------------------------------------------")

    # 1. Create target directories
    rgb_dir = os.path.join(args.target_dir, "rgb")
    depth_dir = os.path.join(args.target_dir, "depth")
    masks_dir = os.path.join(args.target_dir, "masks")
    vis_dir = os.path.join(masks_dir, "vis")
    mesh_dir = os.path.join(args.target_dir, "mesh")

    for d in [rgb_dir, depth_dir, masks_dir, vis_dir, mesh_dir]:
        os.makedirs(d, exist_ok=True)

    # 2. Extract intrinsics and save cam_K.txt
    metadata_files = sorted(glob.glob(os.path.join(args.raw_dir, "*_Depth_metadata.csv")))
    if metadata_files:
        meta_src = metadata_files[0]
        K, (res_w, res_h) = parse_camera_metadata(meta_src)
        print(f"Loaded camera calibration from {meta_src}:")
        print(f"  Resolution: {res_w}x{res_h}")
        print(f"  Fx={K[0,0]:.4f}, Fy={K[1,1]:.4f}, Cx={K[0,2]:.4f}, Cy={K[1,2]:.4f}")
    else:
        print("⚠️ No metadata CSV found, using standard RealSense D435 calibration.")
        K = np.array([
            [597.742371, 0.0, 314.510773],
            [0.0, 597.742371, 245.596130],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)
        res_w, res_h = 640, 480

    cam_k_path = os.path.join(args.target_dir, "cam_K.txt")
    np.savetxt(cam_k_path, K, fmt="%.8e")
    print(f"✅ Saved camera intrinsics: {cam_k_path}")

    # 3. Setup 3D mesh
    if os.path.exists(args.mesh_src):
        for item in os.listdir(args.mesh_src):
            s_item = os.path.join(args.mesh_src, item)
            d_item = os.path.join(mesh_dir, item)
            if not os.path.exists(d_item):
                if os.path.isdir(s_item):
                    shutil.copytree(s_item, d_item)
                else:
                    shutil.copy2(s_item, d_item)
        print(f"✅ Setup 3D mesh files in {mesh_dir}")
    else:
        print(f"⚠️ Warning: Mesh source {args.mesh_src} does not exist.")

    # 4. Find all raw color images
    color_files = sorted(glob.glob(os.path.join(args.raw_dir, "*_Color.png")) +
                         glob.glob(os.path.join(args.raw_dir, "*_rgb.png")))
    if not color_files:
        raise FileNotFoundError(f"No color images (*_Color.png) found in {args.raw_dir}")

    print(f"Found {len(color_files)} raw captures to process.")

    # 5. Initialize Lang-SAM
    print(f"Initializing Lang-SAM ({args.sam_type}) on {args.device}...")
    from lang_sam import LangSAM
    model = LangSAM(sam_type=args.sam_type, device=args.device)
    print("✅ Lang-SAM loaded.")

    # 6. Process each frame
    results_summary = []

    for i, color_path in enumerate(color_files):
        # Determine base sample id (e.g. s1, s2, s3, s4)
        fname = os.path.basename(color_path)
        base_id = fname.replace("_Color.png", "").replace("_rgb.png", "")
        print(f"\n[{i+1}/{len(color_files)}] Processing {base_id}...")

        # Load RGB
        img_pil = Image.open(color_path).convert("RGB")
        rgb_np = np.array(img_pil)
        H, W = rgb_np.shape[:2]

        # Save standardized RGB
        dst_rgb = os.path.join(rgb_dir, f"{base_id}.png")
        cv2.imwrite(dst_rgb, cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))

        # Look for corresponding raw depth
        raw_depth_path = os.path.join(args.raw_dir, f"{base_id}_Depth.raw")
        if not os.path.exists(raw_depth_path):
            raw_depth_path = os.path.join(args.raw_dir, f"{base_id}_depth.raw")

        depth_uint16 = None
        if os.path.exists(raw_depth_path):
            # Load Z16 16-bit raw depth (millimeters)
            raw_data = np.fromfile(raw_depth_path, dtype=np.uint16)
            if raw_data.size == H * W:
                depth_uint16 = raw_data.reshape((H, W))
            else:
                print(f"  ⚠️ Warning: Raw depth size {raw_data.size} does not match {H}x{W}")
        else:
            # Check for .npy fallback
            npy_path = os.path.join(args.raw_dir, f"{base_id}_Depth.npy")
            if os.path.exists(npy_path):
                arr = np.load(npy_path)
                if arr.dtype == np.uint16:
                    depth_uint16 = arr
                elif arr.max() < 20.0:
                    depth_uint16 = (arr * 1000.0).astype(np.uint16)
                else:
                    depth_uint16 = arr.astype(np.uint16)

        if depth_uint16 is not None:
            dst_depth_png = os.path.join(depth_dir, f"{base_id}.png")
            dst_depth_npy = os.path.join(depth_dir, f"{base_id}.npy")
            cv2.imwrite(dst_depth_png, depth_uint16)
            np.save(dst_depth_npy, depth_uint16)
            print(f"  Depth processed: 16-bit PNG saved ({depth_uint16.min()}mm to {depth_uint16.max()}mm)")
        else:
            print(f"  ⚠️ Warning: No valid raw depth found for {base_id}")

        # Run Lang-SAM detection
        print(f"  Running Lang-SAM segmentation for '{args.text_prompt}'...")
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

        final_mask = np.zeros((H, W), dtype=np.uint8)
        best_score = 0.0

        if len(masks) > 0:
            if len(scores) > 1:
                best_idx = int(np.argmax(scores))
                best_mask = masks[best_idx]
                best_score = float(scores[best_idx])
                print(f"  Detected {len(masks)} candidate(s). Best candidate score: {best_score:.3f}")
            else:
                best_mask = masks[0]
                best_score = float(scores[0]) if len(scores) > 0 else 1.0
                print(f"  Detected 1 candidate with score: {best_score:.3f}")

            if best_mask.ndim == 3:
                best_mask = best_mask.squeeze()

            final_mask = clean_mask(best_mask)
            mask_pixels = int((final_mask > 0).sum())
            print(f"  Mask generated: {mask_pixels} pixels.")
        else:
            print(f"  ⚠️ Warning: No strawberry detected in {base_id}!")
            mask_pixels = 0

        # Save mask image (8-bit binary uint8: 255 for strawberry, 0 for background)
        dst_mask_png = os.path.join(masks_dir, f"{base_id}.png")
        cv2.imwrite(dst_mask_png, final_mask)

        # Calculate median depth within strawberry mask
        median_depth_m = 0.0
        if depth_uint16 is not None and mask_pixels > 0:
            mask_bool = final_mask > 0
            valid_depths = depth_uint16[mask_bool]
            valid_depths = valid_depths[valid_depths > 0]
            if len(valid_depths) > 0:
                median_depth_m = float(np.median(valid_depths)) / 1000.0
                print(f"  Median distance to strawberry: {median_depth_m:.3f} meters ({median_depth_m*100:.1f} cm)")

        # Create verification visualization overlay
        overlay = rgb_np.copy()
        if mask_pixels > 0:
            # Green tint over detected strawberry
            overlay[final_mask > 0] = (overlay[final_mask > 0] * 0.4 + np.array([0, 255, 0]) * 0.6).astype(np.uint8)
            contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)

            # Draw text label with confidence score and distance
            label_text = f"Strawberry: {best_score:.2f} ({median_depth_m:.2f}m)"
            y_indices, x_indices = np.where(final_mask > 0)
            text_x = max(10, int(np.min(x_indices)))
            text_y = max(30, int(np.min(y_indices)) - 10)
            cv2.putText(overlay, label_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        dst_vis_png = os.path.join(vis_dir, f"{base_id}_overlay.png")
        cv2.imwrite(dst_vis_png, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        results_summary.append({
            "id": base_id,
            "score": best_score,
            "pixels": mask_pixels,
            "depth_m": median_depth_m,
            "mask_path": dst_mask_png,
            "vis_path": dst_vis_png
        })

    print("\n==================================================================")
    print("✅ Strawberry2 Reformatting & Segmentation Completed Successfully!")
    print("==================================================================")
    print(f"{'Sample ID':<12} {'Confidence':<12} {'Mask Pixels':<14} {'Median Distance':<18}")
    print("-" * 58)
    for res in results_summary:
        print(f"{res['id']:<12} {res['score']:<12.3f} {res['pixels']:<14} {res['depth_m']:<18.3f} m")
    print("------------------------------------------------------------------")
    print(f"Standardized RGB:       {rgb_dir}")
    print(f"Metric 16-bit Depth:    {depth_dir}")
    print(f"Clean Instance Masks:   {masks_dir}")
    print(f"Visual Overlays:        {vis_dir}")
    print(f"Camera Intrinsics:      {cam_k_path}")
    print(f"Strawberry 3D Mesh:     {mesh_dir}")
    print("==================================================================")


if __name__ == "__main__":
    main()

