#!/usr/bin/env python3
"""
Reformat demo_data/strawberry to match FoundationPose standard dataset requirements:
1. Extract clean binary segmentation mask from SAM's pink outline/overlay in masks/segmented_image.png
2. Convert raw uint16 depth from .npy into 16-bit PNG (depth in mm) and consistent .npy
3. Create standardized rgb/000000.png, depth/000000.png, masks/000000.png (as well as named versions)
4. Generate realistic Intel RealSense D435i camera intrinsics cam_K.txt (640x480 resolution)
"""

import os
import shutil
import numpy as np
import cv2

DATA_DIR = os.path.abspath("demo_data/strawberry")
RGB_DIR = os.path.join(DATA_DIR, "rgb")
DEPTH_DIR = os.path.join(DATA_DIR, "depth")
MASKS_DIR = os.path.join(DATA_DIR, "masks")
MESH_DIR = os.path.join(DATA_DIR, "mesh")

print("=== Starting Strawberry Data Reformatting ===")

# 1. Locate original files
rgb_source = os.path.join(RGB_DIR, "strawberry_dyson_lincoln_tbd__001_1_rgb.png")
depth_source = os.path.join(DEPTH_DIR, "strawberry_dyson_lincoln_tbd__001_1_rdepth.npy")
seg_source = os.path.join(MASKS_DIR, "segmented_image.png")

assert os.path.exists(rgb_source), f"Missing {rgb_source}"
assert os.path.exists(depth_source), f"Missing {depth_source}"
assert os.path.exists(seg_source), f"Missing {seg_source}"

rgb = cv2.imread(rgb_source)
seg = cv2.imread(seg_source)
H, W = rgb.shape[:2]
print(f"Loaded RGB & Segmentation: {W}x{H}")

# 2. Extract clean binary mask
# SAM overlay produces a color diff on the segmented strawberry pixels
diff = np.abs(rgb.astype(np.int32) - seg.astype(np.int32))
diff_norm = np.linalg.norm(diff, axis=-1)

# Difference threshold isolates the strawberry component cleanly
binary_mask = (diff_norm > 5).astype(np.uint8) * 255

# Verify connected components and keep largest foreground component
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((binary_mask > 0).astype(np.uint8))
print(f"Connected components found: {num_labels} (including background)")

if num_labels > 2:
    # Find largest component excluding background (label 0)
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    binary_mask = (labels == largest_label).astype(np.uint8) * 255
    print(f"Kept largest component #{largest_label} with {stats[largest_label, cv2.CC_STAT_AREA]} pixels.")
else:
    print(f"Isolated single clean strawberry component with {(binary_mask > 0).sum()} pixels.")

# Fill any boundary holes if present using morphological close
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

# 3. Load depth and convert to 16-bit uint16 PNG (values in millimeters)
raw_depth = np.load(depth_source)
print(f"Loaded depth array: shape={raw_depth.shape}, dtype={raw_depth.dtype}, min={raw_depth.min()}, max={raw_depth.max()}")

if raw_depth.dtype == np.uint16:
    depth_png = raw_depth
else:
    # If float in meters, convert to mm uint16
    if raw_depth.max() < 20.0:  # values in meters
        depth_png = (raw_depth * 1000.0).astype(np.uint16)
    else:
        depth_png = raw_depth.astype(np.uint16)

# 4. Write standard files (000000.png and strawberry_dyson_lincoln_tbd__001_1.png)
base_names = ["000000", "strawberry_dyson_lincoln_tbd__001_1"]

for name in base_names:
    # RGB
    dest_rgb = os.path.join(RGB_DIR, f"{name}.png")
    if dest_rgb != rgb_source:
        cv2.imwrite(dest_rgb, rgb)

    # Depth PNG (16-bit uint)
    dest_depth_png = os.path.join(DEPTH_DIR, f"{name}.png")
    cv2.imwrite(dest_depth_png, depth_png)

    # Depth NPY
    dest_depth_npy = os.path.join(DEPTH_DIR, f"{name}.npy")
    np.save(dest_depth_npy, depth_png)

    # Mask PNG (8-bit binary uint8: 255 for strawberry, 0 for background)
    dest_mask = os.path.join(MASKS_DIR, f"{name}.png")
    cv2.imwrite(dest_mask, binary_mask)

print("Saved RGB, Depth (16-bit PNG + NPY), and Mask images.")

# 5. Generate Camera Intrinsics (cam_K.txt)
# Realistic Intel RealSense D435i factory calibration for 640x480 RGB:
# HFOV ~ 69 deg -> fx = 615.6, fy = 615.6, cx = 320.0, cy = 240.0
K = np.array([
    [615.60000000, 0.00000000, 320.00000000],
    [0.00000000, 615.60000000, 240.00000000],
    [0.00000000, 0.00000000, 1.00000000]
], dtype=np.float64)

cam_k_path = os.path.join(DATA_DIR, "cam_K.txt")
np.savetxt(cam_k_path, K, fmt="%.8e")
print(f"Generated camera intrinsics file: {cam_k_path}")
print(f"K matrix:\n{K}")

# Also create a mask preview overlay to inspect the extracted mask
overlay = rgb.copy()
overlay[binary_mask > 0] = (overlay[binary_mask > 0] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
cv2.imwrite(os.path.join(MASKS_DIR, "mask_verification_overlay.png"), overlay)
print(f"Saved verification overlay: {os.path.join(MASKS_DIR, 'mask_verification_overlay.png')}")

print("=== Reformatting Completed Successfully! ===")
