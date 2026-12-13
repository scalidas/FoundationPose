# Copyright (c) 2024. All rights reserved.
# Headless 6DoF Pose Estimation and Tracking script for Strawberries using FoundationPose.
# Designed for Purdue RCAC Gilbreth cluster batch execution.

import os
import sys
import glob
import json
import argparse
import logging
import numpy as np
import cv2
import imageio
import trimesh
import torch

# Ensure local imports work
code_dir = os.path.dirname(os.path.realpath(__file__))
if code_dir not in sys.path:
    sys.path.insert(0, code_dir)

from estimater import FoundationPose, ScorePredictor, PoseRefinePredictor
from Utils import draw_posed_3d_box, draw_xyz_axis, set_logging_format, set_seed
import nvdiffrast.torch as dr
from scipy.spatial.transform import Rotation as R


def parse_args():
    parser = argparse.ArgumentParser(description="Estimate 6DoF pose of strawberries using FoundationPose.")
    parser.add_argument("--mesh_file", type=str, required=True, help="Path to textured strawberry 3D model (.obj or .ply) in METRIC units (meters).")
    parser.add_argument("--test_scene_dir", type=str, required=True, help="Directory containing rgb/, depth/, masks/, and cam_K.txt.")
    parser.add_argument("--output_dir", type=str, default=f"{code_dir}/strawberry_results", help="Directory to save pose matrices and visualizations.")
    parser.add_argument("--mode", type=str, choices=["register", "track"], default="track",
                        help="'track': register on frame 0 and track on subsequent frames. 'register': run independent registration on every frame.")
    parser.add_argument("--depth_scale", type=float, default=1000.0, help="Divisor to convert raw depth values to meters (default 1000 for uint16 mm).")
    parser.add_argument("--est_refine_iter", type=int, default=5, help="Number of refinement iterations for registration.")
    parser.add_argument("--track_refine_iter", type=int, default=2, help="Number of refinement iterations for tracking.")
    parser.add_argument("--axis_scale", type=float, default=0.03, help="Length of 3D XYZ coordinate axes in meters (default 0.03m / 3cm for strawberries).")
    parser.add_argument("--save_vis", action="store_true", default=True, help="Save overlay visualizations (3D bounding box & coordinate axes) to disk.")
    parser.add_argument("--device", type=str, default="cuda:0", help="CUDA device identifier.")
    return parser.parse_args()


def load_cam_k(k_path):
    """Load 3x3 camera intrinsic matrix from space or comma separated text file."""
    try:
        K = np.loadtxt(k_path).reshape(3, 3)
        return K
    except Exception as e:
        raise ValueError(f"Failed to load camera intrinsic matrix from {k_path}: {e}")


def load_depth_map(depth_path, depth_scale=1000.0, zfar=2.0):
    """Load depth map and convert to meters."""
    if depth_path.endswith('.npy'):
        depth = np.load(depth_path).astype(np.float32)
    else:
        # 16-bit PNG or image
        raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Could not load depth image: {depth_path}")
        depth = raw.astype(np.float32) / depth_scale

    depth[(depth < 0.01) | (depth >= zfar) | np.isnan(depth) | np.isinf(depth)] = 0.0
    return depth


def get_mask_instances(mask_path):
    """
    Load mask. If mask has multiple non-zero values (instance IDs), return a dict of {id: binary_mask}.
    If binary, extract connected components or treat as single instance.
    """
    raw_mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if raw_mask is None:
        raise FileNotFoundError(f"Could not load mask image: {mask_path}")

    if len(raw_mask.shape) == 3:
        raw_mask = raw_mask[..., 0]

    unique_vals = np.unique(raw_mask)
    unique_vals = unique_vals[unique_vals > 0]

    instances = {}
    if len(unique_vals) == 0:
        return instances

    # If already instance IDs (e.g. 1, 2, 3...)
    if len(unique_vals) > 1 and not (len(unique_vals) == 1 and unique_vals[0] == 255):
        for val in unique_vals:
            instances[int(val)] = (raw_mask == val).astype(bool)
    else:
        # Binary mask (0 and 255/1). Extract connected components if multiple strawberries exist
        binary = (raw_mask > 0).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        inst_idx = 1
        for lbl in range(1, num_labels):
            area = stats[lbl, cv2.CC_STAT_AREA]
            if area > 100:  # Filter noise (<100 pixels)
                instances[inst_idx] = (labels == lbl)
                inst_idx += 1

    return instances


def pose_to_dict(pose_4x4):
    """Convert 4x4 matrix to dict with translation, rotation matrix, quaternion, and Euler angles."""
    R_mat = pose_4x4[:3, :3]
    t_vec = pose_4x4[:3, 3]
    rot = R.from_matrix(R_mat)
    quat = rot.as_quat()  # [qx, qy, qz, qw]
    euler_xyz = rot.as_euler('xyz', degrees=True)

    return {
        "matrix_4x4": pose_4x4.tolist(),
        "translation_xyz_meters": {
            "x": float(t_vec[0]),
            "y": float(t_vec[1]),
            "z": float(t_vec[2])
        },
        "quaternion_xyzw": {
            "x": float(quat[0]),
            "y": float(quat[1]),
            "z": float(quat[2]),
            "w": float(quat[3])
        },
        "euler_xyz_degrees": {
            "roll_x": float(euler_xyz[0]),
            "pitch_y": float(euler_xyz[1]),
            "yaw_z": float(euler_xyz[2])
        }
    }


def main():
    args = parse_args()
    set_logging_format()
    set_seed(0)

    logging.info("=================================================================")
    logging.info("  FoundationPose Strawberry 6DoF Pose Estimation Pipeline (Headless)")
    logging.info("=================================================================")

    # 1. Prepare output directories
    pose_out_dir = os.path.join(args.output_dir, "poses")
    vis_out_dir = os.path.join(args.output_dir, "visualizations")
    json_out_dir = os.path.join(args.output_dir, "json_metadata")
    os.makedirs(pose_out_dir, exist_ok=True)
    os.makedirs(vis_out_dir, exist_ok=True)
    os.makedirs(json_out_dir, exist_ok=True)

    # 2. Load 3D model
    logging.info(f"Loading strawberry 3D mesh: {args.mesh_file}")
    mesh = trimesh.load(args.mesh_file)

    # Compute oriented bounding box and diameter
    to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
    bbox = np.stack([-extents / 2.0, extents / 2.0], axis=0).reshape(2, 3)
    diameter = np.linalg.norm(extents)
    logging.info(f"Mesh loaded: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces.")
    logging.info(f"Strawberry dimensions (extents in meters): X={extents[0]:.4f}m, Y={extents[1]:.4f}m, Z={extents[2]:.4f}m | Diameter: {diameter:.4f}m")

    if diameter > 0.5:
        logging.warning("⚠️  WARNING: Strawberry mesh diameter is > 0.5m! Check if your mesh units are in millimeters instead of meters!")

    # 3. Initialize FoundationPose
    logging.info("Initializing FoundationPose network models (Scorer & Refiner)...")
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()

    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        debug_dir=args.output_dir,
        debug=0,  # debug=0 prevents internal window popups
        glctx=glctx
    )
    logging.info("FoundationPose initialization complete.")

    # 4. Find data files
    rgb_files = sorted(glob.glob(os.path.join(args.test_scene_dir, "rgb", "*.png")) +
                       glob.glob(os.path.join(args.test_scene_dir, "rgb", "*.jpg")))
    if not rgb_files:
        raise FileNotFoundError(f"No RGB images found under {args.test_scene_dir}/rgb/")

    k_file = os.path.join(args.test_scene_dir, "cam_K.txt")
    if not os.path.exists(k_file):
        raise FileNotFoundError(f"Camera intrinsics file not found: {k_file}")
    K = load_cam_k(k_file)
    logging.info(f"Loaded camera intrinsics K:\n{K}")

    all_results = {}

    # 5. Process Frames
    logging.info(f"Starting pose estimation for {len(rgb_files)} frames in mode: '{args.mode}'...")

    for i, rgb_path in enumerate(rgb_files):
        frame_name = os.path.splitext(os.path.basename(rgb_path))[0]
        logging.info(f"--- Frame [{i + 1}/{len(rgb_files)}]: {frame_name} ---")

        color = imageio.imread(rgb_path)[..., :3]

        # Match depth and mask files
        depth_path = os.path.join(args.test_scene_dir, "depth", f"{frame_name}.png")
        if not os.path.exists(depth_path):
            depth_path = os.path.join(args.test_scene_dir, "depth", f"{frame_name}.npy")
        if not os.path.exists(depth_path):
            logging.warning(f"Depth not found for {frame_name}, skipping.")
            continue

        depth = load_depth_map(depth_path, depth_scale=args.depth_scale)

        mask_path = os.path.join(args.test_scene_dir, "masks", f"{frame_name}.png")
        instances = {}
        if os.path.exists(mask_path):
            instances = get_mask_instances(mask_path)

        vis_img = color.copy()
        frame_poses = {}

        if args.mode == "track":
            # Tracking mode: initialize on frame 0, track on subsequent frames
            if i == 0:
                if not instances:
                    logging.error(f"Cannot initialize tracking: no mask found for frame 0 at {mask_path}!")
                    break

                # For tracking single object in demo style
                target_inst_id = list(instances.keys())[0]
                mask = instances[target_inst_id]
                pose = est.register(K=K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
                frame_poses[f"strawberry_{target_inst_id}"] = pose
            else:
                pose = est.track_one(rgb=color, depth=depth, K=K, iteration=args.track_refine_iter)
                frame_poses["strawberry_1"] = pose

            # Save pose matrix
            for inst_name, p in frame_poses.items():
                txt_path = os.path.join(pose_out_dir, f"{frame_name}_{inst_name}.txt")
                np.savetxt(txt_path, p.reshape(4, 4), fmt="%.8e")

                # Visualization overlay
                if args.save_vis:
                    center_pose = p @ np.linalg.inv(to_origin)
                    vis_img = draw_posed_3d_box(K, img=vis_img, ob_in_cam=center_pose, bbox=bbox)
                    vis_img = draw_xyz_axis(vis_img, ob_in_cam=center_pose, scale=args.axis_scale, K=K,
                                            thickness=2, transparency=0, is_input_rgb=True)

        elif args.mode == "register":
            # Register every strawberry instance independently in each frame
            if not instances:
                logging.warning(f"No strawberry instances detected in frame {frame_name}.")
            else:
                for inst_id, mask in instances.items():
                    logging.info(f"  Registering strawberry instance #{inst_id} ({mask.sum()} pixels)...")
                    pose = est.register(K=K, rgb=color, depth=depth, ob_mask=mask, iteration=args.est_refine_iter)
                    inst_name = f"strawberry_{inst_id}"
                    frame_poses[inst_name] = pose

                    # Save individual 4x4 matrix
                    txt_path = os.path.join(pose_out_dir, f"{frame_name}_{inst_name}.txt")
                    np.savetxt(txt_path, pose.reshape(4, 4), fmt="%.8e")

                    # Draw visualization
                    if args.save_vis:
                        center_pose = pose @ np.linalg.inv(to_origin)
                        vis_img = draw_posed_3d_box(K, img=vis_img, ob_in_cam=center_pose, bbox=bbox)
                        vis_img = draw_xyz_axis(vis_img, ob_in_cam=center_pose, scale=args.axis_scale, K=K,
                                                thickness=2, transparency=0, is_input_rgb=True)

        # Save visualization to disk (headless!)
        if args.save_vis:
            vis_save_path = os.path.join(vis_out_dir, f"{frame_name}_vis.png")
            imageio.imwrite(vis_save_path, vis_img)

        # Record JSON metadata for this frame
        frame_json = {
            "frame": frame_name,
            "instances": {k: pose_to_dict(v) for k, v in frame_poses.items()}
        }
        all_results[frame_name] = frame_json

        with open(os.path.join(json_out_dir, f"{frame_name}.json"), "w") as jf:
            json.dump(frame_json, jf, indent=2)

    # Save complete dataset results
    summary_json_path = os.path.join(args.output_dir, "strawberry_poses_all.json")
    with open(summary_json_path, "w") as jf:
        json.dump(all_results, jf, indent=2)

    logging.info("=================================================================")
    logging.info(f"✅ Finished! Poses saved to: {pose_out_dir}")
    logging.info(f"✅ Visualizations saved to: {vis_out_dir}")
    logging.info(f"✅ JSON summaries saved to: {summary_json_path}")
    logging.info("=================================================================")


if __name__ == "__main__":
    main()
