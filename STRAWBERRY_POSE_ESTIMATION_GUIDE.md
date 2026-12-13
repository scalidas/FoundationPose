# 🍓 6DoF Pose Estimation of Strawberries Using FoundationPose on Purdue Gilbreth

This report provides a complete, step-by-step engineering roadmap for estimating the **6DoF pose (3D rotation $R \in SO(3)$ and 3D translation $t \in \mathbb{R}^3$)** of strawberries using **FoundationPose** on Purdue RCAC's **Gilbreth** compute cluster.

---

## 1. Executive Summary & Repository Capabilities

**FoundationPose** (CVPR 2024 Highlight) is a unified foundation model designed for zero-shot 6D object pose estimation and tracking. Unlike classical instance-level models (e.g., PoseCNN, DenseFusion) that require fine-tuning or retraining on every new object class, FoundationPose achieves **instant generalization to novel objects** at test time without any network weight updates.

It operates via a two-stage coarse-to-fine neural architecture:
1. **Pose Hypothesis Generation**: Generates coarse $SE(3)$ pose candidates sampled across an icosphere viewpoint grid centered around the 3D centroid estimated from the 2D mask and depth map.
2. **Neural Pose Refinement (`refiner`)**: A transformer-based network iteratively refines candidate poses by comparing differentiable renderings (`nvdiffrast`) of the object model against the real RGB-D crop.
3. **Contrastive Scoring (`scorer`)**: A ranking network scores the refined candidates to select the global optimal 6DoF pose.

```mermaid
flowchart LR
    A["Target RGB-D Frame\n+ 2D Strawberry Mask"] --> C["Centroid & 3D Bounding Sphere"]
    B["Strawberry 3D Representation\n(Mesh or Ref. Views)"] --> D["Sample Viewpoints on Icosphere"]
    C & D --> E["Neural Pose Refiner\n(Iterative Template vs. Crop)"]
    E --> F["Contrastive Scorer\n(Hypothesis Ranking)"]
    F --> G["Optimal 6DoF Pose Matrix\nT_cam_strawberry (4x4)"]
```

---

## 2. Comparing the Two Input Modalities

You mentioned you can provide either:
1. **A textured 3D model (CAD / Photogrammetry Mesh)**, or
2. **A set of reference RGB-D images of the strawberry**.

Here is how both options interface with this repository, along with a trade-off comparison:

| Metric / Dimension | Path A: Textured 3D Mesh (`.obj` / `.ply`) | Path B: Reference RGB-D Views (Neural Object Field) |
| :--- | :--- | :--- |
| **Repo Module** | Direct input to `FoundationPose(...)` | Reconstruct via `bundlesdf/run_nerf.py`, then feed into `FoundationPose` |
| **Prerequisites** | Clean UV-textured or vertex-colored 3D mesh in metric units (meters) | 10–30 RGB-D images + **calibrated camera poses ($T_{cam\_ob}$)** + 2D masks |
| **Preparation Overhead** | **Low to Moderate**: 1 scan or photogrammetry model | **High**: Requires camera pose calibration for reference frames |
| **Inference Latency** | Instant (~0.8–1.2s registration, ~35ms tracking) | Requires initial ~10–20 min NeRF training, then identical inference |
| **Pose Accuracy** | Highest (crisp geometric boundaries & normal maps) | Good, but dependent on NeRF marching-cubes quality & depth noise |
| **Recommendation** | ⭐️ **Strongly Recommended** | Secondary alternative (or use external photogrammetry) |

### Path A: Textured 3D Model (Recommended)
- **Format**: Wavefront `.obj` with an associated `.mtl` and texture image (`.png`/`.jpg`), or a colored `.ply`.
- **How to create**:
  - **Smartphone Photogrammetry**: Place a strawberry on a thin needle/skewer against a neutral background. Capture 40–80 photos around it. Use apps like Polycam, Luma AI, RealityCapture, Meshroom, or COLMAP to reconstruct a textured `.obj`.
  - **Structured Light Scanner**: EinScan, Artec, or Revopoint scanner.
  - **Synthetic / Generic Strawberry**: Download a high-quality 3D strawberry from Objaverse, Sketchfab, or TurboSquid. Because FoundationPose is robust to minor shape variations, a representative generic strawberry mesh works surprisingly well across different real strawberries.
- **Critical Requirement**: **Metric scale in meters**. In 3D software (Blender), strawberries are often exported in millimeters ($35 \times 45 \text{ mm}$). You must scale it so the diameter is in meters (e.g., $0.035 \times 0.045 \text{ m}$).

### Path B: Set of Reference RGB-D Images (Model-Free / Neural Object Field)
- FoundationPose handles "model-free" novel objects by training a **Neural Object Field** (using BundleSDF's implicit neural representation under `bundlesdf/run_nerf.py`).
- **The Bottleneck**: `bundlesdf/run_nerf.py` takes:
  1. `rgb/`: Reference color images.
  2. `depth/`: Aligned depth images.
  3. `mask/`: Foreground segmentation masks isolating the strawberry.
  4. `cam_in_ob/`: **The relative 4x4 camera pose for every reference image**.
- If you capture reference views with a handheld RGB-D camera (e.g., Intel RealSense) without pose tracking, you cannot immediately run `run_nerf.py` without first tracking camera poses (e.g., using an ArUco marker board turntable or robot arm forward kinematics).
- **Practical Recommendation**: If you only have RGB-D images of a strawberry, it is significantly faster and more robust to pass the RGB images through photogrammetry (or 3D Gaussian Splatting meshing) to generate a textured `.obj`, rather than tuning the custom BundleSDF NeRF extension.

---

## 3. Input Data Pipeline for Test Images

To estimate the 6DoF poses of strawberries in your test scenes, your input dataset should follow this standard structure:

```
strawberry_dataset/
├── mesh/
│   ├── strawberry.obj             # 3D mesh (in meters)
│   ├── strawberry.mtl             # Material file
│   └── strawberry_texture.png     # Texture image
├── cam_K.txt                      # 3x3 camera intrinsic matrix
├── rgb/                           # RGB scene images
│   ├── 000000.png
│   ├── 000001.png
│   └── ...
├── depth/                         # Aligned depth images
│   ├── 000000.png                 # uint16 in mm (or float .npy in meters)
│   ├── 000001.png
│   └── ...
└── masks/                         # 2D segmentation masks (one per image)
    ├── 000000.png
    ├── 000001.png
    └── ...
```

### Camera Intrinsics (`cam_K.txt`)
A plain text file with the 9 elements of the $3 \times 3$ intrinsic matrix:
```
fx  0  cx
 0 fy  cy
 0  0   1
```
*(e.g., for RealSense D435 at 640x480: `615.0 0 320.0 0 615.0 240.0 0 0 1`).*

### Automated 2D Mask Generation for Strawberries
> [!IMPORTANT]
> FoundationPose is a **6D pose estimation and tracking model**, not an object detector. To initialize registration (`est.register`), it requires a 2D bounding prompt or segmentation mask indicating where each strawberry is located in the frame.

For automated batch processing, use one of the following methods to generate `masks/`:
1. **Segment Anything Model (SAM / SAM 2) + Grounding DINO**:
   - Zero-shot prompt: `"ripe strawberry"` or `"red strawberry"`.
   - Generates pixel-perfect binary instance masks with zero manual labeling.
2. **YOLOv8-seg / YOLOv11-seg**:
   - Pretrained strawberry detection models are freely available on HuggingFace and Roboflow (e.g., agricultural strawberry harvesting datasets).
3. **HSV Color Thresholding** *(Controlled lab / turntable scenes)*:
   - Strawberries have high chromatic contrast against green foliage or neutral backgrounds. A quick OpenCV script filtering red HSV ranges (`H in [0, 10] U [160, 180]`, `S > 100`, `V > 50`) can generate foreground masks instantly.

### Multi-Strawberry Scenes
In agricultural scenes, multiple strawberries often hang in the same frame:
- The custom script `estimate_strawberry_pose.py` automatically inspects the mask file:
  - If the mask contains distinct integer labels (`1, 2, 3...`) or connected components, it registers the 6DoF pose for **each strawberry independently**.
  - All strawberry poses are saved with instance tags (e.g., `000000_strawberry_1.txt`, `000000_strawberry_2.txt`).

---

## 4. Headless & Efficient Execution on Gilbreth Cluster

### Eliminating the ThinLinc / Qt Live Display Requirement
In your initial tests, you noted:
> *"Note I only had to use thinlinc so the QT live display would work."*

**Why this happened:**
In `run_demo.py`, lines 68–74 call:
```python
if debug >= 1:
    cv2.imshow('1', vis[..., ::-1])
    cv2.waitKey(1)
```
When OpenCV calls `cv2.imshow()`, it requires a connection to an active X11 display. In a remote SSH shell, it crashes with `cannot connect to X server`. ThinLinc provided an X11 desktop environment, allowing Qt to open the window.

**The Cluster Solution (Headless Mode):**
On compute clusters like Gilbreth, jobs should run completely unattended in the background via SLURM (`sbatch`).
In `estimate_strawberry_pose.py`:
1. `debug` is set to `0` inside FoundationPose so no GUI popup windows are triggered.
2. 3D projected bounding boxes and 3D coordinate axes are rendered purely in-memory using OpenCV's projective line algorithms (`draw_posed_3d_box`, `draw_xyz_axis`).
3. Overlays are written directly to disk via `imageio.imwrite()`.
4. **Result:** You can run non-interactive batch jobs on Gilbreth without launching ThinLinc, without keeping a terminal open, and without X11.

---

## 5. Strawberry-Specific Engineering Considerations

### 1. Conical / Axial Quasi-Symmetry
Strawberries are roughly conical or ellipsoidal. While seed distributions (achenes) and the leafy green calyx at the stem break mathematical symmetry, their geometric silhouette can exhibit rotational ambiguity around the central longitudinal axis.
- **Handling in FoundationPose:**
  FoundationPose supports discrete symmetry transformations via the `symmetry_tfs` argument in `FoundationPose(..., symmetry_tfs=...)`.
  If you find that the strawberry's axial rotation flips by $180^\circ$ between frames, you can specify discrete rotational symmetries around the Z-axis:
  ```python
  # Example: 4-fold rotational symmetry around Z-axis
  symmetry_tfs = [euler_matrix(0, 0, np.deg2rad(angle)) for angle in [0, 90, 180, 270]]
  est = FoundationPose(..., symmetry_tfs=symmetry_tfs)
  ```
  In practice, if your 3D mesh has a textured calyx (green leaves) and visible seed texture, FoundationPose's neural refiner successfully resolves the axial orientation without explicit symmetry constraints.

### 2. Mesh Metric Scale (Meters vs. Millimeters)
> [!CAUTION]
> FoundationPose works strictly in **meters**. A typical strawberry diameter is $0.035\text{ m}$ to $0.05\text{ m}$.
> If your OBJ model was exported in millimeters ($35 \times 50$), FoundationPose will believe the strawberry is a 50-meter building! The translation guess and depth rendering will fail catastrophically.

Verify your mesh bounds in Python before running:
```python
import trimesh
mesh = trimesh.load("strawberry.obj")
print("Extents in meters:", mesh.extents)
# Expected output: array([0.035, 0.038, 0.048])
```
If your extents are ~`[35.0, 38.0, 48.0]`, apply `mesh.apply_scale(0.001)` and re-export.

### 3. Depth Noise & Specular Reflections
Ripe strawberries have glossy, wet surfaces that can produce specularity and dropouts (zero-depth holes) in active infrared stereo depth sensors (such as the Intel RealSense D435).
- FoundationPose already applies bilateral filtering and morphological erosion to depth maps (`erode_depth`, `bilateral_filter_depth`).
- Ensure your depth map is captured within the sensor's optimal operating range ($0.2\text{m} - 0.8\text{m}$ for close-range fruit inspection).

### 4. Coordinate Frame Convention
The output 6DoF pose $T_{cam\_ob} = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}$ follows the standard **OpenCV camera coordinate system**:
- $+X$: Points right
- $+Y$: Points down
- $+Z$: Points forward (along optical axis into the scene)
- Translation $t = [t_x, t_y, t_z]^T$ represents the strawberry's 3D position in meters relative to the camera focal point.

---

## 6. Provided Scripts in This Repository

### 1. [`estimate_strawberry_pose.py`](estimate_strawberry_pose.py)
A headless, batch-optimized inference script:
- Supports both **tracking mode** (`--mode track`: register on frame 0, high-speed tracking on subsequent frames) and **registration mode** (`--mode register`: independent pose estimation on every image).
- Supports **multi-strawberry instance segmentation**.
- Automatically converts 16-bit depth (mm) to metric float (meters).
- Saves:
  - 4x4 matrix `.txt` files compatible with BOP / FoundationPose benchmarks.
  - Formatted JSON metadata containing translation ($x,y,z$), rotation matrix, quaternions ($x,y,z,w$), and Euler angles ($roll, pitch, yaw$).
  - Visual overlays of the 3D bounding box and 3D coordinate axes ($3\text{cm}$ calibrated axis length for strawberries).

### 2. [`generate_strawberry_masks.py`](generate_strawberry_masks.py) & [`reformat_strawberry2.py`](reformat_strawberry2.py)
- **`generate_strawberry_masks.py`**: Runs Lang-SAM (`GroundingDINO` + `SAM 2.1`) on an existing `rgb/` directory to produce binary instance masks in `masks/`, visual verification overlays in `masks/vis/`, and optionally converts `.npy` depth maps into 16-bit PNGs.
- **`reformat_strawberry2.py`**: Converts raw Intel RealSense captures (`*_Color.png`, `*_Depth.raw` Z16, `*_Depth_metadata.csv`) into FoundationPose's expected structure (`rgb/`, `depth/`, `cam_K.txt`, `mesh/`) and runs Lang-SAM segmentation in one pass.

### 3. SLURM Batch Scripts
- [`docker/pull_image.sub`](docker/pull_image.sub): Pulls `shingarey/foundationpose_custom_cuda121:latest` and converts it to `foundationpose.sif`.
- [`run_langsam_segmentation.sub`](run_langsam_segmentation.sub): Submits Lang-SAM mask generation to an A30 GPU node.
- [`run_strawberry_batch.sub`](run_strawberry_batch.sub) & [`run_strawberry2_batch.sub`](run_strawberry2_batch.sub): Headless Singularity SLURM jobs for 6DoF pose estimation (parameterized via `$SLURM_SUBMIT_DIR`, `$USER`, and optional `SCENE_DIR`, `MESH_FILE`, `OUTPUT_DIR`, `MODE` environment overrides).

---

## 7. Team Onboarding & Running Jobs on Gilbreth

### First-Time Cluster Setup (Once Per User)

1. **Clone the repository into your scratch space:**
   ```bash
   cd /scratch/gilbreth/$USER
   git clone <YOUR_TEAM_GITHUB_REPO_URL> FoundationPose
   cd FoundationPose
   ```

2. **Pull the Singularity container (`foundationpose.sif`):**
   ```bash
   sbatch docker/pull_image.sub
   squeue --me
   ```
   *(If a teammate already built `foundationpose.sif` in a shared lab location, you can copy it directly into the repo root instead of pulling.)*

3. **Download pretrained FoundationPose weights:**
   Download `2023-10-28-18-33-37` (refiner) and `2024-01-11-20-02-45` (scorer) from the [FoundationPose weights Google Drive](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) and place them under `weights/`:
   ```text
   weights/
   ├── 2023-10-28-18-33-37/model_best.pth
   └── 2024-01-11-20-02-45/model_best.pth
   ```

4. **Create NVIDIA library symlinks & build CUDA extensions:**
   Start an interactive GPU session on Gilbreth and build `mycpp` and `bundlesdf/mycuda` inside the container (the `c++17` patch in `bundlesdf/mycuda/setup.py` is already included):
   ```bash
   sinteractive -A shey -N 1 -n 4 --gres=gpu:1 -t 01:00:00 -p a30 --mem=32GB

   cd /scratch/gilbreth/$USER/FoundationPose
   PARENT_DIR=$(dirname "$PWD")
   mkdir -p /scratch/gilbreth/$USER/nvidia_libs

   singularity shell --cleanenv --nv \
     --bind "$PARENT_DIR":"$PARENT_DIR" \
     --bind /scratch:/scratch \
     --bind /tmp:/tmp \
     --env LD_LIBRARY_PATH="/scratch/gilbreth/$USER/nvidia_libs:/usr/lib/x86_64-linux-gnu:/opt/conda/envs/my/lib/python3.8/site-packages/torch/lib:\$LD_LIBRARY_PATH" \
     --env NVIDIA_DISABLE_REQUIRE=1 \
     foundationpose.sif

   # Inside Singularity shell:
   ln -sf /.singularity.d/libs/libcuda.so* /scratch/gilbreth/$USER/nvidia_libs/
   ln -sf /.singularity.d/libs/libnvidia-ml.so* /scratch/gilbreth/$USER/nvidia_libs/
   ln -sf /.singularity.d/libs/libnvidia-ptxjitcompiler.so* /scratch/gilbreth/$USER/nvidia_libs/

   cd /scratch/gilbreth/$USER/FoundationPose
   bash build_all.sh
   cd bundlesdf/mycuda && pip install -e . --no-build-isolation
   exit
   ```

5. **Set up the separate Lang-SAM Python 3.11 environment (for automated masking):**
   ```bash
   /apps/spack/gilbreth-r9/apps/python/3.11.9-gcc-11.5.0-n4wk7bz/bin/python3 -m venv /scratch/gilbreth/$USER/venv_langsam
   /scratch/gilbreth/$USER/venv_langsam/bin/pip install --upgrade pip wheel setuptools
   /scratch/gilbreth/$USER/venv_langsam/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   /scratch/gilbreth/$USER/venv_langsam/bin/pip install -U git+https://github.com/luca-medeiros/lang-segment-anything.git
   /scratch/gilbreth/$USER/venv_langsam/bin/pip install "transformers<4.49.0" opencv-python
   ```

---

### Running Data Prep, Segmentation, and Pose Estimation

#### Step 1: Prepare & Segment Data
- **Option A — Raw RealSense captures (`*_Color.png`, `*_Depth.raw`, `*_Depth_metadata.csv`)** inside `demo_data/<scene>/raw/`:
  ```bash
  /scratch/gilbreth/$USER/venv_langsam/bin/python reformat_strawberry2.py \
    --raw_dir demo_data/<scene>/raw \
    --target_dir demo_data/<scene> \
    --mesh_src path/to/mesh_dir
  ```
- **Option B — Pre-formatted `rgb/` + `depth/` folder** (generate masks via SLURM GPU job):
  ```bash
  sbatch --export=ALL,DATA_DIR=demo_data/<scene> run_langsam_segmentation.sub
  ```
  Always inspect `demo_data/<scene>/masks/vis/` to confirm the strawberry masks are clean before running pose estimation.

#### Step 2: Enqueue Pose Estimation (Headless SLURM Batch)
Submit from the repository root (`$SLURM_SUBMIT_DIR` automatically resolves to the current directory):
```bash
# Default strawberry1 / strawberry2 jobs:
sbatch run_strawberry_batch.sub
# or:
sbatch run_strawberry2_batch.sub

# Or point to any custom scene directory without editing the .sub file:
sbatch --export=ALL,SCENE_DIR=$PWD/demo_data/<scene>,MESH_FILE=$PWD/demo_data/<scene>/mesh/strawberry1.obj,OUTPUT_DIR=$PWD/demo_data/<scene>/output,MODE=register run_strawberry_batch.sub
```

#### Step 3: Monitor Jobs & Inspect Outputs
```bash
squeue --me
tail -f strawberry_fp_*.log
```

Once the job finishes, check `<output_dir>/`:
- `poses/`: Text files containing 4x4 transformation matrices ($T_{cam\_ob}$).
- `json_metadata/`: Per-frame JSON files + `strawberry_poses_all.json` containing translations (meters), quaternions, and Euler angles.
- `visualizations/`: Overlay images showing the projected 3D bounding box and RGB coordinate axes aligned with each strawberry.

#### Optional: Interactive Sanity Check (No ThinLinc Required)
```bash
sinteractive -A shey -N 1 -n 4 --gres=gpu:1 -t 00:30:00 -p a30 --mem=32GB

cd /scratch/gilbreth/$USER/FoundationPose
PARENT_DIR=$(dirname "$PWD")

singularity exec --cleanenv --nv \
  --bind "$PARENT_DIR":"$PARENT_DIR" \
  --bind /scratch:/scratch \
  --bind /tmp:/tmp \
  --env LD_LIBRARY_PATH="/scratch/gilbreth/$USER/nvidia_libs:/usr/lib/x86_64-linux-gnu:/opt/conda/envs/my/lib/python3.8/site-packages/torch/lib:\$LD_LIBRARY_PATH" \
  --env NVIDIA_DISABLE_REQUIRE=1 \
  foundationpose.sif \
  python estimate_strawberry_pose.py \
    --mesh_file "$PWD/demo_data/<scene>/mesh/strawberry1.obj" \
    --test_scene_dir "$PWD/demo_data/<scene>" \
    --output_dir "$PWD/demo_data/<scene>/output" \
    --mode register
```
