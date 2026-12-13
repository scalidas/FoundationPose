# Strawberry 6DoF Pose Estimation Guide (Purdue Gilbreth)

Step-by-step team instructions for setting up **FoundationPose**, preparing RGB-D strawberry data, generating automated segmentation masks with **Lang-SAM**, and running headless **SLURM** batch jobs on Purdue RCAC's **Gilbreth** cluster.

---

## 1. Repository Scripts & Files

### Python Scripts
- **[`estimate_strawberry_pose.py`](estimate_strawberry_pose.py)**: Headless 6DoF pose estimation and tracking pipeline.
  - Supports `--mode register` (independent registration per frame, best for disconnected images) and `--mode track` (register frame 0, track subsequent frames, best for continuous video).
  - Supports multi-strawberry scenes via integer label masks or connected components.
  - Outputs:
    - `poses/*.txt`: 4x4 homogeneous pose matrices ($T_{cam\_ob}$).
    - `json_metadata/*.json` and `strawberry_poses_all.json`: Translations (meters), quaternions ($x, y, z, w$), and Euler angles (degrees).
    - `visualizations/*_vis.png`: Projected 3D bounding box and 3D XYZ coordinate axes overlays rendered directly to disk.
- **[`reformat_strawberry2.py`](reformat_strawberry2.py)**: End-to-end converter for raw Intel RealSense captures (`*_Color.png`, `*_Depth.raw` Z16, `*_Depth_metadata.csv`). Extracts `cam_K.txt`, converts Z16 `.raw` depth to 16-bit metric PNG/NPY, copies the mesh, and runs Lang-SAM segmentation.
- **[`generate_strawberry_masks.py`](generate_strawberry_masks.py)**: Runs Lang-SAM (`GroundingDINO` + `SAM 2.1`) on an existing `rgb/` directory to produce binary masks in `masks/`, verification overlays in `masks/vis/`, and optionally converts `.npy` depth files to 16-bit PNGs.
- **[`reformat_strawberry_data.py`](reformat_strawberry_data.py)**: Legacy helper script for converting single-frame SAM outline overlays into FoundationPose binary masks.

### SLURM Batch Scripts
- **[`docker/pull_image.sub`](docker/pull_image.sub)**: Pulls `shingarey/foundationpose_custom_cuda121:latest` and converts it to `foundationpose.sif`.
- **[`run_langsam_segmentation.sub`](run_langsam_segmentation.sub)**: Runs `generate_strawberry_masks.py` on an A30 GPU node using `venv_langsam`.
- **[`run_strawberry_batch.sub`](run_strawberry_batch.sub)** & **[`run_strawberry2_batch.sub`](run_strawberry2_batch.sub)**: Runs `estimate_strawberry_pose.py` headlessly inside `foundationpose.sif` via Singularity on an A30 GPU node.

---

## 2. First-Time Gilbreth Cluster Setup

Perform these steps once per user on Gilbreth.

### Step 1: Clone the Repository
```bash
cd /scratch/gilbreth/$USER
git clone https://github.com/scalidas/FoundationPose.git
cd FoundationPose
```

### Step 2: Pull the Singularity Container (`foundationpose.sif`)
Submit the pull job (or copy `foundationpose.sif` from a shared lab directory if already available):
```bash
sbatch docker/pull_image.sub
squeue --me
```
Wait for the job to finish (`foundationpose.sif` will appear in the repository root).

### Step 3: Download Pretrained FoundationPose Weights
Download `2023-10-28-18-33-37` (refiner) and `2024-01-11-20-02-45` (scorer) from the [FoundationPose weights Google Drive](https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i?usp=sharing) and place them under `weights/`:
```text
weights/
├── 2023-10-28-18-33-37/
│   └── model_best.pth
└── 2024-01-11-20-02-45/
    └── model_best.pth
```

### Step 4: Create NVIDIA Library Symlinks & Build CUDA Extensions
Start an interactive GPU session, link the Singularity NVIDIA libraries, and compile `mycpp` and `bundlesdf/mycuda` (`bundlesdf/mycuda/setup.py` is already patched for C++17):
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

### Step 5: Set Up the Lang-SAM Environment (Automated Masking)
Create a separate Python 3.11 virtual environment for Lang-SAM outside the container:
```bash
/apps/spack/gilbreth-r9/apps/python/3.11.9-gcc-11.5.0-n4wk7bz/bin/python3 -m venv /scratch/gilbreth/$USER/venv_langsam
/scratch/gilbreth/$USER/venv_langsam/bin/pip install --upgrade pip wheel setuptools
/scratch/gilbreth/$USER/venv_langsam/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
/scratch/gilbreth/$USER/venv_langsam/bin/pip install -U git+https://github.com/luca-medeiros/lang-segment-anything.git
/scratch/gilbreth/$USER/venv_langsam/bin/pip install "transformers<4.49.0" opencv-python
```

---

## 3. Expected Dataset Format

Each dataset directory under `demo_data/<scene>/` must follow this structure:

```text
demo_data/<scene>/
├── mesh/
│   ├── strawberry1.obj            # Textured 3D mesh in METERS
│   ├── strawberry1.mtl            # Material file
│   └── ...                        # Texture map(s)
├── cam_K.txt                      # 3x3 camera intrinsic matrix
├── rgb/                           # RGB images (*.png or *.jpg)
│   └── frame_000.png
├── depth/                         # Aligned depth matching RGB filenames
│   └── frame_000.png              # 16-bit uint PNG in millimeters (or float .npy)
└── masks/                         # Binary or instance-labeled masks matching RGB filenames
    └── frame_000.png              # 8-bit PNG (255 = foreground, or 1, 2, ... per instance)
```

### Key Requirements
- **Mesh scale in meters:** FoundationPose operates strictly in meters (a typical strawberry is ~`0.035m - 0.055m`). Verify with `trimesh.load("mesh.obj").extents` before running; if exported in millimeters (e.g. `[38.9, 40.1, 56.6]`), scale by `0.001`.
- **Camera intrinsics (`cam_K.txt`):** 3x3 plain-text matrix:
  ```text
  fx  0  cx
   0 fy  cy
   0  0   1
  ```
- **Depth units:** 16-bit PNGs in millimeters with `--depth_scale 1000.0` (recommended sensor distance: `0.2m - 0.8m`).

---

## 4. Preparing Data & Generating Masks

### Option A: From Raw RealSense Captures (`*_Color.png`, `*_Depth.raw`, `*_Depth_metadata.csv`)
Place raw files in `demo_data/<scene>/raw/` and run `reformat_strawberry2.py`:
```bash
/scratch/gilbreth/$USER/venv_langsam/bin/python reformat_strawberry2.py \
  --raw_dir demo_data/<scene>/raw \
  --target_dir demo_data/<scene> \
  --mesh_src path/to/mesh_dir
```
This parses intrinsics from `*_Depth_metadata.csv`, converts Z16 `.raw` files into 16-bit PNG depth maps, copies the 3D mesh, generates Lang-SAM masks, and writes overlay previews to `demo_data/<scene>/masks/vis/`.

### Option B: From Pre-Extracted `rgb/` and `depth/`
Place `rgb/`, `depth/`, `mesh/`, and `cam_K.txt` inside `demo_data/<scene>/`, then submit the Lang-SAM SLURM job:
```bash
sbatch --export=ALL,DATA_DIR=demo_data/<scene> run_langsam_segmentation.sub
```
Optional overrides for `run_langsam_segmentation.sub`:
- `TEXT_PROMPT` (default: `"strawberry"`)
- `BOX_THRESHOLD` (default: `0.25`)
- `TEXT_THRESHOLD` (default: `0.20`)

> **Always inspect `demo_data/<scene>/masks/vis/`** before running pose estimation to verify each strawberry mask is clean and accurate.

---

## 5. Enqueuing & Running Pose Estimation Jobs

All jobs run headlessly via `singularity exec`—**no ThinLinc or X11 display is required**.

### Submit a SLURM Batch Job
Always run `sbatch` from the repository root (`$SLURM_SUBMIT_DIR` resolves to the submission directory):

```bash
# Run default strawberry1 or strawberry2 configs:
sbatch run_strawberry_batch.sub
# or:
sbatch run_strawberry2_batch.sub

# Run on any custom scene without editing the .sub file:
sbatch --export=ALL,SCENE_DIR=$PWD/demo_data/<scene>,MESH_FILE=$PWD/demo_data/<scene>/mesh/strawberry1.obj,OUTPUT_DIR=$PWD/demo_data/<scene>/output,MODE=register run_strawberry_batch.sub
```

### Overridable Batch Parameters
| Variable | Default (`run_strawberry_batch.sub`) | Description |
| :--- | :--- | :--- |
| `SCENE_DIR` | `$REPO_DIR/demo_data/strawberry1` | Dataset directory (`rgb/`, `depth/`, `masks/`, `cam_K.txt`) |
| `MESH_FILE` | `$SCENE_DIR/mesh/strawberry1.obj` | Textured `.obj`/`.ply` mesh in meters |
| `OUTPUT_DIR` | `$SCENE_DIR/output` | Destination for poses, JSON, and overlays |
| `MODE` | `register` | `register` (per-frame) or `track` (video sequence) |
| `DEPTH_SCALE` | `1000.0` | Divisor converting depth PNG units to meters |
| `AXIS_SCALE` | `0.03` | Rendered 3D coordinate axis length in meters |

### Monitor Jobs
```bash
# Check queue status
squeue --me

# Watch live job output
tail -f strawberry_fp_*.log
```

### Optional: Interactive GPU Run (Debugging / Quick Tests)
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

---

## 6. Inspecting Outputs & Troubleshooting

### Output Files (`<output_dir>/`)
- **`poses/<frame>_strawberry_<id>.txt`**: 4x4 transformation matrix $T_{cam\_ob}$ in standard **OpenCV camera coordinates** ($+X$ right, $+Y$ down, $+Z$ forward into the scene, translation in meters).
- **`json_metadata/<frame>.json`** and **`strawberry_poses_all.json`**: Full dictionary of `matrix_4x4`, `translation_xyz_meters`, `quaternion_xyzw`, and `euler_xyz_degrees`.
- **`visualizations/<frame>_vis.png`**: RGB frame overlaid with the predicted 3D oriented bounding box and XYZ axes.

### Common Issues
- **Pose box is huge or completely missing:** Verify mesh units are in meters (`0.03m - 0.06m`), not millimeters (`30 - 60`).
- **Missing or empty depth:** Check `depth/` values under the mask; depth pixels outside `[0.01m, 2.0m)` are masked out in `estimate_strawberry_pose.py`. Close-range captures (`0.2m - 0.8m`) work best on RealSense D435i.
- **CUDA / `libcuda.so` errors inside Singularity:** Ensure `/scratch/gilbreth/$USER/nvidia_libs/` contains symlinks to `/.singularity.d/libs/libcuda.so*`, `libnvidia-ml.so*`, and `libnvidia-ptxjitcompiler.so*`, and `--nv` is passed to `singularity exec`.
- **180° axial rotation flips:** If a nearly symmetric strawberry flips axially, pass `symmetry_tfs` when instantiating `FoundationPose(...)` inside `estimate_strawberry_pose.py`.
