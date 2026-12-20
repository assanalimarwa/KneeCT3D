from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "deidentified-data"
LABELED_DIR = ROOT / "reconstructed_deidentified_data"
CACHE_DIR = ROOT / "cache"
RUNS_DIR = ROOT / "runs"

# Output classes. Index 0 is background.
BONES = ["femur", "tibia", "fibula", "patella"]
NUM_CLASSES = len(BONES) + 1

# Segment names in .seg.nrrd are matched by prefix to tolerate typos ("patell").
BONE_PREFIXES = {"femur": "fem", "tibia": "tib", "fibula": "fib", "patella": "pat"}

# Display colours (RGB 0-255) used for meshes in the web viewer.
BONE_COLORS = {
    "femur": (230, 214, 178),
    "tibia": (120, 178, 214),
    "fibula": (150, 205, 140),
    "patella": (226, 130, 110),
}

# Preprocessing
TARGET_SPACING = (1.0, 1.0, 1.0)  # mm, isotropic
HU_MIN, HU_MAX = -500.0, 1500.0

# 3D mesh building (knee/inference.py: build_meshes). Raise these for smoother, hole-free surfaces;
# lower them if fine anatomical detail gets lost.
MESH_CLOSING_MM = 2.0     # close surface pits / tunnels narrower than ~2x this (0 = off)
MESH_FILL_AXIAL = True    # fill enclosed gaps slice by slice (e.g. medullary canal open at one end)
MESH_SIGMA = 1.0          # Gaussian blur of the mask before marching cubes, in voxels (was 0.7)
MESH_SMOOTH_ITERS = 25    # Taubin smoothing iterations, volume-preserving (was 10)

# Model / training
ROI_SIZE = (128, 128, 128)
SPLIT_SEED = 42
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1
