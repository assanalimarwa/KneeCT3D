"""CT -> bone segmentation -> 3D meshes.

Usage:  python -m knee.inference <dicom_dir | volume.nrrd> --ckpt runs/swin_v1/best.pt --out out_dir
"""
import argparse
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
import trimesh
from monai.inferers import sliding_window_inference
from scipy import ndimage
from skimage.measure import marching_cubes

from .config import BONE_COLORS, BONES, MESH_CLOSING_MM, MESH_FILL_AXIAL, MESH_SIGMA, MESH_SMOOTH_ITERS
from .io import from_array, normalize_hu, read_ct, resample_to_spacing, to_array
from .model import load_checkpoint

# LPS (x=left, y=posterior, z=superior) -> viewer (x=left, y=up, z=anterior). Proper rotation.
LPS_TO_VIEW = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)


class KneeReconstructor:
    def __init__(self, ckpt_path, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.cfg = load_checkpoint(ckpt_path, self.device)
        self.spacing = tuple(self.cfg["spacing"])
        self.roi = tuple(self.cfg["roi_size"])

    # ------------------------------------------------------------ segmentation
    @torch.no_grad()
    def predict_probs(self, arr_norm, overlap=0.5):
        """arr_norm: (x,y,z) float32 in [0,1] -> softmax probabilities (C,x,y,z) float16."""
        x = torch.from_numpy(arr_norm)[None, None].to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            logits = sliding_window_inference(x, self.roi, 4, self.model, overlap=overlap, mode="gaussian",
                                              sw_device=self.device, device="cpu")
        return torch.softmax(logits[0].float(), 0).half().numpy()

    def segment(self, ct_img, progress=lambda msg: None):
        """Returns (ct resampled to model spacing, label array (x,y,z), probs)."""
        progress("Resampling CT")
        ct_r = resample_to_spacing(ct_img, self.spacing)
        progress("Running transformer model")
        probs = self.predict_probs(normalize_hu(to_array(ct_r)))
        progress("Post-processing")
        label = keep_largest_components(probs.argmax(0).astype(np.uint8))
        return ct_r, label, probs

    # ------------------------------------------------------------ full pipeline
    def reconstruct(self, ct_path, out_dir, progress=lambda msg: None, save_view=False):
        """save_view: also write the resampled CT and label map as .npy for the web slice viewer."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        progress("Reading CT")
        ct = read_ct(ct_path)
        ct_r, label, probs = self.segment(ct, progress)

        progress("Building 3D meshes")
        meshes = build_meshes(label, ct_r)
        stats = {}
        scene = trimesh.Scene()
        for bone, mesh in meshes.items():
            mesh.export(out_dir / f"{bone}.stl")  # LPS mm, same convention as Slicer STL export
            view = mesh.copy()
            view.apply_transform(LPS_TO_VIEW)
            view.visual.face_colors = (*BONE_COLORS[bone], 255)
            scene.add_geometry(view, node_name=bone, geom_name=bone)
            voxels = int((label == BONES.index(bone) + 1).sum())
            stats[bone] = {"volume_ml": round(voxels * float(np.prod(self.spacing)) / 1000, 1),
                           "faces": int(len(mesh.faces))}
        scene.export(out_dir / "knee.glb", include_normals=True)  # without normals the viewer renders black

        progress("Saving segmentation")
        lbl_img = from_array(label, ct_r)
        lbl_orig = sitk.Resample(lbl_img, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        sitk.WriteImage(lbl_orig, str(out_dir / "segmentation.nrrd"), useCompression=True)

        result = {"bones": stats, "missing": [b for b in BONES if b not in meshes],
                  "ct_size": list(ct.GetSize()), "ct_spacing": [round(s, 3) for s in ct.GetSpacing()]}
        if save_view:
            result["volume"] = save_view_volume(out_dir, ct_r, label)
        result["seconds"] = round(time.time() - t0, 1)
        return result


def save_view_volume(out_dir, ct_r, label):
    """Write the CT (HU, int16) and labels on the model grid, array order (x,y,z) in LPS, and return
    the geometry the viewer needs to place slices and match them to the 3D meshes."""
    ct = np.clip(np.rint(to_array(ct_r)), -32768, 32767).astype(np.int16)
    np.save(Path(out_dir) / "ct_view.npy", ct)
    np.save(Path(out_dir) / "label_view.npy", label.astype(np.uint8))
    return {"shape": list(ct.shape), "spacing": list(ct_r.GetSpacing()), "origin": list(ct_r.GetOrigin()),
            "direction": list(ct_r.GetDirection()), "focus": view_focus(label)}


def view_focus(label):
    """Voxel (x,y,z) to centre the slice views on: knee-joint level (patella height) through the
    femur/tibia, falling back to the centre of all bone, then the centre of the volume."""
    bone = label > 0
    if not bone.any():
        return [s // 2 for s in label.shape]
    patella = label == BONES.index("patella") + 1
    z = int(np.argwhere(patella if patella.any() else bone)[:, 2].mean())
    slab = np.isin(label[:, :, max(z - 15, 0):z + 16], (BONES.index("femur") + 1, BONES.index("tibia") + 1))
    pts = np.argwhere(slab) if slab.any() else np.argwhere(bone)
    return [int(pts[:, 0].mean()), int(pts[:, 1].mean()), z]


def keep_largest_components(label):
    """Keep the largest connected component of each bone (removes stray false positives)."""
    out = np.zeros_like(label)
    for cls in range(1, len(BONES) + 1):
        mask = label == cls
        if not mask.any():
            continue
        cc, n = ndimage.label(mask)
        if n > 1:
            sizes = ndimage.sum(mask, cc, range(1, n + 1))
            mask = cc == (np.argmax(sizes) + 1)
        out[mask] = cls
    return out


def clean_mask(mask, spacing, closing_mm=MESH_CLOSING_MM, fill_axial=MESH_FILL_AXIAL):
    """Make a bone mask solid so its surface has no holes: morphological closing bridges pits and
    tunnels left where the network missed voxels (thin cortex), then interior voids are filled in 3D
    and, optionally, in each axial slice (array axis 2 is superior-inferior)."""
    if closing_mm > 0:
        r = np.maximum(np.round(closing_mm / np.asarray(spacing)).astype(int), 1)
        grid = np.ogrid[tuple(slice(-k, k + 1) for k in r)]
        ball = sum((g / k) ** 2 for g, k in zip(grid, r)) <= 1.0
        p = int(r.max()) + 1  # room at the border, otherwise erosion eats the edges
        mask = ndimage.binary_closing(np.pad(mask, p), structure=ball)[p:-p, p:-p, p:-p]
    mask = ndimage.binary_fill_holes(mask)
    if fill_axial:
        in_plane = np.zeros((3, 3, 3), bool)
        in_plane[:, :, 1] = ndimage.generate_binary_structure(2, 1)
        mask = ndimage.binary_fill_holes(mask, structure=in_plane)
    return mask


def build_meshes(label, ref_img, sigma=MESH_SIGMA, smooth_iters=MESH_SMOOTH_ITERS, min_piece_fraction=0.01):
    """One closed surface per bone: close pits and fill interior voids, blur the mask, marching cubes,
    drop tiny fragments (they spike under smoothing), then volume-preserving Taubin smoothing."""
    spacing = np.array(ref_img.GetSpacing())
    direction = np.array(ref_img.GetDirection()).reshape(3, 3)
    origin = np.array(ref_img.GetOrigin())
    pad = 2
    margin = 3 + int(np.ceil(MESH_CLOSING_MM / spacing.min()))
    meshes = {}
    for cls, bone in enumerate(BONES, start=1):
        mask = label == cls
        if mask.sum() < 50:
            continue
        idx = np.argwhere(mask)
        lo, hi = np.maximum(idx.min(0) - margin, 0), np.minimum(idx.max(0) + margin + 1, mask.shape)
        crop = tuple(slice(a, b) for a, b in zip(lo, hi))
        sub = clean_mask(mask[crop], spacing)
        sub &= np.isin(label[crop], (0, cls))  # never grow into a neighbouring bone
        field = ndimage.gaussian_filter(np.pad(sub, pad).astype(np.float32), sigma)
        verts, faces, _, _ = marching_cubes(field, level=0.5)
        verts = (verts - pad + lo) * spacing  # voxel index -> mm in image axes
        verts = verts @ direction.T + origin  # -> LPS world coordinates
        mesh = trimesh.Trimesh(verts, faces)
        pieces = mesh.split(only_watertight=False)
        mesh = trimesh.util.concatenate([p for p in pieces if len(p.faces) >= min_piece_fraction * len(mesh.faces)])
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=smooth_iters)
        meshes[bone] = mesh
    return meshes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="DICOM folder or volume file")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="reconstruction")
    args = ap.parse_args()
    rec = KneeReconstructor(args.ckpt)
    print(rec.reconstruct(args.input, args.out, progress=print))


if __name__ == "__main__":
    main()
