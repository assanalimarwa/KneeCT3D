"""Reading CT volumes / Slicer segmentations and resampling them to the training grid."""
from pathlib import Path

import nrrd
import numpy as np
import SimpleITK as sitk

from .config import BONES, BONE_PREFIXES, HU_MAX, HU_MIN, TARGET_SPACING


# ---------------------------------------------------------------- reading

def read_dicom_dir(directory):
    """Read the largest DICOM series found anywhere under `directory` (HU values)."""
    directory = str(directory)
    best_files = []
    for root in [directory] + [str(p) for p in Path(directory).rglob("*") if p.is_dir()]:
        for sid in sitk.ImageSeriesReader.GetGDCMSeriesIDs(root) or []:
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(root, sid)
            if len(files) > len(best_files):
                best_files = files
    if not best_files:
        raise ValueError(f"No DICOM series found in {directory}")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(best_files)
    return reader.Execute()


def read_ct(path):
    """Read a CT from a DICOM folder or a single volume file (.nrrd/.nii/.nii.gz/.mha)."""
    path = Path(path)
    img = read_dicom_dir(path) if path.is_dir() else sitk.ReadImage(str(path))
    if img.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Expected a single-channel CT volume")
    return sitk.DICOMOrient(sitk.Cast(img, sitk.sitkFloat32), "LPS")


def _match_bone(name):
    name = name.strip().lower()
    for bone in BONES:
        if name.startswith(BONE_PREFIXES[bone]):
            return bone
    return None


def read_slicer_seg(path, reference):
    """Read a Slicer .seg.nrrd and return a label image (0=bg, 1..4=BONES) on `reference`'s grid.

    Label values differ from file to file, so bones are identified by segment name.
    """
    header = nrrd.read_header(str(path))
    segments = {}
    i = 0
    while f"Segment{i}_Name" in header:
        bone = _match_bone(header[f"Segment{i}_Name"])
        if bone is not None:
            if bone in segments:
                raise ValueError(f"Duplicate segment for {bone} in {path}")
            layer = int(header.get(f"Segment{i}_Layer", 0))
            segments[bone] = (layer, int(header[f"Segment{i}_LabelValue"]))
        i += 1
    missing = set(BONES) - set(segments)
    if missing:
        raise ValueError(f"Missing segments {sorted(missing)} in {path}")

    seg = sitk.ReadImage(str(path))
    n_layers = seg.GetNumberOfComponentsPerPixel()
    layers = [seg] if n_layers == 1 else [sitk.VectorIndexSelectionCast(seg, c) for c in range(n_layers)]
    out = None
    for cls, bone in enumerate(BONES, start=1):
        layer, value = segments[bone]
        mask = sitk.Cast(layers[layer] == value, sitk.sitkUInt8) * cls
        out = mask if out is None else sitk.Maximum(out, mask)
    out = sitk.DICOMOrient(out, "LPS")
    # Slicer may store a cropped extent; bring labels onto the CT grid.
    return sitk.Resample(out, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)


# ---------------------------------------------------------------- resampling

def resample_to_spacing(img, spacing=TARGET_SPACING, interp=sitk.sitkLinear, default=-1024.0):
    in_size, in_sp = np.array(img.GetSize()), np.array(img.GetSpacing())
    out_size = [int(round(s)) for s in in_size * in_sp / np.array(spacing)]
    return sitk.Resample(img, out_size, sitk.Transform(), interp, img.GetOrigin(), spacing,
                         img.GetDirection(), default, img.GetPixelID())


def to_array(img):
    """SimpleITK (z,y,x) -> numpy (x,y,z) so spatial axis 0 is left-right."""
    return sitk.GetArrayFromImage(img).transpose(2, 1, 0)


def from_array(arr, reference):
    img = sitk.GetImageFromArray(np.ascontiguousarray(arr.transpose(2, 1, 0)))
    img.CopyInformation(reference)
    return img


def normalize_hu(arr):
    arr = np.clip(arr.astype(np.float32), HU_MIN, HU_MAX)
    return (arr - HU_MIN) / (HU_MAX - HU_MIN)
