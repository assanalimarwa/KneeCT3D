"""Find labeled legs, resample CT + labels to TARGET_SPACING and cache them as .npy.

Usage:  python -m knee.preprocess [--workers 3]
"""
import argparse
import json
import random
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from .config import (BONES, CACHE_DIR, LABELED_DIR, RAW_DIR, SPLIT_SEED, TARGET_SPACING,
                     TEST_FRACTION, VAL_FRACTION)
from .io import read_ct, read_slicer_seg, resample_to_spacing, to_array

OUT_DIR = CACHE_DIR / f"preproc_{TARGET_SPACING[0]:g}mm"


def discover_cases(root=LABELED_DIR):
    """Return [{id, patient, side, ct, seg}] for every leg folder with a CT and a segmentation."""
    cases = []
    for side_dir in sorted(Path(root).glob("P*/*")):
        if not side_dir.is_dir():
            continue
        patient, side = side_dir.parent.name, side_dir.name
        segs = sorted(side_dir.glob("*.seg.nrrd"))
        cts = sorted(p for p in side_dir.glob("*.nrrd") if not p.name.endswith(".seg.nrrd"))
        if not segs or not cts:
            continue
        # Prefer files saved by annotation.py (Pxxx_SIDE...) over Slicer defaults.
        seg = next((p for p in segs if p.name == f"{patient}_{side}.seg.nrrd"), segs[0])
        ct = next((p for p in cts if p.name.endswith("_CT.nrrd")), cts[0])
        cases.append({"id": f"{patient}_{side}", "patient": patient, "side": side,
                      "ct": str(ct), "seg": str(seg)})
    return cases


def load_ct_for_case(case):
    """Read the labeled CT .nrrd; if it is unreadable, fall back to the raw DICOM series whose
    geometry matches the segmentation exactly. Both side folders are tried because some raw
    LEFT/RIGHT folders are swapped (see deidentification_report.csv, e.g. P002)."""
    try:
        return read_ct(case["ct"])
    except Exception as nrrd_error:
        seg = sitk.ReadImage(case["seg"])
        for side in [case["side"], "RIGHT" if case["side"] == "LEFT" else "LEFT"]:
            ct = read_ct(RAW_DIR / case["patient"] / side)
            if (ct.GetSize() == seg.GetSize()
                    and np.allclose(ct.GetOrigin(), seg.GetOrigin(), atol=0.01)
                    and np.allclose(ct.GetSpacing(), seg.GetSpacing(), atol=1e-4)):
                print(f"{case['id']}: CT .nrrd unreadable, using raw DICOM {case['patient']}/{side}", flush=True)
                return ct
        raise RuntimeError(f"CT nrrd unreadable ({nrrd_error}) and no raw DICOM matches the labels")


def process_case(case):
    img_path = OUT_DIR / f"{case['id']}_img.npy"
    lbl_path = OUT_DIR / f"{case['id']}_lbl.npy"
    if img_path.exists() and lbl_path.exists():
        return case["id"], None
    try:
        ct = load_ct_for_case(case)
        lbl = read_slicer_seg(case["seg"], ct)
        ct_r = resample_to_spacing(ct)
        lbl_r = resample_to_spacing(lbl, interp=sitk.sitkNearestNeighbor, default=0)
        np.save(img_path, to_array(ct_r).round().clip(-1024, 32767).astype(np.int16))
        np.save(lbl_path, to_array(lbl_r).astype(np.uint8))
        return case["id"], None
    except Exception:
        return case["id"], traceback.format_exc(limit=2)


def make_split(case_ids):
    """Split by patient so a patient's two legs never land in different subsets."""
    patients = sorted({c.split("_")[0] for c in case_ids})
    random.Random(SPLIT_SEED).shuffle(patients)
    n_test = max(1, round(len(patients) * TEST_FRACTION))
    n_val = max(1, round(len(patients) * VAL_FRACTION))
    groups = {"test": set(patients[:n_test]), "val": set(patients[n_test:n_test + n_val])}
    split = {"train": [], "val": [], "test": []}
    for cid in sorted(case_ids):
        p = cid.split("_")[0]
        key = next((k for k, v in groups.items() if p in v), "train")
        split[key].append(cid)
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cases = discover_cases()
    print(f"Found {len(cases)} labeled legs")

    ok, failed = [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process_case, c) for c in cases]
        for i, fut in enumerate(as_completed(futures), 1):
            cid, err = fut.result()
            if err:
                failed[cid] = err
                print(f"[{i}/{len(cases)}] SKIP {cid}: {err.strip().splitlines()[-1]}")
            else:
                ok.append(cid)
                print(f"[{i}/{len(cases)}] ok   {cid}")

    split = make_split(ok)
    meta = {"spacing": TARGET_SPACING, "bones": BONES, "split": split, "failed": failed,
            "cases": {c["id"]: c for c in cases if c["id"] in ok}}
    (OUT_DIR / "dataset.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDone: {len(ok)} ok, {len(failed)} failed")
    print({k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
