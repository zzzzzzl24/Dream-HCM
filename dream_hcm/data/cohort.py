"""Load one English JSON per case, in stable case-ID and feature order."""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import nibabel as nib
import numpy as np
import pandas as pd

from ..utils import resolve, sha256, write_json, STAGES


@lru_cache(maxsize=1)
def feature_names():
    names = list(json.loads(resolve("configs/table_template.json").read_text()))
    if len(names) != 61 or any(not re.fullmatch("[a-z][a-z0-9_]*", key) for key in names):
        raise ValueError("Expected 61 English clinical fields")
    return tuple(names)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_case(path, *, query=False, fingerprint=None, geometry=True):
    path = Path(path)
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Case files must be local regular files")
    raw = path.read_bytes()
    item = json.loads(raw, object_pairs_hook=_unique)
    if fingerprint is not None:
        fingerprint.update(raw)
    cid = item["case_id"]
    if (not isinstance(cid, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", cid)
            or path.name != cid + ".json" or path.parent.name != cid):
        raise ValueError("Case ID, directory and JSON filename must match")
    values = item["clinical"]
    if not isinstance(values, dict) or set(values) != set(feature_names()):
        raise ValueError("Clinical fields differ from the 61-field schema")
    if not all(_number(v) or v is None for v in values.values()):
        raise ValueError("Clinical values must be finite numbers or null")
    report = item["report"]
    if report is not None and not isinstance(report, str):
        raise ValueError("Expected a report string or null")
    report = (report or "").strip()
    image, mask = item["image_path"], item["mask_path"]
    # The native volume is a separate research asset, never a fallback model input.
    native = item.get("raw_image_path")
    if not query and (native is not None) != (image is not None):
        raise ValueError("Study cases require a complete LGE triplet or no imaging")
    native_path = None
    if native is not None:
        if native != "LGE_raw.nii.gz" or native in (image, mask):
            raise ValueError("Use a separate LGE_raw.nii.gz for native LGE")
        native_path = path.parent / native
        if native_path.is_symlink() or not native_path.is_file():
            raise ValueError("Missing or linked native LGE")
    if "LGE_raw.nii.gz" in (image, mask):
        raise ValueError("Native LGE cannot replace the processed image or its mask")
    has_image = image is not None
    if has_image != (mask is not None):
        raise ValueError("Provide both LGE and mask, or set both to null")
    files = []
    if has_image:
        if image == mask:
            raise ValueError("Image and segmentation must be distinct")
        for name in (image, mask):
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+\.nii(\.gz)?", name):
                raise ValueError("Expected a local NIfTI filename")
            source = path.parent / name
            if source.is_symlink() or not source.is_file():
                raise ValueError("Missing or linked image file")
            if fingerprint is not None:
                fingerprint.update(bytes.fromhex(sha256(source)))
            files.append(str(source))
        if geometry:
            a, b = map(nib.load, files)
            if len(a.shape) != 3 or a.shape != b.shape or not np.allclose(a.affine, b.affine, rtol=0, atol=1e-4):
                raise ValueError("LGE/mask geometry mismatch")
    if query:
        if not report or not has_image:
            raise ValueError("New-case inference requires all three modalities")
        label, days, center = 0, None, "new"
    else:
        label, days, center = item["event"], item["followup_days"], item["center"]
        if type(label) is not int or label not in (0, 1) or not _number(days) or days < 0:
            raise ValueError("Invalid event or follow-up duration")
    return dict(values, case_id=cid, center=center, label=label, followup_days=days,
                raw_image_path=str(native_path) if native_path else None,
                has_image=has_image, lge_path=files[0] if files else None,
                lge_gt_path=files[1] if files else None, report=report,
                has_text=bool(report), has_table=any(v is not None for v in values.values()))


def load_case_frame(cfg, *, geometry=True):
    root = resolve(cfg["data"]["root"])
    columns = list(feature_names())
    fingerprint = hashlib.sha256()
    centers = set(cfg["data"]["internal_centers"] + [cfg["data"]["external_center"]])
    directories = [d for d in root.iterdir() if not d.name.startswith(".")]
    if set(d.name for d in directories) != centers:
        raise ValueError("Expected one dataset directory per configured center")
    folders = []
    for directory in directories:
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Expected a local center directory")
        folders.extend(f for f in directory.iterdir() if not f.name.startswith("."))
    rows = []
    # Global case order preserves training batches and the archived split order.
    for folder in sorted(folders, key=lambda f: f.name):
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Expected a local case directory")
        row = read_case(folder / (folder.name + ".json"), fingerprint=fingerprint, geometry=geometry)
        if row["center"] != folder.parent.name:
            raise ValueError("JSON center disagrees with the center directory")
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty or frame.case_id.duplicated().any() or set(frame.center) != centers:
        raise ValueError("Empty cohort, duplicate case IDs or unexpected centers")
    checks = cfg["cohort_checks"]
    external = frame[(frame.center == cfg["data"]["external_center"]) & frame.has_table & frame.has_image & frame.has_text]
    if len(external) != checks["external"] or external.label.sum() != checks["events"]:
        raise ValueError("Unexpected matched external cohort")
    frame.attrs["dataset_sha256"] = fingerprint.hexdigest()
    expected = checks.get("dataset_sha256")
    if expected and expected != frame.attrs["dataset_sha256"]:
        raise ValueError("Dataset fingerprint mismatch. Check the cohort and its files.")
    return frame, columns


def select_stage(frame, stage):
    mask = (frame.has_table & frame.has_text & frame.has_image) if stage == "fusion" else frame["has_" + stage]
    return frame.loc[mask].reset_index(drop=True)


def split_fold(frame, cfg, fold):
    d = cfg["data"]
    if fold not in range(len(d["validation_centers"])):
        raise ValueError("fold must be 0..4")
    valid_center = d["validation_centers"][fold]
    subsets = {
        "train": frame[frame.center.isin(d["internal_centers"]) & frame.center.ne(valid_center)],
        "valid": frame[frame.center.eq(valid_center)],
        "external": frame[frame.center.eq(d["external_center"])],
    }
    seen = set()
    for name, part in subsets.items():
        if part.empty or seen & set(part.case_id):
            raise ValueError(f"Empty or overlapping split: {name}")
        seen.update(part.case_id)
        if name in ("train", "valid") and part.label.nunique() != 2:
            raise ValueError(f"Both classes required in {name}")
    return {k: v.reset_index(drop=True) for k, v in subsets.items()}


def preprocess(cfg):
    frame, columns = load_case_frame(cfg)
    print("Native LGE", frame.raw_image_path.notna().sum())
    print("Dataset SHA-256", frame.attrs["dataset_sha256"])
    out = resolve(cfg["output_dir"]) / "cohort"
    out.mkdir(parents=True, exist_ok=True)
    frame[["case_id", "center", "label", "has_table", "has_text", "has_image"]].to_csv(out / "cases.csv", index=False)
    write_json(out / "table_columns.json", columns)
    write_json(out / "table_template.json", dict.fromkeys(columns))
    summary = {}
    for stage in STAGES:
        subset = select_stage(frame, stage)
        summary[stage] = {"total": len(subset), "folds": {}}
        for fold in range(5):
            splits = split_fold(subset, cfg, fold)
            summary[stage]["folds"][fold] = {k: v.case_id.tolist() for k,v in splits.items()}
        print(stage, len(subset), {k: len(v) for k,v in splits.items()})
    write_json(out / "splits.json", summary)
    return frame, columns
