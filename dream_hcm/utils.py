"""Shared configuration, paths and reproducible random streams."""
import hashlib
import json
import random
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("table", "text", "image", "fusion")


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def resolve(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def load_config(path="configs/config.yaml"):
    cfg = yaml.safe_load(resolve(path).read_text())
    import os
    for name,section,key in (("DREAM_DATASET",cfg["data"],"root"),
                             ("DREAM_BERT",cfg["model"]["text"],"pretrained"),
                             ("DREAM_SWIN",cfg["model"]["image"],"pretrained"),
                             ("DREAM_BRANCHES",cfg,"branches")):
        if os.getenv(name):
            section[key] = os.environ[name]
    if cfg["seed"] != 42:
        raise ValueError("Dream-HCM uses base seed=42 (model seed=42+fold)")
    d = cfg["data"]
    centers = d["validation_centers"]
    if len(centers) != 5 or len(set(centers)) != 5:
        raise ValueError("Expected five distinct validation centers")
    if not set(centers) <= set(d["internal_centers"]) or d["external_center"] in d["internal_centers"]:
        raise ValueError("Invalid internal/validation/external centers")
    for stage in STAGES:
        s = cfg["train"]["stages"][stage]
        if any(s[k] <= 0 for k in ("epochs", "batch_size", "lr", "patience", "accumulation_steps")):
            raise ValueError(f"Invalid training settings for {stage}")
    if cfg["train"]["workers"] < 0:
        raise ValueError("workers must be nonnegative")
    t = cfg["model"]["text"]
    if not 3 <= t["max_length"] <= 512 or t["max_chunks"] < 1:
        raise ValueError("Invalid text window settings")
    p = cfg["preprocess"]
    if len(p["image_size"]) != 3 or min(p["image_size"]) < 16:
        raise ValueError("image_size must contain three dimensions >=16")
    if not p["intensity_clip"][0] < p["intensity_clip"][1]:
        raise ValueError("Invalid intensity_clip")
    return cfg


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def fold_dir(cfg, fold):
    return resolve(cfg["output_dir"]) / f"fold_{fold}"
