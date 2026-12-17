"""Single-encoder training loop and checkpoint selection."""
import gc
import json
import math
import torch
import torch.nn.functional as F
import pandas as pd
from .utils import seed_all, fold_dir, write_json
from .data.cohort import load_case_frame, select_stage, split_fold
from .data.dataset import make_loader
from .data.table import TablePreprocessor
from .models import build_model
from .metrics import classification_metrics, select_youden_threshold


def run_epoch(stage, model, loader, device, optimizer=None, accumulation_steps=1, amp=True):
    training = optimizer is not None
    model.train(training)
    mixed = amp and device.type == "cuda"
    scaler = None
    if training and mixed:
        scaler = (torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler")
                  else torch.cuda.amp.GradScaler())
    if training:
        optimizer.zero_grad(set_to_none=True)
    records, total_loss, total = [], 0.0, 0
    for step, cpu_batch in enumerate(loader):
        batch = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k,v in cpu_batch.items()}
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=mixed):
                if stage == "text":
                    logits, _ = model(batch["input_ids"], batch["attention_mask"])
                else:
                    logits, _ = model(batch[stage])
                labels = batch["label"]
                loss = F.binary_cross_entropy_with_logits(logits, labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            if training:
                # Match EMOE: average batch losses, including the final partial group.
                remaining = len(loader) - (step // accumulation_steps) * accumulation_steps
                divisor = min(accumulation_steps, remaining)
                if scaler is None:
                    (loss / divisor).backward()
                else:
                    scaler.scale(loss / divisor).backward()
                if (step + 1) % accumulation_steps == 0 or step + 1 == len(loader):
                    if scaler is None:
                        optimizer.step()
                    else:
                        scaler.step(optimizer)
                        scaler.update()
                    optimizer.zero_grad(set_to_none=True)
        score_logits = logits.detach()
        # Preserve the original per-encoder AMP scoring precision.
        if stage == "text":
            score_logits = score_logits.float()
        scores = score_logits.sigmoid().cpu().tolist()
        for i, score in enumerate(scores):
            row = dict(case_id=cpu_batch["case_id"][i], center=cpu_batch["center"][i],
                       label=int(cpu_batch["label"][i]), probability=score)
            records.append(row)
        total_loss += float(loss.detach()) * labels.numel()
        total += labels.numel()
    if total == 0:
        raise ValueError("Empty loader")
    return total_loss / total, pd.DataFrame(records)


def stage_splits(frame, cfg, stage, fold, smoke=False):
    splits = split_fold(select_stage(frame, stage), cfg, fold)
    if smoke:
        # Retain both labels for validation metrics; do not report these as full-cohort results.
        splits = {k: pd.concat([v[v.label.eq(y)].head(2) for y in (0, 1)]).reset_index(drop=True)
                  for k,v in splits.items()}
    return splits


def signature(cfg):
    result = dict({k: cfg[k] for k in ("seed", "data", "preprocess", "model")},
                training_protocol="emoe-v1", legacy_source=cfg["train"].get("legacy_source"),
                legacy_shared_source=cfg["train"].get("legacy_shared_source"))
    if "seed_offsets" in cfg["train"]:
        result["seed_offsets"] = cfg["train"]["seed_offsets"]
    return result


def validate_checkpoint(checkpoint, cfg, stage, fold, columns, splits, smoke):
    expected_ids = {k: v.case_id.tolist() for k,v in splits.items()}
    actual, expected = checkpoint["signature"], signature(cfg)
    if (checkpoint["stage"] != stage or checkpoint["fold"] != fold
            or checkpoint["feature_columns"] != columns or checkpoint["split_ids"] != expected_ids
            or actual != expected or checkpoint["smoke"] != smoke):
        raise ValueError(f"Incompatible {stage} checkpoint; use a separate output directory or retrain")


def train_stage(cfg, stage, fold, force=False, smoke=False, cohort=None):
    if stage not in ("table","image","text"):
        raise ValueError("Expected a Dream-HCM encoder")
    seed_all(int(cfg["seed"]) + (fold if cfg["train"].get("seed_offsets", True) else 0))
    device = torch.device(cfg["train"]["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; set train.device to cpu")
    frame, columns = load_case_frame(cfg) if cohort is None else cohort
    splits = stage_splits(frame, cfg, stage, fold, smoke) #按照stage和fold划分训练集、验证集、外部测试集
    directory = fold_dir(cfg, fold)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stage}_best.pt"
    metric_path = directory / f"{stage}_metrics.json"
    if path.is_file() and metric_path.is_file() and not force:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        validate_checkpoint(checkpoint, cfg, stage, fold, columns, splits, smoke)
        if (checkpoint["training"] != cfg["train"]["stages"][stage]
                or any(checkpoint["config"]["train"][k] != cfg["train"][k]
                       for k in ("weight_decay", "amp", "workers"))):
            raise ValueError("Training settings changed; choose --force or another output directory")
        print(f"SKIP {stage} fold={fold}", flush=True)
        return
    prep = TablePreprocessor(columns).fit(splits["train"]) if stage == "table" else None
    model = build_model(stage, cfg, len(columns))
    if stage == "image":
        image = cfg["model"]["image"]
        if image["pretrained"]:
            print("Swin pretraining:", model.load_pretrained(image["pretrained"], image["pretrained_sha256"]), flush=True)
    model.to(device)
    settings = cfg["train"]["stages"][stage]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=settings["lr"], weight_decay=cfg["train"]["weight_decay"])
    loaders = {k: make_loader(v, cfg, prep, stage, training=k == "train") for k,v in splits.items() if k != "external"}
    print(json.dumps(dict(stage=stage, fold=fold, seed=cfg["seed"], smoke=smoke,
                          counts={k: len(v) for k,v in splits.items()})), flush=True)
    best, stale, history = -math.inf, 0, []
    for epoch in range(1, settings["epochs"] + 1):
        train_loss, _ = run_epoch(stage, model, loaders["train"], device, optimizer,
                                  settings["accumulation_steps"], cfg["train"]["amp"])
        valid_loss, pred = run_epoch(stage, model, loaders["valid"], device, amp=cfg["train"]["amp"])
        threshold = select_youden_threshold(pred.label, pred.probability)
        metrics = classification_metrics(pred.label, pred.probability, threshold)
        score = metrics["auroc"]
        if score is None or not math.isfinite(score):
            raise ValueError("Validation AUROC undefined")
        record = dict(epoch=epoch, train_loss=train_loss, valid_loss=valid_loss, valid=metrics)
        history.append(record)
        print(json.dumps(record), flush=True)
        if score > best:
            best, stale = score, 0
            torch.save(dict(model=model.state_dict(), stage=stage, fold=fold, epoch=epoch,
                            threshold=threshold, best_valid_auroc=best, seed=cfg["seed"], smoke=smoke,
                            config=cfg, signature=signature(cfg), training=settings,
                            training_protocol="emoe-v1", model_seed=int(cfg["seed"]) + (fold if cfg["train"].get("seed_offsets", True) else 0),
                            feature_columns=columns, split_ids={k: v.case_id.tolist() for k,v in splits.items()},
                            table_preprocessor=prep.state_dict() if prep is not None else None), path)
        else:
            stale += 1
            if stale >= settings["patience"]:
                break
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    threshold = checkpoint["threshold"]
    results = dict(stage=stage, fold=fold, seed=cfg["seed"], model_seed=int(cfg["seed"]) + (fold if cfg["train"].get("seed_offsets", True) else 0),
                   training_protocol="emoe-v1", smoke=smoke, best_epoch=checkpoint["epoch"],
                   weight_decay=cfg["train"]["weight_decay"])
    del checkpoint
    loss, pred = run_epoch(stage, model, loaders["valid"], device, amp=cfg["train"]["amp"])
    results["valid"] = dict(loss=loss, **classification_metrics(pred.label, pred.probability, threshold))
    write_json(metric_path, results)
    write_json(directory / f"{stage}_history.json", history)
    del model, optimizer, loaders
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return results
