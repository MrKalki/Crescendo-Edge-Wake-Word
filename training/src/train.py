from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import (
    scan, load_quarantine, CachedFeatureDataset,
    collate, make_sampler, VAL_SPEAKERS
)
from .model import CrescendoCTC5, parameter_count


TARGET = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ctc_target_nll(log_probs, lengths):
    """
    log_probs: [B,T,C]
    Returns per-example -log P(K1..K5 | x)
    """
    B = log_probs.shape[0]
    targets = TARGET.to(log_probs.device).repeat(B)
    target_lengths = torch.full((B,), 5, dtype=torch.long, device=log_probs.device)
    ctc = torch.nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    return ctc(
        log_probs.transpose(0, 1),
        targets,
        lengths,
        target_lengths,
    )


def evidence_score(log_probs, lengths):
    target_nll = ctc_target_nll(log_probs, lengths)
    B, T, C = log_probs.shape
    mask = torch.arange(T, device=log_probs.device)[None, :] < lengths[:, None]
    blank_logp = (log_probs[:, :, 0] * mask).sum(dim=1)
    target_logp = -target_nll
    return (target_logp - blank_logp) / lengths.float().clamp_min(1)


def batch_loss(model, batch, device, margin=0.12):
    x = batch["x"].to(device, non_blocking=True)
    lengths = batch["lengths"].to(device, non_blocking=True)
    y = batch["labels"].to(device, non_blocking=True)

    logits = model(x)
    log_probs = F.log_softmax(logits, dim=-1)

    target_nll = ctc_target_nll(log_probs, lengths)
    score = evidence_score(log_probs, lengths)

    T = log_probs.shape[1]
    mask = torch.arange(T, device=device)[None, :] < lengths[:, None]
    blank_nll = -(log_probs[:, :, 0] * mask).sum(dim=1) / lengths.float().clamp_min(1)

    pos = y == 1
    neg = y == 0

    # Positive CTC normalized by length.
    pos_loss = (
        (target_nll[pos] / lengths[pos].float().clamp_min(1)).mean()
        if pos.any() else torch.tensor(0.0, device=device)
    )

    # Negative examples are trained toward blank.
    neg_loss = (
        blank_nll[neg].mean()
        if neg.any() else torch.tensor(0.0, device=device)
    )

    # Explicit target-vs-blank margin for both classes.
    m_pos = (
        F.relu(margin - score[pos]).mean()
        if pos.any() else torch.tensor(0.0, device=device)
    )
    m_neg = (
        F.relu(margin + score[neg]).mean()
        if neg.any() else torch.tensor(0.0, device=device)
    )

    loss = 1.00 * pos_loss + 0.70 * neg_loss + 1.20 * (m_pos + m_neg)

    return loss, {
        "pos_ctc": float(pos_loss.detach().cpu()),
        "neg_blank": float(neg_loss.detach().cpu()),
        "margin_pos": float(m_pos.detach().cpu()),
        "margin_neg": float(m_neg.detach().cpu()),
    }


@torch.no_grad()
def score_dataset(model, loader, device):
    model.eval()
    rows = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=-1)
        scores = evidence_score(log_probs, lengths).detach().cpu().numpy()
        for i, s in enumerate(scores):
            rows.append({
                "filename": batch["filename"][i],
                "speaker": batch["speaker"][i],
                "label": int(batch["labels"][i].item()),
                "score": float(s),
                "path": batch["path"][i],
            })
    return rows


def threshold_at_fpr(rows, max_fpr=0.01):
    pos = np.array([r["score"] for r in rows if r["label"] == 1], dtype=float)
    neg = np.array([r["score"] for r in rows if r["label"] == 0], dtype=float)

    if len(pos) == 0 or len(neg) == 0:
        raise RuntimeError("Validation needs both positive and negative examples.")

    candidates = np.unique(np.concatenate([
        pos, neg,
        [neg.max() + 1e-6, neg.min() - 1e-6],
    ]))

    best = None
    for th in candidates:
        tpr = float(np.mean(pos >= th))
        fpr = float(np.mean(neg >= th))
        feasible = fpr <= max_fpr + 1e-12

        key = (
            1 if feasible else 0,
            tpr if feasible else -fpr,
            -fpr if feasible else tpr,
            -th,
        )
        if best is None or key > best["key"]:
            best = {
                "key": key,
                "threshold": float(th),
                "tpr": tpr,
                "fpr": fpr,
                "feasible": bool(feasible),
            }

    y = np.array([r["label"] for r in rows], dtype=int)
    s = np.array([r["score"] for r in rows], dtype=float)
    try:
        auc = float(roc_auc_score(y, s))
    except Exception:
        auc = float("nan")
    best["auc"] = auc
    return best


def per_speaker(rows, threshold):
    d = defaultdict(list)
    for r in rows:
        d[r["speaker"]].append(r)
    out = {}
    for spk, rr in sorted(d.items()):
        p = [x for x in rr if x["label"] == 1]
        n = [x for x in rr if x["label"] == 0]
        out[spk] = {
            "positive_n": len(p),
            "negative_n": len(n),
            "tpr": float(np.mean([x["score"] >= threshold for x in p])) if p else None,
            "fpr": float(np.mean([x["score"] >= threshold for x in n])) if n else None,
            "positive_score_mean": float(np.mean([x["score"] for x in p])) if p else None,
            "negative_score_mean": float(np.mean([x["score"] for x in n])) if n else None,
        }
    return out


def save_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def make_loaders(train_rows, val_rows, cache_dir, seed, mined=None, batch_size=48):
    tr = CachedFeatureDataset(train_rows, cache_dir, augment=True, seed=seed)
    va = CachedFeatureDataset(val_rows, cache_dir, augment=False, seed=seed)
    sampler = make_sampler(train_rows, mined_filenames=mined)
    train_loader = DataLoader(
        tr, batch_size=batch_size, sampler=sampler,
        collate_fn=collate, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        va, batch_size=batch_size, shuffle=False,
        collate_fn=collate, num_workers=0, pin_memory=True
    )
    return train_loader, val_loader


def train_stage(
    model, train_loader, val_loader, device, ckpt_path,
    epochs, lr, stage_name
):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_rank = None
    best_meta = None
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        t0 = time.time()

        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss, parts = batch_loss(model, batch, device)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu()))

        sched.step()

        val_rows = score_dataset(model, val_loader, device)
        cal = threshold_at_fpr(val_rows, 0.01)

        # Prefer feasible low-FPR checkpoints, then recall, then AUC.
        rank = (
            1 if cal["feasible"] else 0,
            cal["tpr"] if cal["feasible"] else -cal["fpr"],
            cal["auc"],
            -cal["fpr"],
        )

        print(
            f"[{stage_name}] epoch {epoch:02d}/{epochs} "
            f"loss={np.mean(losses):.4f} "
            f"valTPR={cal['tpr']:.3f} valFPR={cal['fpr']:.3f} "
            f"AUC={cal['auc']:.4f} feasible={cal['feasible']} "
            f"time={time.time()-t0:.1f}s"
        )

        if best_rank is None or rank > best_rank:
            best_rank = rank
            best_meta = {
                "epoch": epoch,
                "calibration": cal,
                "rank": list(rank),
            }
            torch.save({
                "model": model.state_dict(),
                "meta": best_meta,
            }, ckpt_path)
            stale = 0
        else:
            stale += 1

        # The model is tiny; patience keeps us within the 2-3h deadline.
        if stale >= 7 and epoch >= 12:
            print(f"[{stage_name}] early stop after {stale} stale epochs.")
            break

    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    return saved["meta"]


def run_seed(seed, train_rows, val_rows, out, cache_dir, device):
    print("\n" + "=" * 70)
    print(f"SEED {seed}")
    print("=" * 70)
    seed_all(seed)

    seed_dir = out / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    model = CrescendoCTC5().to(device)
    print("parameters:", parameter_count(model))

    train_loader, val_loader = make_loaders(
        train_rows, val_rows, cache_dir, seed, mined=None
    )

    stage1_path = seed_dir / "stage1.pt"
    if stage1_path.exists():
        print(f"[resume] Found existing {stage1_path}. Reusing completed stage-1 checkpoint.")
        saved_stage1 = torch.load(stage1_path, map_location=device, weights_only=False)
        model.load_state_dict(saved_stage1["model"])
        meta1 = saved_stage1.get("meta", {})
    else:
        meta1 = train_stage(
            model, train_loader, val_loader, device,
            stage1_path, epochs=28, lr=2.5e-3, stage_name="stage1"
        )

    # Mine the top 25% highest-scoring training negatives.
    train_eval_ds = CachedFeatureDataset(train_rows, cache_dir, augment=False, seed=seed)
    train_eval_loader = DataLoader(
        train_eval_ds, batch_size=64, shuffle=False,
        collate_fn=collate, num_workers=0, pin_memory=True
    )
    train_scores = score_dataset(model, train_eval_loader, device)
    neg_scores = sorted(
        [r for r in train_scores if r["label"] == 0],
        key=lambda r: r["score"],
        reverse=True,
    )
    mine_n = max(24, int(round(0.25 * len(neg_scores))))
    mined = {r["filename"] for r in neg_scores[:mine_n]}
    save_csv(seed_dir / "mined_hard_negatives.csv", neg_scores[:mine_n])
    print(f"mined hard negatives: {len(mined)}")

    # Stage 2 starts from stage-1 best and focuses on mined negatives.
    train_loader2, val_loader2 = make_loaders(
        train_rows, val_rows, cache_dir, seed + 1000, mined=mined
    )
    stage2_path = seed_dir / "stage2.pt"
    if stage2_path.exists():
        print(f"[resume] Found existing {stage2_path}. Reusing completed hard-mining checkpoint.")
        saved_stage2 = torch.load(stage2_path, map_location=device, weights_only=False)
        model.load_state_dict(saved_stage2["model"])
        meta2 = saved_stage2.get("meta", {})
    else:
        meta2 = train_stage(
            model, train_loader2, val_loader2, device,
            stage2_path, epochs=16, lr=8e-4, stage_name="hardmine"
        )

    # Compare stage 1 vs stage 2 using only validation.
    candidates = []
    for name, path in [("stage1", stage1_path), ("stage2", stage2_path)]:
        saved = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        val_rows_scored = score_dataset(model, val_loader, device)
        cal = threshold_at_fpr(val_rows_scored, 0.01)
        rank = (
            1 if cal["feasible"] else 0,
            cal["tpr"] if cal["feasible"] else -cal["fpr"],
            cal["auc"],
            -cal["fpr"],
        )
        candidates.append((rank, name, path, cal, val_rows_scored))

    candidates.sort(key=lambda x: x[0], reverse=True)
    rank, best_stage, best_path, cal, val_scored = candidates[0]

    best_saved = torch.load(best_path, map_location="cpu", weights_only=False)
    final_path = seed_dir / "best.pt"
    torch.save({
        "model": best_saved["model"],
        "seed": seed,
        "best_stage": best_stage,
        "calibration": cal,
        "parameter_count": parameter_count(model),
    }, final_path)

    save_csv(seed_dir / "validation_scores.csv", val_scored)
    per = per_speaker(val_scored, cal["threshold"])

    summary = {
        "seed": seed,
        "best_stage": best_stage,
        "parameter_count": parameter_count(model),
        "calibration": cal,
        "per_speaker": per,
        "stage1_meta": meta1,
        "stage2_meta": meta2,
    }
    (seed_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"SEED {seed} WINNER: {best_stage}")
    print(json.dumps(cal, indent=2))
    print("per-speaker:")
    print(json.dumps(per, indent=2))

    return summary, final_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos-root", type=Path, required=True)
    ap.add_argument("--neg-root", type=Path, required=True)
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3])
    args = ap.parse_args()

    root = args.project_root.resolve()
    results = root / "results"
    cache_dir = root / "cache"
    ckpt_root = root / "checkpoints"
    results.mkdir(exist_ok=True)
    cache_dir.mkdir(exist_ok=True)
    ckpt_root.mkdir(exist_ok=True)

    quarantine = load_quarantine(root / "quarantine_filenames.txt")
    rows = scan(args.pos_root, args.neg_root, quarantine)

    train_rows = [r for r in rows if r.split == "train"]
    val_rows = [r for r in rows if r.split == "val"]

    counts = {
        "train": {
            "positive": sum(r.label == 1 for r in train_rows),
            "negative": sum(r.label == 0 for r in train_rows),
            "speakers": sorted(set(r.speaker for r in train_rows if r.speaker.startswith("sam"))),
            "ambiguous_train_only": sum(not r.speaker.startswith("sam") for r in train_rows),
        },
        "validation": {
            "positive": sum(r.label == 1 for r in val_rows),
            "negative": sum(r.label == 0 for r in val_rows),
            "speakers": sorted(set(r.speaker for r in val_rows)),
        },
        "quarantined_filename_count": len(quarantine),
    }

    print("Dataset:")
    print(json.dumps(counts, indent=2))

    if counts["validation"]["positive"] < 10 or counts["validation"]["negative"] < 20:
        raise RuntimeError("Validation split is unexpectedly small.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        raise RuntimeError(
            "CUDA is required for this deadline-focused run. "
            "Use the known V7 CUDA environment."
        )

    all_summaries = []
    final_paths = []

    for seed in args.seeds:
        summary, path = run_seed(
            seed, train_rows, val_rows,
            ckpt_root, cache_dir, device
        )
        all_summaries.append(summary)
        final_paths.append(path)

    # Select final seed by the same validation-only rule.
    def seed_rank(s):
        c = s["calibration"]
        return (
            1 if c["feasible"] else 0,
            c["tpr"] if c["feasible"] else -c["fpr"],
            c["auc"],
            -c["fpr"],
        )

    winner_i = max(range(len(all_summaries)), key=lambda i: seed_rank(all_summaries[i]))
    winner = all_summaries[winner_i]
    winner_path = final_paths[winner_i]

    frozen = torch.load(winner_path, map_location="cpu", weights_only=False)
    torch.save(frozen, results / "CRESCENDO_CTC5_PCEN_FROZEN.pt")

    final = {
        "system": "CRESCENDO_CTC5_PCEN",
        "protocol_note": (
            "sam11/sam13/sam14 were previously inspected and are development training, "
            "not blind test. Validation is sam1/sam8/sam10. A true final test needs fresh speakers."
        ),
        "frontend": {"type": "PCEN-Mel", "n_mels": 24, "pcen_gain": 0.98, "pcen_bias": 2.0, "pcen_power": 0.5, "pcen_time_constant": 0.4},
        "dataset": counts,
        "seeds": all_summaries,
        "selected_seed": winner["seed"],
        "selected_stage": winner["best_stage"],
        "validation": winner["calibration"],
        "validation_per_speaker": winner["per_speaker"],
        "success_target": {
            "tpr": 0.95,
            "max_fpr": 0.01,
            "met_on_validation": bool(
                winner["calibration"]["feasible"] and
                winner["calibration"]["tpr"] >= 0.95
            ),
        },
    }
    (results / "FINAL_CTC5_PCEN_REPORT.json").write_text(
        json.dumps(final, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("FINAL CTC5-PCEN SELECTION")
    print("=" * 70)
    print("selected seed:", winner["seed"])
    print("selected stage:", winner["best_stage"])
    print("validation TPR:", winner["calibration"]["tpr"])
    print("validation FPR:", winner["calibration"]["fpr"])
    print("validation AUC:", winner["calibration"]["auc"])
    print("threshold:", winner["calibration"]["threshold"])
    print(">=95% target met:", final["success_target"]["met_on_validation"])

    # Package results and selected checkpoint, not the feature cache.
    zip_path = root / "RESULTS_FOR_COUNCIL_CRESCENDO_CTC5_PCEN.zip"
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in results.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(root))
        for seed in args.seeds:
            sd = ckpt_root / f"seed_{seed}"
            for name in ["summary.json", "validation_scores.csv", "mined_hard_negatives.csv"]:
                p = sd / name
                if p.exists():
                    z.write(p, p.relative_to(root))

    print("\nSaved:", zip_path)


if __name__ == "__main__":
    main()
