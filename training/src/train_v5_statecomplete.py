from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from statistics import median

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from .data import Row, scan, load_quarantine, CachedFeatureDataset, collate, make_sampler
from .model import CrescendoCTC5, parameter_count
from .train import ctc_target_nll, evidence_score, threshold_at_fpr
from .v5_state_objective import StateLossConfig, state_regularizers, state_mean_logit_margins, normalized_softmin


VARIANTS = {
    "A1": StateLossConfig(lambda_complete=0.35, lambda_break=0.00, lambda_state_margin=0.00),
    "A2": StateLossConfig(lambda_complete=0.35, lambda_break=0.30, lambda_state_margin=0.00),
    "A3": StateLossConfig(lambda_complete=0.35, lambda_break=0.30, lambda_state_margin=0.15),
}


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_csv(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def resolve_cut(session: Path, proposal_id: int, cut: str, csv_value: str = "") -> Path:
    name = Path(str(csv_value or "")).name
    candidates = []
    if name:
        candidates += [session / "candidate_cuts" / name, session / name]
    fallback = f"candidate_{proposal_id:04d}_{cut}.wav"
    candidates += [session / "candidate_cuts" / fallback, session / fallback]
    for p in candidates:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(f"Missing {cut} cut for proposal {proposal_id} in {session}")


def field_false_rows(session: Path):
    labels = read_csv(session / "field_labels.csv")
    candidates = {int(r["proposal_id"]): r for r in read_csv(session / "candidates.csv")}
    rows = []
    manifest = []
    seen = set()
    for lab in labels:
        label = str(lab.get("label", "")).strip().upper()
        if label != "FALSE":
            continue
        event_id = int(lab["event_id"])
        proposal_id = int(lab["proposal_id"])
        # Deduplicate accidental repeated label rows.
        key = (event_id, proposal_id)
        if key in seen:
            continue
        seen.add(key)
        crow = candidates.get(proposal_id)
        if crow is None:
            continue
        for cut in ("tight", "normal", "loose"):
            p = resolve_cut(session, proposal_id, cut, crow.get(f"{cut}_wav", ""))
            filename = f"{session.name}__event{event_id:04d}__proposal{proposal_id:04d}__{cut}.wav"
            rows.append(Row(
                path=str(p), filename=filename, label=0,
                speaker=f"field::{session.name}", split="train"
            ))
            manifest.append({
                "session": session.name, "event_id": event_id, "proposal_id": proposal_id,
                "cut": cut, "path": str(p), "filename": filename,
            })
    return rows, manifest


def base_loss_from_logits(logits, batch, device, margin=0.12):
    lengths = batch["lengths"].to(device, non_blocking=True)
    y = batch["labels"].to(device, non_blocking=True)
    log_probs = F.log_softmax(logits, dim=-1)

    target_nll = ctc_target_nll(log_probs, lengths)
    score = evidence_score(log_probs, lengths)
    T = log_probs.shape[1]
    mask = torch.arange(T, device=device)[None, :] < lengths[:, None]
    blank_nll = -(log_probs[:, :, 0] * mask).sum(dim=1) / lengths.float().clamp_min(1)

    pos = y == 1
    neg = y == 0
    zero = logits.sum() * 0.0
    pos_loss = (target_nll[pos] / lengths[pos].float().clamp_min(1)).mean() if pos.any() else zero
    neg_loss = blank_nll[neg].mean() if neg.any() else zero
    m_pos = F.relu(margin - score[pos]).mean() if pos.any() else zero
    m_neg = F.relu(margin + score[neg]).mean() if neg.any() else zero
    base = 1.00 * pos_loss + 0.70 * neg_loss + 1.20 * (m_pos + m_neg)
    return base, {
        "pos_ctc": float(pos_loss.detach().cpu()),
        "neg_blank": float(neg_loss.detach().cpu()),
        "margin_pos": float(m_pos.detach().cpu()),
        "margin_neg": float(m_neg.detach().cpu()),
    }


def batch_loss_v5(model, batch, device, cfg: StateLossConfig):
    x = batch["x"].to(device, non_blocking=True)
    lengths = batch["lengths"].to(device, non_blocking=True)
    labels = batch["labels"].to(device, non_blocking=True)
    logits = model(x)
    base, parts = base_loss_from_logits(logits, batch, device)
    reg, state_parts, _, _, _, _ = state_regularizers(logits, lengths, labels, cfg)
    loss = base + reg
    parts.update(state_parts)
    parts["base_loss"] = float(base.detach().cpu())
    parts["state_reg"] = float(reg.detach().cpu())
    return loss, parts


@torch.no_grad()
def score_dataset_v5(model, loader, device):
    model.eval()
    rows = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)
        logits = model(x)
        log_probs = F.log_softmax(logits, dim=-1)
        scalar = evidence_score(log_probs, lengths)
        ev, _, _ = state_mean_logit_margins(logits, lengths)
        bottleneck = normalized_softmin(ev, tau=0.20, dim=1)
        for i in range(len(batch["filename"])):
            r = {
                "filename": batch["filename"][i],
                "speaker": batch["speaker"][i],
                "label": int(batch["labels"][i].item()),
                "score": float(scalar[i].cpu()),
                "bottleneck": float(bottleneck[i].cpu()),
                "path": batch["path"][i],
            }
            for k in range(5):
                r[f"K{k+1}_mean_logit_margin"] = float(ev[i, k].cpu())
            rows.append(r)
    return rows


def safe_auc(rows, key):
    y = np.array([r["label"] for r in rows], dtype=int)
    s = np.array([r[key] for r in rows], dtype=float)
    try:
        return float(roc_auc_score(y, s))
    except Exception:
        return float("nan")


def state_thresholds_from_validation(rows):
    pos = [r for r in rows if r["label"] == 1]
    if not pos:
        raise RuntimeError("validation has no positives")
    th = {}
    med = {}
    for k in range(1, 6):
        key = f"K{k}_mean_logit_margin"
        vals = [float(r[key]) for r in pos]
        th[f"K{k}"] = float(min(vals))  # zero observed FN on validation
        med[f"K{k}"] = float(np.median(vals))
    return th, med


def state_gate_stats(rows, thresholds):
    def passes(r):
        return all(float(r[f"K{k}_mean_logit_margin"]) >= float(thresholds[f"K{k}"]) for k in range(1, 6))
    pos = [r for r in rows if r["label"] == 1]
    neg = [r for r in rows if r["label"] == 0]
    return {
        "tpr": float(np.mean([passes(r) for r in pos])) if pos else None,
        "fpr": float(np.mean([passes(r) for r in neg])) if neg else None,
        "positive_n": len(pos), "negative_n": len(neg),
    }


def save_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


def make_loaders(train_rows, val_rows, cache_dir, seed, hard_names, batch_size=48):
    tr = CachedFeatureDataset(train_rows, cache_dir, augment=True, seed=seed)
    va = CachedFeatureDataset(val_rows, cache_dir, augment=False, seed=seed)
    sampler = make_sampler(train_rows, mined_filenames=set(hard_names))
    return (
        DataLoader(tr, batch_size=batch_size, sampler=sampler, collate_fn=collate, num_workers=0, pin_memory=True),
        DataLoader(va, batch_size=batch_size, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True),
    )


def load_v4(model, ckpt: Path, device):
    saved = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    return saved


def train_variant(name, cfg, v4_ckpt, train_rows, val_rows, hard_names, out_dir, cache_dir, device, seed, epochs, lr):
    seed_all(seed)
    model = CrescendoCTC5().to(device)
    base_meta = load_v4(model, v4_ckpt, device)
    print(f"[{name}] initialized from V4 seed={base_meta.get('seed')} stage={base_meta.get('best_stage')}")
    train_loader, val_loader = make_loaders(train_rows, val_rows, cache_dir, seed, hard_names)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_rank = None
    best = None
    ckpt_path = out_dir / f"{name}.pt"
    history = []
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        accum = {}
        n_batches = 0
        t0 = time.time()
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss, parts = batch_loss_v5(model, batch, device, cfg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            losses.append(float(loss.detach().cpu()))
            n_batches += 1
            for k, v in parts.items():
                if math.isfinite(v): accum[k] = accum.get(k, 0.0) + v
        sched.step()

        val_rows_scored = score_dataset_v5(model, val_loader, device)
        cal = threshold_at_fpr(val_rows_scored, 0.01)
        state_auc = safe_auc(val_rows_scored, "bottleneck")
        state_th, state_med = state_thresholds_from_validation(val_rows_scored)
        state_stats = state_gate_stats(val_rows_scored, state_th)

        rank = (
            1 if cal["feasible"] else 0,
            cal["tpr"] if cal["feasible"] else -cal["fpr"],
            state_auc if math.isfinite(state_auc) else -1.0,
            cal["auc"] if math.isfinite(cal["auc"]) else -1.0,
            -cal["fpr"],
        )
        epoch_row = {
            "epoch": epoch, "loss": float(np.mean(losses)),
            "scalar_tpr": cal["tpr"], "scalar_fpr": cal["fpr"], "scalar_auc": cal["auc"],
            "state_auc": state_auc, "state_gate_tpr": state_stats["tpr"], "state_gate_fpr": state_stats["fpr"],
            "seconds": time.time() - t0,
        }
        for k, v in accum.items(): epoch_row[k] = v / max(1, n_batches)
        history.append(epoch_row)
        print(
            f"[{name}] epoch {epoch:02d}/{epochs} loss={epoch_row['loss']:.4f} "
            f"scalar TPR/FPR={cal['tpr']:.3f}/{cal['fpr']:.3f} "
            f"stateAUC={state_auc:.4f} stateFPR@0FN={state_stats['fpr']:.3f} "
            f"time={epoch_row['seconds']:.1f}s"
        )

        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = {
                "variant": name,
                "epoch": epoch,
                "loss_config": asdict(cfg),
                "calibration": cal,
                "state_auc": state_auc,
                "state_thresholds": state_th,
                "state_positive_medians": state_med,
                "state_validation": state_stats,
                "rank": list(rank),
                "base_checkpoint": str(v4_ckpt),
                "parameter_count": parameter_count(model),
            }
            torch.save({"model": model.state_dict(), **best}, ckpt_path)
            stale = 0
        else:
            stale += 1
        if stale >= 4 and epoch >= 6:
            print(f"[{name}] early stop: {stale} stale epochs")
            break

    save_csv(out_dir / f"{name}_history.csv", history)
    if best is None:
        raise RuntimeError(f"{name} produced no checkpoint")
    (out_dir / f"{name}_summary.json").write_text(json.dumps(best, indent=2), encoding="utf-8")
    return ckpt_path, best


def checkpoint_meta_for_a0(v4_ckpt, val_loader, device):
    model = CrescendoCTC5().to(device)
    saved = load_v4(model, v4_ckpt, device)
    rows = score_dataset_v5(model, val_loader, device)
    cal = threshold_at_fpr(rows, 0.01)
    state_th, state_med = state_thresholds_from_validation(rows)
    return model, {
        "variant": "A0", "epoch": 0,
        "calibration": cal,
        "state_auc": safe_auc(rows, "bottleneck"),
        "state_thresholds": state_th,
        "state_positive_medians": state_med,
        "state_validation": state_gate_stats(rows, state_th),
        "parameter_count": parameter_count(model),
        "base_checkpoint": str(v4_ckpt),
    }


def load_audio(path: Path, sr_expected=16000):
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 2: y = y.mean(axis=1)
    if int(sr) != sr_expected:
        raise ValueError(f"{path}: expected {sr_expected} Hz, got {sr}")
    return y.reshape(-1)


@torch.no_grad()
def eval_field_session(model, meta, session: Path, device):
    # Import exact live preprocessing only here, so training stays tied to src.data.
    from live_mic_pcen import exact_live_preprocess, SR

    labels = read_csv(session / "field_labels.csv")
    candidates = {int(r["proposal_id"]): r for r in read_csv(session / "candidates.csv")}
    seen = set(); rows = []
    th = meta["state_thresholds"]

    for lab in labels:
        label = str(lab.get("label", "")).strip().upper()
        if label not in {"TRUE", "FALSE"}: continue
        event_id = int(lab["event_id"]); proposal_id = int(lab["proposal_id"])
        if (event_id, proposal_id) in seen: continue
        seen.add((event_id, proposal_id))
        crow = candidates.get(proposal_id)
        if crow is None: continue

        cut_scalar = []; cut_ev = []
        for cut in ("tight", "normal", "loose"):
            p = resolve_cut(session, proposal_id, cut, crow.get(f"{cut}_wav", ""))
            y = load_audio(p, SR)
            X = exact_live_preprocess(y)
            if X is None: raise RuntimeError(f"preprocess rejected {p}")
            x = torch.from_numpy(X).unsqueeze(0).to(device)
            lengths = torch.tensor([len(X)], dtype=torch.long, device=device)
            logits = model(x)
            scalar = evidence_score(F.log_softmax(logits, dim=-1), lengths)[0]
            ev, _, _ = state_mean_logit_margins(logits, lengths)
            cut_scalar.append(float(scalar.cpu()))
            cut_ev.append(ev[0].cpu().numpy())

        scalar_med = float(median(cut_scalar))
        ev_med = np.median(np.stack(cut_ev, axis=0), axis=0)
        deficits = [float(ev_med[k-1] - th[f"K{k}"]) for k in range(1, 6)]
        state_pass = all(d >= 0.0 for d in deficits)
        row = {
            "session": session.name, "event_id": event_id, "proposal_id": proposal_id,
            "label": label, "logged_verify_score": float(lab.get("verify_score") or float("nan")),
            "replayed_scalar": scalar_med, "state_pass": int(state_pass),
            "worst_state_deficit": float(min(deficits)),
            "worst_state": f"K{int(np.argmin(deficits))+1}",
        }
        for k in range(1, 6):
            row[f"K{k}_margin"] = float(ev_med[k-1])
            row[f"K{k}_threshold"] = float(th[f"K{k}"])
            row[f"K{k}_deficit"] = float(deficits[k-1])
        rows.append(row)

    true_rows = [r for r in rows if r["label"] == "TRUE"]
    false_rows = [r for r in rows if r["label"] == "FALSE"]
    metrics = {
        "session": session.name,
        "true_n": len(true_rows), "false_n": len(false_rows),
        "state_true_kept": sum(r["state_pass"] for r in true_rows),
        "state_false_rejected": sum(not r["state_pass"] for r in false_rows),
        "state_tpr": float(np.mean([r["state_pass"] for r in true_rows])) if true_rows else None,
        "state_fpr": float(np.mean([r["state_pass"] for r in false_rows])) if false_rows else None,
    }
    return rows, metrics


def package_results(root: Path, run_dir: Path):
    zip_path = root / f"RESULTS_V5_STATECOMPLETE_{run_dir.name}.zip"
    if zip_path.exists(): zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in run_dir.rglob("*"):
            if p.is_file(): z.write(p, p.relative_to(root))
    return zip_path


def main():
    ap = argparse.ArgumentParser(description="CTC5-V5 state-complete fine-tuning and cross-session evaluation")
    ap.add_argument("--pos-root", type=Path, required=True)
    ap.add_argument("--neg-root", type=Path, required=True)
    ap.add_argument("--project-root", type=Path, required=True)
    ap.add_argument("--train-session", type=Path, required=True)
    ap.add_argument("--test-session", type=Path, required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--variants", nargs="*", default=["A0", "A1", "A2", "A3"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    args = ap.parse_args()

    root = args.project_root.resolve()
    train_session = args.train_session if args.train_session.is_absolute() else (root / args.train_session).resolve()
    test_session = args.test_session if args.test_session.is_absolute() else (root / args.test_session).resolve()
    v4_ckpt = root / "results" / "CRESCENDO_CTC5_PCEN_FROZEN.pt"
    if not v4_ckpt.exists(): raise FileNotFoundError(v4_ckpt)

    run_dir = root / "v5_runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = root / "cache_v5"

    quarantine = load_quarantine(root / "quarantine_filenames.txt")
    original = scan(args.pos_root, args.neg_root, quarantine)
    train_rows = [r for r in original if r.split == "train"]
    val_rows = [r for r in original if r.split == "val"]
    hard_rows, hard_manifest = field_false_rows(train_session)
    train_rows_aug = train_rows + hard_rows
    hard_names = {r.filename for r in hard_rows}
    save_csv(run_dir / "field_hard_negative_manifest.csv", hard_manifest)

    print("="*90)
    print("CTC5-V5 STATE-COMPLETE EXPERIMENT")
    print("run:", args.run_name)
    print("train hard-negative session:", train_session.name)
    print("held-out field session:", test_session.name)
    print("original train:", len(train_rows), "validation:", len(val_rows), "field hard-negative cuts:", len(hard_rows))
    print("="*90)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device.type != "cuda":
        raise RuntimeError("CUDA required for V5 fine-tuning. Use the same CUDA environment as CTC5-PCEN.")

    # Fixed validation loader for A0 and consistent calibration.
    val_ds = CachedFeatureDataset(val_rows, cache_dir, augment=False, seed=args.seed)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)

    report = {
        "run_name": args.run_name,
        "train_session": train_session.name,
        "test_session": test_session.name,
        "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
        "variants": {},
    }

    for variant in args.variants:
        variant = variant.upper()
        if variant == "A0":
            model, meta = checkpoint_meta_for_a0(v4_ckpt, val_loader, device)
            ckpt_used = v4_ckpt
        else:
            if variant not in VARIANTS: raise ValueError(f"Unknown variant {variant}")
            ckpt_used, meta = train_variant(
                variant, VARIANTS[variant], v4_ckpt,
                train_rows_aug, val_rows, hard_names,
                run_dir, cache_dir, device, args.seed, args.epochs, args.lr,
            )
            saved = torch.load(ckpt_used, map_location=device, weights_only=False)
            model = CrescendoCTC5().to(device); model.load_state_dict(saved["model"]); model.eval()

        field_rows, field_metrics = eval_field_session(model, meta, test_session, device)
        save_csv(run_dir / f"{variant}_heldout_field.csv", field_rows)
        report["variants"][variant] = {
            "checkpoint": str(ckpt_used),
            "validation": {
                "scalar": meta["calibration"],
                "state_auc": meta["state_auc"],
                "state_thresholds": meta["state_thresholds"],
                "state_gate": meta["state_validation"],
            },
            "heldout_field": field_metrics,
            "loss_config": meta.get("loss_config"),
        }
        print(f"\n[{variant}] HELD-OUT {test_session.name}: {json.dumps(field_metrics)}")

    (run_dir / "RUN_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    zip_path = package_results(root, run_dir)
    print("\nSaved report:", run_dir / "RUN_REPORT.json")
    print("Saved package:", zip_path)


if __name__ == "__main__":
    main()
