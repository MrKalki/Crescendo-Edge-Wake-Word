from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import random
import re

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset, WeightedRandomSampler


SR = 16000
N_FFT = 512
WIN = 400
HOP = 160
N_MELS = 24
FMIN = 80
FMAX = 7600

VAL_SPEAKERS = {"sam1", "sam8", "sam10"}


def sam_speaker(name: str):
    m = re.search(r"(?i)(?:^|[^a-z])sam[_\-\s]?(\d+)(?:[^0-9]|$)", name)
    return f"sam{int(m.group(1))}" if m else None


def load_quarantine(path: Path):
    if not path.exists():
        return set()
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


@dataclass
class Row:
    path: str
    filename: str
    label: int
    speaker: str
    split: str


def scan(pos_root: Path, neg_root: Path, quarantine: set[str]):
    rows = []
    for label, root in [(1, pos_root), (0, neg_root)]:
        for p in sorted(root.rglob("*.wav")):
            if p.name in quarantine:
                continue
            spk = sam_speaker(p.name)
            if spk in VAL_SPEAKERS:
                split = "val"
            else:
                split = "train"
            # Unknown speaker identity is train-only.
            speaker = spk if spk else f"ambiguous::{p.stem.split('__')[0]}"
            rows.append(Row(
                path=str(p.resolve()),
                filename=p.name,
                label=label,
                speaker=speaker,
                split=split,
            ))
    return rows


def _read_audio(path: str):
    y, sr = sf.read(path, dtype="float32", always_2d=False)
    if getattr(y, "ndim", 1) > 1:
        y = y.mean(axis=1)
    y = np.asarray(y, dtype=np.float32)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR).astype(np.float32)
    if len(y) == 0:
        y = np.zeros(int(0.4 * SR), dtype=np.float32)
    y = y - float(np.mean(y))
    yt, _ = librosa.effects.trim(y, top_db=38)
    if len(yt) >= int(0.20 * SR):
        y = yt
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-6:
        y = y / max(peak, 0.2)
    return y.astype(np.float32)


def waveform_to_pcen(y: np.ndarray):
    """
    PCEN acoustic frontend for the controlled CTC5 comparison.

    Everything around the frontend is intentionally kept identical to the
    clean log-Mel CTC5 experiment: 16 kHz audio, 24 Mel channels, 25 ms
    window, 10 ms hop, 80-7600 Hz band, same utterance trimming and the same
    downstream per-channel utterance normalization.

    The only intended representation change is:
        log(power-Mel)  ->  PCEN(magnitude-Mel)
    """
    S = librosa.feature.melspectrogram(
        y=y, sr=SR,
        n_fft=N_FFT,
        hop_length=HOP,
        win_length=WIN,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=1.0,
        center=False,
    )

    # Standard fixed PCEN parameters. We deliberately do not tune them on the
    # validation speakers in this first experiment; the goal is a clean
    # frontend A/B comparison, not a parameter sweep.
    X = librosa.pcen(
        S,
        sr=SR,
        hop_length=HOP,
        gain=0.98,
        bias=2.0,
        power=0.5,
        time_constant=0.4,
        eps=1e-6,
    ).T.astype(np.float32)

    # Keep the original per-utterance normalization so the neural architecture
    # and optimization see a comparable scale. PCEN contributes its temporal
    # automatic-gain-control behavior before this normalization.
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    X = (X - mu) / (sd + 1e-3)
    return X.astype(np.float32)

def augment_feature(X: np.ndarray, rng: np.random.Generator):
    X = X.copy()

    # Elastic speaking-rate variation at the feature level.
    rate = float(rng.uniform(0.86, 1.16))
    new_t = max(12, int(round(len(X) / rate)))
    if new_t != len(X):
        old = np.linspace(0.0, 1.0, len(X))
        new = np.linspace(0.0, 1.0, new_t)
        X = np.stack(
            [np.interp(new, old, X[:, j]) for j in range(X.shape[1])],
            axis=1
        ).astype(np.float32)

    # Smooth spectral coloration: simulates microphone / vocal-tract coloration.
    tilt = float(rng.uniform(-0.22, 0.22))
    curve = np.linspace(-1.0, 1.0, X.shape[1], dtype=np.float32) * tilt
    X = X + curve[None, :]

    # Mild feature noise.
    X = X + rng.normal(0.0, rng.uniform(0.00, 0.055), size=X.shape).astype(np.float32)

    # Frequency mask.
    if rng.random() < 0.35:
        w = int(rng.integers(1, 4))
        s = int(rng.integers(0, max(1, X.shape[1] - w + 1)))
        X[:, s:s+w] = 0.0

    # Time mask, deliberately small so the complete word remains recoverable.
    if rng.random() < 0.35 and len(X) > 20:
        w = int(rng.integers(1, max(2, min(7, len(X)//8))))
        s = int(rng.integers(0, max(1, len(X) - w + 1)))
        X[s:s+w] = 0.0

    # Random leading/trailing blank context prevents positional cheating.
    left = int(rng.integers(0, 9))
    right = int(rng.integers(0, 9))
    if left or right:
        noise_left = rng.normal(0, 0.02, size=(left, X.shape[1])).astype(np.float32)
        noise_right = rng.normal(0, 0.02, size=(right, X.shape[1])).astype(np.float32)
        X = np.concatenate([noise_left, X, noise_right], axis=0)

    return X.astype(np.float32)


class CachedFeatureDataset(Dataset):
    def __init__(self, rows, cache_dir: Path, augment=False, seed=1):
        self.rows = list(rows)
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.augment = augment
        self.seed = int(seed)

    def __len__(self):
        return len(self.rows)

    def _cache_path(self, row: Row):
        import hashlib
        h = hashlib.sha1(("pcen_v1|" + row.path).encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"{h}.npy"

    def _get_base(self, row: Row):
        cp = self._cache_path(row)
        if cp.exists():
            return np.load(cp)
        y = _read_audio(row.path)
        X = waveform_to_pcen(y)
        np.save(cp, X)
        return X

    def __getitem__(self, idx):
        row = self.rows[idx]
        X = self._get_base(row)
        if self.augment:
            # Different augmentation each access while reproducible enough for a seed.
            rng = np.random.default_rng(
                (self.seed * 1000003 + idx * 9176 + random.randint(0, 2**20-1)) & 0xFFFFFFFF
            )
            X = augment_feature(X, rng)
        return {
            "x": torch.from_numpy(X),
            "label": int(row.label),
            "speaker": row.speaker,
            "filename": row.filename,
            "path": row.path,
        }


def collate(batch):
    lengths = torch.tensor([len(b["x"]) for b in batch], dtype=torch.long)
    max_t = int(lengths.max().item())
    mels = int(batch[0]["x"].shape[1])
    x = torch.zeros(len(batch), max_t, mels, dtype=torch.float32)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.long)
    for i, b in enumerate(batch):
        x[i, :len(b["x"])] = b["x"]
    return {
        "x": x,
        "lengths": lengths,
        "labels": labels,
        "speaker": [b["speaker"] for b in batch],
        "filename": [b["filename"] for b in batch],
        "path": [b["path"] for b in batch],
    }


def make_sampler(rows, mined_filenames=None):
    mined_filenames = set(mined_filenames or [])

    # Speaker-aware balancing within each class.
    counts = {}
    for r in rows:
        key = (r.label, r.speaker)
        counts[key] = counts.get(key, 0) + 1

    class_counts = {
        0: sum(r.label == 0 for r in rows),
        1: sum(r.label == 1 for r in rows),
    }

    weights = []
    for r in rows:
        speaker_balance = 1.0 / counts[(r.label, r.speaker)]
        class_balance = 1.0 / max(1, class_counts[r.label])
        # Preserve equal class mass, then equalize speakers inside a class.
        w = speaker_balance * class_balance
        if r.filename in mined_filenames:
            w *= 4.0
        weights.append(w)

    # Scale is irrelevant to WeightedRandomSampler.
    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=max(len(rows), 512),
        replacement=True,
    )
