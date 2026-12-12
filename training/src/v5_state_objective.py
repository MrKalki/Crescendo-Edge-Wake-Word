from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

# Standard CTC expanded target for K1,K2,K3,K4,K5.
# positions: blank,K1,blank,K2,blank,K3,blank,K4,blank,K5,blank
EXTENDED = torch.tensor([0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0], dtype=torch.long)


@dataclass
class StateLossConfig:
    lambda_complete: float = 0.0
    lambda_break: float = 0.0
    lambda_state_margin: float = 0.0
    positive_floor: float = 0.20
    negative_ceiling: float = -0.10
    state_floor: float = 0.10
    tau: float = 0.20


def forced_ctc_alignment(log_probs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Best CTC alignment of K1..K5 for each example.

    Args:
        log_probs: [B,T,6] log probabilities.
        lengths:   [B] valid frame counts.

    Returns:
        labels: [B,T] with 0..5 on valid frames and -1 on padding.

    The argmax path is intentionally detached (hard-EM style). Gradients later
    flow through the logits selected by this path, not through path selection.
    """
    if log_probs.ndim != 3 or log_probs.shape[-1] != 6:
        raise ValueError(f"expected [B,T,6], got {tuple(log_probs.shape)}")

    with torch.no_grad():
        lp = log_probs.detach()
        device = lp.device
        B, T, _ = lp.shape
        ext = EXTENDED.to(device)
        S = int(ext.numel())
        neg_inf = torch.tensor(-1e30, dtype=lp.dtype, device=device)

        dp = torch.full((B, S), neg_inf, dtype=lp.dtype, device=device)
        dp[:, 0] = lp[:, 0, 0]
        if S > 1:
            dp[:, 1] = lp[:, 0, 1]

        # choice[t,b,s] = predecessor offset (0 stay, 1 advance, 2 skip)
        choices = torch.zeros((T, B, S), dtype=torch.int8, device=device)

        allow_skip = torch.zeros(S, dtype=torch.bool, device=device)
        for s in range(2, S):
            lab = int(ext[s].item())
            prev2 = int(ext[s - 2].item())
            if lab != 0 and lab != prev2:
                allow_skip[s] = True

        for t in range(1, T):
            stay = dp
            adv1 = torch.full_like(dp, neg_inf)
            adv1[:, 1:] = dp[:, :-1]
            adv2 = torch.full_like(dp, neg_inf)
            adv2[:, 2:] = dp[:, :-2]
            adv2 = torch.where(allow_skip[None, :], adv2, neg_inf)

            cand = torch.stack([stay, adv1, adv2], dim=0)  # [3,B,S]
            best, choice = cand.max(dim=0)
            emit = lp[:, t, :].index_select(1, ext)  # [B,S]
            new_dp = best + emit

            active = (lengths > t)[:, None]
            dp = torch.where(active, new_dp, dp)
            choices[t] = torch.where(active, choice.to(torch.int8), torch.zeros_like(choice, dtype=torch.int8))

        # Valid CTC termination: last blank or K5.
        end_pair = torch.stack([dp[:, S - 1], dp[:, S - 2]], dim=1)
        which = end_pair.argmax(dim=1)
        state = torch.where(which == 0,
                            torch.full_like(which, S - 1),
                            torch.full_like(which, S - 2)).long()

        labels = torch.full((B, T), -1, dtype=torch.long, device=device)
        batch_idx = torch.arange(B, device=device)
        for t in range(T - 1, -1, -1):
            active = lengths > t
            if active.any():
                labels[active, t] = ext[state[active]]
                if t > 0:
                    offset = choices[t, batch_idx, state].long()
                    prev = (state - offset).clamp_min(0)
                    state = torch.where(active, prev, state)

    return labels


def state_mean_logit_margins(logits: torch.Tensor, lengths: torch.Tensor, alignment: torch.Tensor | None = None):
    """Mean (K_i logit - blank logit) over frames aligned to each K state.

    Returns:
      evidence [B,5]
      counts   [B,5]
      alignment [B,T]
    """
    log_probs = F.log_softmax(logits, dim=-1)
    if alignment is None:
        alignment = forced_ctc_alignment(log_probs, lengths)

    B, T, _ = logits.shape
    evidence = []
    counts = []
    blank = logits[:, :, 0]
    for k in range(1, 6):
        mask = (alignment == k)
        cnt = mask.sum(dim=1)
        margin = logits[:, :, k] - blank
        total = (margin * mask.to(margin.dtype)).sum(dim=1)
        ev = total / cnt.clamp_min(1).to(margin.dtype)
        # Impossible/missing state should look like a strong collapse.
        ev = torch.where(cnt > 0, ev, torch.full_like(ev, -10.0))
        evidence.append(ev)
        counts.append(cnt)
    return torch.stack(evidence, dim=1), torch.stack(counts, dim=1), alignment


def normalized_softmin(x: torch.Tensor, tau: float = 0.20, dim: int = -1) -> torch.Tensor:
    """Smooth minimum with no log(K) bias when all values are equal."""
    tau = max(float(tau), 1e-4)
    k = x.shape[dim]
    return -tau * (torch.logsumexp(-x / tau, dim=dim) - math.log(k))


def state_regularizers(logits: torch.Tensor, lengths: torch.Tensor, labels: torch.Tensor, cfg: StateLossConfig):
    evidence, counts, alignment = state_mean_logit_margins(logits, lengths)
    bottleneck = normalized_softmin(evidence, tau=cfg.tau, dim=1)

    pos = labels == 1
    neg = labels == 0
    zero = logits.sum() * 0.0

    # A genuine Crescendo should not have one catastrophically weak state.
    pos_complete = (
        F.softplus((cfg.positive_floor - bottleneck[pos]) / cfg.tau).mean() * cfg.tau
        if pos.any() else zero
    )

    # A negative should be unable to complete all five states convincingly.
    # softmin low => at least one state is broken, which is what we want.
    neg_break = (
        F.softplus((bottleneck[neg] - cfg.negative_ceiling) / cfg.tau).mean() * cfg.tau
        if neg.any() else zero
    )

    # Stronger A3 supervision: each aligned positive state should beat blank.
    pos_state_margin = (
        F.softplus((cfg.state_floor - evidence[pos]) / cfg.tau).mean() * cfg.tau
        if pos.any() else zero
    )

    reg = (
        cfg.lambda_complete * pos_complete
        + cfg.lambda_break * neg_break
        + cfg.lambda_state_margin * pos_state_margin
    )

    stats = {
        "state_pos_complete": float(pos_complete.detach().cpu()),
        "state_neg_break": float(neg_break.detach().cpu()),
        "state_pos_margin": float(pos_state_margin.detach().cpu()),
        "state_bottleneck_pos": float(bottleneck[pos].mean().detach().cpu()) if pos.any() else float("nan"),
        "state_bottleneck_neg": float(bottleneck[neg].mean().detach().cpu()) if neg.any() else float("nan"),
    }
    return reg, stats, evidence, bottleneck, counts, alignment
