"""Linear probes on frozen embeddings: how much morphology can a straight line read off?

Two probes:

- **classification** (Galaxy10): softmax regression, reported as top-1 accuracy;
- **vote fractions** (Galaxy Zoo DECaLS): one linear layer predicts, per question, a
  probability for each answer. The loss is the multinomial negative log-likelihood of the
  actual vote *counts*, so a galaxy seen by 40 volunteers counts more than one seen by 3, and
  unanswered questions drop out naturally. This is the same likelihood Zoobot trains with
  (without its Dirichlet extension). Reported as R² of predicted vs. observed fractions per
  question, over galaxies with at least ``min_votes`` votes on that question.

Weight decay is the only hyper-parameter; it is chosen on the validation split and the test
split is touched once.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..data.gzdecals import QUESTIONS, question_slices

WEIGHT_DECAYS = (0.0, 1e-5, 1e-4, 1e-3, 1e-2)
MIN_STEPS = 500


class Standardiser:
    def __init__(self, x: np.ndarray):
        self.mean = x.mean(0, keepdims=True)
        self.std = x.std(0, keepdims=True) + 1e-6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)


def _fit(
    x: torch.Tensor,
    loss_fn,
    out_dim: int,
    weight_decay: float,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> torch.nn.Linear:
    """Mini-batch AdamW with cosine decay, for ``epochs`` epochs but never fewer than
    ``MIN_STEPS`` optimizer steps: a 1%-label subset of ~100 galaxies would otherwise get a
    handful of updates and every encoder would look bad at low labels for the wrong reason."""
    torch.manual_seed(seed)
    model = torch.nn.Linear(x.shape[1], out_dim).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    batch_size = min(batch_size, len(x))
    steps_per_epoch = -(-len(x) // batch_size)
    total = max(epochs * steps_per_epoch, MIN_STEPS)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    step = 0
    while step < total:
        perm = torch.randperm(len(x), generator=gen).to(x.device)
        for s in range(0, len(x), batch_size):
            b = perm[s : s + batch_size]
            loss = loss_fn(model(x[b]), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step >= total:
                break
    return model


def _device(device):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


# -- classification ---------------------------------------------------------------------------


def classification_probe(
    train_x,
    train_y,
    val_x,
    val_y,
    test_x,
    test_y,
    weight_decays=WEIGHT_DECAYS,
    epochs: int = 100,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 0,
    device=None,
) -> dict[str, float]:
    dev = _device(device)
    std = Standardiser(train_x)
    xt = torch.as_tensor(std(train_x), device=dev)
    yt = torch.as_tensor(np.asarray(train_y), device=dev, dtype=torch.long)
    xv, xs = (torch.as_tensor(std(a), device=dev) for a in (val_x, test_x))
    n_classes = int(max(yt.max().item(), np.max(val_y), np.max(test_y))) + 1

    def acc(model, x, y):
        with torch.no_grad():
            return float((model(x).argmax(1).cpu().numpy() == np.asarray(y)).mean())

    best = None
    for wd in weight_decays:
        model = _fit(
            xt,
            lambda out, b: F.cross_entropy(out, yt[b]),
            n_classes,
            wd,
            epochs,
            batch_size,
            lr,
            seed,
        )
        score = acc(model, xv, val_y)
        if best is None or score > best[0]:
            best = (score, wd, model)
    val_acc, wd, model = best
    return {
        "probe_top1": acc(model, xs, test_y),
        "probe_val_top1": val_acc,
        "probe_weight_decay": wd,
    }


# -- vote fractions ---------------------------------------------------------------------------


def multinomial_nll(logits: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Mean over galaxies of −Σ_answers counts · log p(answer | question)."""
    loss = torch.zeros((), device=logits.device)
    for _, sl in question_slices():
        logp = F.log_softmax(logits[:, sl], dim=1)
        loss = loss - (counts[:, sl] * logp).sum()
    return loss / counts.sum().clamp_min(1)


def predict_fractions(logits: torch.Tensor) -> torch.Tensor:
    return torch.cat([F.softmax(logits[:, sl], dim=1) for _, sl in question_slices()], dim=1)


def vote_r2(pred: np.ndarray, counts: np.ndarray, min_votes: int = 5) -> dict[str, float]:
    """R² per question (over all its answers) on galaxies with ≥ ``min_votes`` on it."""
    out = {}
    for q, sl in question_slices():
        c = counts[:, sl]
        total = c.sum(1)
        keep = total >= min_votes
        if keep.sum() < 10:
            continue
        obs = c[keep] / total[keep, None]
        p = pred[keep][:, sl]
        ss_res = ((obs - p) ** 2).sum()
        ss_tot = ((obs - obs.mean(0, keepdims=True)) ** 2).sum()
        out[f"r2_{q}"] = float(1 - ss_res / max(ss_tot, 1e-12))
    out["r2_mean"] = float(np.mean([v for k, v in out.items() if k.startswith("r2_")]))
    return out


def vote_probe(
    train_x,
    train_counts,
    val_x,
    val_counts,
    test_x,
    test_counts,
    weight_decays=WEIGHT_DECAYS,
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 1e-3,
    min_votes: int = 5,
    seed: int = 0,
    device=None,
) -> dict[str, float]:
    dev = _device(device)
    std = Standardiser(train_x)
    xt = torch.as_tensor(std(train_x), device=dev)
    ct = torch.as_tensor(np.asarray(train_counts, np.float32), device=dev)
    xv, xs = (torch.as_tensor(std(a), device=dev) for a in (val_x, test_x))
    cv = torch.as_tensor(np.asarray(val_counts, np.float32), device=dev)
    n_answers = sum(len(a) for a in QUESTIONS.values())

    best = None
    for wd in weight_decays:
        model = _fit(
            xt,
            lambda out, b: multinomial_nll(out, ct[b]),
            n_answers,
            wd,
            epochs,
            batch_size,
            lr,
            seed,
        )
        with torch.no_grad():
            val_loss = float(multinomial_nll(model(xv), cv))
        if best is None or val_loss < best[0]:
            best = (val_loss, wd, model)
    val_loss, wd, model = best
    with torch.no_grad():
        pred = predict_fractions(model(xs)).cpu().numpy()
    return {
        **vote_r2(pred, np.asarray(test_counts), min_votes),
        "vote_val_nll": val_loss,
        "vote_weight_decay": wd,
    }
