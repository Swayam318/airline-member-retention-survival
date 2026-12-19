"""Metrics for monthly cancellation probabilities."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

from .config import SPIKE, SEED


def losses(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def score(d, p):
    y, s = d["y"].to_numpy(), (d["tenure"] == SPIKE).to_numpy()
    k = int(round(0.05 * len(y)))
    top = np.argsort(-p, kind="stable")[:k]
    return {"log_loss_x1000": float(1000 * losses(y, p).mean()), "auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "cancellations_actual": int(y.sum()), "cancellations_predicted": float(p.sum()),
            "spike_actual": int(y[s].sum()), "spike_predicted": float(p[s].sum()),
            "other_actual": int(y[~s].sum()), "other_predicted": float(p[~s].sum()),
            "recall_top5pct": float(y[top].sum() / y.sum())}


def member_bootstrap(d, preds, reference, n_boot=1000, seed=SEED):
    """95% CI of each model's log loss minus the reference's, resampling whole
    members because one member contributes many rows."""
    codes = np.unique(d["member"].to_numpy(), return_inverse=True)[1]
    n = codes.max() + 1
    rows = np.bincount(codes)
    y = d["y"].to_numpy()
    total = {k: np.bincount(codes, weights=losses(y, p)) for k, p in preds.items()}
    rng = np.random.default_rng(seed)
    out = {k: [] for k in preds if k != reference}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)
        for k in out:
            out[k].append(1000 * (w @ (total[k] - total[reference])) / (w @ rows))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def auc_ci(y, p, member, n_boot=1000, seed=SEED):
    """95% CI of the AUC, resampling whole members."""
    y, p = np.asarray(y), np.asarray(p)
    codes = np.unique(np.asarray(member), return_inverse=True)[1]
    n, rng, a = codes.max() + 1, np.random.default_rng(seed), []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[codes]
        if (w * y).sum() and (w * (1 - y)).sum():
            a.append(roc_auc_score(y, p, sample_weight=w))
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def two_rate_range(model, n_spike, n_other, n_sim=20000, seed=SEED):
    """95% range for a month's cancellations: uncertainty in the two estimated
    rates (beta) plus month-to-month chance (binomial)."""
    rng = np.random.default_rng(seed)
    (k1, n1), (k0, n0) = model.counts
    draws = (rng.binomial(n_spike, rng.beta(k1 + 0.5, n1 - k1 + 0.5, n_sim))
             + rng.binomial(n_other, rng.beta(k0 + 0.5, n0 - k0 + 0.5, n_sim)))
    return [int(v) for v in np.percentile(draws, [2.5, 97.5])]
