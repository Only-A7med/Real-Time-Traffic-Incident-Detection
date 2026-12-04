"""HOTA (Luiten et al., IJCV 2021), following the reference TrackEval implementation.

TrackEval itself relies on NumPy aliases removed in NumPy 1.24, so the metric is
re-implemented here and checked against hand-computed cases in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

ALPHAS = np.arange(0.05, 0.99, 0.05)
EPS = np.finfo(float).eps


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N, 4) and (M, 4) arrays of x1, y1, x2, y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, EPS), 0.0)


@dataclass
class HotaCounts:
    """Sums that can be added across sequences before the final ratios are taken."""

    tp: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))
    fn: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))
    fp: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))
    # sum over true positives of their association score, per alpha
    ass_sum: np.ndarray = field(default_factory=lambda: np.zeros(len(ALPHAS)))

    def __add__(self, other: HotaCounts) -> HotaCounts:
        return HotaCounts(
            self.tp + other.tp,
            self.fn + other.fn,
            self.fp + other.fp,
            self.ass_sum + other.ass_sum,
        )

    def scores(self) -> dict[str, float]:
        det_a = self.tp / np.maximum(1.0, self.tp + self.fn + self.fp)
        ass_a = self.ass_sum / np.maximum(1.0, self.tp)
        hota = np.sqrt(det_a * ass_a)
        return {
            "HOTA": float(hota.mean()),
            "DetA": float(det_a.mean()),
            "AssA": float(ass_a.mean()),
            "HOTA50": float(hota[9]),
        }


def hota_counts(
    gt_ids: list[np.ndarray],
    gt_boxes: list[np.ndarray],
    tr_ids: list[np.ndarray],
    tr_boxes: list[np.ndarray],
) -> HotaCounts:
    """HOTA sums for one sequence. Each list has one entry per frame."""
    gt_unique = np.unique(np.concatenate([g for g in gt_ids if len(g)] or [np.zeros(0)]))
    tr_unique = np.unique(np.concatenate([t for t in tr_ids if len(t)] or [np.zeros(0)]))
    gt_index = {int(v): i for i, v in enumerate(gt_unique)}
    tr_index = {int(v): i for i, v in enumerate(tr_unique)}
    n_gt, n_tr = len(gt_unique), len(tr_unique)
    counts = HotaCounts()

    total_gt = sum(len(g) for g in gt_ids)
    total_tr = sum(len(t) for t in tr_ids)
    if n_gt == 0 or n_tr == 0:
        counts.fn += total_gt
        counts.fp += total_tr
        return counts

    sims = [box_iou_matrix(g, t) for g, t in zip(gt_boxes, tr_boxes, strict=True)]
    gt_frames = [np.array([gt_index[int(v)] for v in g], dtype=int) for g in gt_ids]
    tr_frames = [np.array([tr_index[int(v)] for v in t], dtype=int) for t in tr_ids]

    # Global alignment between every gt identity and every tracker identity.
    potential = np.zeros((n_gt, n_tr))
    gt_id_count = np.zeros((n_gt, 1))
    tr_id_count = np.zeros((1, n_tr))
    for g, t, sim in zip(gt_frames, tr_frames, sims, strict=True):
        if len(g) and len(t):
            denominator = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
            sim_iou = np.zeros_like(sim)
            mask = denominator > EPS
            sim_iou[mask] = sim[mask] / denominator[mask]
            potential[g[:, None], t[None, :]] += sim_iou
        gt_id_count[g] += 1
        tr_id_count[0, t] += 1
    alignment = potential / (gt_id_count + tr_id_count - potential)

    matches = np.zeros((len(ALPHAS), n_gt, n_tr))
    for g, t, sim in zip(gt_frames, tr_frames, sims, strict=True):
        if len(g) == 0 or len(t) == 0:
            counts.fn += len(g)
            counts.fp += len(t)
            continue
        score = alignment[g[:, None], t[None, :]] * sim
        rows, cols = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = sim[rows, cols] >= alpha - EPS
            n_matched = int(ok.sum())
            counts.tp[a] += n_matched
            counts.fn[a] += len(g) - n_matched
            counts.fp[a] += len(t) - n_matched
            matches[a, g[rows[ok]], t[cols[ok]]] += 1

    for a in range(len(ALPHAS)):
        m = matches[a]
        ass = m / np.maximum(1.0, gt_id_count + tr_id_count - m)
        counts.ass_sum[a] = float((m * ass).sum())
    return counts
