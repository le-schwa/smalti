r"""How well a fitted model predicts the type (and the block) of a point.

The conditional intensity of a marked Gibbs model gives, at every point ``u``
of a scored part, a distribution over the types allowed there:

.. math:: p(c \mid u) = \frac{\lambda^*(u, c)}{\sum_{c'} \lambda^*(u, c')},
          \qquad \log \lambda^*(u, c) = \log \lambda_c(u) + S_c(u).

``S`` includes the saturation and the hard core, as in the pseudolikelihood;
a latent field is at its posterior mean (evaluation mode). Over all allowed
types (``within="all"``) it factors into the block and the type within it,

.. math:: p(c \mid u) = p(B(c) \mid u)\, p(c \mid u, B(c)), \qquad
          p(B \mid u) = \frac{\sum_{c \in B} \lambda^*(u, c)}
                             {\sum_{c'} \lambda^*(u, c')},

the sums over the types allowed at ``u``. ``within="block"`` (the default)
takes the block of the point as known and scores ``p(c | u, B(c))``;
`block_accuracy` scores ``p(B | u)`` where two or more blocks are allowed (in
the Ntekas tissue: cells and microbes).

The offset of a part cancels in all of these (it is the same for every type).
A subsampling of single blocks before the split does not: the model then
estimates the subsampled densities, and ``p(B | u)`` is their ratio, not that
of the full data (on the Ntekas data the microbes are subsampled; roadmap item
p11-7: the subsampling fraction as part of the model).

`mark_prediction` gives all of this per point, `mark_accuracy` and
`block_accuracy` summarise it next to base rates that know only the shares in
the fit part.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch

from smalti.data.pattern import PointPattern
from smalti.model.likelihood import GibbsDesign, _scatter, _unwrap

_EPS = 1e-12

__all__ = ["block_accuracy", "mark_accuracy", "mark_prediction"]


def _model_design(obj, part) -> tuple:
    """``(model, design, fit pattern or None, regions or None)``."""
    if hasattr(obj, "model") and hasattr(obj, "split") and hasattr(obj, "design"):
        design = part if isinstance(part, GibbsDesign) else obj.design(part)
        return obj.model, design, obj.split.fit
    if not isinstance(part, GibbsDesign):
        raise TypeError("with a model, pass the GibbsDesign of the scored part")
    return obj, part, None


@torch.no_grad()
def _log_lambda_star(model, design: GibbsDesign) -> np.ndarray:
    """(n, T) ``log lambda_c(u) + S_c(u)`` at the scored points; -inf where not allowed."""
    if tuple(model.vocab) != design.vocab:
        raise ValueError("model and design must have the same vocab")
    interaction, intensity = _unwrap(model)
    if intensity is None:
        raise ValueError(
            "mark prediction needs the intensity of every type at the points: pass a "
            "GibbsModel with a GroundMarkIntensity (e.g. Smalti.model)"
        )
    if not design.has_intensity_inputs:
        raise ValueError("the design has no intensity inputs; build it with gibbs_design")
    was = model.training
    model.eval()
    try:
        dtype = next(interaction.parameters()).dtype
        n, t = design.n_points, design.n_types
        s = _scatter(interaction(design.nb_pts_values.to(dtype)), design.nb_pts_active, n, t)
        if design.has_hard_core:
            s = s - design.hc_penalty * design.hc_pts[:, design.type_block].to(dtype)
        # as in the pseudolikelihood: points and nodes in one evaluation
        both = {
            k: torch.cat([design.inputs_pts[k], design.inputs_quad[k]]) for k in design.inputs_pts
        }
        log_lam = intensity.log_lambda_inputs(both)[:n]
    finally:
        model.train(was)
    return (log_lam + s.double()).numpy()


def _labels(vocab) -> list[str]:
    marks = [m for _, m in vocab]
    return [m if marks.count(m) == 1 else f"{b}/{m}" for b, m in vocab]


def _regions(model) -> tuple[str, ...] | None:
    _, intensity = _unwrap(model)
    return getattr(intensity, "regions", None)


def _softmax(ll: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """(n, T) softmax of ``ll`` over the candidates ``cand`` of every row; 0 elsewhere."""
    z = np.where(cand, ll, -np.inf)
    z = z - z.max(axis=1, keepdims=True)
    p = np.where(cand, np.exp(z), 0.0)
    p /= p.sum(axis=1, keepdims=True)
    return p


def _rank(p: np.ndarray, true: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Rank of the true column (1 = largest; ties count against it)."""
    p_true = p[np.arange(len(true)), true]
    return ((p >= p_true[:, None]) & cand).sum(axis=1)


def _predict(model, design: GibbsDesign, within: str) -> dict:
    """Everything `mark_prediction` and `block_accuracy` read, computed once."""
    if within not in ("block", "all"):
        raise ValueError(f"within must be 'block' or 'all', got {within!r}")
    ll = _log_lambda_star(model, design)
    vocab = design.vocab
    blocks = list(dict.fromkeys(b for b, _ in vocab))
    type_block = np.array([blocks.index(b) for b, _ in vocab])
    y = design.mark.numpy()
    allowed = np.isfinite(ll)
    same_block = type_block[None, :] == type_block[y][:, None]
    cand = allowed & same_block if within == "block" else allowed
    p = _softmax(ll, cand)
    # blocks: the softmax over all allowed types, summed per block
    onehot = type_block[:, None] == np.arange(len(blocks))[None, :]
    p_block = _softmax(ll, allowed) @ onehot
    block_allowed = (allowed[:, :, None] & onehot[None]).any(axis=1)
    return {"ll": ll, "vocab": vocab, "blocks": blocks, "type_block": type_block, "y": y,
            "cand": cand, "p": p, "p_block": p_block, "block_allowed": block_allowed}  # fmt: skip


def _compartments(model, design: GibbsDesign) -> np.ndarray:
    regions = _regions(model)
    if regions is not None and design.inputs_pts is not None:
        reg = design.inputs_pts["region"].numpy()
        return np.array([regions[k] if k >= 0 else "outside" for k in reg], dtype=object)
    return np.full(design.n_points, None, dtype=object)


def _table(model, design: GibbsDesign, within: str) -> tuple[pd.DataFrame, dict]:
    """The table of `mark_prediction` and the arrays of `_predict`."""
    r = _predict(model, design, within)
    y, p, cand, blocks = r["y"], r["p"], r["cand"], r["blocks"]
    idx = np.arange(len(y))
    labels = np.array(_labels(r["vocab"]), dtype=object)
    true_block = r["type_block"][y]
    names = np.array(blocks, dtype=object)
    table = pd.DataFrame(
        {
            "block": names[true_block],
            "compartment": _compartments(model, design),
            "type": labels[y],
            "predicted": labels[p.argmax(axis=1)],
            "rank": _rank(p, y, cand),
            "log_p": np.log(np.maximum(p[idx, y], _EPS)),
            "n_candidates": cand.sum(axis=1),
            "block_predicted": names[r["p_block"].argmax(axis=1)],
            "log_p_block": np.log(np.maximum(r["p_block"][idx, true_block], _EPS)),
            "n_blocks": r["block_allowed"].sum(axis=1),
        }
    )
    return table, r


def mark_prediction(
    sm_or_model: Any,
    design: GibbsDesign | str = "test",
    *,
    within: Literal["block", "all"] = "block",
    return_proba: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Predicted type distribution ``p(c | u)`` at every point of a scored part.

    Parameters
    ----------
    sm_or_model : Smalti or GibbsModel
        A fitted analysis, or a `GibbsModel` with a `GroundMarkIntensity`.
    design : GibbsDesign or str
        The scored part: its design, or (with a `Smalti`) its name.
    within : {"block", "all"}
        Candidates of a point: the types of its block allowed at ``u``
        (``"block"``, the block taken as known), or all types allowed at
        ``u``, of any block (``"all"``). See the module docstring.
    return_proba : bool
        Also return the (n, T) matrix of ``p(c | u)`` over the candidates of
        ``within`` (0 elsewhere).

    Returns
    -------
    table : pd.DataFrame
        One row per point: ``block``, ``compartment``, ``type`` (true),
        ``predicted`` (largest ``p``, the first on ties), ``rank`` of the true
        type (1 = largest; ties count against it: a true type sharing the
        largest ``p`` with ``k`` others has rank ``k + 1``), ``log_p`` of the
        true type and ``n_candidates`` (number of candidates); and, from all
        allowed types whatever ``within``, ``block_predicted`` (the block with
        the largest ``p(B | u)``, the first on ties), ``log_p_block`` (``log
        p(B | u)`` of the true block, clipped at 1e-12) and ``n_blocks`` (the
        blocks allowed at ``u``).
    proba : np.ndarray
        Only with ``return_proba``.

    Examples
    --------
    >>> table = mark_prediction(sm, "test", within="all")
    >>> (table.block_predicted == table.block)[table.n_blocks > 1].mean()
    """
    model, design, _ = _model_design(sm_or_model, design)
    table, r = _table(model, design, within)
    return (table, r["p"]) if return_proba else table


def _scores(rank: np.ndarray, y: np.ndarray, pred: np.ndarray, log_p: np.ndarray, top_k) -> dict:
    # recall of a type: the share of its points ranked first (ties count against it,
    # as in the accuracy)
    recalls = [float((rank[y == c] == 1).mean()) for c in np.unique(y)]
    out = {
        "n": len(y),
        "accuracy": float((rank == 1).mean()),
        "balanced_accuracy": float(np.mean(recalls)),
    }
    for k in top_k:
        out[f"top_{k}"] = float((rank <= k).mean())
    out["cross_entropy"] = float(-log_p.mean())
    out["n_types"] = len(np.unique(y))
    out["n_predicted"] = len(np.unique(pred))
    return out


def _base_scores(y: np.ndarray, shares: np.ndarray, top_k, cand: np.ndarray | None = None) -> dict:
    """Scores of predicting ``shares`` at every point.

    ``shares`` is one distribution over the ranked types (K,) for all points,
    or one per point (n, K). With ``cand`` ((n, K) bool, the types allowed at
    each point) the shares are restricted to the candidates of each point and
    renormalised there.
    """
    if shares.ndim == 2 and cand is None:
        cand = np.ones(shares.shape, dtype=bool)
    if cand is None:
        p_true = shares[y]
        rank = (shares[None, :] >= p_true[:, None]).sum(axis=1)
        pred = np.full(len(y), int(np.argmax(shares)))
    else:
        q = (shares if shares.ndim == 2 else shares[None, :]) * cand
        q = q / np.maximum(q.sum(axis=1, keepdims=True), _EPS)
        p_true = q[np.arange(len(y)), y]
        rank = ((q >= p_true[:, None]) & cand).sum(axis=1)
        pred = q.argmax(axis=1)
    return _scores(rank, y, pred, np.log(np.maximum(p_true, _EPS)), top_k)


def _fit_compartments(model, fit_pp: PointPattern) -> np.ndarray | None:
    """Compartment of every fit point, or None without regions."""
    _, intensity = _unwrap(model)
    regions = _regions(model)
    if regions is None:
        return None
    reg = intensity.region_index(fit_pp.xy)
    return np.array([regions[k] if k >= 0 else "outside" for k in reg], dtype=object)


def _groups(comp: np.ndarray, base: np.ndarray, by: str | None) -> list[tuple[str, np.ndarray]]:
    """``[("all", base), (compartment, base & in it), ...]``."""
    groups = [("all", base)]
    if by == "compartment":
        for c in sorted(set(comp[base]) - {None}):
            groups.append((c, base & (comp == c)))
    return groups


def _point_shares(
    labels: np.ndarray, n: int, comp_fit, comp_pts, fallback: np.ndarray
) -> np.ndarray:
    """(m, n) shares of ``0..n-1`` among the fit ``labels`` in the compartment of each
    scored point (``comp_pts``), ``fallback`` where it has none (or without compartments)."""
    out = np.broadcast_to(fallback, (len(comp_pts), n)).copy()
    if comp_fit is None:
        return out
    for c in set(comp_pts) - {None}:
        out[comp_pts == c] = _shares(labels, n, comp_fit, c, fallback)
    return out


def _shares(labels: np.ndarray, n: int, comp_fit, comp: str, fallback: np.ndarray) -> np.ndarray:
    """Shares of ``0..n-1`` among ``labels`` (fit points), in ``comp`` unless it is "all";
    ``fallback`` where the compartment has none."""
    if comp != "all" and comp_fit is not None:
        sel = comp_fit == comp
        if sel.any():
            counts = np.bincount(labels[sel], minlength=n)
            return counts / counts.sum()
    return fallback


def _check_by(by) -> None:
    if by not in (None, "compartment"):
        raise ValueError(f"by must be None or 'compartment', got {by!r}")


def _fit_pattern(fit_pp, vocab):
    if fit_pp is not None and tuple(fit_pp.vocab) != tuple(vocab):
        raise ValueError("the fit pattern has another vocab than the design")
    return fit_pp


def mark_accuracy(
    sm_or_model: Any,
    part: GibbsDesign | str = "test",
    *,
    by: str | None = None,
    top_k: Sequence[int] = (1, 3, 5),
    within: Literal["block", "all"] = "block",
    fit: PointPattern | None = None,
) -> pd.DataFrame:
    """Accuracy of the type prediction per block, against the base rate.

    Per block of the true type (and per compartment with
    ``by="compartment"``): accuracy (the true type has the largest ``p(c |
    u)``; ties count as wrong, see `mark_prediction`), balanced accuracy (the
    mean over the true types of the share predicted correctly), top-k
    accuracy, cross entropy ``-mean log p(c_i | u_i)`` (nats per point; ``p``
    below 1e-12 is clipped), the number of true types present and of types
    ever predicted.

    The base rate predicts at every point the shares of the types in the fit
    part. With ``within="block"`` they are the shares of the types of the
    point's block, overall (and in the compartment of the row with
    ``by="compartment"``). With ``within="all"`` they are the shares, among
    the fit points in the compartment of the point, of every type allowed
    there (renormalised over them), in every row including ``"all"``: which
    blocks are allowed depends on the compartment, so one overall
    distribution would mix them. Where a compartment has no fit point, the
    shares overall are used. It is the floor a model has to beat with more
    than the composition.

    Balanced accuracy and accuracy use the same rule: a type is predicted
    right when it ranks first, a tie counting against it.

    Parameters
    ----------
    sm_or_model : Smalti or GibbsModel
        A fitted analysis, or a `GibbsModel` with a `GroundMarkIntensity`.
    part : str or GibbsDesign
        Scored part: its name (with a `Smalti`) or its design.
    by : {None, "compartment"}
        Also resolve by the compartment of the point.
    top_k : sequence of int
        The k of the top-k accuracies.
    within : {"block", "all"}
        Candidates: the types of the point's block, or all allowed types
        (`mark_prediction`).
    fit : PointPattern, optional
        The fit part, for the base rate; taken from a `Smalti`. Without it
        (a bare model) there are no base-rate rows.

    Returns
    -------
    pd.DataFrame
        Index ``(block, compartment, predictor)``, ``predictor`` in
        ``{"model", "base rate"}``, ``compartment = "all"`` for the whole
        block; columns ``n, accuracy, balanced_accuracy, top_<k>...,
        cross_entropy, n_types, n_predicted``.

    Examples
    --------
    >>> mark_accuracy(sm, "test", by="compartment", within="all")
    """
    _check_by(by)
    top_k = tuple(int(k) for k in top_k)
    model, design, fit_pp = _model_design(sm_or_model, part)
    vocab = design.vocab
    fit_pp = _fit_pattern(fit if fit is not None else fit_pp, vocab)
    table, r = _table(model, design, within)
    y = design.mark.numpy()
    pred = r["p"].argmax(axis=1)
    comp = table.compartment.to_numpy()
    fit_comp = None if fit_pp is None else _fit_compartments(model, fit_pp)
    rows = []
    for block in dict.fromkeys(b for b, _ in vocab):
        in_block = np.array([b == block for b, _ in vocab])
        # the types the prediction (and the base rate) ranks
        cols = np.flatnonzero(in_block) if within == "block" else np.arange(len(vocab))
        local = np.full(len(vocab), -1)
        local[cols] = np.arange(len(cols))
        fit_labels, overall = None, None
        if fit_pp is not None:
            keep = local[fit_pp.mark] >= 0
            fit_labels = local[fit_pp.mark[keep]]
            fit_comp_b = None if fit_comp is None else fit_comp[keep]
            overall = np.bincount(fit_labels, minlength=len(cols)) / max(len(fit_labels), 1)
        for c, sel in _groups(comp, in_block[y], by):
            if not sel.any():
                continue
            key = {"block": block, "compartment": c}
            scores = _scores(table["rank"].to_numpy()[sel], y[sel], pred[sel],
                             table.log_p.to_numpy()[sel], top_k)  # fmt: skip
            rows.append(key | {"predictor": "model"} | scores)
            if fit_labels is None:
                continue
            if within == "block":
                shares = _shares(fit_labels, len(cols), fit_comp_b, c, overall)
            else:
                shares = _point_shares(fit_labels, len(cols), fit_comp_b, comp[sel], overall)
            cand = None if within == "block" else r["cand"][sel]
            base = _base_scores(local[y[sel]], shares, top_k, cand)
            rows.append(key | {"predictor": "base rate"} | base)
    return pd.DataFrame(rows).set_index(["block", "compartment", "predictor"])


def _block_scores(rank, yb, log_p, blocks) -> dict:
    """Scores of a block prediction: ``rank`` of the true block (1 = right, ties wrong)."""
    out = {"n": len(yb), "accuracy": float((rank == 1).mean())}
    present = np.unique(yb)
    recall = {b: float((rank[yb == b] == 1).mean()) for b in present}
    out["balanced_accuracy"] = float(np.mean(list(recall.values())))
    out["cross_entropy"] = float(-log_p.mean())
    for k, name in enumerate(blocks):
        out[f"recall_{name}"] = recall.get(k, np.nan)
    return out


def block_accuracy(
    sm_or_model: Any,
    part: GibbsDesign | str = "test",
    *,
    by: str | None = None,
    fit: PointPattern | None = None,
) -> pd.DataFrame:
    """Accuracy of the block prediction ``p(B | u)`` where it is not trivial.

    Only the points at which two or more blocks are allowed (``n_blocks >= 2``
    of `mark_prediction`; elsewhere the block is fixed by the support). The
    block is right if the true block has the largest ``p(B | u)``; a tie
    counts as wrong. Balanced accuracy is the mean of the recalls over the
    true blocks; the cross entropy is ``-mean log p(B_i | u_i)``.

    The base rate predicts at every point the shares of the blocks among the
    fit points with two or more allowed blocks in the point's compartment (in
    every row, ``"all"`` included), renormalised over the blocks allowed at
    the point, falling back to the shares over all compartments where the
    compartment has none. Its balanced accuracy is ``1 / (number of blocks)``. The
    block shares, of the model and of the base rate, are those of the data
    as fitted: a block subsampled before the split shifts them (see the
    module docstring).

    Parameters
    ----------
    sm_or_model : Smalti or GibbsModel
        A fitted analysis, or a `GibbsModel` with a `GroundMarkIntensity`.
    part : str or GibbsDesign
        Scored part: its name (with a `Smalti`) or its design.
    by : {None, "compartment"}
        Also resolve by the compartment of the point.
    fit : PointPattern, optional
        The fit part, for the base rate; taken from a `Smalti`.

    Returns
    -------
    pd.DataFrame
        Index ``(compartment, predictor)`` (``"all"`` for the whole part,
        ``predictor`` in ``{"model", "base rate"}``); columns ``n``,
        ``share_ambiguous`` (share of the part's points, in the row's
        compartment, with two or more allowed blocks), ``accuracy``,
        ``balanced_accuracy``, ``cross_entropy`` and ``recall_<block>`` per
        block. Empty (with a warning) if no point has two allowed blocks.

    Examples
    --------
    >>> block_accuracy(sm, "test", by="compartment")
    """
    import warnings

    _check_by(by)
    model, design, fit_pp = _model_design(sm_or_model, part)
    vocab = design.vocab
    fit_pp = _fit_pattern(fit if fit is not None else fit_pp, vocab)
    r = _predict(model, design, "block")
    blocks = r["blocks"]
    cols = (["n", "share_ambiguous", "accuracy", "balanced_accuracy", "cross_entropy"]
            + [f"recall_{b}" for b in blocks])  # fmt: skip
    yb = r["type_block"][r["y"]]
    ambiguous = r["block_allowed"].sum(axis=1) >= 2
    if not ambiguous.any():
        warnings.warn(
            "no point of the part has two or more blocks allowed: the block is fixed by the "
            "support everywhere, so there is no block prediction to score",
            stacklevel=2,
        )
        index = pd.MultiIndex.from_arrays([[], []], names=["compartment", "predictor"])
        return pd.DataFrame(columns=cols, index=index)
    p_block = r["p_block"]
    rank = _rank(p_block, yb, r["block_allowed"])
    log_p = np.log(np.maximum(p_block[np.arange(len(yb)), yb], _EPS))
    comp = _compartments(model, design)
    fit_lab = fit_comp = overall = None
    if fit_pp is not None:
        _, intensity = _unwrap(model)
        reg = intensity.region_index(fit_pp.xy)
        allowed_blocks = np.zeros((len(fit_pp.mark), len(blocks)), dtype=bool)
        ok = reg >= 0
        table = np.asarray(intensity.allowed)  # (R, T)
        for k in range(len(blocks)):
            allowed_blocks[ok, k] = table[reg[ok]][:, r["type_block"] == k].any(axis=1)
        amb_fit = allowed_blocks.sum(axis=1) >= 2
        fit_lab = r["type_block"][fit_pp.mark[amb_fit]]
        fc = _fit_compartments(model, fit_pp)
        fit_comp = None if fc is None else fc[amb_fit]
        overall = np.bincount(fit_lab, minlength=len(blocks)) / max(len(fit_lab), 1)
    rows = []
    every = np.ones(len(yb), dtype=bool)
    for c, in_group in _groups(comp, every, by):
        sel = in_group & ambiguous
        if not sel.any():
            continue
        share = float(ambiguous[in_group].mean())
        key = {"compartment": c}
        rows.append(key | {"predictor": "model", "n": int(sel.sum()), "share_ambiguous": share}
                    | _block_scores(rank[sel], yb[sel], log_p[sel], blocks))  # fmt: skip
        if fit_lab is None:
            continue
        allowed = r["block_allowed"][sel]
        q = _point_shares(fit_lab, len(blocks), fit_comp, comp[sel], overall) * allowed
        q = q / np.maximum(q.sum(axis=1, keepdims=True), _EPS)
        q_true = q[np.arange(int(sel.sum())), yb[sel]]
        b_rank = ((q >= q_true[:, None]) & allowed).sum(1)
        b_log_p = np.log(np.maximum(q_true, _EPS))
        rows.append(key | {"predictor": "base rate", "n": int(sel.sum()), "share_ambiguous": share}
                    | _block_scores(b_rank, yb[sel], b_log_p, blocks))  # fmt: skip
    out = pd.DataFrame(rows).set_index(["compartment", "predictor"])
    return out[cols]
