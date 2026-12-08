"""Tools on a fitted model: the trend at the nodes, the latent embedding and its clusters.

`fields` evaluates the first-order intensity (the trend ``lambda_c(u)``,
without the interaction) of a fitted `Smalti` at its quadrature nodes and
derives the total per block, the type shares, the most likely type and, for a
latent model, the posterior mean of ``z(u)``. `latent_umap` and
`latent_clusters` follow the latent-space analysis of the workshop paper
(Schwarzmeier & Müller, 2026, Fig. 1b and the appendix figure on the latent
space): UMAP on all dimensions of ``z`` at the nodes (30 neighbours, minimum
distance 0.1), k-means with k = 8 on the embedding, and the clusters numbered
by their mean on the first principal component of ``z``, so that the numbers
(and the colours of `smalti.pl.latent_umap`) follow the leading axis of the
latent field. `cluster_agreement` compares two partitions.

UMAP and scikit-learn are optional (``pip install 'smalti[latent]'``) and
imported on first use. The module is imported on first access
(``smalti.tl``), so ``import smalti`` loads none of this.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

#: a latent dimension counts as alive above this standard deviation over the nodes
ALIVE_SD = 0.2

__all__ = ["cluster_agreement", "fields", "latent_clusters", "latent_umap"]


def _need(module: str, package: str):
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as err:
        raise ImportError(
            f"this needs {package}, an optional dependency of smalti; install the 'latent' "
            "extra, e.g. `uv sync --extra latent` or `pip install 'smalti[latent]'`"
        ) from err


# ----------------------------------------------------------------------
# fields


def _latent_term(sm):
    from smalti.model.latent import Latent

    intensity = sm.model.intensity
    for term in getattr(intensity, "terms", ()):
        if isinstance(term, Latent):
            return term
    return None


def _z_names(term) -> list[str]:
    names = [f"z_shared_{i}" for i in range(term.latent_dim)]
    for block, dim in term.private_dims.items():
        names += [f"z_{block}_{i}" for i in range(dim)]
    return names


def fields(sm: Any, *, scale: str = "fit") -> pd.DataFrame:
    r"""The fitted trend at every quadrature node.

    Only the first-order intensity ``lambda_c(u)`` (the trend: region levels
    and latent field), without the interaction: the intensity a type would
    have at ``u`` with no neighbours. Evaluated with the model's own
    intensity in evaluation mode (a latent field at its posterior mean).

    Parameters
    ----------
    sm : Smalti
        A fitted analysis.
    scale : {"fit", "full"}
        ``"fit"``: the intensity of the fit part, as the model estimates it.
        ``"full"``: rescaled to the whole pattern (``Split.offset("full")``,
        i.e. divided by the fit fraction). Shares and ``z`` do not depend on
        it.

    Returns
    -------
    pd.DataFrame
        One row per node, in the order of ``sm.quad.xy``:

        - ``x``, ``y`` (µm) and ``compartment`` (the domain label at the node);
        - ``log_lambda:<block>:<mark>`` per type, the natural log of
          ``lambda_c(u)`` in points per µm²; NaN where the type is not
          allowed;
        - ``total:<block>`` ``= sum_{c in block} lambda_c(u)``, NaN where the
          block is not allowed;
        - ``p:<block>:<mark>`` ``= lambda_c / total:<block>`` and
          ``dominant:<block>``, the mark with the largest share;
        - for a latent model ``z_shared_0 ...`` and ``z_<block>_0 ...``, the
          posterior mean ``mu(u)`` of the shared and the private dimensions.

        ``attrs`` holds ``spacing_um``, ``vocab``, ``blocks`` and ``scale``.

    Examples
    --------
    >>> f = smalti.tl.fields(sm)
    >>> f[["x", "y", "total:cell", "dominant:cell"]].head()
    """
    import torch

    if scale not in ("fit", "full"):
        raise ValueError(f"scale must be 'fit' or 'full', got {scale!r}")
    intensity = sm.model.intensity
    if not hasattr(intensity, "log_lambda_inputs"):
        raise ValueError("fields needs a GroundMarkIntensity (the intensity of a Smalti)")
    quad = sm.quad
    vocab = list(sm.split.fit.vocab)
    blocks = list(dict.fromkeys(b for b, _ in vocab))
    was = sm.model.training
    sm.model.eval()
    try:
        with torch.no_grad():
            log_lam = intensity.log_lambda_inputs(intensity.inputs(quad.xy)).numpy().copy()
        term = _latent_term(sm)
        z = term.posterior_mean() if term is not None else None
    finally:
        sm.model.train(was)
    if scale == "full":
        log_lam = log_lam + sm.split.offset("full")
    log_lam[~np.isfinite(log_lam)] = np.nan
    lam = np.exp(log_lam)
    names = sm.domain.names
    lab = sm.domain.label_at(quad.xy)
    comp = np.array([names.get(int(k), "empty" if k == 0 else "not observed") for k in lab],
                    dtype=object)  # fmt: skip
    cols: dict[str, np.ndarray] = {"x": quad.xy[:, 0], "y": quad.xy[:, 1], "compartment": comp}
    for c, (b, m) in enumerate(vocab):
        cols[f"log_lambda:{b}:{m}"] = log_lam[:, c]
    for b in blocks:
        idx = [c for c, (bb, _) in enumerate(vocab) if bb == b]
        sub = lam[:, idx]
        allowed = np.isfinite(sub).any(axis=1)
        total = np.where(allowed, np.nansum(sub, axis=1), np.nan)
        cols[f"total:{b}"] = total
        with np.errstate(invalid="ignore", divide="ignore"):
            share = sub / total[:, None]
        for k, c in enumerate(idx):
            cols[f"p:{b}:{vocab[c][1]}"] = share[:, k]
        best = np.argmax(np.where(np.isfinite(share), share, -1.0), axis=1)
        marks = np.array([vocab[c][1] for c in idx], dtype=object)
        cols[f"dominant:{b}"] = np.where(allowed, marks[best], None)
    if z is not None:
        for k, name in enumerate(_z_names(term)):
            cols[name] = z[:, k]
    out = pd.DataFrame(cols)
    out.attrs = {"spacing_um": float(quad.spacing_um), "vocab": [tuple(t) for t in vocab],
                 "blocks": blocks, "scale": scale}  # fmt: skip
    return out


# ----------------------------------------------------------------------
# latent embedding and clusters


def _z(obj) -> tuple[np.ndarray, pd.DataFrame]:
    """``(Z (M, D + P), fields)`` of a Smalti or a fields table; error without a latent field."""
    f = obj if isinstance(obj, pd.DataFrame) else fields(obj)
    zc = [c for c in f.columns if c.startswith("z_")]
    if not zc:
        raise ValueError(
            "the model has no latent field (no z columns); latent_umap and latent_clusters "
            "need intensity='latent'"
        )
    return f[zc].to_numpy(dtype=np.float64), f


def latent_umap(
    sm_or_fields: Any,
    *,
    n_neighbors: int = 30,
    min_dist: float = 0.1,
    seed: int = 0,
    subsample: int | None = None,
    n_jobs: int = 1,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """UMAP of the latent field at the nodes, as in the workshop paper.

    On all dimensions of ``z`` (shared and private), ``n_components=2``,
    ``random_state=seed``; with umap-learn >= 0.6 ``compatibility_layout=True``,
    the nearest-neighbour, initialisation and layout pipeline of umap-learn
    0.5.x that the paper used (0.5.12). UMAP with a ``random_state`` runs single-threaded
    (umap-learn overrides ``n_jobs`` to 1) and is then reproducible: the same
    ``z`` and seed give the same embedding bit for bit in one environment
    (checked on the Ntekas nodes with umap-learn 0.6.0; a different numba or
    umap-learn version may give a different one). The paper's run differed
    between repetitions; see ``examples/ntekas/latent_fields.py``.

    Parameters
    ----------
    sm_or_fields : Smalti or pd.DataFrame
        A latent analysis, or its `fields`.
    n_neighbors, min_dist : int, float
        UMAP settings; 30 and 0.1 as in the paper.
    seed : int
        ``random_state`` of UMAP and the seed of the subsample.
    subsample : int, optional
        Embed a random subset of this many nodes (as the paper did with 30 000
        nodes on a larger section).
    n_jobs : int
        Passed to UMAP (ignored by umap-learn when ``random_state`` is set).

    Returns
    -------
    np.ndarray or (np.ndarray, np.ndarray)
        (M, 2) embedding; with ``subsample`` ``(embedding (n, 2), node
        indices (n,))``.

    Raises
    ------
    ValueError
        Without a latent field.
    ImportError
        Without umap-learn.

    Examples
    --------
    >>> emb = smalti.tl.latent_umap(sm)
    """
    z, _ = _z(sm_or_fields)
    umap = _need("umap", "umap-learn")
    idx = None
    if subsample is not None and subsample < len(z):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(z), size=int(subsample), replace=False))
        z = z[idx]
    import inspect
    import warnings

    kw = {"n_neighbors": n_neighbors, "min_dist": min_dist, "n_components": 2,
          "random_state": seed, "n_jobs": n_jobs}  # fmt: skip
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        kw["compatibility_layout"] = True  # umap-learn >= 0.6: the 0.5.x pipeline of the paper
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*n_jobs value.*")
        emb = umap.UMAP(**kw).fit_transform(z)
    emb = np.asarray(emb, dtype=np.float64)
    return emb if idx is None else (emb, idx)


def _pc1(z: np.ndarray) -> np.ndarray:
    """Scores on the first principal component of centred ``z``; sign: largest loading > 0."""
    zc = z - z.mean(axis=0)
    v = np.linalg.svd(zc, full_matrices=False)[2][0]
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    return zc @ v


def latent_clusters(
    sm_or_fields: Any,
    *,
    k: int = 8,
    on: str = "umap",
    embedding: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Clusters of the latent field at the nodes, numbered along its PC1.

    ``on="umap"`` (default, as in the paper): k-means (``n_init=10``,
    ``random_state=seed``) on the UMAP embedding (``embedding``, or
    `latent_umap` with ``seed``). ``on="z"``: k-means on the live dimensions
    of ``z`` (sd over the nodes > `ALIVE_SD`); ``on="gmm"``: a Gaussian
    mixture with full covariances on them. The clusters are then renumbered by
    their mean score on the first principal component of the centred live
    dimensions (cluster 0 has the smallest mean), the ordering of the paper;
    the sign of PC1 is fixed so that its largest loading is positive.

    Parameters
    ----------
    sm_or_fields : Smalti or pd.DataFrame
        A latent analysis, or its `fields`.
    k : int
        Number of clusters.
    on : {"umap", "z", "gmm"}
    embedding : np.ndarray or (np.ndarray, np.ndarray), optional
        For ``on="umap"``: the result of `latent_umap` (also with
        ``subsample``: then only those nodes get a cluster, the others -1).
    seed : int
        Random state of k-means / the mixture (and of UMAP if computed here).

    Returns
    -------
    labels : np.ndarray
        (M,) int cluster of every node (-1 for nodes outside a subsample).
    table : pd.DataFrame
        One row per cluster: ``cluster``, ``n_nodes``, ``area_mm2``,
        ``pc1_mean`` and ``share:<compartment>`` (share of its nodes in each
        compartment).

    Examples
    --------
    >>> emb = smalti.tl.latent_umap(sm)
    >>> labels, table = smalti.tl.latent_clusters(sm, embedding=emb)
    """
    if on not in ("umap", "z", "gmm"):
        raise ValueError(f"on must be 'umap', 'z' or 'gmm', got {on!r}")
    z, f = _z(sm_or_fields)
    alive = z.std(axis=0) > ALIVE_SD
    if not alive.any():
        raise ValueError(f"no latent dimension has an sd above {ALIVE_SD}")
    za = z[:, alive]
    rows = np.arange(len(z))
    if on == "umap":
        if embedding is None:
            embedding = latent_umap(f, seed=seed)
        if isinstance(embedding, tuple):
            embedding, rows = embedding
        x = np.asarray(embedding, dtype=np.float64)
        if len(x) != len(rows):
            raise ValueError("the embedding does not match the nodes")
    else:
        x = za
    cluster = _need("sklearn.cluster", "scikit-learn")
    if on == "gmm":
        mixture = _need("sklearn.mixture", "scikit-learn")
        raw = mixture.GaussianMixture(k, covariance_type="full", random_state=seed).fit_predict(x)
    else:
        raw = cluster.KMeans(k, n_init=10, random_state=seed).fit_predict(x)
    pc1 = _pc1(za)[rows]
    present = np.unique(raw)
    means = np.array([pc1[raw == c].mean() for c in present])
    new = {int(c): i for i, c in enumerate(present[np.argsort(means, kind="stable")])}
    labels = np.full(len(z), -1, dtype=np.int64)
    labels[rows] = [new[int(c)] for c in raw]
    spacing = f.attrs.get("spacing_um", math.nan)
    comps = sorted(set(f.compartment))
    out = []
    for c in range(len(present)):
        m = labels == c
        row = {"cluster": c, "n_nodes": int(m.sum()),
               "area_mm2": float(m.sum() * spacing**2 / 1e6),
               "pc1_mean": float(_pc1(za)[m].mean())}  # fmt: skip
        for comp in comps:
            row[f"share:{comp}"] = float((f.compartment[m] == comp).mean())
        out.append(row)
    return labels, pd.DataFrame(out)


def cluster_agreement(a: Sequence[int], b: Sequence[int]) -> float:
    """Adjusted Rand index of two partitions of the same nodes (1 = the same, up to numbering).

    Nodes with -1 in either (outside a subsample) are left out.

    Examples
    --------
    >>> score = smalti.tl.cluster_agreement(labels_umap, labels_gmm)
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("the partitions must have the same length")
    keep = (a >= 0) & (b >= 0)
    metrics = _need("sklearn.metrics", "scikit-learn")
    return float(metrics.adjusted_rand_score(a[keep], b[keep]))
