"""Do a point pattern and a domain fit together?

`check_alignment` reports, per block, where the points fall on the domain's
label raster and warns about points outside the observed area or outside
their block's support. `support_mask` selects the points inside the support,
for ``pattern.subset(support_mask(...))``.

Recommended order: check and restrict to the support first, then subsample,
then split with `thin`.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from smalti.data.domain import Domain
from smalti.data.pattern import PointPattern

Support = Mapping[str, str | Sequence[str]]

UNOBSERVED = -1


def support_mask(
    pattern: PointPattern, domain: Domain, support: Support | None = None
) -> np.ndarray:
    """Whether each point lies in the support of its block.

    Parameters
    ----------
    pattern : PointPattern
        Points to check.
    domain : Domain
        Label raster in the same coordinates as ``pattern``.
    support : mapping of str to str or sequence of str, optional
        Compartment name(s) where each block may have points, e.g.
        ``{"cell": "tissue", "microbe": ["tissue", "lumen"]}``. A block not in
        the mapping, or ``support=None``, may lie in every compartment
        (any label >= 1).

    Returns
    -------
    np.ndarray
        (n,) bool, read-only.

    Raises
    ------
    ValueError
        If ``support`` names an unknown block or compartment.

    Examples
    --------
    >>> inside = pattern.subset(support_mask(pattern, domain, {"cell": "tissue"}))
    """
    allowed = _resolve_support(pattern, domain, support)
    labels = domain.label_at(pattern.xy)
    out = _allowed_table(allowed, domain)[pattern.point_block, labels - UNOBSERVED]
    out.setflags(write=False)
    return out


def check_alignment(
    pattern: PointPattern,
    domain: Domain,
    support: Support | None = None,
    *,
    max_outside_share: float = 0.05,
    max_unobserved_share: float = 0.001,
) -> pd.DataFrame:
    """Where the points of each block fall on the domain.

    Never modifies or filters ``pattern``; use `support_mask` for that.

    The table always shows the share of each block on unobserved pixels
    (label -1, including points off the raster). The warning about them is
    only for conspicuous shares, which point to a raster cropped too tightly
    or a wrong origin / pixel size, not for a few stray reads.

    Parameters
    ----------
    pattern : PointPattern
        Points to check.
    domain : Domain
        Label raster in the same coordinates as ``pattern``.
    support : mapping of str to str or sequence of str, optional
        Compartment name(s) per block; see `support_mask`.
    max_outside_share : float
        Warn about a block if more than this share of its points lies
        outside its support on an observed pixel (label >= 0).
    max_unobserved_share : float
        Warn about a block if more than this share of its points lies on
        unobserved pixels or off the raster. 0 warns about any such point.

    Returns
    -------
    pd.DataFrame
        One row per block, in ``pattern.blocks`` order, with columns ``n``
        (number of points), the shares on ``unobserved`` (label -1),
        ``empty`` (label 0) and each compartment, and the shares
        ``in_support`` and ``outside_support``. Shares are NaN for a block
        without points.

    Raises
    ------
    ValueError
        If ``support`` names an unknown block or compartment or gives a block
        an empty support, or a threshold is not in [0, 1].

    Warns
    -----
    UserWarning
        If a block has more than ``max_unobserved_share`` of its points on
        unobserved pixels or off the raster, and if a block has more than
        ``max_outside_share`` of its points outside its support on observed
        pixels. At most one warning of each kind, listing all affected blocks.
    """
    for what, value in (
        ("max_outside_share", max_outside_share),
        ("max_unobserved_share", max_unobserved_share),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{what} must be in [0, 1], got {value!r}")
    allowed = _resolve_support(pattern, domain, support)
    labels = domain.label_at(pattern.xy)
    codes = sorted(domain.names)
    columns = ["unobserved", "empty", *(domain.names[k] for k in codes)]
    all_labels = [UNOBSERVED, 0, *codes]

    n_labels = max(all_labels) + 2  # labels -1 .. max, shifted to start at 0
    counts = np.bincount(
        pattern.point_block * n_labels + (labels - UNOBSERVED),
        minlength=len(pattern.blocks) * n_labels,
    ).reshape(len(pattern.blocks), n_labels)[:, [k - UNOBSERVED for k in all_labels]]
    n = counts.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = counts / n[:, None]  # NaN for blocks without points
    in_support = np.array(
        [shares[b, [all_labels.index(k) for k in sorted(allowed[b])]].sum() for b in range(len(n))]
    )
    in_support[n == 0] = np.nan

    report = pd.DataFrame(shares, index=pd.Index(pattern.blocks, name="block"), columns=columns)
    report.insert(0, "n", n)
    report["in_support"] = in_support
    report["outside_support"] = 1.0 - in_support
    _warn_alignment(report, counts[:, 0], allowed, domain, max_outside_share, max_unobserved_share)
    return report


# ----------------------------------------------------------------------
# Helpers


def _resolve_support(
    pattern: PointPattern, domain: Domain, support: Support | None
) -> list[frozenset[int]]:
    """Allowed labels of each block, indexed like ``pattern.blocks``."""
    everywhere = frozenset(domain.names)
    allowed = [everywhere] * len(pattern.blocks)
    if support is None:
        return allowed
    unknown = [b for b in support if b not in pattern.blocks]
    if unknown:
        raise ValueError(f"unknown blocks {unknown}; blocks are {list(pattern.blocks)}")
    code = {v: k for k, v in domain.names.items()}
    for block, comps in support.items():
        comps = [comps] if isinstance(comps, str) else list(comps)
        if not comps:
            raise ValueError(f"block {block!r} has an empty support")
        missing = [c for c in comps if c not in code]
        if missing:
            raise ValueError(
                f"unknown compartments {missing} for block {block!r}; "
                f"compartments are {list(domain.compartments)}"
            )
        allowed[pattern.blocks.index(block)] = frozenset(code[c] for c in comps)
    return allowed


def _allowed_table(allowed: list[frozenset[int]], domain: Domain) -> np.ndarray:
    """(n_blocks, n_labels) bool lookup; column ``k + 1`` is label ``k``."""
    n_labels = max(domain.names, default=0) + 2
    table = np.zeros((len(allowed), n_labels), dtype=bool)
    for b, labels in enumerate(allowed):
        table[b, [k - UNOBSERVED for k in labels]] = True
    return table


def _compartment_list(labels: frozenset[int], domain: Domain) -> str:
    names = [domain.names[k] for k in sorted(labels)]
    return ", ".join(names) if names else "(none)"


def _percent(share: float) -> str:
    """``share`` as a percentage with two decimals; never "0.00%" for a positive share."""
    return "<0.01%" if 0 < share < 0.00005 else f"{share:.2%}"


def _warn_alignment(
    report: pd.DataFrame,
    n_unobserved: np.ndarray,
    allowed: list[frozenset[int]],
    domain: Domain,
    max_outside_share: float,
    max_unobserved_share: float,
) -> None:
    """The two warnings of `check_alignment`, each at most once."""
    lines = [
        f"{_percent(row.unobserved)} of {block} points ({count}) lie outside the observed "
        "area (label -1)."
        for (block, row), count in zip(report.iterrows(), n_unobserved)
        if count > 0 and row.unobserved > max_unobserved_share
    ]
    if lines:
        warnings.warn(
            "\n".join(lines) + "\nPoints cannot occur where nothing was measured: the domain may "
            "be cropped too tightly, or origin / px_um may be wrong.",
            UserWarning,
            stacklevel=3,
        )

    observed_cols = ["empty", *(domain.names[k] for k in sorted(domain.names))]
    observed_labels = [0, *sorted(domain.names)]
    lines = []
    for b, (block, row) in enumerate(report.iterrows()):
        outside = [
            (col, row[col])
            for col, k in zip(observed_cols, observed_labels)
            if k not in allowed[b] and row[col] > 0
        ]
        share = sum(s for _, s in outside)
        if share > max_outside_share:
            breakdown = ", ".join(f"{col} {100 * s:.1f} %" for col, s in outside)
            lines.append(
                f"{share:.1%} of {block} points lie outside their support "
                f"{_compartment_list(allowed[b], domain)}: {breakdown}."
            )
    if lines:
        warnings.warn("\n".join(lines), UserWarning, stacklevel=3)
