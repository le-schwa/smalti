"""Support of each block: which domain labels its points may lie on.

Shared by `smalti.pp.check` and `smalti.model.quadrature`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from smalti.data.domain import Domain

Support = Mapping[str, str | Sequence[str]]

UNOBSERVED = -1


def resolve_support(
    blocks: Sequence[str], domain: Domain, support: Support | None
) -> list[frozenset[int]]:
    """Allowed labels of each block, indexed like ``blocks``.

    A block not in ``support``, or ``support=None``, may lie in every
    compartment (any label >= 1).

    Raises
    ------
    ValueError
        If ``support`` names an unknown block or compartment, or gives a block
        an empty support.
    """
    blocks = list(blocks)
    everywhere = frozenset(domain.names)
    allowed = [everywhere] * len(blocks)
    if support is None:
        return allowed
    unknown = [b for b in support if b not in blocks]
    if unknown:
        raise ValueError(f"unknown blocks {unknown}; blocks are {blocks}")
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
        allowed[blocks.index(block)] = frozenset(code[c] for c in comps)
    return allowed


def allowed_table(allowed: list[frozenset[int]], domain: Domain) -> np.ndarray:
    """(n_blocks, n_labels) bool lookup; column ``k + 1`` is label ``k``."""
    n_labels = max(domain.names, default=0) + 2
    table = np.zeros((len(allowed), n_labels), dtype=bool)
    for b, labels in enumerate(allowed):
        table[b, [k - UNOBSERVED for k in labels]] = True
    return table
