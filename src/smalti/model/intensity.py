"""First-order intensity: the offset of the pseudolikelihood.

The conditional intensity of a marked Gibbs process is factored as
``lambda*(u, c) = lambda_c(u) * exp(S(u, c))``. The intensity ``lambda_c(u)``
enters the pseudolikelihood as a fixed input (an offset); only the
interaction ``S`` is estimated there. Every intensity implements the
`Intensity` protocol: a type vocabulary and ``log lambda_c`` at given
locations.

`HomogeneousIntensity` is fixed. The trainable `GroundMarkIntensity` (ground
intensity × mark distribution, fitted jointly with the interaction by a
`GibbsModel`) lives in `smalti.model.ground_mark`, since it needs torch, and
is exported lazily from `smalti.model`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from smalti.data.pattern import PointPattern, Vocab, _check_vocab, _normalise_vocab
from smalti.model.quadrature import Quadrature


@runtime_checkable
class Intensity(Protocol):
    """First-order intensity ``lambda_c(u)`` of every type.

    Attributes
    ----------
    vocab : tuple of (str, str)
        Types as ``(block, mark)`` pairs; the column order of `log_lambda`.
    """

    vocab: Vocab

    def log_lambda(self, xy: np.ndarray) -> np.ndarray:
        """(n, T) float64 ``log lambda_c(u)`` in log(points / µm²).

        ``xy`` is (n, 2) in µm; columns follow `vocab`.
        """
        ...


@dataclass(frozen=True, eq=False)
class HomogeneousIntensity:
    """Intensity constant in space, one value per type.

    ``log_lam`` is copied on construction and set read-only.

    Parameters
    ----------
    vocab : tuple of (str, str)
        Types as ``(block, mark)`` pairs, as in `PointPattern`.
    log_lam : np.ndarray
        (T,) float64 ``log lambda_c`` in log(points / µm²), finite.

    Raises
    ------
    ValueError
        If ``vocab`` is not a valid vocabulary or ``log_lam`` does not have
        shape (T,) with finite values.

    See Also
    --------
    HomogeneousIntensity.from_pattern : estimates ``lambda_c = n_c / |W_c|``.
    """

    vocab: Vocab
    log_lam: np.ndarray  # (T,) float64, log(points / µm²)

    def __post_init__(self) -> None:
        vocab = _normalise_vocab(self.vocab)
        _check_vocab(vocab)
        log_lam = np.array(self.log_lam, dtype=np.float64)
        if log_lam.shape != (len(vocab),):
            raise ValueError(f"log_lam must have shape ({len(vocab)},), got {log_lam.shape}")
        if not np.isfinite(log_lam).all():
            raise ValueError("log_lam contains non-finite values")
        log_lam.setflags(write=False)
        object.__setattr__(self, "vocab", vocab)
        object.__setattr__(self, "log_lam", log_lam)

    @classmethod
    def from_pattern(
        cls, pattern: PointPattern, quad: Quadrature, *, min_count: float = 0.5
    ) -> HomogeneousIntensity:
        """Estimate ``lambda_c = max(n_c, min_count) / |W_c|`` per type.

        ``n_c`` is the number of points of type ``c`` (weights are ignored, as
        in `PointPattern.counts`) and ``|W_c|`` the area of the support of
        the block of ``c`` in ``quad`` (`Quadrature.area`). Blocks are matched
        by name, so the block order of ``quad`` may differ from ``pattern``.

        ``pattern`` should be the fit part of a `smalti.pp.Split`: the
        intensity then describes the thinned process the pseudolikelihood is
        fitted on, and evaluating on another part adds ``Split.offset``.

        Parameters
        ----------
        pattern : PointPattern
            Points to count; gives the vocabulary.
        quad : Quadrature
            Gives the support area of every block.
        min_count : float
            Floor on ``n_c``, > 0, so that types without points keep a finite
            log intensity.

        Returns
        -------
        HomogeneousIntensity

        Raises
        ------
        ValueError
            If ``min_count`` is not finite and > 0, or a block of ``pattern``
            is missing from ``quad`` or has a support of area 0.
        """
        min_count = float(min_count)
        if not (math.isfinite(min_count) and min_count > 0):
            raise ValueError(f"min_count must be finite and > 0, got {min_count!r}")
        block_area = np.array([quad.area(b) for b in pattern.blocks], dtype=np.float64)
        empty = [b for b, a in zip(pattern.blocks, block_area) if a <= 0]
        if empty:
            raise ValueError(f"blocks {empty} have a support of area 0 in the quadrature")
        n_c = pattern.counts().to_numpy(dtype=np.float64)
        area_c = block_area[pattern.type_block]
        return cls(pattern.vocab, np.log(np.maximum(n_c, min_count) / area_c))

    @property
    def lam(self) -> np.ndarray:
        """(T,) ``lambda_c`` in points / µm²."""
        return np.exp(self.log_lam)

    def log_lambda(self, xy: np.ndarray) -> np.ndarray:
        """(n, T) ``log lambda_c`` at every location, columns in `vocab` order.

        The result is a read-only broadcast view of `log_lam` (every row is
        the same); copy it before writing.

        Raises
        ------
        ValueError
            If ``xy`` does not have shape (n, 2) or has non-finite values.
        """
        xy = np.asarray(xy, dtype=np.float64)
        if xy.size == 0:
            xy = xy.reshape(0, 2)
        if xy.ndim != 2 or xy.shape[1] != 2:
            raise ValueError(f"xy must have shape (n, 2), got {xy.shape}")
        if not np.isfinite(xy).all():
            raise ValueError("xy contains non-finite values")
        return np.broadcast_to(self.log_lam, (len(xy), len(self.vocab)))

    def __repr__(self) -> str:
        per_block: dict[str, float] = {}
        for (b, _), lam in zip(self.vocab, self.lam):
            per_block[b] = per_block.get(b, 0.0) + lam * 1e6  # per mm²
        sums = ", ".join(f"{b}: {v:,.0f} /mm²" for b, v in per_block.items())
        n = len(self.vocab)
        return f"HomogeneousIntensity({n} type{'' if n == 1 else 's'}; {sums})"
