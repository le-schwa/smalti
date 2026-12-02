"""Training loop: Adam on a loss, with early stopping on a validation loss.

The loss is either one tensor or a dict of named terms (`loss_terms`); for
the latter `fit` weights the terms, ramps the weight of ``"pnll"`` in with a
`Ramp` and logs every term.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

Loss = Callable[[], Tensor]
LossTerms = Callable[[], "Tensor | Mapping[str, Tensor]"]


@dataclass(frozen=True)
class Ramp:
    """Weight of the PNLL over the epochs: 0 in a warm-up, then a linear ramp.

    ``alpha(e) = 0`` for ``e < warmup``, ``weight * (e - warmup) / ramp``
    during the ramp and ``weight`` from ``warmup + ramp`` on; ``ramp = 0`` jumps to
    ``weight`` at ``warmup``. During the warm-up only the other loss terms
    train (for a latent field: the autoencoder).

    Parameters
    ----------
    warmup : int
        Epochs with weight 0, >= 0.
    ramp : int
        Epochs of the linear ramp, >= 0.
    weight : float
        Final weight, finite and >= 0.
    """

    warmup: int
    ramp: int
    weight: float = 1.0

    def __post_init__(self) -> None:
        for name in ("warmup", "ramp"):
            v = getattr(self, name)
            if int(v) != v or v < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {v!r}")
        if not (math.isfinite(self.weight) and self.weight >= 0):
            raise ValueError(f"weight must be finite and >= 0, got {self.weight!r}")

    @property
    def ready(self) -> int:
        """First epoch at full weight, ``warmup + ramp``."""
        return int(self.warmup + self.ramp)

    def __call__(self, epoch: int) -> float:
        if epoch < self.warmup:
            return 0.0
        if self.ramp <= 0:
            return float(self.weight)
        frac = (epoch - self.warmup) / self.ramp
        return float(self.weight) * min(max(frac, 0.0), 1.0)


def fit(
    model: nn.Module,
    loss_fit: LossTerms,
    loss_val: Loss | None = None,
    *,
    lr: float = 0.01,
    epochs: int = 500,
    grad_clip: float | None = 5.0,
    weight_decay: float = 0.0,
    weight_decay_latent: float = 0.0,
    restore_best: bool = True,
    log_every: int = 0,
    weights: Mapping[str, float] | None = None,
    pp_weight: Callable[[int], float] | None = None,
    select_from: int = 0,
) -> pd.DataFrame:
    """Minimise ``loss_fit`` with Adam, tracking ``loss_val`` for early stopping.

    Every epoch takes one Adam step on ``loss_fit``, with the gradient norm
    capped at ``grad_clip``. Every ``max(epochs // 100, 1)`` epochs and in the
    last one, the trace records ``nll_fit`` and ``nll_val``, both at the
    parameters *before* that epoch's step: row ``e`` describes the model after
    ``e`` steps, and ``epochs`` steps are taken in total.

    Early stopping: the parameters with the smallest recorded ``nll_val`` are
    kept and, with ``restore_best``, loaded back at the end. The interaction
    weights are free and many (``K * T * (T + 1) / 2``); the validation loss
    stops the fit before poorly determined weights drift far from 0.
    ``weight_decay`` is Adam's L2 penalty on all parameters (0 by default, as
    in the workshop paper, Schwarzmeier & Müller, 2026). Only recorded epochs ``>= select_from`` can be
    selected; with ``select_from`` past every recorded epoch, or without
    ``loss_val``, the model keeps its last parameters.

    Named loss terms: ``loss_fit`` may return a dict of 0-dim tensors with a
    ``"pnll"`` entry, e.g. ``lambda: loss_terms(model, design_fit)``. The
    loss of epoch ``e`` is then ``alpha(e) * pnll + sum_k weights[k] *
    term_k`` over the other entries, with ``alpha = pp_weight`` (a `Ramp`;
    1 if None) and ``weights`` (1 for a name not given; usually
    ``model.loss_weights``). Every term is recorded unweighted, plus
    ``alpha`` and the weighted total ``loss``. For a latent field select
    only from the end of the ramp on (``select_from = ramp.ready``): before
    it the PNLL is not, or not fully, trained.

    Parameters
    ----------
    model : nn.Module
        Model whose parameters are fitted, in place.
    loss_fit : callable
        No-argument function returning the scalar training loss, e.g.
        ``lambda: pseudo_nll(model, design_fit)``; with a `GibbsModel`,
        ``lambda: pseudo_nll(model, design_fit) + model.penalty() /
        design_fit.n_points``, since `pseudo_nll` (per point) does not include
        the penalties (on the scale of the summed pseudolikelihood). Or a dict of named
        terms with ``"pnll"`` (see above).
    loss_val : callable, optional
        No-argument function returning the scalar validation loss; evaluated
        without gradient and in eval mode (a latent field at its posterior
        mean). Usually the data term only, without penalties.
    lr : float
        Adam learning rate, > 0.
    epochs : int
        Number of steps, >= 0.
    grad_clip : float or None
        Cap on the total gradient norm, > 0; None disables it. It guards
        against single oversized steps that would push ``exp(S)`` into
        overflow over the whole quadrature.
    weight_decay : float
        L2 penalty on the parameters, >= 0 (with ``weight_decay_latent`` > 0:
        on all parameters outside the latent field).
    weight_decay_latent : float
        L2 penalty on the parameters of the `Latent` terms of the model
        (encoder, decoder, ground and mark nets of the field), >= 0. 0
        (default): one parameter group with ``weight_decay``, as before.
        Otherwise Adam gets two groups: the latent parameters with
        ``weight_decay_latent`` and all others with ``weight_decay``.
    restore_best : bool
        Load the parameters of the best validation epoch at the end; without
        ``loss_val`` the model keeps its last parameters.
    log_every : int
        Print a line every ``log_every`` epochs; 0 prints nothing.
    weights : mapping of str to float, optional
        Weights of the named terms other than ``"pnll"``, finite and >= 0.
    pp_weight : callable, optional
        ``epoch -> alpha``, the weight of ``"pnll"``; a `Ramp`. Needs named
        terms.
    select_from : int
        First epoch early stopping may select, >= 0.

    Returns
    -------
    pd.DataFrame
        One row per recorded epoch: ``epoch``, ``nll_fit`` (a single loss)
        or ``alpha``, ``loss`` and one column per term (named terms), and,
        with ``loss_val``, ``nll_val`` and ``best`` (True in the selected
        epoch; nowhere if none was selectable).

    Raises
    ------
    ValueError
        If an argument is out of range, ``model`` has no parameters, or named
        terms lack ``"pnll"``.
    TypeError
        If ``pp_weight`` is given and ``loss_fit`` returns a single tensor.
    """
    if int(epochs) != epochs or epochs < 0:
        raise ValueError(f"epochs must be an integer >= 0, got {epochs!r}")
    epochs = int(epochs)
    if not (math.isfinite(lr) and lr > 0):
        raise ValueError(f"lr must be finite and > 0, got {lr!r}")
    if not (math.isfinite(weight_decay) and weight_decay >= 0):
        raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay!r}")
    if not (math.isfinite(weight_decay_latent) and weight_decay_latent >= 0):
        raise ValueError(
            f"weight_decay_latent must be finite and >= 0, got {weight_decay_latent!r}"
        )
    if grad_clip is not None and not (math.isfinite(grad_clip) and grad_clip > 0):
        raise ValueError(f"grad_clip must be None or finite and > 0, got {grad_clip!r}")
    if int(log_every) != log_every or log_every < 0:
        raise ValueError(f"log_every must be an integer >= 0, got {log_every!r}")
    if int(select_from) != select_from or select_from < 0:
        raise ValueError(f"select_from must be an integer >= 0, got {select_from!r}")
    weights = dict(weights or {})
    for name, w in weights.items():
        if not (math.isfinite(w) and w >= 0):
            raise ValueError(f"weight of {name!r} must be finite and >= 0, got {w!r}")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")

    if weight_decay_latent > 0:
        latent, rest = parameter_groups(model)
        if not latent:
            raise ValueError("weight_decay_latent needs a model with a Latent term")
        opt = torch.optim.Adam(
            [{"params": rest, "weight_decay": weight_decay},
             {"params": latent, "weight_decay": weight_decay_latent}],
            lr=lr,
        )  # fmt: skip
    else:
        opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    every = max(epochs // 100, 1)
    rows: list[dict[str, float]] = []
    best, best_epoch, best_state = np.inf, None, None
    for epoch in range(epochs + 1):
        last = epoch == epochs
        record = epoch % every == 0 or last or (log_every and epoch % log_every == 0)
        model.train()
        if last:  # no step follows: the loss needs no gradient
            with torch.no_grad():
                loss, terms = _combine(loss_fit(), epoch, weights, pp_weight)
        else:
            opt.zero_grad()
            loss, terms = _combine(loss_fit(), epoch, weights, pp_weight)
            loss.backward()
        if record:
            row = {"epoch": epoch}
            if terms is None:
                row["nll_fit"] = float(loss.detach())
            else:
                row["alpha"] = 1.0 if pp_weight is None else float(pp_weight(epoch))
                row["loss"] = float(loss.detach())
                row.update({k: float(v.detach()) for k, v in terms.items()})
            if loss_val is not None:
                model.eval()
                with torch.no_grad():
                    row["nll_val"] = float(loss_val())
                if epoch >= select_from and row["nll_val"] < best:
                    best, best_epoch = row["nll_val"], epoch
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            rows.append(row)
            if log_every and (epoch % log_every == 0 or last):
                print(
                    f"epoch {epoch:5d}  "
                    + "  ".join(f"{k}={v:.5f}" for k, v in row.items() if k != "epoch"),
                    flush=True,
                )
        if not last:
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()

    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    trace = pd.DataFrame(rows)
    if loss_val is not None:
        trace["best"] = trace.epoch == best_epoch
    return trace


def parameter_groups(model: nn.Module) -> tuple[list[Tensor], list[Tensor]]:
    """``(latent, rest)``: the trainable parameters of the `Latent` terms and all others.

    Every trainable parameter of ``model`` is in exactly one of the two lists,
    in the order of ``model.parameters()``.
    """
    from smalti.model.latent import Latent

    in_latent = {id(p) for m in model.modules() if isinstance(m, Latent) for p in m.parameters()}
    params = [p for p in model.parameters() if p.requires_grad]
    return [p for p in params if id(p) in in_latent], [p for p in params if id(p) not in in_latent]


def _combine(
    out, epoch: int, weights: dict[str, float], pp_weight: Callable[[int], float] | None
) -> tuple[Tensor, dict[str, Tensor] | None]:
    """``(loss, terms)``: the loss to minimise and the named terms (None for a tensor)."""
    if isinstance(out, Tensor):
        if pp_weight is not None:
            raise TypeError("pp_weight needs named loss terms (a dict with 'pnll')")
        return out, None
    terms = dict(out)
    if "pnll" not in terms:
        raise ValueError(f"named loss terms must contain 'pnll', got {list(terms)}")
    alpha = 1.0 if pp_weight is None else float(pp_weight(epoch))
    loss = alpha * terms["pnll"]
    for name, value in terms.items():
        if name != "pnll":
            loss = loss + weights.get(name, 1.0) * value
    return loss, terms
