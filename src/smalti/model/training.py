"""Training loop: Adam on a loss, with early stopping on a validation loss."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

Loss = Callable[[], Tensor]


def fit(
    model: nn.Module,
    loss_fit: Loss,
    loss_val: Loss | None = None,
    *,
    lr: float = 0.01,
    epochs: int = 500,
    grad_clip: float | None = 5.0,
    weight_decay: float = 0.0,
    restore_best: bool = True,
    log_every: int = 0,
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
    in the reference fits).

    Parameters
    ----------
    model : nn.Module
        Model whose parameters are fitted, in place.
    loss_fit : callable
        No-argument function returning the scalar training loss, e.g.
        ``lambda: pseudo_nll(model, design_fit)``; with a `GibbsModel`,
        ``lambda: pseudo_nll(model, design_fit) + model.penalty()``, since
        `pseudo_nll` does not include the penalties.
    loss_val : callable, optional
        No-argument function returning the scalar validation loss; evaluated
        without gradient. Usually the data term only, without penalties.
    lr : float
        Adam learning rate, > 0.
    epochs : int
        Number of steps, >= 0.
    grad_clip : float or None
        Cap on the total gradient norm, > 0; None disables it. It guards
        against single oversized steps that would push ``exp(S)`` into
        overflow over the whole quadrature.
    weight_decay : float
        L2 penalty on the parameters, >= 0.
    restore_best : bool
        Load the parameters of the best validation epoch at the end; without
        ``loss_val`` the model keeps its last parameters.
    log_every : int
        Print a line every ``log_every`` epochs; 0 prints nothing.

    Returns
    -------
    pd.DataFrame
        One row per recorded epoch: ``epoch``, ``nll_fit`` and, with
        ``loss_val``, ``nll_val`` and ``best`` (True in the selected epoch).

    Raises
    ------
    ValueError
        If an argument is out of range or ``model`` has no parameters.
    """
    if int(epochs) != epochs or epochs < 0:
        raise ValueError(f"epochs must be an integer >= 0, got {epochs!r}")
    epochs = int(epochs)
    if not (math.isfinite(lr) and lr > 0):
        raise ValueError(f"lr must be finite and > 0, got {lr!r}")
    if not (math.isfinite(weight_decay) and weight_decay >= 0):
        raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay!r}")
    if grad_clip is not None and not (math.isfinite(grad_clip) and grad_clip > 0):
        raise ValueError(f"grad_clip must be None or finite and > 0, got {grad_clip!r}")
    if int(log_every) != log_every or log_every < 0:
        raise ValueError(f"log_every must be an integer >= 0, got {log_every!r}")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("model has no trainable parameters")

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
                loss = loss_fit()
        else:
            opt.zero_grad()
            loss = loss_fit()
            loss.backward()
        if record:
            row = {"epoch": epoch, "nll_fit": float(loss.detach())}
            if loss_val is not None:
                model.eval()
                with torch.no_grad():
                    row["nll_val"] = float(loss_val())
                if row["nll_val"] < best:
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
