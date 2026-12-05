"""Where the time of a training step goes: the reference fits of ``fit_regression.py``.

For the latent and the Region fit (Ntekas, R = 90 µm; latent with
``trend_scale_um=150``):

1. the whole step as ``smalti.model.fit`` takes it (loss, backward, gradient
   clipping, Adam step) and the validation PNLL, median of 5 after 2 warm-up
   steps;
2. every part on its own, forward and backward (a backward with a random
   upstream gradient of the part's output shape, on detached inputs), median
   of 5: the latent networks (encoder, private encoder, mark and ground nets,
   decoder), the ground x mark intensity at the nodes (nets + softmax), the
   trend smoothing (`TrendSmoother.smooth` + reading the points), the
   interaction on the neighbour sums of points and nodes, hard core and the
   rest of the PNLL, every loss term, the optimizer step.

Times with 1 torch thread and with the default number. Sizes and the peak
memory are printed too.

    uv run python benchmarks/profile_fit.py --threads 1 0     # 0 = default
"""

from __future__ import annotations

import argparse
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fit_regression as F


def timed(fn, reps: int = 5, warm: int = 1) -> float:
    for _ in range(warm):
        fn()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def fwd_bwd(make, reps: int = 5) -> tuple[float, float]:
    """Median forward and backward time of ``make()`` -> output tensor(s)."""

    def fwd():
        return make()

    def both():
        out = make()
        outs = out if isinstance(out, tuple) else (out,)
        outs = [o for o in outs if o.requires_grad]
        grads = [torch.randn_like(o).nan_to_num(0) for o in outs]
        masked = [torch.where(torch.isfinite(o), o, torch.zeros_like(o)) for o in outs]
        torch.autograd.backward(masked, grads)

    t_f = timed(lambda: fwd(), reps)
    t_fb = timed(both, reps)
    return t_f, max(t_fb - t_f, 0.0)


def step_times(sm, kind: str) -> dict:
    from smalti.model.likelihood import loss_terms, pseudo_nll

    model = sm.model
    d_fit, d_val = sm.design("fit"), sm.design("val")
    weights = model.loss_weights
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.01)

    def loss():
        if kind == "latent":
            terms = loss_terms(model, d_fit)
            return terms["pnll"] + sum(weights.get(k, 1.0) * v for k, v in terms.items()
                                       if k != "pnll")  # fmt: skip
        return pseudo_nll(model, d_fit) + model.penalty() / d_fit.n_points

    res = {}
    model.train()
    res["loss forward"] = timed(lambda: loss())

    def fb():
        opt.zero_grad()
        loss().backward()

    res["loss forward + backward"] = timed(fb)
    fb()

    def step():
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()

    res["clip + Adam step"] = timed(step)

    def val():
        model.eval()
        with torch.no_grad():
            pseudo_nll(model, d_val)
        model.train()

    res["validation PNLL"] = timed(val)
    return res


def parts(sm, kind: str) -> dict:
    """Forward / backward of every part on its own."""
    from smalti.model.likelihood import _scatter

    model = sm.model
    gm = model.intensity
    d = sm.design("fit")
    inter = model.interaction
    out = {}
    dtype = next(inter.parameters()).dtype  # float32 for the interaction
    nb_p, nb_q = d.nb_pts_values.to(dtype), d.nb_quad_values.to(dtype)
    out["interaction (points + nodes)"] = fwd_bwd(lambda: (inter(nb_p), inter(nb_q)))

    def pnll_rest():
        s_p = inter(nb_p).detach().requires_grad_()
        s_q = inter(nb_q).detach().requires_grad_()
        lam_q = torch.zeros(d.n_nodes, d.n_types, dtype=torch.float64, requires_grad=True)

        def make():
            a = _scatter(s_p, d.nb_pts_active, d.n_points, d.n_types)
            b = _scatter(s_q, d.nb_quad_active, d.n_nodes, d.n_types)
            if d.has_hard_core:
                a = a - d.hc_penalty * d.hc_pts[:, d.type_block].to(a.dtype)
                b = b - d.hc_penalty * d.hc_quad[:, d.type_block].to(b.dtype)
            e = torch.where(d.support, torch.clamp(lam_q + b.double(), max=30.0), -torch.inf)
            return a.gather(1, d.mark[:, None]).double().sum() - torch.exp(e).sum()

        return make

    out["scatter + hard core + integral"] = fwd_bwd(pnll_rest())
    model.train()
    if gm._smoother is None:
        grid = {k: torch.cat([d.inputs_pts[k], d.inputs_quad[k]]) for k in d.inputs_pts}
        out["intensity: terms + softmax (points + nodes)"] = fwd_bwd(
            lambda: gm._raw_log_lambda(grid)
        )
    else:
        out["intensity: terms + softmax (all nodes)"] = fwd_bwd(
            lambda: gm._raw_log_lambda(gm._grid_inputs)
        )
        raw = gm._raw_log_lambda(gm._grid_inputs).detach().requires_grad_()
        both = {k: torch.cat([d.inputs_pts[k], d.inputs_quad[k]]) for k in d.inputs_pts}
        sm_ = gm._smoother
        out["trend smoothing (smooth)"] = fwd_bwd(lambda: sm_.smooth(raw))
        smoothed = sm_.smooth(raw).detach().requires_grad_()
        out["trend smoothing (read points + nodes)"] = fwd_bwd(
            lambda: sm_.read(smoothed, both["trend_cell"], both["trend_w"], both["region"])
        )
    lat = [t for t in gm.terms if type(t).__name__ == "Latent"]
    if lat:
        L = lat[0]
        out["latent: encode (shared + private)"] = fwd_bwd(lambda: L.encode())
        mu, logvar = (t.detach().requires_grad_() for t in L.encode())
        z = L.draw(mu, logvar).detach().requires_grad_()
        out["latent: ground net"] = fwd_bwd(lambda: L.ground(z[:, : L.latent_dim]))
        out["latent: mark nets"] = fwd_bwd(lambda: L.mark_logits(z))
        out["loss: recon (decoder)"] = fwd_bwd(lambda: L.reconstruction(z))
        out["loss: kl"] = fwd_bwd(lambda: L.kl_divergence(mu, logvar))
        from smalti.model.latent import dirichlet_energy

        out["loss: smooth_z"] = fwd_bwd(lambda: dirichlet_energy(mu, L.edge_i, L.edge_j))
        lq = torch.randn(d.n_nodes, d.n_types, dtype=torch.float64, requires_grad=True)
        out["loss: smooth_lambda"] = fwd_bwd(
            lambda: dirichlet_energy(lq, L.edge_i, L.edge_j, mask=d.support)
        )
        if L.mark_ce_weight > 0:
            from smalti.model.latent import mark_cross_entropy

            lp = torch.randn(d.n_points, d.n_types, dtype=torch.float64, requires_grad=True)
            out["loss: mark_ce"] = fwd_bwd(lambda: mark_cross_entropy(lp, d.mark, None))
    return out


def sizes(sm) -> dict:
    d = sm.design("fit")
    n_params = sum(p.numel() for p in sm.model.parameters())
    gm = sm.model.intensity
    out = {"nodes": d.n_nodes, "fit points": d.n_points, "types": d.n_types,
           "neighbour sums at points": tuple(d.nb_pts_values.shape),
           "neighbour sums at nodes": tuple(d.nb_quad_values.shape),
           "parameters": n_params}  # fmt: skip
    if gm._smoother is not None:
        out["smoothing raster"] = gm._smoother.shape
        out["smoothing padded"] = getattr(gm._smoother, "_padded", None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 0])
    ap.add_argument("--kinds", nargs="+", default=list(F.KINDS))
    args = ap.parse_args()
    default = torch.get_num_threads()
    for kind in args.kinds:
        sm = F.build(kind)
        print(f"\n== {kind}: {sizes(sm)}")
        for n in args.threads:
            torch.set_num_threads(n or default)
            print(f"-- {torch.get_num_threads()} threads")
            for k, v in step_times(sm, kind).items():
                print(f"   {k:45s} {v * 1e3:8.1f} ms")
            for k, (f, b) in parts(sm, kind).items():
                print(f"   {k:45s} fwd {f * 1e3:7.1f} ms  bwd {b * 1e3:7.1f} ms")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS
    print(f"\npeak memory {peak:.2f} GB")


if __name__ == "__main__":
    main()
