"""Latent-field term: encoder -> latent field z at the nodes -> ground and mark nets.

The core of the SI-VAE intensity (Sturm, Bensalem & Sbalzarini, ICLR 2026),
as used in the workshop paper (Schwarzmeier & Müller, 2026): an encoder maps the covariate channels ``X`` at the
quadrature nodes to a Gaussian posterior ``N(mu, sigma^2)`` per node, a
latent field ``z`` is drawn from it, and two networks read ``z`` only:

    g(u)   = ground_net(z(u))
    m_c(u) = mark_net(z(u))_c

Both network heads start at zero, so a fresh `Latent` adds nothing and the
start identity of `GroundMarkIntensity` holds for any encoder weights. A
point uses ``z`` of its nearest node, and within one evaluation points and
nodes see the same draw (`GroundMarkIntensity` is evaluated once on the points
and nodes together, see `smalti.model.likelihood.pseudo_nll`).

Besides ``(g, m)`` the term returns four named loss terms per evaluation
(`Latent.loss_terms`), always active: the reconstruction of ``X`` by a
decoder, the KL divergence of the posterior from ``N(0, I)``, the Dirichlet
energy of ``mu`` over grid-adjacent nodes, and that of ``log lambda_c``.
Optional: a class-balanced mark cross-entropy (``mark_ce_weight``) and
private latent dimensions per block (``private_dims``). Their weights are
`Latent.loss_weights`; `smalti.model.training.fit` applies them. The mass
calibration concerns the whole intensity and is an option of
`GroundMarkIntensity` (``calib_weight``).

Not implemented: residual fields and a latent interaction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn

from smalti.model.ground_mark import GroundMarkIntensity, Inputs, Term, TermShape
from smalti.model.quadrature import Quadrature

if TYPE_CHECKING:
    from smalti.model.likelihood import GibbsDesign
    from smalti.pp.covariates import Covariates

DEFAULT_WEIGHTS = {"recon": 1.0, "kl": 0.1, "smooth_z": 1.0, "smooth_lambda": 10.0}


class _Default(float):
    """A default value that can be told apart from the same value passed explicitly."""

    def __repr__(self) -> str:
        return f"{float(self):g}"


#: Default of ``Latent(recon_channels=...)``: reconstruction weight ``9 / F``
#: (9 is the number of channels of the earlier encoder input, on which the
#: weight 1 was chosen)
RECON_CHANNELS = _Default(9.0)


# ----------------------------------------------------------------------
# Building blocks


def _mlp(n_in: int, hidden: Sequence[int], n_out: int) -> nn.Sequential:
    """Linear + Tanh per hidden layer, last layer linear."""
    layers: list[nn.Module] = []
    width = n_in
    for h in hidden:
        layers += [nn.Linear(width, h), nn.Tanh()]
        width = h
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


class SineLayer(nn.Module):
    """``sin(w0 * (W x + b))`` with the SIREN initialisation.

    The first layer draws from ``U(-1/n_in, 1/n_in)``, deeper layers from
    ``U(-sqrt(6/n_in)/w0, sqrt(6/n_in)/w0)`` (Sitzmann et al. 2020).
    """

    def __init__(self, n_in: int, n_out: int, w0: float, is_first: bool) -> None:
        super().__init__()
        self.w0 = float(w0)
        self.linear = nn.Linear(n_in, n_out)
        bound = 1.0 / n_in if is_first else math.sqrt(6.0 / n_in) / self.w0
        with torch.no_grad():
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        return torch.sin(self.w0 * self.linear(x))


def _head_net(
    n_in: int, hidden: Sequence[int], n_out: int, *, siren_w0: float | None
) -> nn.Sequential:
    """Hidden layers (tanh, or SIREN with ``siren_w0``) and a zero-initialised linear head.

    The head starts at zero, so the net starts at whatever fixed offset the
    caller adds.
    """
    layers: list[nn.Module] = []
    width = n_in
    for k, h in enumerate(hidden):
        if siren_w0 is None:
            layers += [nn.Linear(width, h), nn.Tanh()]
        else:
            layers.append(SineLayer(width, h, siren_w0, is_first=k == 0))
        width = h
    head = nn.Linear(width, n_out)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    return nn.Sequential(*layers, head)


def grid_adjacency(quad: Quadrature) -> tuple[np.ndarray, np.ndarray]:
    """4-neighbour pairs of the quadrature nodes.

    Two nodes are adjacent if they are horizontal or vertical neighbours on
    the node grid (``spacing_um`` apart). A smalti quadrature has nodes on the
    support only, so the edges are those between support nodes.

    Returns
    -------
    i0, i1 : np.ndarray
        (E,) int64 node indices, every edge once: first the horizontal pairs,
        then the vertical ones.

    Raises
    ------
    ValueError
        If the nodes do not lie on a grid of ``quad.spacing_um``.
    """
    xy = np.asarray(quad.xy, dtype=np.float64)
    if len(xy) == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    k = (xy - xy.min(axis=0)) / quad.spacing_um
    if not np.allclose(k, np.rint(k), atol=1e-6):
        raise ValueError("the quadrature nodes do not lie on a grid of spacing_um")
    k = np.rint(k).astype(np.int64)
    width = int(k[:, 1].max()) + 2
    key = k[:, 0] * width + k[:, 1]
    order = np.argsort(key)
    sorted_key = key[order]
    out0, out1 = [], []
    for shift in (width, 1):  # x + 1 (horizontal), then y + 1 (vertical)
        pos = np.searchsorted(sorted_key, key + shift)
        pos = np.minimum(pos, len(key) - 1)
        hit = sorted_key[pos] == key + shift
        out0.append(np.flatnonzero(hit))
        out1.append(order[pos[hit]])
    return np.concatenate(out0).astype(np.int64), np.concatenate(out1).astype(np.int64)


def dirichlet_energy(values: Tensor, i0: Tensor, i1: Tensor, mask: Tensor | None = None) -> Tensor:
    """Mean squared difference of ``values`` (M, C) over the edges ``(i0, i1)``.

    The mean runs over edges and columns.
    With ``mask`` (M, C) bool it runs only over the (edge, column) pairs where
    the column is True at both ends; other entries of ``values`` may be
    non-finite and get a zero gradient. 0 without any such pair.
    """
    if mask is None:
        if i0.numel() == 0:
            return values.new_zeros(())
        return ((values[i0] - values[i1]) ** 2).mean()
    both = mask[i0] & mask[i1]
    n = both.sum()
    if n == 0:
        return values.new_zeros(())
    safe = torch.where(mask, values, torch.zeros_like(values))
    diff = torch.where(both, safe[i0] - safe[i1], torch.zeros((), dtype=values.dtype))
    return (diff**2).sum() / n


def class_weights(mark: Tensor, type_block: Tensor, n_types: int) -> Tensor:
    """(T,) per-type weights ``1 / n_c``, normalised to mean 1 over the points of each block.

    Within each block the weights are rescaled so that their average over the block's
    points is 1, so every type of a block carries the same total weight and
    the two blocks are balanced separately. A type without points gets 0.

    Parameters
    ----------
    mark : Tensor
        (n,) int64 types of the points.
    type_block : Tensor
        (T,) int64 block of every type.
    n_types : int
        T.
    """
    counts = torch.bincount(mark, minlength=n_types).double()
    inv = torch.where(counts > 0, 1.0 / counts.clamp(min=1.0), torch.zeros_like(counts))
    n_blocks = int(type_block.max()) + 1 if type_block.numel() else 0
    per_block_n = counts.new_zeros(n_blocks).index_add(0, type_block, counts)
    per_block_w = counts.new_zeros(n_blocks).index_add(0, type_block, inv * counts)
    mean_w = per_block_w / per_block_n.clamp(min=1.0)
    return inv / mean_w[type_block].clamp(min=1e-12)


def mark_cross_entropy(log_lam_pts: Tensor, mark: Tensor, weight: Tensor | None = None) -> Tensor:
    """Mean cross-entropy of the observed types under the mark distribution at the points.

    ``-log p_{c_i}(x_i)`` with ``p_c(u) = lambda_c(u) / sum_{c'} lambda_c'(u)``
    over the types allowed at ``u`` (the masked softmax of
    `GroundMarkIntensity`), averaged over the points, each weighted by
    ``weight[c_i]`` if given (``(ce * w).mean()``, not divided by the sum of
    the weights).

    Parameters
    ----------
    log_lam_pts : Tensor
        (n, T) ``log lambda_c`` at the points, ``-inf`` where a type is not
        allowed.
    mark : Tensor
        (n,) int64 observed types.
    weight : Tensor, optional
        (T,) per-type weights (`class_weights`).
    """
    log_p = log_lam_pts - torch.logsumexp(log_lam_pts, dim=1, keepdim=True)
    ce = -log_p.gather(1, mark[:, None]).squeeze(1)
    if weight is not None:
        ce = ce * weight.to(ce.dtype)[mark]
    return ce.mean()


# ----------------------------------------------------------------------
# The term


class Latent(Term):
    """Latent field ``z`` from an encoder on covariates; ``g`` and ``m`` are nets on ``z``.

    Encoder: ``h = trunk(X)``, ``mu = mu_head(h)``,
    ``logvar = logvar_head(h)``, with ``trunk`` the MLP of `hidden` (tanh)
    ending in a linear layer of width ``hidden[-1]`` and ``logvar_head``
    zero-initialised (unit variance at the start). The decoder is the MLP
    ``latent_dim -> hidden -> F``.

    Private dimensions (``private_dims = {block: P_b}``): every listed block
    gets its own
    encoder trunk (the MLP of `private_hidden`, reading ``X`` directly) with
    its own ``mu`` and ``logvar`` heads (``logvar`` zero-initialised), which
    append ``P_b`` columns to ``z``; ``z`` has ``D + P`` columns, ``P = sum_b
    P_b``, the shared ones first, then the private ones in the order of
    ``private_dims``. The ground net and the decoder read the shared part
    only. The mark net is split: the types of every listed block get their own net reading the shared part
    and that block's private columns, the types of all other blocks share
    one net on the shared part. A gradient of one block's marks therefore
    never reaches another block's private columns. The KL term and
    ``smooth_z`` run over all ``D + P`` columns.

    Sampling: in training mode ``z = mu + eps * sigma /
    sqrt(S)``, ``eps ~ N(0, I)``, ``S = mc_samples`` (the average of S draws,
    as variance reduction); in eval mode ``z = mu``, the posterior mean. One
    draw per forward call, for all nodes at once; a location reads ``z`` of
    its node (input ``"node"``, the nearest node of the covariates'
    quadrature).

    The ground net (tanh, `ground_hidden`) gives ``g = ground_net(z)``, the
    mark net (`mark_hidden`; tanh by default, SIREN with ``mark_siren_w0``)
    gives ``m = mark_net(z)``; both heads are zero-initialised. Tanh is the
    default of the mark net: on the Ntekas data, tanh in the mark net
    improved the test PNLL over a SIREN (Sitzmann et al., 2020) of matched
    capacity by 0.029 +- 0.013 over three seeds and on a second section. A
    SIREN with ``w0 = 5`` is the mark net of the workshop paper (Schwarzmeier & Müller, 2026)
    and of the poster model; `smalti.Smalti` uses tanh by default.
    `GroundMarkIntensity` adds them to its own base and prior:

        log lambda_c(u) = base[r(u)] + g(u) + log softmax_allowed(log pi_c + m_c(u)).

    The base is per region and the softmax runs over the types allowed at
    ``u``, so the start identity is exact per region.

    Mark cross-entropy (``mark_ce_weight > 0``): `mark_cross_entropy` of the
    observed types at the points of the design `loss_terms` is called with
    (the fit part), under the mark distribution of the same evaluation (the
    same draw as the PNLL), optionally weighted by `class_weights` of those
    points (``class_balanced``). The distribution is that of the intensity:
    the masked softmax over the types allowed at the point, and with further
    terms (a `Region`) their ``m`` is part of it. With `Latent` as the only
    term the logits are ``log pi_c + m_c`` restricted to the allowed types.

    Loss terms (`loss_terms`, per evaluation, on the draw of the last forward
    call):

    - ``recon``: ``mean_nodes sum_features (decoder(z) - X)^2``;
    - ``kl``: ``mean_nodes sum_dims KL(N(mu, sigma^2 / S) || N(0, 1))``, with the
      same effective variance as the draw, so the bound stays a bound;
    - ``smooth_z``: `dirichlet_energy` of ``mu`` over grid-adjacent nodes;
    - ``smooth_lambda``: `dirichlet_energy` of ``log lambda_c`` at the nodes,
      only over the (edge, type) pairs where the type is allowed at both
      nodes (elsewhere ``log lambda_c`` is ``-inf``);
    - ``mark_ce`` (only with ``mark_ce_weight > 0``): the mark cross-entropy.

    Parameters
    ----------
    covariates : Covariates
        Encoder input ``X`` (M, F) at the nodes, usually standardised
        (`smalti.pp.Covariates.standardise`). Its ``quad`` must be the
        quadrature of every design the model is used with; `gibbs_design`
        checks this.
    latent_dim : int
        Width D of ``z``; 16, as in the workshop paper (Schwarzmeier & Müller, 2026).
    hidden : sequence of int
        Hidden widths of the encoder and decoder; (64, 64).
    ground_hidden, mark_hidden : sequence of int
        Hidden widths of the ground and mark nets; (64, 64).
    mark_siren_w0 : float or None
        None (default): the mark net uses tanh. A float makes it a SIREN with
        this frequency; 5 is the setting of the workshop paper (Schwarzmeier &
        Müller, 2026).
    mc_samples : int
        S, >= 1; 16.
    private_dims : mapping of str to int, optional
        Number of private latent columns (>= 1) per block; None (default) has
        none. ``{"microbe": 16}`` is the setting used on the Ntekas data. Every
        key must be a block of the vocabulary (checked when the
        term is bound).
    private_hidden : sequence of int
        Hidden widths of every private encoder trunk; (32,).
    mark_ce_weight : float
        Weight, >= 0, of the loss term ``mark_ce``; 0 (default) leaves it
        out. 20 in the workshop paper (Schwarzmeier & Müller, 2026).
    class_balanced : bool
        Weight the mark cross-entropy by `class_weights` of the points
        (default, as ``class_balanced_marks=True``); False gives the plain
        mean.
    weights : mapping of str to float, optional
        Weights of the loss terms, merged into ``DEFAULT_WEIGHTS`` (kl 0.1,
        smooth_z 1, smooth_lambda 10; recon see ``recon_channels``). An
        explicit ``weights["recon"]`` replaces the default rule of
        ``recon_channels``.
    recon_channels : float or None
        The reconstruction weight is ``recon_channels / F`` (``F`` the number
        of covariate channels), resolved here, where ``F`` is known. The
        reconstruction term sums over the channels, so this keeps its size
        independent of ``F``; the default 9 gives every channel the weight it
        had in a fit on 9 channels with ``recon = 1`` (9 / 114 on the 114 genes
        of the Ntekas reference section). None: ``weights["recon"]``, or 1.
        Passing ``recon_channels`` explicitly together with ``weights["recon"]``
        is an error; with the default, ``weights["recon"]`` wins.
    seed : int
        ``torch.manual_seed(seed)`` before the encoder (shared trunk and
        heads, then the private trunk and heads of every listed block in
        order) and the decoder, ``seed`` before the ground net and ``seed + 1``
        before the mark net; with private columns ``seed + 1`` before the
        shared net of the other blocks and ``seed + 2 + k`` before that of the
        listed block number k (k = 0, 1, ...). The initialisation order is fixed
        so that a seed gives the same parameters in every version. The global RNG
        state is not changed.

    Notes
    -----
    All parameters are float64. They are created in float32 in a fixed
    order and then cast, so a seed gives the same initial weights as a
    float32 model. float64 because every parameter
    receives gradient contributions from all ~5e4 nodes and ~2e4 points (the
    reason `Term` asks for float64), and so that the intensity, the
    interaction sums and the loss terms share one dtype.
    """

    inputs = ("node",)

    def __init__(
        self,
        covariates: Covariates,
        *,
        latent_dim: int = 16,
        hidden: Sequence[int] = (64, 64),
        ground_hidden: Sequence[int] = (64, 64),
        mark_hidden: Sequence[int] = (64, 64),
        mark_siren_w0: float | None = None,
        mc_samples: int = 16,
        private_dims: Mapping[str, int] | None = None,
        private_hidden: Sequence[int] = (32,),
        mark_ce_weight: float = 0.0,
        class_balanced: bool = True,
        weights: Mapping[str, float] | None = None,
        recon_channels: float | None = RECON_CHANNELS,
        seed: int = 0,
    ) -> None:
        super().__init__()
        values = np.array(covariates.values, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] == 0:
            raise ValueError(f"covariates must have shape (M, F) with F >= 1, got {values.shape}")
        if int(latent_dim) != latent_dim or latent_dim < 1:
            raise ValueError(f"latent_dim must be an integer >= 1, got {latent_dim!r}")
        if int(mc_samples) != mc_samples or mc_samples < 1:
            raise ValueError(f"mc_samples must be an integer >= 1, got {mc_samples!r}")
        if mark_siren_w0 is not None and not (math.isfinite(mark_siren_w0) and mark_siren_w0 > 0):
            raise ValueError(f"mark_siren_w0 must be None or finite and > 0, got {mark_siren_w0!r}")
        private_dims = dict(private_dims or {})
        for block, dim in private_dims.items():
            if int(dim) != dim or dim < 1:
                raise ValueError(f"private_dims[{block!r}] must be an integer >= 1, got {dim!r}")
        if not (math.isfinite(mark_ce_weight) and mark_ce_weight >= 0):
            raise ValueError(f"mark_ce_weight must be finite and >= 0, got {mark_ce_weight!r}")
        merged = dict(DEFAULT_WEIGHTS)
        for name, w in (weights or {}).items():
            if name not in DEFAULT_WEIGHTS:
                raise ValueError(f"unknown loss term {name!r}; terms are {list(DEFAULT_WEIGHTS)}")
            if not (math.isfinite(w) and w >= 0):
                raise ValueError(f"weight of {name!r} must be finite and >= 0, got {w!r}")
            merged[name] = float(w)
        explicit_recon = "recon" in (weights or {})
        if (
            explicit_recon
            and recon_channels is not None
            and not isinstance(recon_channels, _Default)
        ):
            raise ValueError("give recon_channels or weights['recon'], not both")
        if recon_channels is not None and not explicit_recon:
            if not (math.isfinite(recon_channels) and recon_channels > 0):
                raise ValueError(f"recon_channels must be finite and > 0, got {recon_channels!r}")
            merged["recon"] = float(recon_channels / values.shape[1])

        self.covariates = covariates
        self.latent_dim = int(latent_dim)
        self.hidden = tuple(int(h) for h in hidden)
        self.ground_hidden = tuple(int(h) for h in ground_hidden)
        self.mark_hidden = tuple(int(h) for h in mark_hidden)
        self.mark_siren_w0 = None if mark_siren_w0 is None else float(mark_siren_w0)
        self.mc_samples = int(mc_samples)
        self.private_dims = {str(b): int(d) for b, d in private_dims.items()}
        self.private_hidden = tuple(int(h) for h in private_hidden)
        self.mark_ce_weight = float(mark_ce_weight)
        self.class_balanced = bool(class_balanced)
        self.seed = int(seed)
        if self.mark_ce_weight > 0:
            merged["mark_ce"] = self.mark_ce_weight
        self.loss_weights: dict[str, float] = merged
        self.register_buffer("x", torch.from_numpy(values))
        i0, i1 = grid_adjacency(covariates.quad)
        self.register_buffer("edge_i", torch.from_numpy(i0))
        self.register_buffer("edge_j", torch.from_numpy(i1))
        self._tree = cKDTree(np.asarray(covariates.quad.xy))
        self._last: dict[str, Tensor] | None = None

        n_features = values.shape[1]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            width = self.hidden[-1] if self.hidden else n_features
            self.trunk = _mlp(n_features, self.hidden, width).double()
            self.mu_head = nn.Linear(width, self.latent_dim).double()
            self.logvar_head = nn.Linear(width, self.latent_dim).double()
            nn.init.zeros_(self.logvar_head.weight)
            nn.init.zeros_(self.logvar_head.bias)
            # private trunks and heads: after the shared heads, before the decoder
            self.private_trunks = nn.ModuleDict()
            self.mu_heads_priv = nn.ModuleDict()
            self.logvar_heads_priv = nn.ModuleDict()
            p_width = self.private_hidden[-1] if self.private_hidden else n_features
            for block, dim in self.private_dims.items():
                self.private_trunks[block] = _mlp(n_features, self.private_hidden, p_width).double()
                self.mu_heads_priv[block] = nn.Linear(p_width, dim).double()
                logvar_head = nn.Linear(p_width, dim).double()
                nn.init.zeros_(logvar_head.weight)
                nn.init.zeros_(logvar_head.bias)
                self.logvar_heads_priv[block] = logvar_head
            self.decoder = _mlp(self.latent_dim, self.hidden, n_features).double()

    # -- sizing ---------------------------------------------------------------
    def build(self, shape: TermShape) -> None:
        blocks: list[str] = []
        for b, _ in shape.vocab:
            if b not in blocks:
                blocks.append(b)
        type_block = torch.tensor([blocks.index(b) for b, _ in shape.vocab], dtype=torch.int64)
        self.register_buffer("type_block", type_block, persistent=False)
        unknown = [b for b in self.private_dims if b not in blocks]
        if unknown:
            raise ValueError(f"private_dims names blocks {unknown} that are not in {blocks}")
        # columns of z: shared [0, D), then each listed block's private columns
        self._private_cols: dict[str, tuple[int, int]] = {}
        start = self.latent_dim
        for block, dim in self.private_dims.items():
            self._private_cols[block] = (start, start + dim)
            start += dim
        private = torch.zeros(shape.n_types, dtype=torch.bool)
        for block in self.private_dims:
            private |= type_block == blocks.index(block)
        self.register_buffer("shared_types", torch.nonzero(~private).squeeze(1), persistent=False)
        self._private_type_names: list[str] = []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.ground = _head_net(self.latent_dim, self.ground_hidden, 1, siren_w0=None)
            torch.manual_seed(self.seed + 1)
            # the net of the blocks without private columns; None if every block has its own
            self.marks = (
                _head_net(
                    self.latent_dim,
                    self.mark_hidden,
                    int((~private).sum()),
                    siren_w0=self.mark_siren_w0,
                ).double()
                if (~private).any()
                else None
            )
            # registered after ground and marks: a fixed parameter order
            self.marks_private = nn.ModuleDict()
            for k, (block, dim) in enumerate(self.private_dims.items()):
                types = torch.nonzero(type_block == blocks.index(block)).squeeze(1)
                self.register_buffer(f"private_types_{k}", types, persistent=False)
                torch.manual_seed(self.seed + 2 + k)
                self.marks_private[block] = _head_net(
                    self.latent_dim + dim,
                    self.mark_hidden,
                    len(types),
                    siren_w0=self.mark_siren_w0,
                ).double()
        self.ground.double()

    # -- the quadrature -------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        """Number of nodes M of the covariates."""
        return self.x.shape[0]

    def check_quadrature(self, quad: Quadrature) -> None:
        """Raise unless ``quad`` is the quadrature of the covariates."""
        own = self.covariates.quad
        same = quad is own or (
            np.isclose(quad.spacing_um, own.spacing_um)
            and quad.xy.shape == own.xy.shape
            and np.array_equal(quad.xy, own.xy)
        )
        if not same:
            raise ValueError(
                f"the covariates of Latent were built on another quadrature "
                f"({len(own.xy):,} nodes, spacing {own.spacing_um:g} µm) than the design "
                f"({len(quad.xy):,} nodes, spacing {quad.spacing_um:g} µm); build the "
                "covariates on the design's quadrature"
            )

    def provide(self, intensity: GroundMarkIntensity, xy: np.ndarray) -> dict[str, np.ndarray]:
        """``"node"``: (n,) int64 index of the nearest node of the covariates."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        if len(xy) == 0:
            return {"node": np.zeros(0, dtype=np.int64)}
        _, node = self._tree.query(xy)
        return {"node": np.asarray(node, dtype=np.int64)}

    # -- the latent field -----------------------------------------------------
    def encode(self) -> tuple[Tensor, Tensor]:
        """``(mu, logvar)``, each (M, D + P), at all nodes; private columns last."""
        h = self.trunk(self.x)
        mus, logvars = [self.mu_head(h)], [self.logvar_head(h)]
        for block in self.private_dims:
            hp = self.private_trunks[block](self.x)
            mus.append(self.mu_heads_priv[block](hp))
            logvars.append(self.logvar_heads_priv[block](hp))
        if len(mus) == 1:
            return mus[0], logvars[0]
        return torch.cat(mus, dim=-1), torch.cat(logvars, dim=-1)

    def mark_logits(self, z: Tensor) -> Tensor:
        """(M, T) ``m`` from ``z`` (M, D + P); with private columns, split by block."""
        shared_z = z[:, : self.latent_dim]
        if not self.private_dims:
            return self.marks(shared_z)
        m = z.new_zeros(z.shape[0], len(self.shape.vocab))
        if self.marks is not None:
            m = m.index_copy(1, self.shared_types, self.marks(shared_z))
        for k, block in enumerate(self.private_dims):
            lo, hi = self._private_cols[block]
            if lo == self.latent_dim and hi == z.shape[1]:  # one block: [shared, own] is all of z
                own = z
            else:
                own = torch.cat([shared_z, z[:, lo:hi]], dim=-1)
            types = getattr(self, f"private_types_{k}")
            m = m.index_copy(1, types, self.marks_private[block](own))
        return m

    def draw(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """``z``: a draw from ``N(mu, sigma^2 / S)`` in training mode, ``mu`` in eval mode."""
        if not self.training:
            return mu
        scale = torch.exp(0.5 * logvar) / math.sqrt(self.mc_samples)
        return mu + torch.randn_like(mu) * scale

    @torch.no_grad()
    def posterior_mean(self) -> np.ndarray:
        """(M, D + P) posterior mean ``mu`` at the nodes; private columns last."""
        return self.encode()[0].cpu().numpy()

    def forward(self, inputs: Inputs) -> tuple[Tensor, Tensor]:
        node = torch.as_tensor(inputs["node"], device=self.x.device).to(torch.int64)
        if node.numel() and (node.min() < 0 or node.max() >= self.n_nodes):
            raise ValueError(f"node indices must lie in [0, {self.n_nodes})")
        mu, logvar = self.encode()
        z = self.draw(mu, logvar)
        g = self.ground(z[:, : self.latent_dim]).squeeze(-1)
        m = self.mark_logits(z)
        self._last = {"mu": mu, "logvar": logvar, "z": z}
        return g[node], m[node]

    @property
    def last_draw(self) -> Tensor | None:
        """(M, D + P) ``z`` of the last forward call, or None."""
        return None if self._last is None else self._last["z"]

    # -- loss terms -------------------------------------------------------------
    def reconstruction(self, z: Tensor) -> Tensor:
        """``mean_nodes sum_features (decoder(z_shared) - X)^2``."""
        return ((self.decoder(z[:, : self.latent_dim]) - self.x) ** 2).sum(-1).mean()

    def kl_divergence(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """``mean_nodes sum_dims KL(N(mu, exp(logvar) / S) || N(0, 1))``."""
        eff = logvar - math.log(self.mc_samples)
        return (-0.5 * (1 + eff - mu**2 - eff.exp()).sum(-1)).mean()

    def loss_terms(
        self, design: GibbsDesign, log_lam_pts: Tensor, log_lam_quad: Tensor
    ) -> dict[str, Tensor]:
        """``recon``, ``kl``, ``smooth_z``, ``smooth_lambda`` (and ``mark_ce``) of the last call.

        Parameters
        ----------
        design : GibbsDesign
            The design of the evaluation (the fit part): its support, and
            for ``mark_ce`` its marks.
        log_lam_pts : Tensor
            (n, T) ``log lambda_c`` at the points of ``design`` from the same
            evaluation; ``-inf`` where a type is not allowed.
        log_lam_quad : Tensor
            (M, T) the same at the nodes.

        Raises
        ------
        RuntimeError
            If the term has not been evaluated yet.
        ValueError
            If ``log_lam_quad`` does not have one row per node.
        """
        if self._last is None:
            raise RuntimeError("Latent.loss_terms needs a forward call first")
        if log_lam_quad.shape[0] != self.n_nodes:
            raise ValueError(
                f"log_lam_quad has {log_lam_quad.shape[0]} rows, the covariates "
                f"{self.n_nodes} nodes"
            )
        mu, logvar, z = self._last["mu"], self._last["logvar"], self._last["z"]
        self._last = None  # consumed; frees the graph of this evaluation
        support = design.support.to(log_lam_quad.device)
        out = {
            "recon": self.reconstruction(z),
            "kl": self.kl_divergence(mu, logvar),
            "smooth_z": dirichlet_energy(mu, self.edge_i, self.edge_j),
            "smooth_lambda": dirichlet_energy(log_lam_quad, self.edge_i, self.edge_j, mask=support),
        }
        if self.mark_ce_weight > 0:
            mark = design.mark.to(log_lam_pts.device)
            weight = None
            if self.class_balanced:
                weight = class_weights(mark, self.type_block, len(self.shape.vocab))
            out["mark_ce"] = mark_cross_entropy(log_lam_pts, mark, weight)
        return out

    # -- pickling -------------------------------------------------------------
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_last"] = None  # a live graph cannot be pickled
        return state

    def extra_repr(self) -> str:
        if not self.is_bound:
            return "unbound"
        mark = "tanh" if self.mark_siren_w0 is None else f"SIREN w0={self.mark_siren_w0:g}"
        out = (
            f"M={self.n_nodes:,}, F={self.x.shape[1]}, D={self.latent_dim}, "
            f"hidden={self.hidden}, ground={self.ground_hidden}, marks={self.mark_hidden} "
            f"({mark}), S={self.mc_samples}, edges={self.edge_i.numel():,}"
        )
        if self.private_dims:
            out += f", private {self.private_dims} (trunk {self.private_hidden})"
        if self.mark_ce_weight:
            balanced = "class-balanced" if self.class_balanced else "unweighted"
            out += f", mark_ce {self.mark_ce_weight:g} ({balanced})"
        return out
