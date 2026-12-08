# Model

smalti fits a marked Gibbs point process to the points of a section: host cells and
microbial reads, each with a type (mark) $c$. This page states the model of the default
`Smalti(pattern, domain, support, covariates=...)`: the model of the ml4spatialbio
workshop poster, with a tanh instead of a SIREN mark net. Every formula names the code that computes it; paths are relative to
`src/smalti/`.

## Notation

| Symbol | Meaning |
|---|---|
| $u$ | a location (µm) in the observation window $W$ |
| $c, c'$ | types, i.e. `(block, mark)` pairs, e.g. `("cell", "Goblet cells")`, `("microbe", "Lactobacillus")` |
| $\mathbf{x}$ | the observed points (of the fit part of the split) |
| $r(u)$ | the region (compartment of the {class}`~smalti.Domain`) at $u$, e.g. tissue or lumen |
| $z(u)$ | the latent field at $u$ |
| $B_k(r)$ | the $K = 8$ radial basis functions, Gaussian bumps on $[0, R]$, $R = 90$ µm |

## Conditional intensity

The model is defined by its conditional intensity: the density of a point of type $c$ at
$u$, given all other points $\mathbf{x}$,

$$
\lambda^*(u, c \mid \mathbf{x}) = \lambda_c(u)\,
\exp\{g(S(u, c \mid \mathbf{x}))\}\; \mathbb{1}\{d(u, \mathbf{x}) > r_0\}.
$$ (eq-lambda-star)

- $\lambda_c(u)$ is the first-order trend ({ref}`model-trend`).
- $S(u, c \mid \mathbf{x})$ is the interaction sum ({ref}`model-interaction`), and $g$
  a soft upper bound on it.
- The hard core $\mathbb{1}\{d(u, \mathbf{x}) > r_0\}$ holds for **host cells only**:
  no two cells closer than $r_0 = 8.4$ µm (`hard_core="auto"`). Microbes have no hard core.
  In the code the indicator is a penalty of 30 per cell within $r_0$, subtracted from the
  exponent after $g$:
  `model/likelihood.py`, `_pnll` (`s_pts - pen * hc_pts`); the counts are
  {meth}`HardCore.counts <smalti.model.HardCore.counts>` (`model/hardcore.py`), the
  radius rule is `_auto_hard_core` in `_smalti.py`.

The saturation is

$$
g(S) = \begin{cases} \dfrac{b\,S}{b + S} & S > 0 \\ S & S \le 0 \end{cases}, \qquad b = 3,
$$

so attraction is bounded by $e^{3}$ and repulsion is not bounded:
{func}`smalti.model.saturate` (`model/saturation.py`), applied in
`BasisInteraction.forward` (`model/interaction.py`).

(model-trend)=
## First-order trend

The trend factorises into a ground intensity of the location and a mark distribution:

$$
\lambda_c(u) = \bar\lambda_{r(u)}\, \exp\{f_{\mathrm{gr}}(z(u))\}\; p(c \mid u),
$$ (eq-trend)

$$
p(c \mid u) = \operatorname{softmax}_{c' \in A(r(u))}
\big(\log \pi_{c'} + f_{\mathrm{mk}}(z(u))_{c'}\big)_c .
$$ (eq-marks)

- $\bar\lambda_r = \sum_{c \in A(r)} \hat\lambda_c$ is the homogeneous density of region
  $r$, with $\hat\lambda_c = \max(n_c, n_{\min}) / |W_c|$ the homogeneous density of type
  $c$ on its support $W_c$ (buffer `base`, $\log \bar\lambda_r$; set by
  `GroundMarkIntensity.from_pattern`).
- $\log \pi_c = \log \hat\lambda_c$ (buffer `log_pi`).
- $A(r)$ is the set of types allowed in region $r$, from the `support` of their block
  (cells in the tissue, microbes in tissue and lumen; table `allowed_rt`). For other
  types $p(c \mid u) = 0$.
- $f_{\mathrm{gr}}$ (ground net, 16 → 64 → 64 → 1, tanh) and $f_{\mathrm{mk}}$ (mark net,
  two tanh layers of width 64; the poster used two SIREN layers with $\omega_0 = 5$,
  `latent_kw={"mark_siren_w0": 5.0}`) start at zero, so a fresh model is the homogeneous
  Poisson model.

Code: `GroundMarkIntensity._raw_log_lambda` (`model/ground_mark.py`):
`logits = self.log_pi + m`, `log_softmax` over the allowed types, then
`out = (self.base[r] + g)[:, None] + log_p`. The ground and mark nets are `Latent.ground`
and `Latent.mark_logits` (`model/latent.py`).

### Latent field

The latent field $z$ lives on the quadrature nodes (20 µm grid). An encoder maps the
covariates $X(u)$ at each node to a Gaussian posterior,

$$
z(u) \sim \mathcal{N}\big(\mu(X(u)),\, \operatorname{diag}\sigma^2(X(u))\big),
\qquad z(u) \in \mathbb{R}^{16 + 16},
$$

with 16 shared dimensions and 16 private dimensions for the block `"microbe"`
(`private_dims`). The ground net reads the shared part; the mark net of the microbes reads
the shared and the private part, that of the cells the shared part. A point uses $z$ of
its nearest node. In evaluation $z = \mu$. Code: `Latent.encode`, `Latent.draw`,
`Latent.forward` (`model/latent.py`).

The covariates of the default model are {func}`smalti.pp.expression_field`:
type-corrected log expression of 114 host genes, averaged with a Gaussian kernel (sd
150 µm in the tissue, 800 µm in the lumen) and standardised per region
(`pp/expression.py`).

(model-interaction)=
## Interaction

The pair potential of two types at distance $r$ is a combination of the basis functions,

$$
\varphi(r, c, c') = \sum_{k=1}^{K} B_k(r)\, M_k[c, c'],
$$ (eq-phi)

and the interaction sum at $u$ adds it over the neighbours $x_j$ (type $c_j$, distance
$r_j = |u - x_j| \le R$):

$$
S(u, c \mid \mathbf{x}) = \sum_{j} \varphi(r_j, c, c_j)
= \sum_k \sum_{c'} M_k[c, c']\, N_k(u, c'),
\qquad N_k(u, c') = \sum_{j:\, c_j = c'} B_k(r_j).
$$ (eq-s)

- $B_k$: {class}`~smalti.model.RadialBasis`, `RadialBasis.quadratic(90.0, 8)`, centres
  $R\,((k-1)/7)^2$ (`model/basis.py`). The neighbour sums $N_k$ are
  {func}`smalti.model.neighbour_sums`.
- $M_k[c, c']$ is `theta[k, c, c']` of {class}`~smalti.model.EmbeddingInteraction`
  (`model/interaction.py`): every type has an embedding $e_c \in \mathbb{R}^8$, and
  $M_{\cdot}[c, c'] = \mathrm{pair\_net}([e_c + e_{c'},\, e_c \odot e_{c'}])$, symmetric
  in $(c, c')$ by construction. $\varphi$ is `interaction.profile(r)`.

## Pseudolikelihood

The model is fitted by the log pseudolikelihood on the fit part $\mathbf{x}$ of $n$ points,
with the integral on the quadrature nodes $u_m$ (cell area $w$):

$$
\mathrm{PNLL} = -\frac{1}{n}\Big[\sum_{i=1}^{n} \log \lambda^*(x_i, c_i \mid \mathbf{x}
\setminus x_i) - \sum_{m} w \sum_{c \in A(r(u_m))} \lambda^*(u_m, c \mid \mathbf{x})\Big].
$$ (eq-pnll)

Code: {func}`smalti.model.pseudo_nll` (`model/likelihood.py`, `_pnll`). A held-out part
(val, test) is scored with an offset $\log(f_{\text{part}} / f_{\text{fit}})$ of the
thinning fractions (`Split.offset`), against the fit part as conditioning pattern.

The fit (`Smalti.fit`, `model/training.py`) minimises the PNLL, ramped in after 150 epochs
over 150 epochs, plus the loss terms of the latent field: reconstruction of $X$ (weight
$9/F$ for $F$ channels), KL divergence (0.1), smoothness of $\mu$ (1) and of
$\log\lambda_c$ (10) over neighbouring nodes, a mark cross-entropy (5) and a mass
calibration (1) (`Latent.loss_terms`, `GroundMarkIntensity`, `LATENT_DEFAULTS`). It runs
500 epochs of Adam (learning rate 0.01) and keeps the epoch with the smallest val PNLL
from the end of the ramp (epoch 300) on.

## Size-relative interaction strength

To compare pairs of types of different size, smalti integrates $\varphi$ over a window
in units of the contact distance $\rho_c + \rho_{c'}$ ($\rho$ the radius of a type, e.g.
the median radius of gyration of its cells; 2 µm for microbes):

$$
I_{\mathrm{rel}}(c, c') = \int_1^2 \varphi\big(s\,(\rho_c + \rho_{c'}),\, c, c'\big)\, ds .
$$ (eq-irel)

Code: {func}`smalti.compare.interaction_strength` with `window=(1, 2)` and `sizes`
(`compare.py`). Over replicate fits (seeds) it reports the mean, the spread and a
$t$-test of the mean against 0 with Benjamini-Hochberg $q$ over the pairs (the stars):
a measure of reproducibility between refits, not of biological significance;
{func}`smalti.compare.difference` compares two conditions. See {doc}`interpreting` for
what these numbers can and cannot say.

## Simulation

{meth}`Smalti.simulate <smalti.Smalti.simulate>` draws from the fitted model by spatial
birth-death MCMC (600 sweeps, burn-in 400) with the conditional intensity
{eq}`eq-lambda-star` (`model/simulate.py`, compiled loop `model/_simulate_numba.py`).
{meth}`Smalti.envelope <smalti.Smalti.envelope>` compares a summary statistic of the
data with 39 simulations by a global rank envelope test (`evaluate/envelopes.py`).
