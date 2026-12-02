# smalti

**S**patial **M**arked point processes with **A**nalysis, **L**atent **T**rends and **I**nteractions

smalti fits marked Gibbs point process models to spatial omics data: points of
several kinds (cells, microbes, transcripts, …), each carrying a type, in a tissue
section. The model separates *where* each type tends to be (a first-order trend,
optionally a learned latent field) from *how types attract or repel each other at
short range* (pairwise interaction curves). It is fitted by pseudolikelihood with
PyTorch, and the fitted model can be compared, summarised, edited and simulated.

> Status: 0.1, pre-release. The API may still change. The default settings
> reproduce the configuration of the ml4spatialbio 2026 workshop paper (see
> *Citation*).

## Installation

```bash
pip install "smalti[plot] @ git+https://github.com/le-schwa/smalti"
# or with uv
uv add "smalti[plot] @ git+https://github.com/le-schwa/smalti"
```

Optional extras, imported only when used (`import smalti` stays light):

| Extra | For |
|---|---|
| `plot` | `smalti.pl` (matplotlib) |
| `anndata` | `smalti.io.from_anndata` |
| `spatialdata` | `smalti.io.points_from_spatialdata`, `smalti.io.domain_from_spatialdata` |
| `expression` | `smalti.pp.expression_pcs` (scanpy), covariates for the latent trend |
| `latent` | `smalti.tl.latent_umap`, `smalti.tl.latent_clusters` (umap-learn, scikit-learn) |

Several at once: `pip install "smalti[plot,anndata,expression] @ git+…"`.

## Quickstart

```python
import numpy as np
import smalti
from smalti import Domain, Smalti

# 1. Data: points in µm with a type, and the observation window
pattern = smalti.io.from_anndata(adata, mark="cell_type", default_block="cell")
domain = Domain.from_labels(labels, px_um=2.0, names={1: "tissue", 2: "lumen"})

# 2. Look at them
smalti.pl.pattern(pattern, domain, color_by="type")
smalti.pl.domain(domain, pattern)          # do mask and points match?

# 3. Build and fit (split, quadrature, interaction and trend are created here)
sm = Smalti(pattern, domain, support={"cell": "tissue"}, hard_core={"cell": 8.4})
sm.fit()
print(sm)                                  # summary with the PNLL per split part

# 4. Results
sm.pnll()                                  # {"fit": …, "val": …, "test": …}
sm.pl.trace()                              # training curve, selected epoch
sm.pl.interaction([("B cells", "T cells"), ("Macrophages", "Macrophages")])
sm.pl.interaction_heatmap(window=(20, 120))   # every pair at once

sm.save("analysis.pt")                     # later: Smalti.load("analysis.pt")
```

A full worked example on real data is in [`examples/ntekas/`](examples/ntekas/)
(Stereo-seq, host cells and intestinal microbes; `fit_smalti.py` is the short
version, the other scripts show each part in detail).
An example without private data is in [`examples/synthetic/`](examples/synthetic/):
it simulates a pattern from known interaction curves and checks how well smalti
recovers them.

## The model

A point pattern is a set of points $x_i$ with types $c_i$. A type is a pair
`(block, mark)`, e.g. `("cell", "B cells")` or `("microbe", "Duncaniella")`; a
block groups types that are observed the same way. The conditional intensity of a
point of type $c$ at location $u$, given all other points, is

$$
\lambda^*(u, c) = \lambda_c(u)\,\exp\big(\mathrm{sat}(S(u, c))\big),
\qquad
S(u, c) = \sum_{t}\;\sum_{j:\,t_j = t,\ \lVert u - x_j\rVert \le r_{\max}} \varphi\big(\lVert u - x_j\rVert,\, c,\, t\big).
$$

- **Trend** $\lambda_c(u)$: where type $c$ tends to be, regardless of its
  neighbours. Either constant per compartment of the domain (`"region"`) or a
  learned latent field from covariates (`"latent"`, a spatially informed VAE).
- **Interaction** $\varphi(r, c, t)$: a smooth curve per pair of types, written in
  a radial basis, $\varphi(r, c, t) = \sum_k \theta[k, c, t]\, B_k(r)$, symmetric in
  $c$ and $t$. $\varphi > 0$ means attraction at distance $r$, $\varphi < 0$
  repulsion. The coefficients are either a free table (`LinearInteraction`) or
  produced by a small network from learned type embeddings
  (`EmbeddingInteraction`, the default; far fewer parameters).
- **Saturation**: the sum $S$ is softly bounded from above, which keeps the model
  well defined when interactions are attractive.
- **Hard core**: within a block, two points closer than $r_0$ are excluded
  (e.g. two cell centres). Below $r_0$ no pair is observed, so $\varphi$ is not
  identified there; smalti never draws or compares it in that range.

The model is fitted by minimising the negative log pseudolikelihood

$$
\mathrm{PNLL} = -\sum_i \log \lambda^*(x_i, c_i) + \sum_c \int \lambda^*(u, c)\,du,
$$

with the integral approximated on a grid of quadrature nodes. The points are split
by independent thinning into `fit`, `val` and `test`; training uses `fit`, early
stopping uses `val`, and `test` is only for the final score.

## Data

| Object | What it is | Build it from |
|---|---|---|
| `PointPattern` | points in µm, a type per point, the vocabulary of types | `PointPattern.from_dataframe(df, x, y, mark, block)`, `smalti.io.from_anndata`, `smalti.io.points_from_spatialdata` |
| `Domain` | a pixel raster of compartment labels: `-1` not observed, `0` observed but empty, `≥ 1` a named compartment | `Domain.from_labels(labels, px_um, origin, names)`, `Domain.rectangle(...)`, `smalti.io.domain_from_spatialdata` |
| `support` | which compartments each block can live in | a dict, e.g. `{"cell": "tissue", "microbe": ["tissue", "lumen"]}` |

Coordinates are always in µm. `from_anndata` and the SpatialData readers take
`um_per_unit=` for data in pixels. With several blocks in separate AnnData objects:
`smalti.io.from_anndata({"cell": adata_cells, "microbe": adata_mic}, mark=…)`.

`smalti.pp` prepares the data before the fit: `check_alignment` (which share of
each block lies in which compartment), `subsample` (fewer points per block),
`thin` / `Split` (the fit/val/test split).

## Choosing the trend

```python
# constant per compartment and type (default)
sm = Smalti(pattern, domain, support=…, intensity="region")

# latent field learned from covariates on the quadrature nodes
from smalti.pp import Covariates, expression_pcs, signed_distance

def covariates(quad, split):            # called by Smalti once the quadrature exists
    return Covariates.concat(
        expression_pcs(adata, split.fit.block("cell"), quad),   # 8 smoothed expression PCs
        signed_distance(domain, quad, "lumen"),                 # depth from the lumen
    ).standardise()

sm = Smalti(pattern, domain, support=…, intensity="latent", covariates=covariates,
            latent_kw={"private_dims": {"microbe": 16}})        # optional, per block
```

The covariates are passed as a function because they must be built on the
quadrature nodes, and the quadrature is created inside `Smalti` from the fit
split. Build them from the fit split only, and not from the point positions
themselves: a smoothed point density (`smalti.pp.log_density`) of the points the
model is fitted on gives the trend a self-signal and biases the interaction at
every distance (`studies/identifiability`). `log_density` is kept for
diagnostics and warns when called.

Trend and interaction compete for the same structure: whatever the trend cannot
explain (e.g. tissue folds in a constant-per-compartment trend) ends up in the
interaction curves. Compare the curves under different trends before reading too
much into a single pair.

## Inspecting, editing and simulating a fit

```python
r = np.linspace(0, 120, 241)
phi = sm.profile(("cell", "B cells"), ("cell", "T cells"), r)   # φ(r) of one pair
curves = sm.curves()                                            # all pairs as a long table

# Pin a curve: φ(30 µm) = 0 for this pair, changing the curve as little as possible
# (in ∫ Δφ² dr); all other pairs stay exactly as they are. Pins also hold when
# training continues (sm.fit()).
sm.pin([(("cell", "B cells"), ("cell", "T cells"), 30.0, 0.0)])
sm.pnll()
sm.unpin()

# Simulate from the fitted model (birth-death MCMC)
sim, trace = sm.simulate()                 # 600 sweeps of ceil(Z) steps, burn-in 400
smalti.pl.pattern(sim, sm.domain)
```

## Comparing models

```python
from smalti import compare

table = compare.compare_curves({"region": sm_region, "latent": sm_latent})
table.head(10)                      # pairs where the curves differ most
fig = smalti.pl.compare_interaction({"region": sm_region, "latent": sm_latent}, n=6)
```

`compare_curves` measures, per pair, $\big(\int_{r_0}^{r_{\max}} (\varphi_1 - \varphi_2)^2\,dr\big)^{1/2}$
on the range where both curves exist, plus the largest pointwise difference and
the size of each curve on its own (`norm_1`, `norm_2`). Models can be smalti
objects or curve tables from elsewhere (columns
`block_a, mark_a, block_b, mark_b, r, phi`). `ref="name"` compares every model with
one reference only.

## Summarising all curves: the interaction heatmap

Each curve is reduced to its integral over a window. In µm:

$$
I(c, c') = \int_{lo}^{hi} \varphi(r, c, c')\,dr .
$$

Or relative to the size of the two types, with radii $\rho_c$ and the contact
distance $s = \rho_c + \rho_{c'}$ (the $I_\mathrm{rel}$ of the workshop paper):

$$
I_\mathrm{rel}(c, c') = \int_{1}^{5} \varphi\big(x\,(\rho_c + \rho_{c'}),\, c,\, c'\big)\,dx ,
$$

so every pair is integrated from 1 to 5 contact distances.

```python
table = compare.interaction_strength(sm, sizes={"cell": 8.0, "microbe": 2.0})  # I_rel
table = compare.interaction_strength(sm, window=(20, 120))                     # I in µm
smalti.pl.interaction_heatmap(table)
```

`sizes` takes a radius in µm per type, per mark name or per block (a type's own
value wins over its block's). In the workshop paper, $\rho$ is the median radius
of gyration of the segmented cells of each cell type, and 2 µm (the bin size) for
microbes.

The heatmap orders types by block, and within a block by their mean row value;
colours are red for attraction and blue for repulsion on a symmetric-log scale
(blocks often differ in magnitude by orders of ten). To compare two heatmaps by
colour, pass both the same `vmax=` and `linthresh=`.

### Replicate fits and significance stars

With a list of fits, `interaction_strength` reports per pair the mean, sd, sem,
$t = \bar I / \mathrm{sem}$, a two-sided p-value with $n-1$ degrees of freedom,
Benjamini–Hochberg q-values over all pairs, and stars (`*` q < 0.05, `**` < 0.01,
`***` < 0.001). With one fit there are no stars. There is deliberately no
built-in replicate function: what varies between fits decides what the stars
mean, so write the loop:

```python
from smalti.pp import subsample

# (a) new subsampling draws of a block: does the result depend on which points were drawn?
fits = []
for k in range(5):
    pp_k = subsample(pattern, n={"microbe": 40_000}, seed=k)
    sm_k = Smalti(pp_k, domain, support=…, hard_core=…, seed=k)
    sm_k.fit()
    fits.append(sm_k)

# (b) same data, other seeds: does it depend on the randomness of training and splitting?
fits = [Smalti(pattern, domain, support=…, hard_core=…, seed=k) for k in range(5)]
for f in fits:
    f.fit()

table = compare.interaction_strength(fits, sizes=sizes)
smalti.pl.interaction_heatmap(table)       # mean of 5 fits, with stars
```

The stars measure reproducibility between these fits, not biological
significance, and cannot see a bias that all fits share (e.g. from the choice of
trend).

### Comparing two conditions

Fit each section several times, summarise each with the same window, and take
the difference pair by pair (a Welch test on the two sets of fits):

```python
def strength(pattern, domain, sizes, seeds=range(5)):
    fits = []
    for k in seeds:
        pp_k = subsample(pattern, n={"microbe": 40_000}, seed=k)
        sm_k = Smalti(pp_k, domain, support=…, hard_core=…, seed=k)
        sm_k.fit()
        fits.append(sm_k)
    return compare.interaction_strength(fits, sizes=sizes)   # window (1, 5) diameters

t_tumour = strength(pp_tumour, domain_tumour, sizes_tumour)
t_healthy = strength(pp_healthy, domain_healthy, sizes_healthy)

d = compare.difference(t_tumour, t_healthy, labels=("tumour", "healthy"))
compare.difference_summary(d)              # per block pair: mean Δ, n with q < 0.05, ...

scale = compare.shared_scale(t_tumour, t_healthy)
smalti.pl.interaction_heatmap(t_tumour, **scale)    # both sections on one colour scale
smalti.pl.interaction_heatmap(t_healthy, **scale)
smalti.pl.interaction_heatmap(d, value="delta")     # Δ I_rel (tumour − healthy), with stars
```

The loop varies the subsampling draw and the seed (split and initial weights)
together, so the stars measure the spread over both. They say that a difference
is larger than the spread between the fits of the two sections, i.e. fit
reproducibility; with one section per condition they
cannot separate the condition from the section. The interaction depends on the
density (S sums over the neighbours), so as a control thin the denser section to
the density of the other (cells with `subsample`, the hard core held fixed) and
repeat the comparison.

## Many fits at once

Fits running in parallel processes should share the cores: call
`smalti.set_threads()` at the start of every worker (it reads the environment
variable `SMALTI_THREADS`) and set that variable to
`smalti.threads_per_process(processes)`, i.e. `cores // processes`. Mind the
memory too: a latent fit of the Ntekas section (~50,000 nodes, 34 types) needs
~2 GB. On 12 cores and 17 GB, 3 such fits with 4 threads each gave 386 fits
per hour, 5 with 2 threads 143 and a single fit with all threads 190
(`benchmarks/threads.py`). The study scripts (`studies/*/run.py`) do this.

## Defaults

Every default lives in one place: the signature of `Smalti` / `Smalti.fit` /
`Smalti.envelope`, a constant of the wrapper, or the building block itself.

| Setting | Default | Where |
|---|---|---|
| trend | `"region"` | `Smalti(intensity=)` |
| interaction | `"embedding"` (`embed_dim=8`, `hidden_pair=(32,)`) | `Smalti(interaction=)`, `EmbeddingInteraction` |
| seed of the interaction | `seed + 2` of `Smalti(seed=)` (2 for the default seed 0, the class default); an interaction object keeps its own | `interaction_seed`, `INTERACTION_SEED_OFFSET` |
| radial basis | `RadialBasis.quadratic(120, 8)`: 8 bumps up to 120 µm, dense at short range | `Smalti(basis=)` |
| saturation | `Saturation(3.0, "soft")` | `Smalti(saturation=)` |
| quadrature spacing | 20 µm | `Smalti(spacing_um=)` |
| split | `thin(pattern, {"fit": 0.5, "val": 0.2, "test": 0.3})` | `Smalti(split=)`, `DEFAULT_FRACS` |
| mass calibration weight | 1.0 for `"latent"`, 0 for `"region"` | `Smalti(calib_weight=)` |
| training | Adam, 500 epochs, lr 0.01, gradient clipping 5, no weight decay, best `val` epoch restored | `Smalti.fit()`, `smalti.model.fit` |
| latent: PNLL ramp | weight 0 for 150 epochs, then ramped in over 150; epoch selected from 300 on | `LATENT_RAMP` |
| latent: mark network | SIREN with $w_0 = 5$, mark cross-entropy with weight 5, not class-balanced (chosen in `studies/latent/`, variant A5) | `LATENT_DEFAULTS` |
| latent: previous mark network | weight 20, class-balanced: st-analysis nb68 and the workshop paper; pass `latent_kw=LATENT_NB68 \| {...}` to reproduce them (the Ntekas examples do) | `smalti.LATENT_NB68` |
| latent: field | 16 dimensions, networks of width 64, 16 Monte Carlo samples; losses recon 1, KL 0.1, smooth_z 1, smooth_λ 10 | `Latent` |
| seed | 0 | `Smalti(seed=)` |
| simulation | birth-death chains of 600 sweeps of `ceil(Z)` steps each (fixed: a state-dependent sweep is biased), burn-in 400 (the Ntekas cells need ~400 sweeps); `engine="numba"` | `birth_death(n_sweeps=, burn_in=, proposals_per_sweep=, engine=)` |
| envelopes | 199 simulations (smallest p 0.005: room for a correction over up to 10 pairs); `smalti.evaluate.envelope` warns when one pair alone cannot pass Benjamini–Hochberg | `Smalti.envelope(n_sim=)` |

Deliberately without a default, because they depend on the data: `support`,
`hard_core` (e.g. `{"cell": 8.4}` for the Ntekas section, set just below the
smallest observed cell–cell distance), `private_dims` of the latent field, the
covariates, and `sizes` for $I_\mathrm{rel}$.

## Lower-level API

`Smalti` only calls the building blocks; `sm.model`, `sm.split`, `sm.quad` and
`sm.design("val")` give access to them, and everything can be assembled by hand:

| Module | Contents |
|---|---|
| `smalti` | `PointPattern`, `Domain`, `Smalti`, `LATENT_DEFAULTS`, `LATENT_NB68` |
| `smalti.io` | `from_anndata`, `points_from_spatialdata`, `domain_from_spatialdata` |
| `smalti.pp` | `check_alignment`, `support_mask`, `subsample`, `thin`, `Split`, `Covariates`, `signed_distance`, `expression_pcs`, `log_density` (diagnostics only) |
| `smalti.model` | `RadialBasis`, `quadrature`, `LinearInteraction`, `EmbeddingInteraction`, `PinnedInteraction`, `Saturation`, `HardCore`, `GroundMarkIntensity`, `Region`, `Latent`, `GibbsModel`, `gibbs_design`, `pseudo_nll`, `loss_terms`, `fit`, `Ramp`, `birth_death` |
| `smalti.compare` | `curves`, `compare_curves`, `interaction_strength`, `difference`, `difference_summary`, `shared_scale` |
| `smalti.evaluate` | `simulate_many`, `envelope`, `rank_envelope_test`, `nearest_neighbour_G`, `k_function`, `l_function`, `pair_correlation`, `default_r`, `overlap_area`, `mark_prediction`, `mark_accuracy`, `block_accuracy` |
| `smalti.tl` | `fields`, `latent_umap`, `latent_clusters`, `cluster_agreement` (`latent_umap` and `latent_clusters` need the extra `latent`) |
| `smalti.pl` | `pattern`, `domain`, `interaction`, `trace`, `compare_interaction`, `interaction_heatmap`, `envelope`, `field`, `dominant`, `latent_umap`, `clusters_on_section`, `colors`, `cluster_colors` |

Every plot function draws on a matplotlib axis (`ax=`) and returns it;
`compare_interaction` and `envelope` return a figure. `sm.pl.<name>(…)` calls the same function
with the data of `sm` filled in.

## Citation

If you use smalti, please cite:

> L. Schwarzmeier and C. L. Müller. *A Generative Latent Neural Spatial Point
> Process Model for Host–Microbe Spatial Transcriptomics Data.* NeurIPS 2026
> Workshop on Machine Learning for Spatially Resolved High-dimensional Biology
> (ml4spatialbio).

## Development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check && uv run ruff format --check
```

## License

MIT, see [LICENSE](LICENSE).
