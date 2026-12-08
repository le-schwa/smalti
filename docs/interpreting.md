# Interpreting results

A fitted smalti model gives a trend $\lambda_c(u)$ per type and pair potentials
$\varphi(r, c, c')$ for every pair of types (see {doc}`model`). This page collects what
the studies behind smalti (`studies/` in the repository) showed about reading them.

## Read short-range interactions only

The interaction and the trend compete for the same signal: a pattern that clusters on a
scale of a few hundred µm can be explained by either. At short range, within a few contact
diameters, the interaction is well determined; at longer range it is not.

- Refits of the same latent model on the same data agree on $I_{\mathrm{rel}}$ over 1-2
  contact diameters (seed-to-seed Spearman 0.67-0.72), much less over 2-5 (0.39-0.41;
  `studies/latent/out/nodens/spearman.csv`).
- Smoothing the trend does not fix this on real data; it worsens the fit
  (`studies/scales`).

So report $I_{\mathrm{rel}}$ over the window 1-2 contact diameters
({func}`smalti.compare.interaction_strength` with `window=(1, 2)`) and treat curves beyond
it as descriptive.

## Cell-cell values measure the packing shell

For two cell types, the window 1-2 contact diameters is the first shell around a cell. In
densely packed tissue every cell has neighbours there, so cell-cell $I_{\mathrm{rel}}$
values are shifted upwards by the packing itself: on the reference section every one of
the 231 cell-cell pairs has $I_{\mathrm{rel}} > 0$, mean 0.51, against 0.02 for
cell-microbe and 0.06 for microbe-microbe pairs
(`studies/genes/out/lumen_kernel_irel.csv`). Compare cell-cell pairs with each
other, not with zero: centre them, e.g. subtract the mean over the cell-cell pairs, before
reading a value as attraction or avoidance.

```python
t = smalti.compare.interaction_strength(fits, window=(1, 2), sizes=sizes)
cc = (t.block_a == "cell") & (t.block_b == "cell")
t.loc[cc, "centred"] = t.loc[cc, "mean"] - t.loc[cc, "mean"].mean()
```

Microbe points are reads, not bodies; they have no packing shell of this kind.

## Read from an ensemble of refits

The latent field and the embedding interaction start from random weights, and different
seeds end in somewhat different fits. Fit every model several times (5 seeds for the
poster), pass the list of fits to {func}`~smalti.compare.interaction_strength`, and read
the mean with its spread. A star means that the refits agree on the sign beyond their
spread (Benjamini-Hochberg over the pairs). It does not mean biological significance: it
cannot see a bias that all fits share, and one section per condition gives no biological
replicates.

## Check the tail

$\varphi(r, c, c') \to 0$ for large $r$ is expected: beyond a few contact diameters
neighbours should not matter. A curve that stays away from zero near $R$ (90 µm) carries
trend into the interaction; read such a pair with care, and compare with the trend maps
({func}`smalti.tl.fields`, {func}`smalti.pl.field`).

## Reads are not cells

A microbe point is one (bin, genus) pair with at least one read, not a bacterium. Its
density reflects the capture of microbial RNA, the read depth and the thinning of the
export (`data/README.md`); the numbers of microbe points of two genera, or of one genus in
two sections, are not abundances. In particular, the microbes of two sections were thinned
per genus with different keep probabilities, so compare interactions, not densities.

## The region mask is part of the trend

The domain's regions (e.g. tissue and lumen) enter the trend in two ways:

- the homogeneous density $\bar\lambda_r$ of each region sets the level of the ground
  intensity ({eq}`eq-trend` on the {doc}`model` page);
- the allowed types $A(r)$ restrict the mark distribution: cells only in the tissue,
  microbes in tissue and lumen.

A jump of a density at the tissue boundary is therefore given by the mask, not learned,
and the latent field only models the variation within the regions. An error in the mask
(e.g. lumen labelled as tissue) shows up as a trend or interaction artefact near the
boundary.

## Simulate and test

A model is a generative model: simulate it ({meth}`Smalti.simulate <smalti.Smalti.simulate>`)
and compare summary statistics of the data with the simulations
({meth}`Smalti.envelope <smalti.Smalti.envelope>`, by default 39 simulations). A rejected
envelope points to a missing part of the model. The default of 39 simulations suits one
pair or a few pairs; for a correction over many pairs, `envelope` warns and names the
number of simulations needed.
