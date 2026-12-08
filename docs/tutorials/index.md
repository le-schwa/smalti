# Tutorials

Step-by-step notebooks with their outputs. They are committed pre-run and are not
executed when the documentation is built; download one with the button at the
top of its page to run it yourself.

```{toctree}
:maxdepth: 1

basics
recovery
host_microbe
```

## Quick start

A first fit on toy data: 2,000 cells of three types in a 500 × 500 µm window.

```python
import numpy as np
import pandas as pd
import smalti
from smalti import Domain, PointPattern, Smalti

rng = np.random.default_rng(0)  # toy data: 2,000 cells of 3 types in 500 x 500 µm
df = pd.DataFrame({"x": rng.uniform(0, 500, 2000), "y": rng.uniform(0, 500, 2000),
                   "cell_type": rng.choice(["T cell", "B cell", "Macrophage"], 2000)})

pattern = PointPattern.from_dataframe(df, x="x", y="y", mark="cell_type", default_block="cell")
domain = Domain.rectangle(500, 500, px_um=5)  # one compartment, "window"
split = smalti.pp.thin(pattern, {"fit": 0.5, "val": 0.2, "test": 0.3}, seed=0)

# toy points are not segmented cells: no hard core
sm = Smalti(pattern, domain, support={"cell": "window"}, split=split, hard_core=None)
sm.fit()
sm.pnll()  # PNLL per point on the fit, val and test parts
sm.pl.interaction([("T cell", "B cell"), ("Macrophage", "Macrophage")])  # needs [plot]
```

## Worked examples

The repository contains scripts that run smalti end to end:

- [`examples/synthetic/`](https://github.com/le-schwa/smalti/tree/main/examples/synthetic):
  synthetic recovery. A marked Gibbs model with hand-set interaction curves is
  simulated, fitted with {class}`~smalti.Smalti`, and the fitted curves are
  compared with the truth. Needs no external data.
- [`examples/ntekas/`](https://github.com/le-schwa/smalti/tree/main/examples/ntekas):
  host cells and intestinal microbes from Stereo-seq (Ntekas et al.); see
  {doc}`../data` for how to obtain the data.
