"""The gene input of the final model on the reference section (``_final_l800``).

`smalti.pp.expression_field` with the Ntekas settings of
``examples/ntekas/genes.py`` on the fit cells of the reference split: the
generic artefact filter, vault RNAs, miRNAs, the 9 lumen-capture genes and the
10 long genes removed; the genes expressed in at least 5 % of the fit cells
(114); type-corrected log expression; Gaussian kernel means without a cut-off,
sd 150 µm at the tissue nodes and 800 µm at the lumen nodes; every gene
standardised per region.

The poster's input was built by the original script, now
``studies/archive/genes_versions/build_final_l800.py``; this one gives the same
values bit for bit. If ``out/covariates_genes_final_l800.npz`` exists, it is
compared with the rebuilt input and not overwritten; otherwise it is written,
with ``out/build_summary_final_l800.json``.

    caffeinate -i uv run python studies/genes/build_final_l800.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "ntekas"))

OUT = HERE / "out"
CELL_HOST = ROOT.parent / "st-analysis" / "data" / "processed" / "GSM8516368_cell_host.h5ad"


def main() -> None:
    import anndata
    from evaluate import SUPPORT, load_data
    from genes import gene_input

    from smalti.model import quadrature

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, domain, split = load_data()
    quad = quadrature(domain, split.fit, SUPPORT, spacing_um=20.0)
    cov, info = gene_input(anndata.read_h5ad(CELL_HOST), quad, domain, split.fit, return_info=True)
    path = OUT / "covariates_genes_final_l800.npz"
    if path.exists():
        with np.load(path) as z:
            same = (np.array_equal(z["xy"], quad.xy) and list(z["names"]) == list(cov.names)
                    and np.array_equal(z["values"], cov.values))  # fmt: skip
        print(f"{path.name} exists, not overwritten; rebuilt input identical: {same}")
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(path, values=cov.values, names=np.array(cov.names), xy=quad.xy)
        summary = {"genes": info["genes"], "n_genes": len(info["genes"]),
                   "removed": {k: len(v) for k, v in info["removed"].items()},
                   "n_nodes": info["n_nodes"], "min_kernel_weight": info["min_weight"]}  # fmt: skip
        (OUT / "build_summary_final_l800.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(info['genes'])} genes, nodes {info['n_nodes']}; {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
