"""Run an existing figure script on the tanh fits, without changing the script.

- ``run_final_l800.load`` reads ``out/fits_final_l800_tanh/`` (the tanh fits
  of ``run_final_l800_tanh.py``): ``path`` and ``FITS`` of the module are
  replaced before the script is imported.
- ``TUMOUR_TANH=1``: ``studies/tumour/run_common.py`` reads ``out/fits_common_tanh/``.
- The script's ``OUT`` is redirected to ``studies/paper_regen/out/tanh/<script>/``,
  so its SIREN outputs stay untouched.
- ``studies/poster/make_figures.py``: ``Smalti.simulate`` of the seed-0 fit
  returns the first chain saved by ``a4_simulation.py``
  (``out/sim0_ref.npz``), and the G curves are those of the tanh simulations.

    uv run python studies/paper_regen/tanh_run.py studies/genes/curves_ref_examples.py [args]
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

os.environ["TUMOUR_TANH"] = "1"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "studies" / "genes", ROOT / "studies" / "tumour", ROOT / "examples" / "ntekas", HERE):
    sys.path.insert(0, str(p))

import run_final_l800 as RF  # noqa: E402
import run_final_l800_tanh as RT  # noqa: E402

RF.path, RF.FITS = RT.path, RT.FITS
TANH_OUT = HERE / "out" / "tanh"


def sim0(vocab):
    import numpy as np

    from smalti import PointPattern

    with np.load(HERE / "out" / "sim0_ref.npz") as z:
        names = [tuple(str(v).split("|", 1)) for v in z["vocab"]]
        assert names == [tuple(t) for t in vocab], "vocab of sim0_ref.npz differs"
        return PointPattern(z["xy"].astype(float), z["mark"], vocab)


def main() -> None:
    script = Path(sys.argv[1]).resolve()
    spec = importlib.util.spec_from_file_location(f"tanh_{script.stem}", script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    out = TANH_OUT / script.stem
    out.mkdir(parents=True, exist_ok=True)
    mod.OUT = out
    if script.name == "make_figures.py":  # the poster: first saved chain, tanh G curves
        from smalti import Smalti

        orig = Smalti.simulate

        def simulate(self, **kw):
            if self.seed == 0 and kw.get("rng") is not None:
                return sim0(self.split.fit.vocab), None
            return orig(self, **kw)

        Smalti.simulate = simulate
        genes = HERE / "out" / "tanh" / "genes_out"
        genes.mkdir(parents=True, exist_ok=True)
        for name in ("g_envelopes_ref_curves.csv", "g_envelopes_ref_tests.csv"):
            target = genes / "out" / name
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                target.symlink_to(HERE / "out" / name)
        mod.GENES = genes
    sys.argv = [str(script), *sys.argv[2:]]
    mod.main()


if __name__ == "__main__":
    main()
