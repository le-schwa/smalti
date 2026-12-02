"""The covariates of the Ntekas latent field, with and without the density channels.

``covariates.py`` writes two files, both standardised channel by channel over
the nodes of the reference quadrature:

``out/covariates_ref_nodens.npz`` (the default)
    9 channels: the 8 smoothed expression PCs and the signed lumen depth.
    Nothing in them is a smoothed count of the fitted points.

``out/covariates_ref_nb68.npz`` (reproduction only)
    The 11 channels of st-analysis nb68 / ``recommended-sat`` and the workshop
    paper: the 9 above plus ``mic:logdens`` and ``cell:logdens``, the log
    densities of the fit points. They give the trend a self-signal (the
    field learns where the fitted points are) and bias the interaction
    (``studies/identifiability``), so they are no longer a default. The file
    is kept because the saved reference fits of ``fit_latent.py``
    (``out/model_latent*.pt``) were fitted on these channels and can only be
    loaded and evaluated with them.

The older ``out/covariates_ref_smalti.npz`` holds the same 11 channels as the
nb68 file; nothing reads it any more.

    from latent_covariates import covariates
    Smalti(..., intensity="latent", covariates=covariates)                # 9 channels
    Smalti(..., covariates=partial(covariates, with_density=True))        # nb68
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from smalti.pp import Covariates

OUT = Path(__file__).resolve().parent / "out"
NODENS = OUT / "covariates_ref_nodens.npz"
NB68 = OUT / "covariates_ref_nb68.npz"
DENSITY_CHANNELS = ("mic:logdens", "cell:logdens")


def path(with_density: bool = False) -> Path:
    return NB68 if with_density else NODENS


def covariates(quad, split=None, *, with_density: bool = False) -> Covariates:
    """The covariates on ``quad`` (the reference quadrature), as `Smalti` calls them.

    ``with_density=True`` gives the 11 nb68 channels (reproduction of the
    saved reference fits); the default the 9 without the density channels.
    """
    with np.load(path(with_density)) as z:
        if not np.array_equal(z["xy"], quad.xy):
            raise ValueError(f"{path(with_density).name} is not on this quadrature; "
                             "rerun covariates.py")  # fmt: skip
        return Covariates(z["values"], tuple(str(n) for n in z["names"]), quad)
