"""The gene input of the final model on the Ntekas sections (dataset-specific settings).

`smalti.pp.expression_field` with the settings of the ml4spatialbio poster
(smalti's default model): the generic artefact filter of smalti,
two further small-RNA patterns, and two gene lists found on the reference
section GSM8516368 (``studies/genes``):

- `LUMEN_CAPTURE`: 9 genes whose reads in the lumen come from microbial RNA
  captured by the host probes, not from host cells (``studies/genes/build.py``);
- `LONG_GENES`: 10 long genes that dominated two axes of the lumen check of the
  first gene input (``studies/genes/build_v2.py``).

Kernel sd 150 µm at the tissue nodes and 800 µm at the lumen nodes; genes
expressed in at least 5 % of the fit cells.
"""

from __future__ import annotations

from types import MappingProxyType

LUMEN_CAPTURE = ("CMSS1", "LARS2", "CDK8", "HID1", "CFAP77", "CAMK1D", "GPHN", "IL31RA", "PEAK1")
LONG_GENES = ("SGCD", "BLNK", "TTLL7", "SETBP1", "CTNNA3", "NEU2", "TET1", "HIRIP3", "UMPS", "APOH")
#: small RNAs beyond `smalti.pp.ARTEFACT_PATTERNS` (gene names are upper case in these files)
EXTRA_PATTERNS = MappingProxyType({"vault RNA": r"^VAULTRC", "miRNA": r"^MIR\d"})
REGION_SD = MappingProxyType({"tissue": 150.0, "lumen": 800.0})
MIN_FRAC = 0.05


def gene_input(adata, quad, domain, fit, **kw):
    """`smalti.pp.expression_field` with the settings of the final model.

    ``fit`` is the fit part of the split; ``kw`` go to `expression_field`
    (e.g. ``return_info=True``).
    """
    from smalti.pp import expression_field

    return expression_field(
        adata,
        quad,
        domain,
        fit,
        region_sd=REGION_SD,
        exclude_artefacts=True,
        exclude_patterns=EXTRA_PATTERNS,
        exclude_genes=LUMEN_CAPTURE + LONG_GENES,
        min_frac=MIN_FRAC,
        **kw,
    )
