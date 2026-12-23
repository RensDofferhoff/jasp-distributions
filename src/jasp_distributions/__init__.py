"""NEO JASP Python Distributions module (`jaspDistributionsNeo`)."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import jasp

from ._ld_engine import LD_ANALYSES, LD_OPTIONS_MODELS, LDCommonOptions
from .compare_continuous import (
    CompareContinuousDistributionsOptions,
    compare_continuous_distributions,
)

_UI_DIR = Path(str(files("jasp_distributions") / "jaspDistributionsNeo"))

_ALL_ANALYSES = {
    **LD_ANALYSES,
    "compareContinuousDistributions": compare_continuous_distributions,
}

MODULE = jasp.JaspModule(
    name="jaspDistributionsNeo",
    version="0.1.0",
    analyses=_ALL_ANALYSES,
    isolation="shared",
    ui_dir=_UI_DIR if _UI_DIR.is_dir() else None,
)

__all__ = [
    "CompareContinuousDistributionsOptions",
    "LDCommonOptions",
    "LD_ANALYSES",
    "LD_OPTIONS_MODELS",
    "MODULE",
    "compare_continuous_distributions",
]
