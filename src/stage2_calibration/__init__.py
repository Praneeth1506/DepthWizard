"""Stage 2: turn Stage 1's relative depth into absolute height.

Tier C has **two distinct paths**, and conflating them has already caused
confusion:

* **GCP anchoring** (:mod:`stage2_calibration.gcp`) -- fit the transform from a
  handful of points whose true height is known. Works on any imagery,
  georeferenced or not, so it is testable on GAMUS today.
* **DEM anchoring** (:mod:`stage2_calibration.srtm`) -- fit against an
  overlapping coarse DEM. **Requires georeferencing**, so it cannot be
  validated on GAMUS at all. Built and measured; the DEM source is pluggable
  (:mod:`stage2_calibration.dem`), with Copernicus GLO-30 and SRTM both shipped.

**The branch point is reference heights first, georeferencing second**, and the
order matters: GCP anchoring never inspects a CRS, so non-georeferenced imagery
with supplied reference heights does get absolute metres. That is the path every
GAMUS number in ``docs/PROJECT_CONTEXT.md`` section 4.2 came from.

Tiers B (IM2ELEVATION) and A (RDAH-Net) are separate and not part of this
module.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .anchors import STRATEGIES, AnchorSet, sample_anchors
from .dem import (
    GLO30_VERTICAL_ACCURACY_M,
    CopernicusGLO30Source,
    DEMSource,
    DEMTile,
    LocalDEMSource,
    SkadiSRTMSource,
)
from .errors import CalibrationError, InsufficientAnchorsError, NotGeoreferencedError
from .fitters import (
    FITTERS,
    AffineFitter,
    FittedTransform,
    PolynomialFitter,
    RobustAffineFitter,
    get_fitter,
)
from .gcp import GCPCalibration, GCPCalibrator
from .srtm import (
    SRTM_VERTICAL_ACCURACY_M,
    DEMCalibrator,
    SRTMCalibration,
    SRTMCalibrator,
    ground_like_mask,
    resample_to_grid,
)

__all__ = [
    "__version__",
    "AnchorSet",
    "sample_anchors",
    "STRATEGIES",
    "CalibrationError",
    "InsufficientAnchorsError",
    "NotGeoreferencedError",
    "FittedTransform",
    "AffineFitter",
    "RobustAffineFitter",
    "PolynomialFitter",
    "FITTERS",
    "get_fitter",
    "GCPCalibration",
    "GCPCalibrator",
    "SRTMCalibrator",
    "DEMCalibrator",
    "SRTMCalibration",
    "SRTM_VERTICAL_ACCURACY_M",
    "GLO30_VERTICAL_ACCURACY_M",
    "ground_like_mask",
    "resample_to_grid",
    "DEMSource",
    "DEMTile",
    "SkadiSRTMSource",
    "CopernicusGLO30Source",
    "LocalDEMSource",
]
