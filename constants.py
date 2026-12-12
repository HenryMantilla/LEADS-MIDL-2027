"""Electrophysiological constants.

Kept in a leaf module with no project imports, so ``model`` and ``datasets``
can use them without depending on each other.
"""

from __future__ import annotations

import torch

LEAD_ORDER = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

# Kors regression: 12-lead -> Frank VCG (X, Y, Z), columns in LEAD_ORDER.
# Kors et al. (1990) publish it over (V1..V6, I, II); the derived limb leads
# III/aVR/aVL/aVF carry no weight. An earlier version kept the published column
# order, so it multiplied lead I by V1's coefficient and so on, and its Y/Z rows
# were wrong past the third entry. Checkpoints store this as a buffer, so an old
# checkpoint still loads the old matrix it was trained with.
#            I      II    III  aVR  aVL  aVF   V1     V2     V3     V4     V5     V6
KORS_MATRIX = (
    (0.38, -0.07, 0.0, 0.0, 0.0, 0.0, -0.13, 0.05, -0.01, 0.14, 0.06, 0.54),   # X
    (-0.07, 0.93, 0.0, 0.0, 0.0, 0.0, 0.06, -0.02, -0.05, 0.06, -0.17, 0.13),  # Y
    (0.11, -0.23, 0.0, 0.0, 0.0, 0.0, -0.43, -0.06, -0.14, -0.20, -0.11, 0.31),  # Z
)


def kors_tensor(dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """[3, 12] Kors transform as a tensor."""
    return torch.tensor(KORS_MATRIX, dtype=dtype)