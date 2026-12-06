# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WeaveStoreInNll placement helpers on their own (no kernel): stores per WMMA, the store window, where _weave puts
the store units, and the B-rotate accumulator map."""
import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Components.WeaveStoreInNll import _bRotateAcc, _placeUnits, _weaveWindow, weaveStoresPerWmma

pytestmark = pytest.mark.unit


def _state(svw, dest, mi=(16, 16, 1)):
  return {"MatrixInstM": mi[0], "MatrixInstN": mi[1], "MatrixInstB": mi[2], "WavefrontSize": 32,
          "StoreVectorWidth": svw, "ProblemType": {"DestDataType": DataType(dest)}}


@pytest.mark.parametrize("svw, dest, stores", [
  (8, "F8", 1), (4, "F8", 2), (2, "F8", 4), (1, "F8", 8),  # 8 outputs per lane on 16x16
  (8, "B", 1), (8, "S", 2),                                # 8 x f32 = 32 bytes: two 16-byte stores
], ids=["f8_svw8", "f8_svw4", "f8_svw2", "f8_svw1", "bf16_svw8", "f32_svw8"])
def test_stores_per_wmma(svw, dest, stores):
  assert weaveStoresPerWmma(_state(svw, dest)) == stores


@pytest.mark.parametrize("units, wmmas, window", [(32, 32, 1), (64, 32, 2), (128, 32, 4), (5, 32, 1), (3, 0, 3)])
def test_weave_window(units, wmmas, window):
  assert _weaveWindow(units, wmmas) == window


def test_place_units_follow_their_wmma():
  # Ready after WMMA 0 and 1: each goes behind the next WMMA (1, 2). Ready after WMMA 2: the next one is the last
  # WMMA, and what would follow it is left for after the sub-iteration (costs numWmmas).
  assert _placeUnits([0, 1, 2], numWmmas=4, window=1) == (1, 1 + 2 + 4)


def test_place_units_window_limits_each_wmma():
  # Four units ready after WMMA 0 with a window of 2: two behind WMMA 1, two behind WMMA 2.
  assert _placeUnits([0, 0, 0, 0], numWmmas=4, window=2) == (0, 1 + 1 + 2 + 2)


def test_place_units_left_after_last_wmma():
  # A unit that reads the last WMMA cannot go in front of it: it is left over and costs numWmmas.
  assert _placeUnits([0, 3], numWmmas=4, window=1) == (1, 1 + 4)


def test_b_rotate_acc_maps_half_a_wave_tile():
  kernel = {"MatrixInstM": 16, "MatrixInstN": 16, "MatrixInstB": 1, "WavefrontSize": 32, "MIWaveTile": [8, 4]}
  accsPerTile = 8
  # Tile (i, j) -> (i, (j + 2) % 4); the offset inside the tile is kept.
  assert _bRotateAcc(kernel, 0) == (2 * 8 + 0) * accsPerTile
  assert _bRotateAcc(kernel, (3 * 8 + 5) * accsPerTile + 7) == (1 * 8 + 5) * accsPerTile + 7
  # Rotating twice by half the wave tile is the identity.
  for acc in range(0, 8 * 4 * accsPerTile, 5):
    assert _bRotateAcc(kernel, _bRotateAcc(kernel, acc)) == acc
