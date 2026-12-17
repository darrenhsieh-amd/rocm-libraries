# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll placement helpers on their own (no kernel): stores per WMMA, the store window, where _interleaveStores puts
the store units, the B-rotate accumulator map, and the alpha == 1 test in front of the two PLSIN stores."""
import pytest

from tensilelite.Common.DataType import DataType
from tensilelite.Components.PostLoopStoreInNll import _alphaIsOne, _placeUnits, _plsinWindow, plsinStoresPerWmma

pytestmark = pytest.mark.unit


def _state(svw, dest, mi=(16, 16, 1)):
  return {"MatrixInstM": mi[0], "MatrixInstN": mi[1], "MatrixInstB": mi[2], "WavefrontSize": 32,
          "StoreVectorWidth": svw, "ProblemType": {"DestDataType": DataType(dest)}}


@pytest.mark.parametrize("svw, dest, stores", [
  (8, "F8", 1), (4, "F8", 2), (2, "F8", 4), (1, "F8", 8),  # 8 outputs per lane on 16x16
  (8, "B", 1), (8, "S", 2),                                # 8 x f32 = 32 bytes: two 16-byte stores
], ids=["f8_svw8", "f8_svw4", "f8_svw2", "f8_svw1", "bf16_svw8", "f32_svw8"])
def test_stores_per_wmma(svw, dest, stores):
  assert plsinStoresPerWmma(_state(svw, dest)) == stores


@pytest.mark.parametrize("units, wmmas, window", [(32, 32, 1), (64, 32, 2), (128, 32, 4), (5, 32, 1), (3, 0, 3)])
def test_plsin_window(units, wmmas, window):
  assert _plsinWindow(units, wmmas) == window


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


@pytest.mark.parametrize("compute, hpa, streamK, code", [
  ("S", True, 0, ["s_cmp_eq_u32 s[sgprAlpha], 1.0"]),
  ("H", False, 0, ["s_mov_b32 s10, 0x3c003c00", "s_cmp_eq_u32 s[sgprAlpha], s10"]),  # packed half 1.0
  ("H", True, 3, ["s_cmp_eq_u32 s[sgprAlpha], 1.0"]),  # persistent HPA half: alpha is fp32
  ("B", False, 0, ["s_mov_b32 s10, 0x3f803f80", "s_cmp_eq_u32 s[sgprAlpha], s10"]),
  ("I", False, 0, ["s_cmp_eq_u32 s[sgprAlpha], 1"]),
  ("D", False, 0, ["s_mov_b32 s10, 0x0", "s_mov_b32 s11, 0x3ff00000", "s_cmp_eq_u64 s[sgprAlpha:sgprAlpha+1], s[10:11]"]),
], ids=["f32", "f16", "f16_hpa_persistent", "bf16", "i32", "f64"])
def test_alpha_is_one(compute, hpa, streamK, code):
  # The same compare as the OptNLL guard's, in the compute type, so W_a1 is taken exactly when OptNLL would be.
  kernel = {"ProblemType": {"ComputeDataType": DataType(compute), "HighPrecisionAccumulate": hpa}, "StreamK": streamK}
  assert [str(inst).split("//")[0].strip() for inst in _alphaIsOne(kernel, 10).flatitems()] == code
