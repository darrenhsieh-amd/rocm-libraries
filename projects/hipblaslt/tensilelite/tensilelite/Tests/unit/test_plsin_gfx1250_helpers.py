# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll placement helpers on their own (no kernel): stores per WMMA, the store window, where the store units go
(plan.planStoreWindows / storeReadiness / chooseWmmaOrder), the host mode and wave variants, the A / B rotate accumulator
map, the alpha == 1 test in front of the two PLSIN stores, and which loop exits HalfPLR retargets to the PLSIN blocks."""
import pytest

from tensilelite.Common.DataType import DataType
from types import SimpleNamespace

from rocisa.code import Label, Module
from rocisa.instruction import SCBranchSCC0, SCBranchSCC1, SNop

from tensilelite.Components.PostLoopStoreInNll.emit import _alphaIsOne
from tensilelite.Components.PostLoopStoreInNll.legacy import _plsinDirectExits
from tensilelite.Components.PostLoopStoreInNll.plan import EARLY_EXIT, EVEN, NLL_SPLIT, ODD, OFF, PLAIN, _placeUnits, \
  _plsinWindow, _rotateAcc, chooseWmmaOrder, planStoreWindows, plsinMode, plsinStoresPerWmma, plsinWaveVariants, \
  storeReadiness
from tensilelite.SolutionStructs.segment_interleave import rotate_acc_swaps, rotate_acc_tile_map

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


def test_b_rotate_acc_maps_half_a_wave_tile():
  kernel = {"MatrixInstM": 16, "MatrixInstN": 16, "MatrixInstB": 1, "WavefrontSize": 32, "MIWaveTile": [8, 4],
            "MIWaveGroup": [2, 2], "VectorWidthB": 1, "LDSSegmentBRotate": 1}
  accsPerTile = 8
  # Tile (i, j) -> (i, (j + 2) % 4); the offset inside the tile is kept.
  assert _rotateAcc(kernel, 0) == (2 * 8 + 0) * accsPerTile
  assert _rotateAcc(kernel, (3 * 8 + 5) * accsPerTile + 7) == (1 * 8 + 5) * accsPerTile + 7
  # Rotating twice by half the wave tile is the identity.
  for acc in range(0, 8 * 4 * accsPerTile, 5):
    assert _rotateAcc(kernel, _rotateAcc(kernel, acc)) == acc


def test_b_rotate_acc_follows_the_epilogue_unswap():
  # One permutation for the PLSIN store and the epilogue un-swap (rotate_acc_swaps): odd nV = 3 swaps tile
  # columns 0 and 2 and keeps the middle one.
  kernel = {"MatrixInstM": 16, "MatrixInstN": 16, "MatrixInstB": 1, "WavefrontSize": 32, "MIWaveTile": [4, 3],
            "MIWaveGroup": [2, 2], "VectorWidthB": 1, "LDSSegmentBRotate": 1}
  assert rotate_acc_swaps(kernel) == [("B-rotate", (i, 0), (i, 2)) for i in range(4)]
  accsPerTile = 8
  for j, k in ((0, 2), (1, 1), (2, 0)):
    assert _rotateAcc(kernel, (j * 4 + 3) * accsPerTile + 5) == (k * 4 + 3) * accsPerTile + 5


_ROTATE_BASE = {"MatrixInstM": 16, "MatrixInstN": 16, "MatrixInstB": 1, "WavefrontSize": 32, "MIWaveGroup": [1, 4],
                "VectorWidthA": 1, "VectorWidthB": 1, "LDSSegmentARotate": 1, "LDSSegmentBRotate": 0}


@pytest.mark.parametrize("state, pairs", [
  # A only: pair 1 holds A row tile i in i + WT0/2.
  ({"MIWaveTile": [4, 2]}, {((0, 0), (2, 0)), ((1, 0), (3, 0)), ((0, 1), (2, 1)), ((1, 1), (3, 1))}),
  # A only, odd nA = 3: the middle A group stays.
  ({"MIWaveTile": [3, 1]}, {((0, 0), (2, 0))}),
  # A + B: both halves, along both diagonals.
  ({"MIWaveTile": [2, 2], "LDSSegmentBRotate": 1}, {((0, 0), (1, 1)), ((0, 1), (1, 0))}),
  # A + B, odd nA = 3: A groups 0 and 2 swap, the middle one stays; B by half.
  ({"MIWaveTile": [3, 2], "LDSSegmentBRotate": 1}, {((0, 0), (2, 1)), ((1, 0), (1, 1)), ((2, 0), (0, 1))}),
  # A + B, odd nB = 3: A by half; B groups 0 and 2 swap, the middle one stays.
  ({"MIWaveTile": [2, 3], "LDSSegmentBRotate": 1}, {((0, 0), (1, 2)), ((1, 0), (0, 2)), ((0, 1), (1, 1))}),
], ids=["a_even", "a_odd", "ab_even", "ab_odd_a", "ab_odd_b"])
def test_rotate_acc_swaps_a_and_a_plus_b(state, pairs):
  """A-only and A+B rotate: the tile pairs the epilogue un-swap swaps back, each tile at most once, and the PLSIN store of
  SIMD pair 1 reads C tile (i, j) from its partner."""
  kernel = dict(_ROTATE_BASE, **state)
  swaps = rotate_acc_swaps(kernel)
  assert {(a, b) for _, a, b in swaps} == pairs
  assert {kind for kind, _, _ in swaps} == {"A+B-rotate" if kernel["LDSSegmentBRotate"] else "A-rotate"}
  tileMap = rotate_acc_tile_map(kernel)
  accsPerTile, wt0 = 8, kernel["MIWaveTile"][0]
  for (i, j), (i1, j1) in tileMap.items():
    assert _rotateAcc(kernel, (j * wt0 + i) * accsPerTile + 3) == (j1 * wt0 + i1) * accsPerTile + 3
  for acc in range(0, wt0 * kernel["MIWaveTile"][1] * accsPerTile):
    assert _rotateAcc(kernel, _rotateAcc(kernel, acc)) == acc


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


def _loop(exits, nops=0, exitComment="exit LoopL"):
  """Three loop copies, each ended by its exit (the last one by the branch back instead) after `nops` instructions."""
  loop = Module("loop")
  loop.add(Label("LoopBeginL", ""))
  for c in range(3):
    for _ in range(nops):
      loop.add(SNop(waitState=0, comment=""))
    if c < exits:
      loop.add(SCBranchSCC1(labelName=Label("LoopEndL", "").getLabelName(), comment=exitComment))
  loop.add(SCBranchSCC0(labelName=Label("LoopBeginL", "").getLabelName(), comment="restart LoopL"))
  return loop


_WRITER = SimpleNamespace(states=SimpleNamespace(indexChars="IJKL", unrollIdx=0), rapLabel=lambda name: name)
_KERNEL = {"ProblemType": {"IndicesSummation": [3]}}


def test_direct_exits_are_the_loop_copies_exits():
  loop = _loop(2)
  exits = _plsinDirectExits(_WRITER, _KERNEL, loop, 3, [10, 10, 10])
  assert [e.labelName for e in exits] == ["label_LoopEndL"] * 2
  # The very instructions in the loop, so retargeting one retargets the loop's branch.
  exits[0].labelName = "label_PostLoopStore_Entry1"
  assert [i.labelName for i in loop.flatitems() if isinstance(i, SCBranchSCC1)] == \
    ["label_PostLoopStore_Entry1", "label_LoopEndL"]


@pytest.mark.parametrize("exits, comment", [(1, "exit LoopL"), (2, "skip LoopL")], ids=["one_exit", "not_an_exit"])
def test_direct_exits_need_one_exit_per_copy_but_the_last(exits, comment):
  assert _plsinDirectExits(_WRITER, _KERNEL, _loop(exits, exitComment=comment), 3, [10, 10, 10]) is None


def test_direct_exits_only_within_short_branch_reach():
  # Copy 0's exit passes the rest of the loop and block 0; copy 1's also block 1.
  nops = 100
  rest0 = 2 * nops + 2 + 1  # copies 1 and 2, copy 1's exit, the branch back, and the exit itself
  fits = 16384 - rest0 - 12
  assert _plsinDirectExits(_WRITER, _KERNEL, _loop(2, nops), 3, [fits, 0, 0]) is not None
  assert _plsinDirectExits(_WRITER, _KERNEL, _loop(2, nops), 3, [fits + 1, 0, 0]) is None


# L1 store placement on abstract sequences (plan.py): no kernel, no instructions.


def test_plan_store_windows():
  # Window 1, 4 WMMAs: units ready after WMMA 0 and 1 follow WMMAs 1 and 2; the one ready after WMMA 2 meets the last
  # WMMA and follows it.
  assert planStoreWindows([0, 1, 2], 4, 1) == ([(1, [0]), (2, [1]), (3, [2])], 1)
  # Window 2: four units ready after WMMA 0 go two behind WMMA 1, two behind WMMA 2.
  assert planStoreWindows([0, 0, 0, 0], 4, 2) == ([(1, [0, 1]), (2, [2, 3])], 0)
  # No WMMA in the region (unknown buffer layout): every unit follows, in windows.
  assert planStoreWindows([-1, -1, -1], 0, 2) == ([(-1, [0, 1]), (-1, [2])], 3)


def test_place_units_scores_plan_store_windows():
  ready, wmmas, window = [0, 0, 1, 3, 5], 6, 1
  windows, left = planStoreWindows(ready, wmmas, window)
  assert _placeUnits(ready, wmmas, window) == (left, sum(n * len(w) for n, w in windows if n < wmmas - 1) + left * wmmas)


def test_store_readiness_sorts_by_last_wmma():
  # Element k reads tiles elementTiles[k]; tile t's last WMMA is at tilePos[t] (tile 9: not in the region).
  order, ready = storeReadiness([{0, 1}, {2}, {1}, {9}], {0: 0, 1: 3, 2: 1})
  assert order == [3, 1, 0, 2] and ready == [-1, 1, 3, 3]


def test_choose_wmma_order_puts_needed_tiles_first():
  # A outer: the region writes tiles 0..3, but every element needs a tile pair (0, 2) or (1, 3); the first-element
  # order (or greedy) finishes a pair two WMMAs earlier than the region's order.
  tileOf = [0, 1, 2, 3]
  need = [{0, 2}, {0, 2}, {1, 3}, {1, 3}]
  rank = chooseWmmaOrder(tileOf, need, 1)
  assert sorted(rank, key=rank.get)[:2] == [0, 2]
  # The region's order wins ties: one element per tile.
  assert chooseWmmaOrder(tileOf, [{0}, {1}, {2}, {3}], 1) == {0: 0, 1: 1, 2: 2, 3: 3}


def test_choose_wmma_order_keeps_multi_wmma_tiles_whole():
  # Tile 1 takes two WMMAs (two K steps): its readiness is its second WMMA.
  rank = chooseWmmaOrder([0, 1, 1, 2], [{1}, {0}, {2}], 1)
  assert set(rank) == {0, 1, 2}


@pytest.mark.parametrize("state, mode", [
  ({"ISA": (12, 5, 0), "PostLoopStoreInNll": True, "HalfPLR": 0}, NLL_SPLIT),
  ({"ISA": (12, 5, 0), "PostLoopStoreInNll": True, "HalfPLR": 2}, EARLY_EXIT),
  ({"ISA": (12, 5, 0), "PostLoopStoreInNll": False, "HalfPLR": 0}, OFF),
  ({"ISA": (9, 5, 0), "PostLoopStoreInNll": True, "HalfPLR": 0}, OFF),
], ids=["nll_split", "early_exit", "off", "gfx950"])
def test_plsin_mode(state, mode):
  assert plsinMode(state) == mode


@pytest.mark.parametrize("state, variants", [
  ({}, [PLAIN]), ({"LDSSegmentBRotate": 1}, [EVEN, ODD]), ({"LDSSegmentARotate": 1}, [EVEN, ODD]),
], ids=["plain", "b_rotate", "a_rotate"])
def test_plsin_wave_variants(state, variants):
  assert plsinWaveVariants(state) == variants
