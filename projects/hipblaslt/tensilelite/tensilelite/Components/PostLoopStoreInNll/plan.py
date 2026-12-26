# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll L1: what the PLSIN store is and where its stores go, from the solution state and abstract
sequences only (no writer, no rocisa instructions).

  gates           plsinOffReason / plsinRejectReason / assignPlsinGfx1250; a host's own limits in its host module
                  (ulm.ulmPlsinRejectReason)
  plsinMode       which host splits the kernel: NLL_SPLIT (in front of the NLL's last sub-iteration) or EARLY_EXIT
                  (HalfPLR: the main loop's last k step)
  store placement chooseWmmaOrder (the WMMA tile order that lets the stores go earliest), storeReadiness (the store
                  elements in the order the WMMAs finish them), planStoreWindows (which store units follow which WMMA)
  wave variants   plsinWaveVariants: A / B rotate leaves SIMD pair 1 with rotated accumulators (_rotateAcc), so the
                  even and odd waves store in their own order
"""

from ...Common.Utilities import isPlsinGfx1250Path
from ...Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar
from ...ExecutionPolicy import hasStaticAssignment, isPersistent, isStreamK
from ...SolutionStructs.segment_interleave import rotate_acc_tile_map as rotateAccTileMap
from .ulm import ulmPlsinRejectReason

PLSIN_KEY = "PostLoopStoreInNll"

# plsinMode
NLL_SPLIT = "nllSplit"
EARLY_EXIT = "earlyExit"
OFF = None

# plsinWaveVariants
PLAIN = "plain"
EVEN = "even"
ODD = "odd"

# Store backends by key; emit._STORE_BACKENDS holds the code of each.
_TDM_STORE_BACKEND = "TDMStoreInst"


def storeBackendName(state):
  """The store backend of the configuration, or None (buffer_store is not implemented yet)."""
  return _TDM_STORE_BACKEND if state["TDMStoreInst"] else None


def _storeBackendRejectReason(name, state):
  """Why the backend does not implement the PLSIN store for the configuration, or None. TDMStoreInst bounds edge tiles
  to D by tensor_dim, so it has no limit of its own; the outputs that keep edge masks there are rejected by
  plsinRejectReason."""
  return None


def plsinMode(state):
  """Which host splits the kernel: NLL_SPLIT (the NLL's last sub-iteration), EARLY_EXIT (HalfPLR 1 / 2 has no NLL: the
  main loop's last k step), or OFF."""
  if not isPlsinGfx1250Path(state):
    return OFF
  return EARLY_EXIT if state["HalfPLR"] else NLL_SPLIT


def plsinOffReason(state):
  """Why the PLSIN store cannot exist for this kernel (the key is turned off), or None."""
  if tuple(state["ISA"]) != (12, 5, 0):
    return "only gfx1250"
  if not state["EnableMatrixInstruction"]:
    return "needs MatrixInstruction"
  if state["UseSubtileImpl"]:
    return "the subtile path has its own NLL store"
  if state["PrefetchGlobalRead"] < 1 or (state["SuppressNoLoadLoop"] and not state["HalfPLR"]) \
      or state["ReuseAcrossPersistent"]:
    return "no NLL (PrefetchGlobalRead 0, SuppressNoLoadLoop without HalfPLR, or ReuseAcrossPersistent)"
  if plsinStoresPerWmma(state) > _MAX_STORES_PER_WMMA:
    return "%u stores per WMMA (StoreVectorWidth %u); PLSIN measured up to %u" \
      % (plsinStoresPerWmma(state), state["StoreVectorWidth"], _MAX_STORES_PER_WMMA)
  # NT reads A and B with ds_load_tr8: the loop schedule puts 24-40 of the last sub-iteration's loads after the
  # copied sub-iterations, and the copy issues them in one burst there.
  if state["HalfPLR"] and state["ProblemType"]["TLUA"] and state["ProblemType"]["TLUB"]:
    return "HalfPLR with A and B not unroll-major (NT): most of the last sub-iteration's ds_loads would follow the copy"
  # plsin_ok holds alpha == 1; with ScaleAB the store multiplies by alpha x scaleA x scaleB, read only in the store prep.
  if state["ProblemType"]["UseScaleAB"] == "Scalar":
    return "UseScaleAB Scalar: the PLSIN store has no alpha multiply, and alpha x scaleA x scaleB is unknown at plsin_ok"
  # Not validated: these kernels give wrong results on the GPU without the PLSIN store too.
  if state.get("AdaptiveGemmNTAB", 0) or state["ProblemType"].get("GroupedGemm", False):
    return "AdaptiveGemmNTAB / GroupedGemm: not validated"
  return None


# Measured up to 4:1 (StoreVectorWidth 2 at 16x16); 8:1 (StoreVectorWidth 1) is untested.
_MAX_STORES_PER_WMMA = 4


def plsinStoresPerWmma(state) -> int:
  """Stores a wave issues per WMMA of the last sub-iteration: the elements of one WMMA output per lane divided by
  StoreVectorWidth, each element taking one store per 16 bytes."""
  outputs = state["MatrixInstM"] * state["MatrixInstN"] * state["MatrixInstB"] // state["WavefrontSize"]
  svw = max(1, state["StoreVectorWidth"])
  elementBytes = svw * state["ProblemType"]["DestDataType"].numBytes()
  return max(1, outputs // svw) * max(1, -(-int(elementBytes) // 16))


def plsinRejectReason(state):
  """Why v1 does not implement the PLSIN store for this configuration, or None."""
  pt = state["ProblemType"]
  if state["KernelLanguage"] != "Assembly" or not state["BufferStore"]:
    return "needs an Assembly kernel with BufferStore"
  if state["LocalSplitU"] != 1 or state.get("NumWaveSplitK", 1) > 1 or state.get("WaveSplitK", False):
    return "LocalSplitU / WaveSplitK are not supported"
  if pt["NumIndicesSummation"] != 1:
    return "needs a single summation index"
  if pt["DataType"].isComplex() or pt["Sparse"]:
    return "complex and sparse are not supported"
  if pt["UseScaleAB"] == "Vector":
    return "UseScaleAB Vector is not supported"
  if pt["UseScaleCD"]:
    return "UseScaleCD is not implemented yet"
  # Bias, ScaleAlphaVec and a run-time activation are checked at run time (plsin_ok): when one is used the
  # workgroup takes the ordinary path. Features that always apply cannot be checked that way.
  if pt["UseBias"] and pt["BiasSrc"] != "D":
    return "bias from A / B is not supported"
  if pt["ActivationType"] not in ("none", "all", "hipblaslt_all"):
    return "a compile-time activation always applies"
  if pt["UseScaleAlphaVec"] and scaleAlphaSupportsDeviceScalar(pt["UseScaleAlphaVec"]):
    return "device-scalar alpha (read through the ScaleAlphaVec pointer) is not supported"
  if pt.get("OutputAmaxD", False) or pt["UseE"] or pt["Gradient"] or pt.get("UseGateResidual", False) \
      or pt.get("OutputPeerD", False):
    return "AmaxD / E / Gradient / gate residual / peer D are not implemented yet"
  if state.get("LDSTrStoreShuffle", 0):
    return "LDSTrStoreShuffle (accumulators shuffled before the store) is not supported"
  # PrefetchLocalRead is read after derivation, which sets it to 0 when it reaches LoopIters: the last sub-iteration
  # would then read A / B from LDS after the TDM store fence (a cross-wave WAR with PrefetchGlobalRead 1).
  if state["PrefetchLocalRead"] == 0:
    return "PrefetchLocalRead 0: the last sub-iteration reads A / B from LDS, which the store stages D in"
  if state["HalfPLR"]:
    if state["HalfPLR"] == 3:
      return "HalfPLR 3 is not implemented yet"
    if state.get("_StinkyTofuOptLevel") != 3:
      return "HalfPLR needs ScheduleIterAlg 4: StinkyTofu copies the loop's sub-iterations 0..L-2 into the PLSIN block"
  backend = storeBackendName(state)
  if backend is None:
    return "buffer_store is not implemented yet: needs TDMStoreInst"
  why = _storeBackendRejectReason(backend, state)
  if why is not None:
    return why
  if state["StoreRemapVectorWidth"]:
    return "StoreRemapVectorWidth is not supported"
  if state["DirectToVgprA"] or state["DirectToVgprB"]:
    return "DirectToVgpr (two NLL copies) is not supported"
  if state["TailloopInNll"] or state["UseCustomMainLoopSchedule"] > 0:
    return "TailloopInNll and custom main-loop schedules are not supported"
  if state.get("UseLoopModel", False):
    return ulmPlsinRejectReason(state)
  if pt.get("FusedA2A", "Disabled") != "Disabled":
    return "FusedA2A is not supported"
  return _persistentRejectReason(state)


def _persistentRejectReason(state):
  """The persistent kernels the PLSIN store implements: StreamK with the StaticGrid assignment, workspace fix-up
  (StreamKAtomic 0) and the linear fix-up, no XCC remap or debug mode. A tile takes the PLSIN path only when one
  workgroup runs it whole (emit._persistentPlsinOk)."""
  if not isPersistent(state):
    return None
  if not isStreamK(state):
    return "persistent kernels other than StreamK (DataParallel) are not implemented yet"
  if not hasStaticAssignment(state):
    return "StreamK with a DynamicWorkQueue / Hybrid assignment is not implemented yet"
  if state.get("StreamKAtomic", 0):
    return "StreamKAtomic is not implemented yet"
  if state.get("StreamKFixupTreeReduction", 0):
    return "StreamKFixupTreeReduction is not implemented yet"
  if state.get("PersistentXCCMapping", 0) or state.get("StreamKXCCMapping", 0):
    return "PersistentXCCMapping / StreamKXCCMapping is not implemented yet"
  if state.get("DebugStreamK", 0) or state.get("DebugPersistentKernelLoopForever", False):
    return "DebugStreamK / DebugPersistentKernelLoopForever are not supported"
  return None


def assignPlsinGfx1250(state, reject, printRejectionReason):
  """Resolve the key once derivation is done: turn it off where it cannot exist and reject what v1
  does not implement. OptNLL stays as the solution has it (legacy.plsinInThisNll splits it too)."""
  if tuple(state["ISA"]) != (12, 5, 0):
    return  # gfx950's PLSIN is the subtile store (Solution.assignPostLoopStoreInNll)
  if state.get(PLSIN_KEY, -1) != 1:
    state[PLSIN_KEY] = False
    return
  if plsinOffReason(state) is not None:
    state[PLSIN_KEY] = False
    return
  why = plsinRejectReason(state)
  if why is not None:
    reject(state, printRejectionReason, "%s: %s" % (PLSIN_KEY, why))


def _accTileLayout(state):
  """(accsPerTile, wt0, wt1): accumulator tile (i, j) starts at (j * wt0 + i) * accsPerTile."""
  accsPerTile = state["MatrixInstM"] * state["MatrixInstN"] * state["MatrixInstB"] // state["WavefrontSize"]
  return accsPerTile, state["MIWaveTile"][0], state["MIWaveTile"][1]


def _rotates(state) -> bool:
  """LDSSegmentARotate / LDSSegmentBRotate: SIMD pair 1 (odd waves) holds some accumulator tiles swapped."""
  return bool(state.get("LDSSegmentARotate") or state.get("LDSSegmentBRotate"))


def plsinWaveVariants(state):
  """[PLAIN], or [EVEN, ODD] with A / B rotate: SIMD pair 1 keeps its accumulators rotated (no un-swap on the PLSIN
  path) and stores them in its own order (_rotateAcc)."""
  return [EVEN, ODD] if _rotates(state) else [PLAIN]


def _rotateAcc(state, acc):
  """Accumulator of SIMD pair 1 that holds what acc holds after the epilogue un-swap (_bRotateUnswapAcc): A / B rotate
  leaves C tile (i, j) in tile rotate_acc_tile_map[(i, j)], the permutation the un-swap undoes."""
  accsPerTile, wt0, _ = _accTileLayout(state)
  t, r = divmod(acc, accsPerTile)
  j, i = divmod(t, wt0)
  i1, j1 = rotateAccTileMap(state).get((i, j), (i, j))
  return (j1 * wt0 + i1) * accsPerTile + r


def _plsinWindow(numUnits, numWmmas):
  """Store units per WMMA: more stores than WMMAs (StoreVectorWidth < 8 on 16x16 WMMAs) puts several behind
  one WMMA."""
  return max(1, -(-numUnits // max(1, numWmmas)))


def planStoreWindows(ready, numWmmas, window):
  """Which store units follow which WMMA. ready[k] = position (among the WMMAs) of the last WMMA store unit k reads,
  -1: none; the units come sorted by it (storeReadiness). A unit starts one WMMA after that one. Behind WMMA n
  (n < numWmmas - 1) go up to `window` ready units; what is left follows the last WMMA, in windows of the same size.

  Returns (windows, left): windows = [(n, [unit indices])] in program order, n = numWmmas - 1 for those after the last
  WMMA; left = the number of units after the last WMMA."""
  windows, nxt = [], 0
  for n in range(numWmmas - 1):
    win = []
    while len(win) < window and nxt < len(ready) and ready[nxt] < n:
      win.append(nxt)
      nxt += 1
    if win:
      windows.append((n, win))
  left = len(ready) - nxt
  while nxt < len(ready):
    win = list(range(nxt, min(len(ready), nxt + window)))
    nxt += len(win)
    windows.append((numWmmas - 1, win))
  return windows, left


def _placeUnits(ready, numWmmas, window):
  """(stores left after the last WMMA, sum of the WMMA index each store follows) when planStoreWindows places store
  units with these readiness values."""
  windows, left = planStoreWindows(sorted(ready), numWmmas, window)
  return left, sum(n * len(win) for n, win in windows if n < numWmmas - 1) + left * numWmmas


def chooseWmmaOrder(tileOf, need, window):
  """The order of the accumulator tiles that lets the stores go earliest. tileOf = the tile each WMMA of the region
  writes, in the region's order (a tile can take several WMMAs, which keep their order: the K order of one C block);
  need[k] = the region tiles store element k reads (acc <-> arch map).

  For any WMMA order an element's readiness is the position of the last WMMA writing one of its tiles. Three tile
  orders are scored by planStoreWindows (fewest stores left after the last WMMA, then the earliest placement): the
  region's own order; tiles by the first element that reads them; and greedily the tile that completes the most
  elements (ties: the first-element key). Nothing is assumed about SourceSwap, vector widths or A / B outer: the
  region's order can make every element wait for the last WMMA pass (e.g. A outer when each store reads one value of
  every A tile). Returns {tile: rank}."""
  numElements = len(need)
  tiles = list(dict.fromkeys(tileOf))  # the region's order (first appearance)
  first = {}
  for k, ts in enumerate(need):
    for t in ts:
      first[t] = min(first.get(t, k), k)
  firstKey = lambda t: (first.get(t, numElements), tiles.index(t))

  def greedy():
    done, order, left = set(), [], list(tiles)
    while left:
      t = max(left, key=lambda t: (sum(1 for ts in need if t in ts and ts <= done | {t} and not ts <= done),
                                   [-x for x in firstKey(t)]))
      order.append(t)
      left.remove(t)
      done.add(t)
    return order

  count = {t: tileOf.count(t) for t in tiles}

  def score(order):
    # The last WMMA of a tile, in WMMA positions.
    end, wpos = {}, 0
    for t in order:
      wpos += count[t]
      end[t] = wpos - 1
    return _placeUnits([max((end[t] for t in ts), default=-1) for ts in need], len(tileOf), window)

  candidates = [tiles, sorted(tiles, key=firstKey), greedy()]
  best = min(range(len(candidates)), key=lambda c: (score(candidates[c]), c))
  return {t: n for n, t in enumerate(candidates[best])}


def storeReadiness(elementTiles, tilePos):
  """The store elements in the order the WMMAs finish them. elementTiles[k] = the accumulator tiles element k reads;
  tilePos = {tile: position of the last WMMA of the region that writes it}. Returns (order, ready): order = element
  indices, ready[n] = the readiness of element order[n] (-1: no WMMA of the region writes it). Ties keep the generated
  order (rows ascending inside a tile). Units of one cost sorted by readiness place best (an exchange argument), so no
  other order is searched."""
  ready = [max((tilePos.get(t, -1) for t in ts), default=-1) for ts in elementTiles]
  order = sorted(range(len(ready)), key=lambda k: (ready[k], k))
  return order, [ready[k] for k in order]
