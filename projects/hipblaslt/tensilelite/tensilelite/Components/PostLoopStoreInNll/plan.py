# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll L1: what the PLSIN store is and where its stores go, from the solution state and abstract
sequences only (no writer, no rocisa instructions).

  gates           plsinOffReason / plsinRejectReason / assignPlsin
  plsinMode       which host splits the kernel: NLL_SPLIT (in front of the NLL's last sub-iteration) or EARLY_EXIT
                  (HalfPLR: the main loop's last k step)
  region          plsinRegion: where the PLSIN path splits off an abstract sequence and the LDS fence point (the
                  first point the store may write the staging LDS)
  store placement chooseWmmaOrder (the WMMA tile order that lets the stores go earliest), storeReadiness (the store
                  elements in the order the WMMAs finish them), planStoreWindows (which store units follow which WMMA:
                  their VALU and their stores, held back by the fence and the data VGPR ring)
  wave variants   plsinWaveVariants: A / B rotate leaves SIMD pair 1 with rotated accumulators (rotateAcc), so the
                  even and odd waves store in their own order
"""

from typing import NamedTuple

from ...Common.Utilities import isPlsinOn, supportsPlsin
from ...Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar
from ...ExecutionPolicy import hasStaticAssignment, isPersistent, isStreamK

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

# The data VGPRs of the interleaved store, in store windows: one being computed, one waiting to store, one in flight.
RING_WINDOWS = 3

# Abstract sequence items (plsinRegion): a WMMA, an LDS read, anything else.
SEQ_WMMA = "wmma"
SEQ_LDS_READ = "ldsRead"
SEQ_OTHER = "other"


class SeqItem(NamedTuple):
  """One item of an abstract sequence: its kind, and for an LDS read whether it reads the LDS the store stages D in."""
  kind: str
  readsStaging: bool = False


class PlsinRegion(NamedTuple):
  """plsinRegion's answer, in positions of the sequence: split = the first item the PLSIN path copies; fence = the first
  item the store may follow (no LDS read of the staging area at or after it). fenceWmmas = the unit planStoreWindows
  takes it in: 0 when nothing is read (fence = split, the store setup goes in front of the region), else the WMMAs up to
  the first one behind the fence; the store setup (its workgroup barrier drains the read) follows that WMMA, so the read
  has one WMMA to return. Past the region's WMMAs (+1) when no WMMA follows the read: the setup follows the region."""
  split: int
  fence: int
  fenceWmmas: int


def storeBackendName(state):
  """The store backend of the configuration, or None (buffer_store is not implemented yet)."""
  return _TDM_STORE_BACKEND if state["TDMStoreInst"] else None


def plsinMode(state):
  """Which host splits the kernel: NLL_SPLIT (the NLL's last sub-iteration), EARLY_EXIT (HalfPLR 1 / 2 has no NLL: the
  main loop's last k step), or OFF."""
  if not isPlsinOn(state):
    return OFF
  return EARLY_EXIT if state["HalfPLR"] else NLL_SPLIT


def plsinOffReason(state):
  """Why the PLSIN store cannot exist for this kernel (the key is turned off), or None."""
  if not supportsPlsin(tuple(state["ISA"])):
    return "the ISA has no PLSIN store (archCap SupportsPostLoopStoreInNll)"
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
  if state["HalfPLR"] and state["ProblemType"]["TLUA"] and state["ProblemType"]["TLUB"]:
    return "HalfPLR with A and B not unroll-major (NT) is not supported yet"
  # The PLSIN guard holds alpha == 1; with ScaleAB the store multiplies by alpha x scaleA x scaleB, read only in the
  # store prep.
  if state["ProblemType"]["UseScaleAB"] == "Scalar":
    return "UseScaleAB Scalar: the PLSIN store has no alpha multiply, and alpha x scaleA x scaleB is unknown at the " \
      "PLSIN guard"
  if state.get("AdaptiveGemmNTAB", 0) or state["ProblemType"].get("GroupedGemm", False):
    return "AdaptiveGemmNTAB / GroupedGemm: not validated yet"
  return None


# Measured up to 4:1 (StoreVectorWidth 2 at 16x16); 8:1 (StoreVectorWidth 1) is untested.
_MAX_STORES_PER_WMMA = 4


def plsinStoresPerWmma(state) -> int:
  """Stores a wave issues per WMMA of the region the store interleaves into: the elements of one WMMA output per
  lane divided by StoreVectorWidth, each element taking one store per 16 bytes."""
  outputs = wmmaTileAccs(state)
  svw = max(1, state["StoreVectorWidth"])
  elementBytes = svw * state["ProblemType"]["DestDataType"].numBytes()
  return max(1, outputs // svw) * max(1, -(-int(elementBytes) // 16))


def plsinRejectReason(state):
  """Why the PLSIN store is not implemented for this configuration yet, or None."""
  pt = state["ProblemType"]
  if state["KernelLanguage"] != "Assembly" or not state["BufferStore"]:
    return "needs an Assembly kernel with BufferStore"
  if state["LocalSplitU"] != 1 or state.get("NumWaveSplitK", 1) > 1 or state.get("WaveSplitK", False):
    return "LocalSplitU / WaveSplitK are not supported"
  # emit._reorderWmmas keeps a tile's WMMAs together, so InnerUnroll > 1 would run them back to back on one
  # accumulator (the K order inside a sub-iteration).
  if state["InnerUnroll"] != 1:
    return "InnerUnroll > 1 is not implemented yet"
  if pt["NumIndicesSummation"] != 1:
    return "needs a single summation index"
  if pt["DataType"].isComplex() or pt["Sparse"]:
    return "complex and sparse are not supported"
  # The store placement maps accumulator VGPRs to WMMA tiles at one VGPR per value (wmmaTileAccs); 16-bit
  # accumulators pack two values per VGPR.
  if pt["ComputeDataType"].isHalf() or pt["ComputeDataType"].isBFloat16():
    return "fp16 / bf16 accumulators are not supported yet"
  if pt["UseScaleAB"] == "Vector":
    return "UseScaleAB Vector is not supported"
  if pt["UseScaleCD"]:
    return "UseScaleCD is not implemented yet"
  # Bias, ScaleAlphaVec and a run-time activation are checked at run time (the PLSIN guard): when one is used the
  # workgroup takes the ordinary path. Features that always apply cannot be checked that way.
  if pt["UseBias"] and pt["BiasSrc"] != "D":
    return "bias from A / B is not supported"
  if pt["UseScaleAlphaVec"] and scaleAlphaSupportsDeviceScalar(pt["UseScaleAlphaVec"]):
    return "device-scalar alpha (read through the ScaleAlphaVec pointer) is not supported"
  if pt.get("OutputAmaxD", False) or pt["UseE"] or pt["Gradient"] or pt.get("UseGateResidual", False) \
      or pt.get("OutputPeerD", False):
    return "AmaxD / E / Gradient / gate residual / peer D are not implemented yet"
  if state.get("LDSTrStoreShuffle", 0):
    return "LDSTrStoreShuffle (accumulators shuffled before the store) is not supported"
  # PrefetchLocalRead is read after derivation, which sets it to 0 when it reaches LoopIters: the region would then
  # read A / B from LDS after the TDM store fence (a cross-wave WAR with PrefetchGlobalRead 1).
  if state["PrefetchLocalRead"] == 0:
    return "PrefetchLocalRead 0: the region reads A / B from LDS, which the store stages D in"
  if state["HalfPLR"]:
    if state["HalfPLR"] == 3:
      return "HalfPLR 3 is not implemented yet"
    if state.get("_StinkyTofuOptLevel") != 3:
      return "HalfPLR needs ScheduleIterAlg 4: StinkyTofu copies the loop's sub-iterations 0..L-2 into the PLSIN block"
  backend = storeBackendName(state)
  if backend is None:
    return "buffer_store is not implemented yet: needs TDMStoreInst"
  if state["StoreRemapVectorWidth"]:
    return "StoreRemapVectorWidth is not supported"
  if state["DirectToVgprA"] or state["DirectToVgprB"]:
    return "DirectToVgpr (two NLL copies) is not supported"
  if state["TailloopInNll"] or state["UseCustomMainLoopSchedule"] > 0:
    return "TailloopInNll and custom main-loop schedules are not supported"
  if state.get("UseLoopModel", False):
    return "UseLoopModel (its own NLL) is not implemented yet"
  if pt.get("FusedA2A", "Disabled") != "Disabled":
    return "FusedA2A is not supported"
  if state.get("WmmaHiPrec", 0):
    return "WmmaHiPrec is not supported yet"
  return _persistentRejectReason(state)


def _persistentRejectReason(state):
  """The persistent kernels the PLSIN store implements: StreamK with the StaticGrid assignment, workspace fix-up
  (StreamKAtomic 0) and the linear fix-up, no XCC remap or debug mode. A tile takes the PLSIN path only when one
  workgroup runs it whole (emit._persistentGuard)."""
  if not isPersistent(state):
    return None
  if not isStreamK(state):
    return "persistent kernels other than StreamK (DataParallel) are not implemented yet"
  if not hasStaticAssignment(state):
    # The PLSIN guard's parallel-reduction term (AddressFlags == 0, in front of the Beta term) is the StaticGrid one.
    # The dynamic paths signal a parallel reduction with a mode bit (flags are set), pack mode bits into skTiles and
    # set sgprSkPartialIdx (= Beta's SGPR) per work item: supporting them needs a term that reads Beta before that.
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


def assignPlsin(state, reject, printRejectionReason):
  """Resolve the key once derivation is done: turn it off where it cannot exist and reject what
  is not implemented yet. OptNLL stays as the solution has it (legacy.plsinInThisNll splits it too)."""
  if not supportsPlsin(tuple(state["ISA"])):
    return  # elsewhere PLSIN is the subtile store (Solution.assignPostLoopStoreInNll)
  if state.get(PLSIN_KEY, -1) != 1:
    state[PLSIN_KEY] = False
    return
  if plsinOffReason(state) is not None:
    state[PLSIN_KEY] = False
    return
  why = plsinRejectReason(state)
  if why is not None:
    reject(state, printRejectionReason, "%s: %s" % (PLSIN_KEY, why))


def wmmaTileAccs(state):
  """The accumulators (C values) of one WMMA tile per lane. Accumulator tile (i, j) of a wave starts at
  (j * MIWaveTile[0] + i) * wmmaTileAccs."""
  return state["MatrixInstM"] * state["MatrixInstN"] * state["MatrixInstB"] // state["WavefrontSize"]


def _rotates(state) -> bool:
  """LDSSegmentARotate / LDSSegmentBRotate: SIMD pair 1 (odd waves) holds some accumulator tiles swapped."""
  return bool(state.get("LDSSegmentARotate") or state.get("LDSSegmentBRotate"))


def plsinWaveVariants(state):
  """[PLAIN], or [EVEN, ODD] with A / B rotate: SIMD pair 1 keeps its accumulators rotated (no un-swap on the PLSIN
  path) and stores them in its own order (rotateAcc)."""
  return [EVEN, ODD] if _rotates(state) else [PLAIN]


def rotateAccTileMap(swaps):
  """{(i, j): (i', j')} for every tile the epilogue un-swap swaps (swaps = KernelWriterAssembly._rotateAccSwaps):
  SIMD pair 1 holds C tile (i, j) in its tile (i', j')."""
  m = {}
  for _, a, b in swaps:
    assert a not in m and b not in m, "%s: rotate swaps tile twice" % PLSIN_KEY
    m[a], m[b] = b, a
  return m


def rotateAcc(state, tileMap, acc):
  """Accumulator of SIMD pair 1 that holds what acc holds after the epilogue un-swap (_bRotateUnswapAcc): A / B rotate
  leaves C tile (i, j) in tile tileMap[(i, j)] (rotateAccTileMap), the permutation the un-swap undoes."""
  accsPerTile, wt0 = wmmaTileAccs(state), state["MIWaveTile"][0]
  t, r = divmod(acc, accsPerTile)
  j, i = divmod(t, wt0)
  i1, j1 = tileMap.get((i, j), (i, j))
  return (j1 * wt0 + i1) * accsPerTile + r


def plsinWindow(numUnits, numWmmas):
  """Store units per WMMA: more stores than WMMAs (StoreVectorWidth < 8 on 16x16 WMMAs) puts several behind
  one WMMA."""
  return max(1, -(-numUnits // max(1, numWmmas)))


def plsinRegion(seq, stagingAliased):
  """Where the PLSIN path starts in an abstract sequence (SeqItems, program order) and its LDS fence.

  split: the legacy hosts hand the region they split (the last sub-iteration of the NLL / of a HalfPLR block), so the
  path starts at its first item. A host that hands a longer sequence (UseLoopModel: the last drain; not implemented
  yet) moves the split to the earliest WMMA the store order needs moved, with the dependence edges of that order.
  fence: the store stages D in LDS; when the staging area overlays LDS the region still reads (stagingAliased: the
  TDMStoreInst staging overlays the A / B buffers), the store waits for the last such read; otherwise fence = split."""
  split = 0
  fence = split
  if stagingAliased:
    for i in range(split, len(seq)):
      if seq[i].kind == SEQ_LDS_READ and seq[i].readsStaging:
        fence = i + 1
  if fence == split:
    return PlsinRegion(split, fence, 0)
  return PlsinRegion(split, fence, sum(1 for it in seq[split:fence] if it.kind == SEQ_WMMA) + 1)


class StoreWindow(NamedTuple):
  """What follows WMMA n of the region (n = the last WMMA: after the region): the VALU / SALU of the compute units,
  then the stores of the units in front of them."""
  n: int
  compute: list
  stores: list


def planStoreWindows(ready, numWmmas, window, fence=0, ringWindows=RING_WINDOWS):
  """Which store units follow which WMMA. ready[k] = position (among the WMMAs) of the last WMMA store unit k reads,
  -1: none; the units come sorted by it (storeReadiness). A unit starts one WMMA after that one. Behind WMMA n
  (n < numWmmas - 1) a window computes up to `window` ready units and then stores the windows computed before it
  (one switch from stores back to VALU per window, and no store waits for its own cvt); what is left follows the last
  WMMA, in windows of the same size, and the last window stores at the end.

  fence = the WMMAs that go before any store (plsinRegion.fenceWmmas; 0: none; numWmmas + 1: the read follows the last
  WMMA): a window behind WMMA n < fence - 1 computes but keeps its stores, and the window behind WMMA fence - 1 (behind
  the store setup) sends all that wait. ringWindows = the windows whose data VGPRs are held (one in flight, so at most
  ringWindows - 1 computed and waiting); a window that would exceed it is not computed until the stores can go.

  Returns (windows, left): windows = [StoreWindow] in program order; left = the units computed after the last WMMA."""
  assert 0 <= fence <= max(numWmmas, 0) + 1, (fence, numWmmas)
  windows, nxt, waiting = [], 0, []
  for n in range(numWmmas - 1):
    canStore = n + 1 >= fence
    win = []
    if canStore or len(waiting) < ringWindows - 1:
      while len(win) < window and nxt < len(ready) and ready[nxt] < n:
        win.append(nxt)
        nxt += 1
    if win or (canStore and n + 1 == fence and waiting):
      stores = [k for w in waiting for k in w] if canStore else []
      if canStore:
        waiting = []
      if win:
        waiting.append(win)
      windows.append(StoreWindow(n, win, stores))
  left = len(ready) - nxt
  while nxt < len(ready):
    win = list(range(nxt, min(len(ready), nxt + window)))
    nxt += len(win)
    windows.append(StoreWindow(numWmmas - 1, win, [k for w in waiting for k in w]))
    waiting = [win]
  if waiting:
    windows.append(StoreWindow(numWmmas - 1, [], [k for w in waiting for k in w]))
  return windows, left


def _placeUnits(ready, numWmmas, window):
  """(stores left after the last WMMA, sum of the WMMA index each store follows) when planStoreWindows places store
  units with these readiness values."""
  windows, left = planStoreWindows(sorted(ready), numWmmas, window)
  return left, sum(w.n * len(w.compute) for w in windows if w.n < numWmmas - 1) + left * numWmmas


def chooseWmmaOrder(tileOf, need, window):
  """The order of the accumulator tiles that lets the stores go earliest. tileOf = the tile each WMMA of the region
  writes, in the region's order (a tile can take several WMMAs, which keep their order: the K order of one C block);
  need[k] = the region tiles store element k reads (acc <-> arch map).

  For any WMMA order an element's readiness is the position of the last WMMA writing one of its tiles. Two tile
  orders are scored by planStoreWindows (fewest stores left after the last WMMA, then the earliest placement): the
  region's own order, and the tiles by the first element (in the store list) that reads them. Nothing is assumed
  about SourceSwap, vector widths or A / B outer: the region's order can make every element wait for the last WMMA
  pass (e.g. A outer when each store reads one value of every A tile). Returns {tile: rank}."""
  numElements = len(need)
  tiles = list(dict.fromkeys(tileOf))  # the region's order (first appearance)
  first = {}
  for k, ts in enumerate(need):
    for t in ts:
      first[t] = min(first.get(t, k), k)
  firstKey = lambda t: (first.get(t, numElements), tiles.index(t))

  count = {t: tileOf.count(t) for t in tiles}

  def score(order):
    # The last WMMA of a tile, in WMMA positions.
    end, wpos = {}, 0
    for t in order:
      wpos += count[t]
      end[t] = wpos - 1
    return _placeUnits([max((end[t] for t in ts), default=-1) for ts in need], len(tileOf), window)

  candidates = [tiles, sorted(tiles, key=firstKey)]
  best = min(range(len(candidates)), key=lambda c: (score(candidates[c]), c))
  return {t: n for n, t in enumerate(candidates[best])}


def batchReadiness(ready, elementsPerBatch):
  """ready (storeReadiness order) with every element of a store batch ready when its last one is: a batch reads the
  accumulators of all its elements in front of its first store (emit._storeUnits puts that in the first element's
  unit). Stays sorted."""
  return [max(ready[k - k % elementsPerBatch:k - k % elementsPerBatch + elementsPerBatch]) for k in range(len(ready))]


def storeReadiness(elementTiles, tilePos):
  """The store elements in the order the WMMAs finish them. elementTiles[k] = the accumulator tiles element k reads;
  tilePos = {tile: position of the last WMMA of the region that writes it}. Returns (order, ready): order = element
  indices, ready[n] = the readiness of element order[n] (-1: no WMMA of the region writes it). Ties keep the generated
  order (rows ascending inside a tile). Units of one cost sorted by readiness place best (an exchange argument), so no
  other order is searched."""
  ready = [max((tilePos.get(t, -1) for t in ts), default=-1) for ts in elementTiles]
  order = sorted(range(len(ready)), key=lambda k: (ready[k], k))
  return order, [ready[k] for k in order]
