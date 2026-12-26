# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll: interleave the D store into the last sub-iteration of the no-load loop (gfx1250).

Without it, the D store of a tile runs after the no-load loop (NLL), behind its last WMMA. With it,
a tile that can take the simple store decides so before the NLL's last sub-iteration and runs its own
copy of that sub-iteration, with the store of every B tile placed after the WMMAs that finish it:

  NLL sub-iterations 0 .. LoopIters-2          shared by both paths
  plsin_ok ?  -- no -->  last sub-iteration, post-loop store (unchanged)
     | yes
  last sub-iteration copy + D store  -->  kernel end

plsin_ok is decided at run time per workgroup: GSU == 1, beta == 0, alpha == 1 and K needs no tail loop. Every other
tile keeps today's path. Edge tiles take the PLSIN path too: the store backend bounds them (_StoreBackend). A kernel
with a run-time epilogue (bias / ScaleAlphaVec / activation a call may leave off) loads those kernargs early in the
prologue and folds them into one SGPR, plsinNoEpilogue, in front of the first wait for the tensor loads
(plsinEpilogueFlag); plsin_ok reads it.
The PLSIN store has no alpha multiply: one store only, so the code after it stays where it was (a second store with
alpha moved the code behind it by thousands of instructions and cost more than it saved).

OptNLL stays. Its guard already holds GSU == 1, beta == 0, alpha == 1, no edge and no K tail, so it gets its own split
in front of its last sub-iteration, with only the run-time epilogue left to check; the rest keep the OptNLL store.
The split in the ordinary NLL checks every term and takes the alpha == 1 tiles OptNLL does not (edge tiles).

HalfPLR (1 or 2) has no NLL: the main loop's last k step plays its part. A workgroup that takes the PLSIN path leaves the loop one
k step early, at the loop's own entry / exit tests, so the loop code and its schedule do not change; the PLSIN block
after the loop runs that k step (plsinHplrBlock):

  prologue               plsinExit = plsin_ok ? 1 : 0;  lastCopy = (k steps - 1) % 3        (two SGPRs; in front of
                         the first wait for the tensor loads, where the wave idles)
  loop exits             LoopCounterL <= plsinExit   (== 0 before: the same test for every other workgroup; the entry
                         test keeps 0, so a single k step runs in the loop and takes the ordinary path). Loop copy c - 1
                         leaves straight for PLSIN block c's entry (the last copy falls through to LoopEndL, block 0's)
  block entries          LoopCounterL == 0 -> ordinary path; else PLSIN block c (one per loop copy, in that copy's
                         register layout): its sub-iterations 0 .. L-2 as the loop schedule has them (WMMAs and local
                         reads; StinkyTofu copies them in) -> its last sub-iteration with the D store interleaved in.
                         An exit too far for a short branch keeps a dispatch at LoopEndL on lastCopy instead.

StreamK (persistent): plsin_ok also asks for a whole, real tile (_persistentPlsinOk; HalfPLR: _persistentPlsinOkValue, per
tile in front of the main loop), the PLSIN path ends with a long branch to PersistentLoopClose, and with HalfPLR the
run-time epilogue term is one kernel-wide flag set in front of the persistent loop (plsinEpilogueFlag). With a spatial
cluster the HalfPLR plsin_ok has no phantom term: the peers of a cluster share the work item, so they leave the main loop
together (a phantom peer on the ordinary path would run the loop's last k step, with its cluster barrier, alone); the
phantom peer's TDM store is skipped in the flush instead.

The key is resolved by assignPlsinGfx1250: it is turned off where the kernel has no NLL or the store
does not fit (plsinOffReason), and a solution asking for it in a configuration v1 does not implement is
rejected (plsinRejectReason).

How the interleaved units store D is the store backend's part (_StoreBackend): its gate, its accumulator-free prep, the
setup in front of the interleaved sub-iteration, and which instruction ends a unit. v1 has one backend, TDMStoreInst.
"""

import copy as copy_module
import re
from contextlib import contextmanager, nullcontext
from copy import copy as shallowCopy, deepcopy

from rocisa import countInstruction
from rocisa.code import Label, Module, RegSet, ValueSet
from rocisa.container import ContinuousRegister, sgpr, vgpr
from rocisa.functions import scalarStaticDivideAndRemainder
from rocisa.instruction import DSLoadInstruction, DSOrB32, DSStoreInstruction, Instruction, MFMAInstruction, \
  MXMFMAInstruction, SAndB32, SBranch, SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SCmpEQU64, SCSelectB32, SSubU32, \
  SMovB32, SOrB32, SWaitCnt, SLongBranchPositive, VReadfirstlaneB32

from ..Activation import ActivationType
from ..Common import DataDirection, persistentSpatialCluster
from ..Common.Utilities import isPlsinGfx1250Path
from ..Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar
from ..ExecutionPolicy import hasStaticAssignment, isPersistent, isStreamK
from ..SolutionStructs.segment_interleave import b_rotate_tile as bRotateTile
from ..KernelWriterModules import accToArchMapper, mapAcctoArchRegs

PLSIN_KEY = "PostLoopStoreInNll"
# A WMMA: plain, or MX (scaled, its own instruction class).
_WMMA = (MFMAInstruction, MXMFMAInstruction)

# endSummation label of the PLSIN path; endSummation keeps the UNDEFs for the post-loop copy.
PLSIN_SUMMATION_END_LABEL = "Summation_End_PostLoopStore"
PLSIN_SKIP_LABEL = "PostLoopStore_End"
PLSIN_SHARED_LABEL = "PostLoopStore_Shared"
# s_cbranch reaches +-32K instructions; past this size the skip branch goes long.
_SHORT_BRANCH_MAX_INSTS = 16384
# HalfPLR unrolls the main loop into three copies (loopCopies): the last k step runs in copy (k steps - 1) % 3.
_HPLR_LOOP_COPIES = 3
# StinkyTofu reads registers from these instruction groups (rocisa Modules of the name; PlsinGroupTags.hpp): one loop
# exit compare `s_cmp_le_u32 LoopCounterL, plsinExit`, and the prologue SALUs whose last one writes lastCopy.
PLSIN_LOOP_EXIT_GROUP = "plsinLoopExit"
PLSIN_LAST_COPY_GROUP = "plsinLastCopy"


class _StoreBackend:
  """How the PLSIN path stores D. The interleaving itself (unit order, windows, the SIMD pair split) does not depend on it.

  A unit's stores are the instructions isStore matches; everything else of the unit is its compute. plsin_ok has
  no M / N edge term, so a backend must bound edge tiles itself."""
  name = None

  @staticmethod
  def applies(state) -> bool:
    raise NotImplementedError

  @staticmethod
  def rejectReason(state):
    """Why this backend does not implement the PLSIN store for the configuration, or None."""
    return None

  @staticmethod
  def prep(writer, kernel) -> Module:
    """Store code that reads no accumulator, once per PLSIN split, in the store prep."""
    return Module("PostLoopStore store backend prep")

  @staticmethod
  def beginStore(writer, setup: Module):
    """In front of each interleaved sub-iteration: setup takes what the store needs there."""

  @staticmethod
  def isStore(item) -> bool:
    raise NotImplementedError

  @staticmethod
  def end(writer):
    """Clear the writer state the backend set for the PLSIN path."""


class _TdmStoreBackend(_StoreBackend):
  """TDMStoreInst: the units stage D in LDS (ds_store) and one tensor_store_from_lds per wave stores the tile, bounded
  to D by tensor_dim (tdmStoreSinglePath), so an edge tile takes the PLSIN path with the code of an inner one. The outputs that
  keep edge masks there (E, Gradient, gate residual, AmaxD) are rejected by plsinRejectReason."""
  name = "TDMStoreInst"

  @staticmethod
  def applies(state) -> bool:
    return bool(state["TDMStoreInst"])


  @staticmethod
  def prep(writer, kernel) -> Module:
    from .TDMStoreInst import emitTDMStorePlsinPrep  # TDMStoreInst imports through Components
    # The staged-tile address and the TDM descriptor read no accumulator: here, not after the last WMMA.
    module, writer.states.plsinTdmPrep = emitTDMStorePlsinPrep(writer, kernel)
    return module

  @staticmethod
  def beginStore(writer, setup: Module):
    # The barrier after every wave's last LDS read and the lane's address in the staged tile, in front of the
    # interleaved sub-iteration, which reads no LDS; GlobalWriteBatch fills it.
    writer.states.plsinTdmSetup = setup
    writer.states.plsinTdmFolds = {}

  @staticmethod
  def isStore(item) -> bool:
    # The ds_store that stages D in LDS (the PLSIN store has no other DS store). The LDS no-op atomic (ds_or_b32)
    # the flush runs after the last staging store belongs to the tail.
    return isinstance(item, DSStoreInstruction) and not isinstance(item, DSOrB32)

  @staticmethod
  def end(writer):
    writer.states.plsinTdmSetup = None
    writer.states.plsinTdmFolds = None
    writer.states.plsinTdmPrep = None


_STORE_BACKENDS = (_TdmStoreBackend,)


def _storeBackend(state):
  """The store backend of the configuration, or None (buffer_store is not implemented yet)."""
  return next((b for b in _STORE_BACKENDS if b.applies(state)), None)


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
  if state["HalfPLR"]:
    if state["HalfPLR"] == 3:
      return "HalfPLR 3 is not implemented yet"
    if state.get("_StinkyTofuOptLevel") != 3:
      return "HalfPLR needs ScheduleIterAlg 4: StinkyTofu copies the loop's sub-iterations 0..L-2 into the PLSIN block"
  backend = _storeBackend(state)
  if backend is None:
    return "buffer_store is not implemented yet: needs TDMStoreInst"
  why = backend.rejectReason(state)
  if why is not None:
    return why
  if state.get("LDSSegmentARotate"):
    return "LDSSegmentARotate (A and A+B rotate) is not implemented yet"
  if state.get("LDSSegmentBRotate"):
    why = _bRotateRejectReason(state)
    if why is not None:
      return why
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
  return _persistentRejectReason(state)


def _persistentRejectReason(state):
  """The persistent kernels the PLSIN store implements: StreamK with the StaticGrid assignment, workspace fix-up
  (StreamKAtomic 0) and the linear fix-up, no XCC remap or debug mode. A tile takes the PLSIN path only when one
  workgroup runs it whole (_persistentPlsinOk)."""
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


def _bRotateRejectReason(state):
  """B-rotate layouts the PLSIN store is validated on: MIWaveGroup [2,2] with an even nV = MIWaveTile[1] /
  VectorWidthB (MX: nV == 2). The other LDSSegmentBRotate layouts (odd nV, [4,1] / [1,4], MX with nV > 2) are not."""
  vwb, wt1 = state["VectorWidthB"], state["MIWaveTile"][1]
  nV = wt1 // vwb if vwb > 0 else 0
  mx = bool(state["ProblemType"].get("MXBlockA") or state["ProblemType"].get("MXBlockB"))
  if list(state["MIWaveGroup"]) != [2, 2] or nV % 2 or (mx and nV != 2):
    return "LDSSegmentBRotate with MIWaveGroup %s, nV %u%s is not implemented yet (validated: [2,2], even nV, MX nV 2)" \
      % (list(state["MIWaveGroup"]), nV, " (MX)" if mx else "")
  return None


def assignPlsinGfx1250(state, reject, printRejectionReason):
  """Resolve the key once derivation is done: turn it off where it cannot exist and reject what v1
  does not implement. OptNLL stays as the solution has it (plsinInThisNll splits it too)."""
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


def plsinInThisNll(kernel, isOptNLL, isNGLL, NLLindex, NLLnum, useTailloopInNll):
  """Where this NLL takes a PLSIN split: "opt" (OptNLL: its tiles take the PLSIN store without alpha), "ord" (the ordinary NLL), or
  None (NGLL, a tail loop in the NLL, an NLL that is not the last)."""
  if not isPlsinGfx1250Path(kernel) or isNGLL or useTailloopInNll or NLLindex != NLLnum - 1:
    return None
  return "opt" if isOptNLL else "ord"


# Run-time epilogue: features a kernel carries but a call may leave off. The PLSIN path is generated without
# them; plsin_ok sends a workgroup whose call uses one to the ordinary path.


def plsinEpilogueTerms(kernel):
  """Store kernargs that must be 0 for the PLSIN path: the bias / ScaleAlphaVec pointers (null) and the
  run-time activation type (none)."""
  if not isPlsinGfx1250Path(kernel):
    return []
  pt = kernel["ProblemType"]
  terms = []
  if pt["UseBias"]:
    terms.append("AddressBias")
  if pt["UseScaleAlphaVec"]:
    terms.append("AddressScaleAlphaVec")
  if pt["ActivationType"] in ("all", "hipblaslt_all") and kernel["ActivationFused"]:
    terms.append("ActivationType")
  return terms


def _storeArgOffsets(writer, kernel, name):
  """(normal, ArgType 2) byte offsets of a store kernarg; layout as in loadFusedEpilogueStoreSgprs."""
  names = writer.states.numStoreSgprNames
  sizes = writer.states.numStoreSgprNameSizes
  assert name in names, "%s: %s is not a store kernarg" % (PLSIN_KEY, name)
  normal = writer.argLoader.getOffset() + sum(sizes[:names.index(name)]) * 4
  if not kernel["ProblemType"]["SupportUserArgs"]:
    return normal, None
  ui = writer.states.userArgsInfo
  sav = ui.scaleASize + ui.scaleBSize + ui.scaleCSize + ui.scaleDSize
  bias = sav + ui.scaleAlphaVecSize
  act = bias + ui.biasSize + ui.factorDimSize + ui.eSize
  ext = writer.externalArgLoader.getOffset() + {"AddressScaleAlphaVec": sav, "AddressBias": bias,
                                                "ActivationType": act + ui.activationSize - 4}[name]
  return normal, ext


def plsinSharedStoreSgprs(writer, kernel) -> bool:
  """Whether the store kernargs can be loaded once, at the NLL start, into the SGPRs endSummation would give
  them, and be shared by plsin_ok and both paths. Needs every main-loop SGPR dead from the NLL start on: no
  tail loop, other summation loop or next persistent tile after this NLL."""
  return bool(writer.states.numStoreSgprToLoad) and kernel["NoTailLoop"] and not writer.states.tailloopInNll \
    and not kernel["HalfPLR"] and not isPersistent(kernel) and writer.states.otherSummationLoops == 0 \
    and writer.states.actualSummationLoops == 1 and not writer.states.rapDeferSgprUndef \
    and not writer._plsinFusedFlagEligible(kernel)


def plsinEpilogueLoad(writer, kernel, where="ord"):
  """At the start of the NLL that holds the PLSIN split, issue the kernarg loads plsin_ok needs, without
  waiting; the NLL sub-iterations in front of the split hide the latency.

  Shared (plsinSharedStoreSgprs): release the main-loop SGPRs here instead of in endSummation and load all
  store kernargs into the SGPRs endSummation would have taken; neither endSummation (PLSIN path, ordinary
  path) loads them again. Otherwise (a tail loop still reads main-loop SGPRs): load only the run-time
  epilogue kernargs into temporaries that go back to the pool after plsin_ok.

  where "opt" (OptNLL, generated on copies of the register pools): no UNDEFs, the ordinary NLL follows in the file; the
  set of lent SGPR variables is put back when OptNLL ends (plsinOptNllEnd). where "prologue" (plsinPrologueEpilogueLoad):
  the run-time epilogue kernargs only, into temporaries; the NLL then loads none of them (plsinNoEpilogue holds them)."""
  writer.states.plsinEpilogueRegs = None
  if where == "opt":
    writer.states.plsinOptNllLent = set(writer.states.freeSgprVarPool)
  if plsinSharedStoreSgprs(writer, kernel) and where != "prologue":
    module = Module("PostLoopStore store kernargs")
    module.addComment1("%s: store kernargs for plsin_ok and both paths (no wait here)" % PLSIN_KEY)
    # The pool moves made between here and endSummation, so the store SGPRs land where they would have.
    writer.removeSgprVarFromPool("SrdWS")
    for tc in ("A", "B", "MXSA", "MXSB"):
      writer.removeSgprVarFromPool("GlobalReadIncs%s" % tc)
    module.add(writer.releasePostLoopSgprs(writer.postLoopKeptSgprs(kernel), emit=(where != "opt")))
    module.addModuleAsFlatItems(writer.loadStoreSgprs(kernel, noSkipLoad=False))
    writer.states.plsinStoreSgprsLoaded = True
    return module
  terms = plsinEpilogueTerms(kernel)
  module = Module("PostLoopStore epilogue kernargs")
  if not terms or (writer.states.plsinNoEpilogueSgpr is not None and where != "prologue"):
    return module
  module.addComment1("%s: load %s for plsin_ok (no wait here)" % (PLSIN_KEY, ", ".join(terms)))
  dwords = [(t, 1 if t == "ActivationType" else 2) for t in terms]
  total = sum(n for _, n in dwords)
  base = writer.sgprPool.checkOutAligned(max(total, 4), 2, tag="plsinEpilogueRegs", preventOverflow=False)
  regs, r = [], base
  for name, n in dwords:
    regs.append((name, r, n))
    r += n

  def loadAll(ext):
    m = Module("PostLoopStore epilogue loads")
    for name, reg, n in regs:
      off = _storeArgOffsets(writer, kernel, name)[1 if ext else 0]
      for d in range(n):
        m.add(writer.argLoader.loadKernArg(reg + d, "KernArgAddress", sgprOffset=hex(off + 4 * d), dword=1))
    return m

  if kernel["ProblemType"]["SupportUserArgs"]:
    extLabel = Label(writer.labels.getNameInc("PostLoopStore_EpilogueExt"), "")
    doneLabel = Label(writer.labels.getNameInc("PostLoopStore_EpilogueLoaded"), "")
    writer.cmpNamedArgTypeEq(module, 2, "ArgType == 2: epilogue kernargs in the user struct")
    module.add(SCBranchSCC1(labelName=extLabel.getLabelName(), comment="ArgType == 2"))
    module.add(loadAll(False))
    module.add(SBranch(labelName=doneLabel.getLabelName()))
    module.add(extLabel)
    module.add(loadAll(True))
    module.add(doneLabel)
  else:
    module.add(loadAll(False))
  writer.states.plsinEpilogueRegs = (base, regs)
  return module


def _plsinEpilogueOk(writer, kernel, skipLabel, isLongBranch):
  """plsin_ok term: every run-time epilogue kernarg is 0 (plsinNoEpilogue, folded in the prologue)."""
  module = Module("plsin_ok epilogue")
  flag = writer.states.plsinNoEpilogueSgpr
  if flag is not None:
    module.add(SCmpEQU32(src0=sgpr(flag), src1=1, comment="plsinNoEpilogue (set in the prologue)"))
    with (writer.allocTmpSgpr(3, tag="plsinEpilogueOk") if isLongBranch else nullcontext()) as tmpSgprInfo:
      module.add(_branchOut(writer, skipLabel, isLongBranch, tmpSgprInfo)("the call uses a run-time epilogue"))
    return module
  if writer.states.plsinStoreSgprsLoaded:
    terms = plsinEpilogueTerms(kernel)
    if not terms:
      return module
    words = ["%s+%u" % (t, d) for t in terms for d in range(1 if t == "ActivationType" else 2)]
    module.add(SWaitCnt(kmcnt=0, comment="%s: store kernargs (issued at the NLL start)" % PLSIN_KEY))
    nTmp = 3 if isLongBranch else (1 if len(words) > 1 else 0)
    with (writer.allocTmpSgpr(nTmp, tag="plsinEpilogueOk") if nTmp else nullcontext()) as tmpSgprInfo:
      if len(words) == 1:  # ActivationType only
        acc = words[0]
      else:
        acc = tmpSgprInfo.idx
        module.add(SOrB32(dst=sgpr(acc), src0=sgpr(words[0]), src1=sgpr(words[1]), comment="%s | %s" % (words[0], words[1])))
        for w in words[2:]:
          module.add(SOrB32(dst=sgpr(acc), src0=sgpr(w), src1=sgpr(acc), comment="|= %s" % w))
      module.add(SCmpEQU32(src0=sgpr(acc), src1=0, comment="bias / ScaleAlphaVec null, activation none ?"))
      if isLongBranch:
        module.add(writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo,
                                         comment="the call uses a run-time epilogue"))
      else:
        module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(), comment="the call uses a run-time epilogue"))
    return module
  # Temporaries: works on those registers only (the OR goes to the last one; a long branch borrows the first
  # three of the >= 4 checked out, after the compare), so it adds none.
  if not writer.states.plsinEpilogueRegs:
    return module
  base, regs = writer.states.plsinEpilogueRegs
  words = [(name, reg + d, d) for name, reg, n in regs for d in range(n)]
  acc = words[-1][1]
  module.add(SWaitCnt(kmcnt=0, comment="%s: epilogue kernargs (issued by plsinEpilogueLoad)" % PLSIN_KEY))
  for name, reg, d in words[:-1]:
    module.add(SOrB32(dst=sgpr(acc), src0=sgpr(reg), src1=sgpr(acc), comment="|= %s[%u]" % (name, d)))
  module.add(SCmpEQU32(src0=sgpr(acc), src1=0, comment="bias / ScaleAlphaVec null, activation none ?"))
  if isLongBranch:
    assert base % 2 == 0
    module.add(writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=ContinuousRegister(base, 3),
                                     comment="the call uses a run-time epilogue"))
  else:
    module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(), comment="the call uses a run-time epilogue"))
  return module


def _releaseEpilogueRegs(writer, checkIn=True):
  if writer.states.plsinEpilogueRegs and checkIn:
    base, regs = writer.states.plsinEpilogueRegs
    writer.sgprPool.checkIn(base)
  writer.states.plsinEpilogueRegs = None


@contextmanager
def _withoutRuntimeEpilogue(writer, kernel):
  """Generate store code as if the kernel had no run-time epilogue: plsin_ok has checked that bias and
  ScaleAlphaVec are null and the activation is none."""
  pt = kernel["ProblemType"]
  if not plsinEpilogueTerms(kernel):
    yield
    return
  saved = (pt, writer.states.useBias, kernel["ActivationFuncCall"], writer.states.FactorDim, writer.states.pureGemmArgBit)
  pure = shallowCopy(pt)
  pure.state = dict(pt.state)
  pure["UseBias"] = 0
  pure["UseScaleAlphaVec"] = 0
  pure["ActivationType"] = ActivationType("none")
  kernel["ProblemType"] = pure
  writer.states.useBias = DataDirection.NONE
  kernel["ActivationFuncCall"] = False
  writer.states.FactorDim = 0
  # The PLSIN store is already the pure-gemm store: no pure pass to branch to on the host bit.
  writer.states.pureGemmArgBit = False
  try:
    yield
  finally:
    kernel["ProblemType"], writer.states.useBias, kernel["ActivationFuncCall"], writer.states.FactorDim, \
      writer.states.pureGemmArgBit = saved


def _plsinOkCheck(writer, kernel, skipLabel, isLongBranch, epilogueOnly=False):
  """plsin_ok: fall through when this workgroup takes the PLSIN path, else branch to skipLabel. epilogueOnly (OptNLL):
  its guard holds the other terms. A persistent kernel also needs the tile to be this workgroup's whole tile."""
  module = Module("plsin_ok")
  persistent = isPersistent(kernel)
  if epilogueOnly:
    module.addComment1("%s: plsin_ok in OptNLL = no run-time epilogue%s (the OptNLL guard holds the rest)"
                       % (PLSIN_KEY, ", a whole StreamK tile" if persistent else ""))
    module.add(_plsinEpilogueOk(writer, kernel, skipLabel, isLongBranch))
    _releaseEpilogueRegs(writer, checkIn=False)
    if persistent:
      with writer.allocTmpSgpr(4, tag="plsinOkCheck") as tmpSgprInfo:
        module.add(_persistentPlsinOk(writer, kernel, _branchOut(writer, skipLabel, isLongBranch, tmpSgprInfo)))
    return module
  module.addComment1("%s: plsin_ok = no run-time epilogue, GSU == 1, beta == 0, alpha == 1, no K tail%s (the store bounds "
                     "edge tiles)" % (PLSIN_KEY, ", a whole StreamK tile" if persistent else ""))
  # First, on the registers loaded at the NLL start, which go back to the pool before the other terms take theirs.
  module.add(_plsinEpilogueOk(writer, kernel, skipLabel, isLongBranch))
  _releaseEpilogueRegs(writer, checkIn=False)  # plsinSplit returned them to the pool before the body
  if writer.states.plsinNoEpilogueSgpr is not None and not persistent:
    # the last reader (OptNLL's check came first)
    writer.sgprPool.checkIn(writer.states.plsinNoEpilogueSgpr)
    writer.states.plsinNoEpilogueSgpr = None
  with writer.allocTmpSgpr(4, tag="plsinOkCheck") as tmpSgprInfo:
    tmpSgpr = tmpSgprInfo.idx
    branchOut = _branchOut(writer, skipLabel, isLongBranch, tmpSgprInfo)
    if kernel["GlobalSplitU"] != 0:
      module.add(SAndB32(dst=sgpr(tmpSgpr), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=1, comment="GSU == 1 ?"))
      module.add(branchOut("branch if GSU != 1"))
    module.add(writer.checkIsBetaZero(kernel, tmpSgprInfo, skipLabel, isLongBranch=isLongBranch, posNeg=1))
    module.add(_alphaIsOne(kernel, tmpSgpr))
    module.add(branchOut("alpha != 1: the PLSIN store has no alpha multiply"))
    if not kernel["NoTailLoop"]:
      # Same test as the OptNLL guard: K % DepthU == 0.
      loopChar = writer.states.indexChars[kernel["ProblemType"]["IndicesSummation"][writer.states.unrollIdx]]
      module.add(scalarStaticDivideAndRemainder(tmpSgpr, tmpSgpr+1, "SizesSum+%u" % writer.states.unrollIdx,
                                                kernel["DepthU"], ContinuousRegister(tmpSgpr+2, 2), 2))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=0, comment="numIter%s == 0" % loopChar))
      module.add(branchOut("skip if tail loop required"))
    if persistent:
      module.add(_persistentPlsinOk(writer, kernel, branchOut))
  return module


def _branchOut(writer, skipLabel, isLongBranch, tmpSgprInfo):
  """A branch to skipLabel when SCC is 0: long past s_cbranch reach."""
  def branch(comment):
    if isLongBranch:
      return writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment=comment)
    return SCBranchSCC0(labelName=skipLabel.getLabelName(), comment=comment)
  return branch


def _persistentConstCmp(writer, kernel, name, compare):
  """compare(sgpr index) on the persistent constant name, read back from its VGPR when the kernel keeps them there."""
  module = Module("persistent constant %s" % name)
  s = writer.acquirePersistentConstSgpr(kernel, name)
  if writer.isPersistentConstantsToVgprEnabled(kernel):
    module.add(VReadfirstlaneB32(dst=sgpr(s), src=vgpr(writer.states.persistentConstVgprs[name])))
  module.add(compare(s))
  writer.releasePersistentConstSgpr(s)
  return module


def _persistentPlsinOk(writer, kernel, branchOut):
  """The StreamK part of plsin_ok: the tile the ordinary store sends to SK_Store (one workgroup ran it from its first
  k step to its last, no parallel reduction) and a real one (a phantom cluster peer skips the store). Partials,
  fix-ups and parallel reductions keep their path. The phantom test has to be here: the PLSIN split comes before the
  one after Summation_End."""
  module = Module("plsin_ok StreamK tile")
  if persistentSpatialCluster(kernel):
    module.add(SCmpEQU32(src0=sgpr("PersistentPhantomTile"), src1=0, comment="phantom tile?"))
    module.add(branchOut("phantom tiles skip the store"))
  # Parallel reduction (the GSU0 store) = AddressFlags == 0 and skTiles != 1.
  notParallel = Label(writer.labels.getNameInc("PostLoopStore_NotParallelReduction"), "")
  module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="synchronizer?"))
  module.add(SCBranchSCC0(labelName=notParallel.getLabelName(), comment="AddressFlags != 0: not a parallel reduction"))
  module.add(_persistentConstCmp(writer, kernel, "skTiles",
                                 lambda s: SCmpEQU32(src0=sgpr(s), src1=1, comment="skTiles == 1 ?")))
  module.add(branchOut("parallel reduction: keep its store"))
  module.add(notParallel)
  module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
  module.add(branchOut("not the first part of the tile"))
  module.add(_persistentConstCmp(writer, kernel, "ItersPerTile",
                                 lambda s: SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(s),
                                                     comment="does wg finish tile?")))
  module.add(branchOut("not the last part of the tile"))
  return module


_VALU_BLOCK_RE = re.compile(r"Valu([AB])_(X\d+_I\d+|G\d+)\b")


def _valuBlocks(writer, kernel, tc):
  """{block name: (firstVgpr, numVgpr)} of ValuA or ValuB ("X<buffer>_I<innerUnroll>", or the three half-block
  groups "G<n>" of a HalfPLR side), or None when the blocks are not laid out back to back (the layouts
  macroAndSet resets or grows)."""
  st = writer.states.a if tc == "A" else writer.states.b
  if st.numVgprValu == 0:
    return {}
  if kernel["DirectToVgpr%s" % tc] or kernel["ReuseAcrossPersistent"]:
    return None
  if kernel.get("HalfPLR%s" % tc):
    half = st.numVgprValuPerBlock // 2
    return {"G%u" % g: (st.startVgprValu + g * half, half) for g in range(3)}
  bpe = kernel["ProblemType"]["DataType%s" % tc].numBytes()
  if getattr(writer.states, "lrvwTile%s" % tc) > 1 and bpe < 4 and not kernel["UnrollMajorLDS%s" % tc]:
    return None
  blk = st.numVgprValuPerBlock
  blocks, ri = {}, 0
  for bi in range(writer.states.numVgprBuffer):
    for iui in range(kernel["InnerUnroll"]):
      blocks["X%u_I%u" % (bi, iui)] = (st.startVgprValu + ri, blk)
      ri += blk
  return blocks


def _deadVgprRanges(writer, kernel, lastSubIter):
  """VGPR ranges the last sub-iteration no longer reads: the ValuA / ValuB blocks of the other buffers.

  None when the layout is not known; the store then has to wait for the last WMMA."""
  text = str(lastSubIter)
  live = {(m.group(1), m.group(2)) for m in _VALU_BLOCK_RE.finditer(text)}
  ranges = []
  for tc in ("A", "B"):
    blocks = _valuBlocks(writer, kernel, tc)
    if blocks is None:
      return None
    ranges += [rng for name, rng in sorted(blocks.items()) if (tc, name) not in live]
  return ranges


def _accTileLayout(kernel):
  """(accsPerTile, wt0, wt1): accumulator tile (i, j) starts at (j * wt0 + i) * accsPerTile."""
  accsPerTile = kernel["MatrixInstM"] * kernel["MatrixInstN"] * kernel["MatrixInstB"] // kernel["WavefrontSize"]
  return accsPerTile, kernel["MIWaveTile"][0], kernel["MIWaveTile"][1]


def _bRotateAcc(kernel, acc):
  """Accumulator that holds what acc holds after the B-rotate un-swap: SIMD pair 1 holds C column tile j in tile
  b_rotate_tile(j), the permutation the epilogue un-swap (_bRotateUnswapAcc) undoes."""
  accsPerTile, wt0, _ = _accTileLayout(kernel)
  t, r = divmod(acc, accsPerTile)
  j, i = divmod(t, wt0)
  return (bRotateTile(kernel, j) * wt0 + i) * accsPerTile + r


def _remapAccReads(kernel, queue):
  """Point every ValuC source of the alpha / acc-read queue at its B-rotated accumulator."""
  for item in queue.items():
    for it in (item.flatitems() if isinstance(item, Module) else [item]):
      for k, src in enumerate(getattr(it, "srcs", []) or []):
        name = getattr(src, "regName", None)
        if name is not None and name.name == "ValuC":
          it.setSrc(k, vgpr("ValuC+%u" % _bRotateAcc(kernel, name.getTotalOffsets()), src.regNum))


def _wmmaAccTilePos(kernel, items):
  """Accumulator tile -> position (0-based, among the WMMAs) of the last WMMA of items that writes it."""
  accsPerTile = _accTileLayout(kernel)[0]
  pos, n = {}, 0
  for it in items:
    if isinstance(it, _WMMA):
      acc = it.acc.regName
      assert acc is not None and acc.name == "ValuC", "%s: WMMA accumulator %s" % (PLSIN_KEY, str(it.acc))
      pos[acc.getTotalOffsets() // accsPerTile] = n
      n += 1
  return pos


def _placeUnits(ready, numWmmas, window):
  """(stores left after the last WMMA, sum of the WMMA index each store follows) when _interleaveStores places store units
  with these readiness values: behind WMMA n go up to `window` units whose last WMMA is before n."""
  r = sorted(ready)
  nxt, cost = 0, 0
  for n in range(numWmmas - 1):
    take = 0
    while take < window and nxt < len(r) and r[nxt] < n:
      cost += n
      nxt += 1
      take += 1
  return len(r) - nxt, cost + (len(r) - nxt) * numWmmas


def _wmmaStoreOrder(kernel, copy, numElements, gwvw, window, oddWave=False):
  """The PLSIN copy of the last sub-iteration with its WMMAs in the order that lets the stores go earliest.

  Each store element reads a set of accumulator tiles (acc <-> arch map), so for any WMMA order its readiness is
  the position of the last WMMA writing one of them. Three tile orders are scored by placing the stores as _interleaveStores
  does (fewest stores left after the last WMMA, then the earliest placement): the loop's own order; tiles by the
  first element that reads them; and greedily the tile that completes the most elements (ties: the first-element
  key). Nothing is assumed about SourceSwap, vector widths or A / B outer: the loop's order can make every element
  wait for the last WMMA pass (e.g. A outer when each store reads one value of every A tile).

  Only the run from the first WMMA to the last moves, and only when nothing else sits in it (the waits for the
  sub-iteration's operands come in front of it). WMMAs of one tile keep their order."""
  items = copy.flatitems()
  idx = [n for n, it in enumerate(items) if isinstance(it, _WMMA)]
  if not idx or any(isinstance(it, Instruction) and not isinstance(it, _WMMA) for it in items[idx[0]:idx[-1] + 1]):
    return copy
  acc2arch, arch2acc = accToArchMapper(kernel)
  accsPerTile = _accTileLayout(kernel)[0]
  accOf = (lambda a: _bRotateAcc(kernel, a)) if oddWave else (lambda a: a)
  wmmas = [it for it in items[idx[0]:idx[-1] + 1] if isinstance(it, _WMMA)]
  tileOf = [it.acc.regName.getTotalOffsets() // accsPerTile for it in wmmas]
  tiles = list(dict.fromkeys(tileOf))  # the loop's order (first appearance)
  need = [{accOf(arch2acc[k * gwvw + vi]) // accsPerTile for vi in range(gwvw)} & set(tiles)
          for k in range(numElements)]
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

  def score(order):
    pos = {}
    for n, t in enumerate(order):
      pos[t] = n
    # The last WMMA of a tile, in WMMA positions (a tile can take several WMMAs).
    count = {t: tileOf.count(t) for t in tiles}
    end, wpos = {}, 0
    for t in order:
      wpos += count[t]
      end[t] = wpos - 1
    return _placeUnits([max((end[t] for t in ts), default=-1) for ts in need], len(wmmas), window)

  candidates = [tiles, sorted(tiles, key=firstKey), greedy()]
  best = min(range(len(candidates)), key=lambda c: (score(candidates[c]), c))
  rank = {t: n for n, t in enumerate(candidates[best])}
  module = Module(copy.name)
  for it in items[:idx[0]]:
    module.add(it)
  for n in sorted(range(len(wmmas)), key=lambda n: (rank[tileOf[n]], n)):
    module.add(wmmas[n])
  for it in items[idx[-1] + 1:]:
    module.add(it)
  return module


def _storeReadyOrder(writer, kernel, elements, gwvw, wmmaPos, oddWave=False):
  """Order the store elements by the last WMMA of the last sub-iteration each one reads, and the alpha /
  acc-read queues globalWriteBatch pops in element order with them. Returns (elements, ready): ready[k] is
  the position of that WMMA (-1: none of them).

  Nothing assumes a WMMA walk order, SourceSwap or vector width: an element's accumulators come from the
  acc <-> arch map, and wmmaPos says when the copy of the last sub-iteration writes each accumulator tile.
  oddWave (B-rotate, SIMD pair 1): the stores read the rotated accumulators directly (no un-swap)."""
  acc2arch, arch2acc = accToArchMapper(kernel)
  accsPerTile = _accTileLayout(kernel)[0]
  queues = [q for q in (getattr(writer.codes, n, None) for n in ("mulAlphaOther", "mulAlphaMultipleBuffer",
                                                                 "accVgprRead")) if q is not None]
  if oddWave:
    for q in queues:
      _remapAccReads(kernel, q)
  accOf = (lambda a: _bRotateAcc(kernel, a)) if oddWave else (lambda a: a)
  ready = [max(wmmaPos.get(accOf(arch2acc[k * gwvw + vi]) // accsPerTile, -1) for vi in range(gwvw))
           for k in range(len(elements))]
  # Ties keep the generated order (rows ascending inside a tile).
  order = sorted(range(len(elements)), key=lambda k: (ready[k], k))
  for queue in queues:
    items = queue.items()
    per = len(items) // (len(elements) * gwvw)
    assert per * len(elements) * gwvw == len(items)
    queue.setItems([items[(k * gwvw + vi) * per + r] for k in order for vi in range(gwvw) for r in range(per)])
  return [elements[k] for k in order], [ready[k] for k in order]


def _storeUnits(storeModule, numElements, backend):
  """Split the store code into one unit per element: (units, tail). A unit is (compute, stores): its VALU / SALU
  work and its stores (backend.isStore). An element wider than one store (e.g. f32 at StoreVectorWidth 8 = 2 x b128)
  has several."""
  # Match instructions by type, not by text: an instruction's text can start with the s_set_vgpr_msb that
  # TensileLite prints in front of it.
  items = storeModule.flatitems()
  storeIdx = [i for i, it in enumerate(items) if backend.isStore(it)]
  assert numElements and len(storeIdx) % numElements == 0, \
    "%s: %u stores for %u elements" % (PLSIN_KEY, len(storeIdx), numElements)
  perElement = len(storeIdx) // numElements
  units, prev = [], 0
  for e in range(numElements):
    first, last = storeIdx[e * perElement], storeIdx[(e + 1) * perElement - 1]
    units.append((items[prev:first], items[first:last + 1]))
    prev = last + 1
  return units, items[prev:]


def _plsinWindow(numUnits, numWmmas):
  """Store units per WMMA: more stores than WMMAs (StoreVectorWidth < 8 on 16x16 WMMAs) puts several behind
  one WMMA."""
  return max(1, -(-numUnits // max(1, numWmmas)))


def _interleaveStores(kernel, copy, units, ready, tail, window):
  """Place the store units between the WMMAs of the last sub-iteration.

  A unit stores one element and starts one WMMA after the last WMMA whose accumulators it reads (ready, from
  _storeReadyOrder; the units come sorted by it). Behind a WMMA goes a window of up to `window` units (the
  stores per WMMA, rounded up); what is left goes after the last WMMA, in windows of the same size.
  With copy None (unknown buffer layout) every unit follows the last WMMA."""
  module = Module("PostLoopStore interleaved sub-iteration")
  items = copy.flatitems() if copy is not None else []
  wmmaIdx = [i for i, it in enumerate(items) if isinstance(it, _WMMA)]
  assert len(ready) == len(units)

  # A window is the VALU of all its units, then the stores of the previous window back to back: one switch
  # from stores back to VALU per window (each costs ~40-65 clk after a store), and no store waits for its own
  # cvt. The data VGPRs of three windows are held (storeDataVgprRing).
  pending = []

  def flushStores():
    for idx in pending:
      for it in units[idx][1]:
        module.add(it)
    pending.clear()

  def emitWindow(idxs):
    for idx in idxs:
      for it in units[idx][0]:
        module.add(it)
    flushStores()
    pending.extend(idxs)

  nextUnit, prev = 0, 0
  for n, i in enumerate(wmmaIdx):
    for it in items[prev:i + 1]:
      module.add(it)
    prev = i + 1
    if n == len(wmmaIdx) - 1:
      break
    win = []
    while len(win) < window and nextUnit < len(units) and ready[nextUnit] < n:
      win.append(nextUnit)
      nextUnit += 1
    if win:
      emitWindow(win)
  for it in items[prev:]:
    module.add(it)
  module.addComment0("%s: %u of %u stores after the last WMMA" % (PLSIN_KEY, len(units) - nextUnit, len(units)))
  while nextUnit < len(units):
    win = list(range(nextUnit, min(len(units), nextUnit + window)))
    nextUnit += len(win)
    emitWindow(win)
  flushStores()
  for it in tail:
    module.add(it)
  return module


def _alphaIsOne(kernel, tmpSgpr):
  """SCC = (alpha == 1): the OptNLL guard's compare in the compute type (complex is rejected)."""
  module = Module("PostLoopStore alpha == 1 ?")
  ct = kernel["ProblemType"]["ComputeDataType"]
  if ct.isHalf() and not (kernel["ProblemType"]["HighPrecisionAccumulate"] and isPersistent(kernel)):
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(0x3c003c00), comment="packed alpha == 1.0"))
    module.add(SCmpEQU32(src0=sgpr("Alpha"), src1=sgpr(tmpSgpr), comment="alpha == 1.0 ?"))
  elif ct.isBFloat16():
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(0x3f803f80), comment="packed alpha == 1.0"))
    module.add(SCmpEQU32(src0=sgpr("Alpha"), src1=sgpr(tmpSgpr), comment="alpha == 1.0 ?"))
  elif ct.isInt32():
    module.add(SCmpEQU32(src0=sgpr("Alpha"), src1=1, comment="alpha == 1 ?"))
  elif ct.isDouble():
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(0x00000000), comment="low part of double 1.0"))
    module.add(SMovB32(dst=sgpr(tmpSgpr + 1), src=hex(0x3ff00000), comment="high part of double 1.0"))
    module.add(SCmpEQU64(src0=sgpr("Alpha", 2), src1=sgpr(tmpSgpr, 2), comment="alpha == 1.0 ?"))
  else:
    module.add(SCmpEQU32(src0=sgpr("Alpha"), src1=1.0, comment="alpha == 1.0 ?"))
  return module


def _plsinStore(writer, kernel, tPA, tPB, lastSubIter, copy, oddWave):
  """The PLSIN path after its prep: the interleaved copy of the last sub-iteration and the full-tile beta-0 store,
  without the alpha multiply (plsin_ok holds alpha == 1). copy None: the copy went in front of the prep (unknown
  buffer layout), so every store follows its last WMMA."""
  module = Module("PostLoopStore store")
  backend = _storeBackend(kernel)
  setup = Module("PostLoopStore store setup")
  module.add(setup)
  backend.beginStore(writer, setup)

  (fullVws, elements, fullVws_1, elements_1) = writer.notLocalFullTileElements(kernel)
  gwvw = fullVws_1[0]
  # WMMAs in the order the store needs their tiles, then the stores in the order the WMMAs finish them.
  numWmmas = sum(1 for it in lastSubIter.flatitems() if isinstance(it, _WMMA))
  window = _plsinWindow(len(elements_1[0]), numWmmas)
  if copy is not None:
    copy = _wmmaStoreOrder(kernel, copy, len(elements_1[0]), gwvw, window, oddWave)
  if kernel["CompactLoopStore"]:
    # The acc-read code was built for the CompactLoopStore loop (v_movrelsd, M0-indexed). Unrolled, plain v_mov
    # copies let StinkyTofu forward the accumulators to the cvt / store that reads them.
    kernel["CompactLoopStore"] = False
    writer.codes.accVgprRead = mapAcctoArchRegs(kernel, writer.states.maxLimitAgprs, write=False)
  ordered, ready = _storeReadyOrder(writer, kernel, elements_1[0], gwvw,
                                    _wmmaAccTilePos(kernel, (copy or lastSubIter).flatitems()), oddWave)
  # One element per batch, so every store is its own unit (two for 16-bit inputs, which pack pairs).
  srcType = kernel["ProblemType"]["DataType"]
  kernel["NumElementsPerBatchStore"] = 2 if (srcType.isHalf() or srcType.isBFloat16()) else 1
  # Every store is interleaved on its own, so no CompactLoopStore loop here (the ordinary path keeps it).
  kernel["CompactLoopStore"] = False
  # Three windows of data VGPRs: one being computed, one waiting to store, one in flight (_interleaveStores).
  writer.states.storeDataVgprRing = max(4, 3 * -(-window // kernel["NumElementsPerBatchStore"]))
  writer.states.plsinFullTileStore = True
  storeModule, _ = writer.globalWriteElements(kernel, tPA, tPB, [fullVws[0]], [gwvw], [elements[0]],
                                              [ordered], noGSUBranch=True, applyAlpha=False,
                                              betas=[False], edge=False)
  units, tail = _storeUnits(storeModule, len(ready), backend)
  module.add(_interleaveStores(kernel, copy, units, ready, tail, window))
  writer.cleanupGlobalWrite(kernel)
  if isPersistent(kernel):
    # Next tile: the loop close the ordinary store reaches too (tile handoff barrier, cluster signal), not a second
    # copy of it (functionEnd).
    with writer.allocTmpSgpr(3, tag="plsinLoopClose") as tmpSgprInfo:
      module.add(SLongBranchPositive(Label("PersistentLoopClose", ""), tmpSgprInfo,
                                     comment="%s: next persistent tile" % PLSIN_KEY))
  else:
    module.add(writer.functionEnd(kernel, addLabel=False))
  return module


# The acc-read / alpha queues endSummation builds and the store pops (_storeReadyOrder reorders them in place).
_ACC_QUEUES = ("accVgprRead", "accVgprWrite", "mulAlphaMultipleBuffer", "mulAlphaOther")


def _plsinPaths(writer, kernel, tPA, tPB, lastSubIter, tag=""):
  """The PLSIN path: store prep, then its own copy of the last sub-iteration with the full-tile beta-0 store; with
  B-rotate one copy + store per SIMD pair after the one prep (it does not depend on the pair).

  Generated like the OptNLL store, in the GSU == 1 view of the kernel, on copies of the register pools so
  the ordinary path allocates as if this code did not exist. The prep (store sgprs, the SrdD start when the
  kernel has no shadow init, lane addresses) runs before the copy and only takes registers the copy
  does not read. tag keeps the labels of a second PLSIN split (in OptNLL) apart."""
  module = Module("PostLoopStore paths")
  gsuBackup = kernel["GlobalSplitU"]
  accumBackup = kernel["_GlobalAccumulation"]
  nepbsBackup = kernel["NumElementsPerBatchStore"]
  clsBackup = kernel["CompactLoopStore"]
  bpeBackup = writer.states.bpeCexternal
  if gsuBackup != 0:
    kernel["GlobalSplitU"] = 1
    kernel["_GlobalAccumulation"] = None
    writer.states.bpeCexternal = writer.states.bpeCexternalGSU1
  savedVgprPool = deepcopy(writer.vgprPool)
  savedSgprPool = deepcopy(writer.sgprPool)
  # The names this path defines live in its own pools. Forget them afterwards, or a later copy of
  # endSummation sees e.g. "SrdD" as defined, skips it, and hands its register to SrdC.
  savedSgprNames = copy_module.copy(writer.sgprs)
  try:
    dead = _deadVgprRanges(writer, kernel, lastSubIter)
    prep = Module("PostLoopStore store prep")
    endLabel = PLSIN_SUMMATION_END_LABEL + tag
    if dead is None:
      # Unknown buffer layout: everything the OptNLL store takes, so the store waits for the last WMMA.
      module.add(deepcopy(lastSubIter))
      prep.add(writer.endSummation(kernel, tPA, tPB, False, endLabel, isOptNLL=True))
    else:
      for start, size in dead:
        writer.vgprPool.add(start, size, "PostLoopStore: buffer the last sub-iteration does not read")
      prep.add(writer.endSummation(kernel, tPA, tPB, False, endLabel, isOptNLL=False))
    if not writer.states.doShadowInit:
      # No shadow init: SrdD is not set up yet. Beta is 0, so only D. The post-loop copy undefines.
      # plsin_ok holds GSU == 1, so no multiple / split buffer offset.
      prep.add(writer.globalWriteWorkGroupInit(kernel, skipUndefine=True, channels=["D"],
                                               labelSuffix="_PostLoopStore" + tag, noMultipleBuffer=True))
    with _withoutRuntimeEpilogue(writer, kernel):
      prep.add(writer.notLocalSplitUGlobalWriteIndices(kernel))
      prep.add(_storeBackend(kernel).prep(writer, kernel))
      module.add(prep)

      def store(oddWave):
        return _plsinStore(writer, kernel, tPA, tPB, lastSubIter, None if dead is None else deepcopy(lastSubIter),
                           oddWave)

      if not kernel.get("LDSSegmentBRotate"):
        module.add(store(False))
      else:
        # B-rotate: SIMD pair 1 keeps its accumulators rotated and stores them in another order, so each pair
        # has its own copy + store (the WMMAs are the same). Pair 1 starts from the state after the prep (the
        # store reorders the prep's acc-read queues in place).
        prepVgprPool = deepcopy(writer.vgprPool)
        prepSgprPool = deepcopy(writer.sgprPool)
        prepSgprNames = copy_module.copy(writer.sgprs)
        prepVgprs = deepcopy(writer.vgprs)
        prepCodes = {n: deepcopy(getattr(writer.codes, n)) for n in _ACC_QUEUES if hasattr(writer.codes, n)}
        oddLabel = Label(PLSIN_SKIP_LABEL + "_Odd" + tag, "")
        writer._emitTdmWaveParitySCCAuto(module, kernel, "%s: B-rotate SIMD pair 1 (odd wave)?" % PLSIN_KEY)
        module.add(SCBranchSCC1(labelName=oddLabel.getLabelName(), comment="odd wave: rotated accumulators"))
        evenStore = store(False)
        module.add(evenStore)
        prepVgprPool.appendPool(writer.vgprPool.size())
        prepSgprPool.appendPool(writer.sgprPool.size())
        writer.vgprPool, writer.sgprPool, writer.sgprs, writer.vgprs = \
          prepVgprPool, prepSgprPool, prepSgprNames, prepVgprs
        for n, q in prepCodes.items():
          setattr(writer.codes, n, q)
        kernel["NumElementsPerBatchStore"] = nepbsBackup
        kernel["CompactLoopStore"] = clsBackup
        # Pair 1 assembles with the symbols from after the prep (pair 0's store .sets names in its own pools).
        module.add(_restoreSymbols(writer, evenStore))
        module.add(oddLabel)
        module.add(store(True))
  finally:
    kernel["GlobalSplitU"] = gsuBackup
    kernel["_GlobalAccumulation"] = accumBackup
    kernel["NumElementsPerBatchStore"] = nepbsBackup
    kernel["CompactLoopStore"] = clsBackup
    writer.states.storeDataVgprRing = 0
    writer.states.plsinFullTileStore = False
    _storeBackend(kernel).end(writer)
    writer.states.bpeCexternal = bpeBackup
    # Keep the larger pool size, as the OptNLL path does (swapBackGprPool).
    savedVgprPool.appendPool(writer.vgprPool.size())
    savedSgprPool.appendPool(writer.sgprPool.size())
    writer.vgprPool = savedVgprPool
    writer.sgprPool = savedSgprPool
    writer.sgprs = savedSgprNames
  return module


def _restoreSymbols(writer, body):
  """The PLSIN block is skipped at run time but read in order by the assembler: put every symbol it .set
  back to its value from before the block, so the code after it assembles as if the block were absent."""
  module = Module("PostLoopStore symbols")
  names = []
  for it in body.flatitems():
    if isinstance(it, (RegSet, ValueSet)) and it.name not in names:
      names.append(it.name)
  for name in names:
    assert name.startswith("sgpr"), "%s: the PLSIN block sets %s" % (PLSIN_KEY, name)
    key = name[len("sgpr"):]
    if key in writer.sgprs:
      module.add(RegSet("s", name, writer.sgprs[key]))
    else:
      module.add(ValueSet(name=name, value="UNDEF", format=-1))
  return module


def _plsinBody(writer, kernel, tPA, tPB, lastSubIter, tag=""):
  """The PLSIN path(s) (tag: see _plsinPaths)."""
  body = Module("PostLoopStore paths")
  body.add(_plsinPaths(writer, kernel, tPA, tPB, lastSubIter, tag=tag))
  # The order chosen here is final (WMMAs, stores, data VGPR ring): StinkyTofu's DAG scheduler leaves
  # these blocks as they are; its wait insertion and hazard passes still run on them.
  for it in body.flatitems():
    if isinstance(it, Instruction):
      it.keepOrder = True
  return body


def plsinSplit(writer, kernel, tPA, tPB, lastSubIter, where="ord"):
  """plsin_ok check, the PLSIN path, and the label the ordinary path resumes at.

  Emitted in front of the NLL's last sub-iteration; lastSubIter is that sub-iteration's code, which the PLSIN path
  copies. where "opt" (OptNLL, generated first): only the run-time epilogue is checked; when the kernel has none
  every OptNLL tile takes the PLSIN path, and its own last sub-iteration and store are left out (plsinOptNllOnly)."""
  tag = "_Opt" if where == "opt" else ""
  module = Module("PostLoopStore split")
  skipLabel = Label(PLSIN_SKIP_LABEL + tag, "")
  # The epilogue kernargs are dead once plsin_ok (emitted first) has compared them: the body may take their
  # registers, or its store kernargs miss the slots the ordinary path gives them.
  if writer.states.plsinEpilogueRegs:
    writer.sgprPool.checkIn(writer.states.plsinEpilogueRegs[0])
  if where == "opt":
    writer.states.plsinOptNll = True
    # plsin_ok here = the run-time epilogue terms; none compiled in: every OptNLL tile takes the PLSIN path.
    writer.states.plsinOptNllOnly = not plsinEpilogueTerms(kernel)
  body = _plsinBody(writer, kernel, tPA, tPB, lastSubIter, tag=tag)
  isLongBranch = countInstruction(body) > _SHORT_BRANCH_MAX_INSTS
  module.add(_plsinOkCheck(writer, kernel, skipLabel, isLongBranch, epilogueOnly=(where == "opt")))
  module.add(body)
  module.add(_restoreSymbols(writer, body))
  module.add(skipLabel)
  return module


def plsinOptNllEnd(writer):
  """At the end of OptNLL (its register pools are swapped back): the lent SGPR variables OptNLL's split took back go to
  the pool again, and the ordinary NLL starts its own kernarg loads."""
  if writer.states.plsinOptNllLent is not None:
    writer.states.freeSgprVarPool = writer.states.plsinOptNllLent
    writer.states.plsinOptNllLent = None
  writer.states.plsinStoreSgprsLoaded = False
  writer.states.plsinEpilogueRegs = None
  writer.states.plsinOptNllOnly = False


# HalfPLR: no NLL. The PLSIN path leaves the main loop in front of the last sub-iteration of its last k step.


def plsinHalfPlr(kernel) -> bool:
  return isPlsinGfx1250Path(kernel) and bool(kernel["HalfPLR"])


@contextmanager
def _keepLentSgprVars(writer):
  """The prologue lends some defined SGPR variables (e.g. SrdD before the shadow init) to the pool and takes them
  back later. Registers checked out here live past that point, so they must not take those slots."""
  lent = [n for n in sorted(writer.states.freeSgprVarPool) if n in writer.sgprs]
  for n in lent:
    writer.sgprPool.removeFromCheckOut(writer.sgprs[n])
  try:
    yield
  finally:
    for n in lent:
      writer.sgprPool.addFromCheckOut(writer.sgprs[n])


def plsinPrologueEpilogueLoad(writer, kernel):
  """Early in the prologue (once the kernarg SGPRs are defined): issue the run-time epilogue kernarg loads, so the
  prologue hides their latency. HalfPLR: plsinHplrInit checks them in front of the main loop; otherwise
  plsinEpilogueFlag folds them into plsinNoEpilogue there and the NLL's plsin_ok reads that (no load in the NLL)."""
  if not plsinEpilogueTerms(kernel):
    return Module("PostLoopStore epilogue kernargs (none)")
  with _keepLentSgprVars(writer):
    return plsinEpilogueLoad(writer, kernel, where="prologue")


def plsinEpilogueFlag(writer, kernel, persistentLoop):
  """Fold the run-time epilogue kernargs plsinPrologueEpilogueLoad issued into one SGPR, plsinNoEpilogue = 1 when the
  call uses none (the loaded words go back to the pool here); plsin_ok reads it.
  persistentLoop: a persistent kernel, in front of the persistent loop; the flag is kept for the whole kernel (the
  kernargs are the same for every tile). Otherwise, without HalfPLR (plsinHplrInit folds them itself): in the prologue,
  in front of the first wait for the tensor loads; the flag lives through the main loop to the NLL's plsin_ok."""
  module = Module("PostLoopStore epilogue flag")
  if persistentLoop != isPersistent(kernel) or not writer.states.plsinEpilogueRegs:
    return module
  if not persistentLoop and plsinHalfPlr(kernel):
    return module
  base, regs = writer.states.plsinEpilogueRegs
  words = [(name, reg + d, d) for name, reg, n in regs for d in range(n)]
  acc = words[-1][1]
  with _keepLentSgprVars(writer):
    sFlag = writer.sgprPool.checkOut(1, "plsinNoEpilogue", preventOverflow=False)
  writer.states.plsinNoEpilogueSgpr = sFlag
  module.addComment1("%s: no run-time epilogue (bias / ScaleAlphaVec / activation)?%s"
                     % (PLSIN_KEY, " one value for every tile" if persistentLoop else ""))
  module.add(SWaitCnt(kmcnt=0, comment="%s: epilogue kernargs (issued by plsinEpilogueLoad)" % PLSIN_KEY))
  for name, reg, d in words[:-1]:
    module.add(SOrB32(dst=sgpr(acc), src0=sgpr(reg), src1=sgpr(acc), comment="|= %s[%u]" % (name, d)))
  module.add(SCmpEQU32(src0=sgpr(acc), src1=0, comment="bias / ScaleAlphaVec null, activation none ?"))
  module.add(SCSelectB32(dst=sgpr(sFlag), src0=1, src1=0, comment="%s: plsinNoEpilogue" % PLSIN_KEY))
  _releaseEpilogueRegs(writer)
  return module


def _persistentPlsinOkValue(writer, kernel, okIf, tmpSgpr):
  """The StreamK terms of plsin_ok as s_cselect folds (HalfPLR, in front of the main loop, where the tile's StreamK
  registers are set): the whole-tile terms of _persistentPlsinOk, which hold for every peer of a spatial cluster alike
  (the cluster block is the work item). Not the phantom term: a phantom peer takes the PLSIN path with its cluster,
  so the peers leave the main loop together, one k step early, with the same cluster barriers; the TDM store flush
  skips its store (emitTDMStoreFlush)."""
  module = Module("plsin_ok value StreamK tile")
  # Parallel reduction (the GSU0 store) = AddressFlags == 0 and skTiles != 1.
  module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="synchronizer?"))
  module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=1, src1=0, comment="1: no synchronizer"))
  module.add(_persistentConstCmp(writer, kernel, "skTiles",
                                 lambda s: SCmpEQU32(src0=sgpr(s), src1=1, comment="skTiles == 1 ?")))
  module.add(SCSelectB32(dst=sgpr(tmpSgpr), src0=0, src1=sgpr(tmpSgpr), comment="0 when skTiles == 1"))
  module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=0, comment="not a parallel reduction ?"))
  module.add(okIf("not a parallel reduction (it keeps its store)"))
  module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
  module.add(okIf("the first part of the tile"))
  module.add(_persistentConstCmp(writer, kernel, "ItersPerTile",
                                 lambda s: SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(s),
                                                     comment="does wg finish tile?")))
  module.add(okIf("the last part of the tile"))
  return module


def _plsinOkValue(writer, kernel, sIter, okValue, failValue):
  """plsin_ok as a value, without branches (HalfPLR): sIter = okValue when every term holds, else failValue. Each
  term sets SCC and an s_cselect folds it in; the terms are the ones _plsinOkCheck branches on (StreamK: with the
  whole-tile terms, _persistentPlsinOkValue; the epilogue term reads the kernel-wide flag plsinEpilogueFlag set)."""
  module = Module("plsin_ok value")
  module.addComment1("%s: plsin_ok = no run-time epilogue, GSU == 1, beta == 0, alpha == 1, no K tail%s (the store bounds "
                     "edge tiles)" % (PLSIN_KEY, ", a whole StreamK tile" if isPersistent(kernel) else ""))
  module.add(SMovB32(dst=sgpr(sIter), src=okValue, comment="%s: PLSIN unless a term fails" % PLSIN_KEY))
  okIf = lambda c: SCSelectB32(dst=sgpr(sIter), src0=sgpr(sIter), src1=failValue, comment="fail unless " + c)
  if writer.states.plsinNoEpilogueSgpr is not None:
    module.add(SCmpEQU32(src0=sgpr(writer.states.plsinNoEpilogueSgpr), src1=1,
                         comment="plsinNoEpilogue (set in front of the persistent loop)"))
    module.add(okIf("no run-time epilogue"))
  elif writer.states.plsinEpilogueRegs:
    base, regs = writer.states.plsinEpilogueRegs
    words = [(name, reg + d, d) for name, reg, n in regs for d in range(n)]
    acc = words[-1][1]
    module.add(SWaitCnt(kmcnt=0, comment="%s: epilogue kernargs (issued by plsinEpilogueLoad)" % PLSIN_KEY))
    for name, reg, d in words[:-1]:
      module.add(SOrB32(dst=sgpr(acc), src0=sgpr(reg), src1=sgpr(acc), comment="|= %s[%u]" % (name, d)))
    module.add(SCmpEQU32(src0=sgpr(acc), src1=0, comment="bias / ScaleAlphaVec null, activation none ?"))
    module.add(okIf("no run-time epilogue"))
  _releaseEpilogueRegs(writer)
  unused = Label("PostLoopStore_unused", "")  # the checks below emit their compare only (placeHolder)
  with writer.allocTmpSgpr(4, tag="plsinOkValue") as tmpSgprInfo:
    tmpSgpr = tmpSgprInfo.idx
    if kernel["GlobalSplitU"] != 0:
      module.add(SAndB32(dst=sgpr(tmpSgpr), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=1, comment="GSU == 1 ?"))
      module.add(okIf("GSU == 1"))
    if kernel["ProblemType"]["UseBeta"]:
      module.add(writer.checkIsBetaZero(kernel, tmpSgprInfo, unused, placeHolder="plsin_ok beta"))
      module.add(okIf("beta == 0"))
    module.add(_alphaIsOne(kernel, tmpSgpr))
    module.add(okIf("alpha == 1"))
    if not kernel["NoTailLoop"]:
      loopChar = writer.states.indexChars[kernel["ProblemType"]["IndicesSummation"][writer.states.unrollIdx]]
      module.add(scalarStaticDivideAndRemainder(tmpSgpr, tmpSgpr+1, "SizesSum+%u" % writer.states.unrollIdx,
                                                kernel["DepthU"], ContinuousRegister(tmpSgpr+2, 2), 2))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=0, comment="numIter%s == 0" % loopChar))
      module.add(okIf("no K tail (the tail loop runs after the last k step)"))
    if isPersistent(kernel):
      module.add(_persistentPlsinOkValue(writer, kernel, okIf, tmpSgpr))
  return module


def plsinHplrInit(writer, kernel):
  """In the prologue, in front of the first wait for the tensor loads (the wave idles there), without branches:
    plsinExit = 1 when this workgroup takes the PLSIN path (plsin_ok), else 0. The loop's exit tests compare LoopCounterL <=
      plsinExit in place of == 0 (KernelWriterAssembly._plsinLoopEnd), so a workgroup on the PLSIN path leaves the loop one k
      step early, at a test the loop already has: the loop code and its schedule do not change.
    lastCopy = (k steps - 1) % 3: the loop copy that would have run the last k step (its register layout).
  Both stay checked out until plsinHplrBlock. The epilogue kernargs were loaded by plsinPrologueEpilogueLoad."""
  copies = _HPLR_LOOP_COPIES  # before the main loop sets unrollLoopCopies; plsinHplrBlock checks they agree
  with _keepLentSgprVars(writer):
    sExit = writer.sgprPool.checkOut(1, "plsinExit", preventOverflow=False)
    sCopy = writer.sgprPool.checkOut(1, "plsinLastCopy", preventOverflow=False)
  writer.states.plsinIterSgpr = sExit
  writer.states.plsinHplrCopySgpr = sCopy
  writer.states.plsinLoopExitTagged = False
  writer.states.plsinHplrPrefixWmmas = 0
  writer.states.plsinHplrDirectExits = False
  writer.states.plsinHplrMac = {}
  module = Module("PostLoopStore HalfPLR loop exit")
  module.add(_plsinOkValue(writer, kernel, sExit, 1, 0))
  # Tagged for StinkyTofu (the last instruction writes lastCopy; PLSIN_LAST_COPY_GROUP).
  lastCopy = Module(PLSIN_LAST_COPY_GROUP)
  with writer.allocTmpSgpr(4, tag="plsinLastCopy") as tmpSgprInfo:
    t = tmpSgprInfo.idx
    lastCopy.add(SSubU32(dst=sgpr(t), src0=sgpr("LoopCounterL"), src1=1, comment="k steps - 1"))
    lastCopy.add(scalarStaticDivideAndRemainder(t + 1, sCopy, t, copies, ContinuousRegister(t + 2, 2), 2))
  module.add(lastCopy)
  module.addComment0("%s: s%u = loop copy of the last k step" % (PLSIN_KEY, sCopy))
  return module


def plsinCopyLabel(lc):
  """The PLSIN block of loop copy lc (copy 0 keeps the shared block's name)."""
  return Label(PLSIN_SHARED_LABEL if lc == 0 else "PostLoopStore_Copy%u" % lc, "")


def plsinEntryLabel(lc):
  """Where loop copy lc - 1 leaves the loop for PLSIN block lc (lc >= 1; block 0's entry is LoopEndL)."""
  return Label("PostLoopStore_Entry%u" % lc, "")


def _plsinDirectExits(writer, kernel, loopModule, copies, sizes):
  """The exit branches of loop copies 0 .. copies-2 (s_cbranch to LoopEndL, closeLoop's "exit Loop"), in program
  order, when each can reach the block it retargets to with a short branch; None otherwise (the dispatch at LoopEndL
  stays). Block lc's entry is past the rest of the loop and blocks 0 .. lc-1."""
  loopChar = writer.states.indexChars[kernel["ProblemType"]["IndicesSummation"][writer.states.unrollIdx]]
  loopEnd = Label(writer.rapLabel("LoopEnd%s" % loopChar), "").getLabelName()
  flat = [it for it in loopModule.flatitems() if isinstance(it, Instruction)]
  idx = [i for i, it in enumerate(flat) if isinstance(it, SCBranchSCC1) and it.labelName == loopEnd
         and it.comment.startswith("exit Loop")]
  if len(idx) != copies - 1:
    return None
  for lc, i in enumerate(idx, start=1):
    if len(flat) - i + 4 * copies + sum(sizes[:lc]) > _SHORT_BRANCH_MAX_INSTS:
      return None
  return [flat[i] for i in idx]


def plsinHplrCapture(writer, kernel, lc, u, subIterCode, macIterCode):
  """Count the WMMAs of sub-iterations 0 .. L-2 (StinkyTofu copies them into each PLSIN block, as scheduled; every
  loop copy has the same count) and keep each loop copy's last sub-iteration MAC code (the interleaved one)."""
  if u < kernel["LoopIters"] - 1:
    if lc == 0:
      writer.states.plsinHplrPrefixWmmas += sum(1 for it in subIterCode.flatitems() if isinstance(it, _WMMA))
  else:
    mac = Module("PostLoopStore HalfPLR last sub-iteration")
    for it in deepcopy(macIterCode).flatitems():
      if isinstance(it, (SWaitCnt, DSLoadInstruction, DSStoreInstruction)):
        continue
      mac.add(it)
    writer.states.plsinHplrMac[lc] = mac


def plsinHplrBlock(writer, kernel, tPA, tPB, loopModule, loopExitCode):
  """After the main loop (label LoopEndL). A workgroup that takes the PLSIN path left the loop with LoopCounterL == 1, one k step
  early (plsinHplrInit); the others with 0 and branch over this block.

  One PLSIN block per loop copy c, in c's register layout, so no register moves: c = the loop copy that would have
  run the last k step (block 0 falls through, blocks 1 and 2 are branched to). Each runs c's last k step:
  sub-iterations 0 .. L-2 as the loop schedule has them (StinkyTofu copies them in after scheduling,
  PostLoopPrefixClonePass, from loop copy c), then the last one with the D store interleaved in. The blocks are a
  Module("noLoadLoopBody"), so StinkyTofu schedules them and inserts its waits on every path into them."""
  macs = writer.states.plsinHplrMac
  copies = writer.states.unrollLoopCopies
  assert copies == _HPLR_LOOP_COPIES, "%s: HalfPLR: %u loop copies, lastCopy assumed %u" % (PLSIN_KEY, copies, _HPLR_LOOP_COPIES)
  assert sorted(macs) == list(range(copies)) and all(countInstruction(m) for m in macs.values()), \
    "%s: HalfPLR: last sub-iteration not captured for every loop copy (%s)" % (PLSIN_KEY, sorted(macs))
  prefixWmmas = writer.states.plsinHplrPrefixWmmas
  assert prefixWmmas, "%s: HalfPLR: no WMMA counted in sub-iterations 0..L-2" % PLSIN_KEY
  sExit, sCopy = writer.states.plsinIterSgpr, writer.states.plsinHplrCopySgpr
  module = Module("PostLoopStore HalfPLR")
  skipLabel = Label(PLSIN_SKIP_LABEL, "")
  # Released before the blocks are generated (as before NLL3): the dispatch, which runs first, still reads sCopy.
  writer.sgprPool.checkIn(sExit)
  writer.sgprPool.checkIn(sCopy)
  writer.states.plsinIterSgpr = None
  writer.states.plsinHplrCopySgpr = None
  blocks = []
  for lc in range(copies):
    block = Module("PostLoopStore HalfPLR copy %u" % lc)
    block.add(plsinCopyLabel(lc))
    block.addComment1("%s: StinkyTofu puts loop copy %u's WMMAs 1..%u here, with their local reads, as scheduled "
                      "(sub-iterations 0..%u of the last k step)" % (PLSIN_KEY, lc, prefixWmmas, kernel["LoopIters"] - 2))
    block.addComment1("%s: sub-iteration %u of the last k step (interleaved)" % (PLSIN_KEY, kernel["LoopIters"] - 1))
    body = _plsinBody(writer, kernel, tPA, tPB, macs[lc], tag="" if lc == 0 else "_C%u" % lc)
    block.add(body)
    # The next block (and the code after the last) assembles with the symbols from before this one.
    block.add(_restoreSymbols(writer, body))
    blocks.append(block)
  writer.states.plsinHplrMac = None
  sizes = [countInstruction(b) + 2 * prefixWmmas for b in blocks]
  exits = _plsinDirectExits(writer, kernel, loopModule, copies, sizes)
  writer.states.plsinHplrDirectExits = exits is not None
  if exits is not None:
    # Direct exits: loop copy lc - 1 leaves the loop to block lc's entry (the last copy falls through to block 0's).
    # Each entry sends a workgroup that ran every k step to the ordinary path.
    for lc in range(copies):
      if lc:
        exits[lc - 1].labelName = plsinEntryLabel(lc).getLabelName()
        module.add(plsinEntryLabel(lc))
      module.add(SCmpEQU32(src0=sgpr("LoopCounterL"), src1=0, comment="%s: the loop ran every k step?" % PLSIN_KEY))
      span = 4 * copies + sum(sizes[lc:])
      if span > _SHORT_BRANCH_MAX_INSTS:
        with writer.allocTmpSgpr(3, tag="plsinSkip") as tmpSgprInfo:
          module.add(writer.longBranchScc1(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo,
                                           comment="%s: ordinary path" % PLSIN_KEY))
      else:
        module.add(SCBranchSCC1(labelName=skipLabel.getLabelName(), comment="%s: ordinary path" % PLSIN_KEY))
      module.add(deepcopy(loopExitCode))
      module.add(SWaitCnt(dscnt=0, comment="%s: the local reads the loop issued for the last k step" % PLSIN_KEY))
      module.add(blocks[lc])
    module.add(skipLabel)
    region = Module("noLoadLoopBody")
    region.add(module)
    return region
  # The dispatch branches to block lc over the blocks before it (s_cbranch reaches +-32K instructions; each copy
  # adds about two instructions per WMMA); past that reach they are long branches, as the ordinary-path one.
  module.add(SCmpEQU32(src0=sgpr("LoopCounterL"), src1=0, comment="%s: the loop ran every k step?" % PLSIN_KEY))
  dispatch = Module("PostLoopStore HalfPLR dispatch")
  dispatch.add(deepcopy(loopExitCode))
  dispatch.add(SWaitCnt(dscnt=0, comment="%s: the local reads the loop issued for the last k step" % PLSIN_KEY))
  for lc in range(1, copies):
    dispatch.add(SCmpEQU32(src0=sgpr(sCopy), src1=lc, comment="%s: loop copy %u would run it?" % (PLSIN_KEY, lc)))
    if 4 * copies + sum(sizes[:lc]) > _SHORT_BRANCH_MAX_INSTS:
      with writer.allocTmpSgpr(3, tag="plsinCopy") as tmpSgprInfo:
        dispatch.add(writer.longBranchScc1(plsinCopyLabel(lc), posNeg=1, tmpSgprInfo=tmpSgprInfo,
                                           comment="%s: its PLSIN block" % PLSIN_KEY))
    else:
      dispatch.add(SCBranchSCC1(labelName=plsinCopyLabel(lc).getLabelName(),
                                comment="%s: its PLSIN block" % PLSIN_KEY))
  span = countInstruction(dispatch) + sum(sizes)
  if span > _SHORT_BRANCH_MAX_INSTS:
    with writer.allocTmpSgpr(3, tag="plsinSkip") as tmpSgprInfo:
      module.add(writer.longBranchScc1(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment="%s: ordinary path" % PLSIN_KEY))
  else:
    module.add(SCBranchSCC1(labelName=skipLabel.getLabelName(), comment="%s: ordinary path" % PLSIN_KEY))
  module.add(dispatch)
  for block in blocks:
    module.add(block)
  module.add(skipLabel)
  # The region StinkyTofu schedules and inserts waits in: prologue through the last Module("noLoadLoopBody").
  region = Module("noLoadLoopBody")
  region.add(module)
  return region
