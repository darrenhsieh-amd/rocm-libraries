# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WeaveStoreInNll: weave the D store into the last sub-iteration of the no-load loop (gfx1250).

Without it, the D store of a tile runs after the no-load loop (NLL), behind its last WMMA. With it,
a tile that can take the simple store decides so before the NLL's last sub-iteration and runs its own
copy of that sub-iteration, with the store of every B tile placed after the WMMAs that finish it:

  NLL sub-iterations 0 .. LoopIters-2          shared by both paths
  weave_ok ?  -- no -->  last sub-iteration, post-loop store (unchanged)
     | yes
  last sub-iteration copy + D store  -->  kernel end

weave_ok is decided at run time per workgroup: GSU == 1, beta == 0, alpha == 1, K needs no tail loop and, without
TDMStoreInst, M % store width == 0 and MT1 x ldd x bpe < 2^32. Edge tiles weave too: TDMStoreInst's tensor_dim bounds
the store (_edgeByTdm), the buffer_store weave store bounds its own (_weaveEdgePrep). Every other tile keeps today's
path.
The weave store has no alpha multiply: one store only, so the code after it stays where it was (a second store with
alpha moved the code behind it by thousands of instructions and cost more than it saved).

OptNLL stays. Its guard already holds GSU == 1, beta == 0, alpha == 1, no edge and no K tail, so it gets its own split
in front of its last sub-iteration, with only the run-time epilogue left to check; the rest keep the OptNLL store.
The split in the ordinary NLL checks every term and takes the alpha == 1 tiles OptNLL does not (edge tiles).

HalfPLR (1 or 2) has no NLL: the main loop's last k step plays its part. A workgroup that weaves leaves the loop one
k step early, at the loop's own entry / exit tests, so the loop code and its schedule do not change; the weave block
after the loop runs that k step (weaveHplrBlock):

  before the loop        weaveExit = weave_ok ? 1 : 0;  lastCopy = (k steps - 1) % 3        (two SGPRs)
  loop exits             LoopCounterL <= weaveExit   (== 0 before: the same test for every other workgroup; the entry
                         test keeps 0, so a single k step runs in the loop and takes the ordinary path)
  after the loop         LoopCounterL == 0 -> ordinary path; else stub lastCopy: move the halved side's groups of
                         sub-iteration 0 to copy 0's places -> copy 0's sub-iterations 0 .. L-2 as the loop schedule has
                         them (WMMAs and local reads; StinkyTofu copies them in) -> its last sub-iteration with the D
                         store woven in

The key is resolved by assignWeaveStoreInNll: it is turned off where the kernel has no NLL or the store
does not fit (weaveOffReason), and a solution asking for it in a configuration v1 does not implement is
rejected (weaveRejectReason).
"""

import copy as copy_module
import re
from contextlib import contextmanager, nullcontext
from copy import copy as shallowCopy, deepcopy

from rocisa import countInstruction
from rocisa.code import Label, Module, RegSet, ValueSet
from rocisa.container import ContinuousRegister, RegisterContainer, sgpr, vgpr
from rocisa.functions import scalarStaticDivideAndRemainder
from rocisa.instruction import CommonInstruction, DSLoadInstruction, DSOrB32, DSStoreInstruction, Instruction, MFMAInstruction, \
  MUBUFStoreInstruction, MXMFMAInstruction, SAndB32, SBranch, SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SCmpEQU64, \
  SCSelectB32, SLShiftLeftB64, SMinU32, SMulHIU32, SMulI32, SSubU32, SLongBranchPositive, SMovB32, SOrB32, SWaitCnt, \
  VMovB32, VMovB64

from ..Activation import ActivationType
from ..Common.Constants import WEAVE_STORE_IN_NLL
from ..Common import DataDirection, persistentSpatialCluster
from ..Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar
from ..ExecutionPolicy import hasStaticAssignment, isPersistent, isStreamK
from ..KernelWriterModules import accToArchMapper, mapAcctoArchRegs

WEAVE_KEY = WEAVE_STORE_IN_NLL
# A WMMA: plain, or MX (scaled, its own instruction class).
_WMMA = (MFMAInstruction, MXMFMAInstruction)

# endSummation label of the weave path; endSummation keeps the UNDEFs for the post-loop copy.
WEAVE_SUMMATION_END_LABEL = "Summation_End_WeaveNLL"
WEAVE_SKIP_LABEL = "WeaveNLL_End"
WEAVE_SHARED_LABEL = "WeaveNLL_Shared"
# s_cbranch reaches +-32K instructions; past this size the skip branch goes long.
_SHORT_BRANCH_MAX_INSTS = 16384


def weaveOffReason(state):
  """Why the weave store cannot exist for this kernel (the key is turned off), or None."""
  if tuple(state["ISA"]) != (12, 5, 0):
    return "only gfx1250"
  if not state["EnableMatrixInstruction"]:
    return "needs MatrixInstruction"
  if state["UseSubtileImpl"]:
    return "the subtile path has its own NLL store"
  if state["PrefetchGlobalRead"] < 1 or (state["SuppressNoLoadLoop"] and not state["HalfPLR"]) \
      or state["ReuseAcrossPersistent"]:
    return "no NLL (PrefetchGlobalRead 0, SuppressNoLoadLoop without HalfPLR, or ReuseAcrossPersistent)"
  if weaveStoresPerWmma(state) > _MAX_STORES_PER_WMMA:
    return "%u stores per WMMA (StoreVectorWidth %u); weave measured up to %u" \
      % (weaveStoresPerWmma(state), state["StoreVectorWidth"], _MAX_STORES_PER_WMMA)
  # NT reads A and B with ds_load_tr8: the loop schedule puts 24-40 of the last sub-iteration's loads after the
  # copied sub-iterations, and the copy issues them in one burst there.
  if state["HalfPLR"] and state["ProblemType"]["TLUA"] and state["ProblemType"]["TLUB"]:
    return "HalfPLR with A and B not unroll-major (NT): most of the last sub-iteration's ds_loads would follow the copy"
  # weave_ok holds alpha == 1; with ScaleAB the store multiplies by alpha x scaleA x scaleB, read only in the store prep.
  if state["ProblemType"]["UseScaleAB"] == "Scalar":
    return "UseScaleAB Scalar: the weave store has no alpha multiply, and alpha x scaleA x scaleB is unknown at weave_ok"
  # Not validated: these kernels give wrong results on the GPU without the weave store too.
  if state.get("AdaptiveGemmNTAB", 0) or state["ProblemType"].get("GroupedGemm", False):
    return "AdaptiveGemmNTAB / GroupedGemm: not validated"
  return None


# Measured up to 4:1 (StoreVectorWidth 2 at 16x16); 8:1 (StoreVectorWidth 1) is untested.
_MAX_STORES_PER_WMMA = 4


def weaveStoresPerWmma(state) -> int:
  """buffer_stores a wave issues per WMMA of the last sub-iteration: the elements of one WMMA output per lane
  divided by StoreVectorWidth, each element taking one store per 16 bytes."""
  outputs = state["MatrixInstM"] * state["MatrixInstN"] * state["MatrixInstB"] // state["WavefrontSize"]
  svw = max(1, state["StoreVectorWidth"])
  elementBytes = svw * state["ProblemType"]["DestDataType"].numBytes()
  return max(1, outputs // svw) * max(1, -(-int(elementBytes) // 16))


def weaveRejectReason(state):
  """Why v1 does not implement the weave store for this configuration, or None."""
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
  # Bias, ScaleAlphaVec and a run-time activation are checked at run time (weave_ok): when one is used the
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
    if isPersistent(state):
      return "HalfPLR with a persistent kernel is not implemented yet"
    if state.get("_StinkyTofuOptLevel") != 3:
      return "HalfPLR needs ScheduleIterAlg 4: StinkyTofu copies the loop's sub-iterations 0..L-2 into the weave block"
  if state["TDMStoreInst"] and isPersistent(state):
    return "TDMStoreInst with a persistent kernel is not implemented yet"
  if state["StoreRemapVectorWidth"]:
    return "StoreRemapVectorWidth is not supported"
  if state["DirectToVgprA"] or state["DirectToVgprB"]:
    return "DirectToVgpr (two NLL copies) is not supported"
  if state["TailloopInNll"] or state["UseCustomMainLoopSchedule"] > 0:
    return "TailloopInNll and custom main-loop schedules are not supported"
  if pt.get("FusedA2A", "Disabled") != "Disabled":
    return "FusedA2A is not supported"
  if isPersistent(state):
    if not isStreamK(state):
      return "persistent kernels other than StreamK are not implemented"
    if state["StreamKAtomic"] or not hasStaticAssignment(state):
      return "StreamK needs StreamKAtomic 0 and the StaticGrid assignment (not SK4 / SK5)"
    if state.get("PrefetchAcrossPersistent", 0):
      return "PrefetchAcrossPersistent with StreamK is on hold"
  return None


def assignWeaveStoreInNll(state, reject, printRejectionReason):
  """Resolve the key once derivation is done: turn it off where it cannot exist and reject what v1
  does not implement. OptNLL stays as the solution has it (weaveInThisNll splits it too)."""
  if not state.get(WEAVE_KEY, False):
    state[WEAVE_KEY] = False
    return
  if weaveOffReason(state) is not None:
    state[WEAVE_KEY] = False
    return
  why = weaveRejectReason(state)
  if why is not None:
    reject(state, printRejectionReason, "%s: %s" % (WEAVE_KEY, why))


def weaveInThisNll(kernel, isOptNLL, isNGLL, NLLindex, NLLnum, useTailloopInNll):
  """Where this NLL takes a weave split: "opt" (OptNLL: its tiles weave without alpha), "ord" (the ordinary NLL), or
  None (NGLL, a tail loop in the NLL, an NLL that is not the last)."""
  if not kernel.get(WEAVE_KEY, False) or isNGLL or useTailloopInNll or NLLindex != NLLnum - 1:
    return None
  return "opt" if isOptNLL else "ord"


# Run-time epilogue: features a kernel carries but a call may leave off. The weave path is generated without
# them; weave_ok sends a workgroup whose call uses one to the ordinary path.


def weaveEpilogueTerms(kernel):
  """Store kernargs that must be 0 for the weave path: the bias / ScaleAlphaVec pointers (null) and the
  run-time activation type (none)."""
  if not kernel.get(WEAVE_KEY, False):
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
  assert name in names, "%s: %s is not a store kernarg" % (WEAVE_KEY, name)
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


def weaveSharedStoreSgprs(writer, kernel) -> bool:
  """Whether the store kernargs can be loaded once, at the NLL start, into the SGPRs endSummation would give
  them, and be shared by weave_ok and both paths. Needs every main-loop SGPR dead from the NLL start on: no
  tail loop, other summation loop or next persistent tile after this NLL."""
  return bool(writer.states.numStoreSgprToLoad) and kernel["NoTailLoop"] and not writer.states.tailloopInNll \
    and not kernel["HalfPLR"] \
    and not isPersistent(kernel) and writer.states.otherSummationLoops == 0 \
    and writer.states.actualSummationLoops == 1 and not writer.states.rapDeferSgprUndef \
    and not writer._plsinFusedFlagEligible(kernel)


def weaveEpilogueLoad(writer, kernel, where="ord"):
  """At the start of the NLL that holds the weave split, issue the kernarg loads weave_ok needs, without
  waiting; the NLL sub-iterations in front of the split hide the latency.

  Shared (weaveSharedStoreSgprs): release the main-loop SGPRs here instead of in endSummation and load all
  store kernargs into the SGPRs endSummation would have taken; neither endSummation (weave path, ordinary
  path) loads them again. Otherwise (a tail loop still reads main-loop SGPRs): load only the run-time
  epilogue kernargs into temporaries that go back to the pool after weave_ok.

  where "opt" (OptNLL, generated on copies of the register pools): no UNDEFs, the ordinary NLL follows in the file; the
  set of lent SGPR variables is put back when OptNLL ends (weaveOptNllEnd)."""
  writer.states.weaveEpilogueRegs = None
  if where == "opt":
    writer.states.weaveOptNllLent = set(writer.states.freeSgprVarPool)
  if weaveSharedStoreSgprs(writer, kernel):
    module = Module("WeaveNLL store kernargs")
    module.addComment1("%s: store kernargs for weave_ok and both paths (no wait here)" % WEAVE_KEY)
    # The pool moves made between here and endSummation, so the store SGPRs land where they would have.
    writer.removeSgprVarFromPool("SrdWS")
    for tc in ("A", "B", "MXSA", "MXSB"):
      writer.removeSgprVarFromPool("GlobalReadIncs%s" % tc)
    module.add(writer.releasePostLoopSgprs(writer.postLoopKeptSgprs(kernel), emit=(where != "opt")))
    module.addModuleAsFlatItems(writer.loadStoreSgprs(kernel, noSkipLoad=False))
    writer.states.weaveStoreSgprsLoaded = True
    return module
  terms = weaveEpilogueTerms(kernel)
  module = Module("WeaveNLL epilogue kernargs")
  if not terms:
    return module
  module.addComment1("%s: load %s for weave_ok (no wait here)" % (WEAVE_KEY, ", ".join(terms)))
  dwords = [(t, 1 if t == "ActivationType" else 2) for t in terms]
  total = sum(n for _, n in dwords)
  base = writer.sgprPool.checkOutAligned(max(total, 4), 2, tag="weaveEpilogueRegs", preventOverflow=False)
  regs, r = [], base
  for name, n in dwords:
    regs.append((name, r, n))
    r += n

  def loadAll(ext):
    m = Module("WeaveNLL epilogue loads")
    for name, reg, n in regs:
      off = _storeArgOffsets(writer, kernel, name)[1 if ext else 0]
      for d in range(n):
        m.add(writer.argLoader.loadKernArg(reg + d, "KernArgAddress", sgprOffset=hex(off + 4 * d), dword=1))
    return m

  if kernel["ProblemType"]["SupportUserArgs"]:
    extLabel = Label(writer.labels.getNameInc("WeaveNLL_EpilogueExt"), "")
    doneLabel = Label(writer.labels.getNameInc("WeaveNLL_EpilogueLoaded"), "")
    writer.cmpNamedArgTypeEq(module, 2, "ArgType == 2: epilogue kernargs in the user struct")
    module.add(SCBranchSCC1(labelName=extLabel.getLabelName(), comment="ArgType == 2"))
    module.add(loadAll(False))
    module.add(SBranch(labelName=doneLabel.getLabelName()))
    module.add(extLabel)
    module.add(loadAll(True))
    module.add(doneLabel)
  else:
    module.add(loadAll(False))
  writer.states.weaveEpilogueRegs = (base, regs)
  return module


def _weaveEpilogueOk(writer, kernel, skipLabel, isLongBranch):
  """weave_ok term: every run-time epilogue kernarg loaded at the NLL start is 0."""
  module = Module("weave_ok epilogue")
  if writer.states.weaveStoreSgprsLoaded:
    terms = weaveEpilogueTerms(kernel)
    if not terms:
      return module
    words = ["%s+%u" % (t, d) for t in terms for d in range(1 if t == "ActivationType" else 2)]
    module.add(SWaitCnt(kmcnt=0, comment="%s: store kernargs (issued at the NLL start)" % WEAVE_KEY))
    nTmp = 3 if isLongBranch else (1 if len(words) > 1 else 0)
    with (writer.allocTmpSgpr(nTmp, tag="weaveEpilogueOk") if nTmp else nullcontext()) as tmpSgprInfo:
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
  if not writer.states.weaveEpilogueRegs:
    return module
  base, regs = writer.states.weaveEpilogueRegs
  words = [(name, reg + d, d) for name, reg, n in regs for d in range(n)]
  acc = words[-1][1]
  module.add(SWaitCnt(kmcnt=0, comment="%s: epilogue kernargs (issued by weaveEpilogueLoad)" % WEAVE_KEY))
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
  if writer.states.weaveEpilogueRegs and checkIn:
    base, regs = writer.states.weaveEpilogueRegs
    writer.sgprPool.checkIn(base)
  writer.states.weaveEpilogueRegs = None


@contextmanager
def _withoutRuntimeEpilogue(writer, kernel):
  """Generate store code as if the kernel had no run-time epilogue: weave_ok has checked that bias and
  ScaleAlphaVec are null and the activation is none."""
  pt = kernel["ProblemType"]
  if not weaveEpilogueTerms(kernel):
    yield
    return
  saved = (pt, writer.states.useBias, kernel["ActivationFuncCall"], writer.states.FactorDim)
  pure = shallowCopy(pt)
  pure.state = dict(pt.state)
  pure["UseBias"] = 0
  pure["UseScaleAlphaVec"] = 0
  pure["ActivationType"] = ActivationType("none")
  kernel["ProblemType"] = pure
  writer.states.useBias = DataDirection.NONE
  kernel["ActivationFuncCall"] = False
  writer.states.FactorDim = 0
  try:
    yield
  finally:
    kernel["ProblemType"], writer.states.useBias, kernel["ActivationFuncCall"], writer.states.FactorDim = saved


def _edgeByTdm(kernel) -> bool:
  """TDMStoreInst: the final-D store is one TDM block that tensor_dim bounds to D per tile (tdmStoreSinglePath), so an
  edge tile weaves with the same code as an inner one. The outputs that keep edge masks there (E, Gradient, gate
  residual, AmaxD) are rejected by weaveRejectReason."""
  return bool(kernel["TDMStoreInst"])


# Without TDMStoreInst the weave store bounds its own edge tiles, so every tile of a cluster takes the same path (a tile
# that took the ordinary path would wait at the cluster barrier of the loop copy the weave block skips):
#   N: SrdD's base stays at the tile; the column steps go to an SGPR offset (soffset counts in the range check) and
#      num_records ends at column N, so the stores of columns past N are dropped (_weaveEdgePrep)
#   M: the lane address of each row offset the stores use is set to BufferOOB where that row is past M (addStore);
#      weave_ok holds M % store width == 0, so a store is wholly inside or wholly past M
#   The SGPR offset steps over all MT1 columns, and the host only checks min(MT1, N) of them against 32 bits: weave_ok
#   holds MT1 x ldd x bpe < 2^32, else a column past N could wrap back below num_records (N < MT1, huge ldd)


def _weaveStoreWidth(writer, kernel) -> int:
  """Elements per buffer_store of the weave store (the GSU == 1 store vector width)."""
  return writer.notLocalFullTileElements(kernel)[2][0]


def _sizeM(writer, kernel):
  return sgpr("PackedSize0") if len(kernel["PackedC0IndicesX"]) > 1 else writer.sizeRef(kernel["ProblemType"]["Index0"])


def _mAligned(writer, kernel, tmpSgpr):
  """SCC = (M % store width == 0): no store straddles M."""
  module = Module("weave_ok M aligned")
  width = _weaveStoreWidth(writer, kernel)
  module.add(SAndB32(dst=sgpr(tmpSgpr), src0=_sizeM(writer, kernel), src1=width - 1, comment="M %% %u" % width))
  module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=0, comment="M %% %u == 0 ?" % width))
  return module


def _strideN(writer, kernel):
  return sgpr("StrideD%s" % writer.states.indexChars[kernel["PackedC1IndicesX"][0]])


def _spanFits(writer, kernel, tmpSgpr):
  """SCC = (MT1 x ldd x bpe < 2^32): the store's SGPR offset never wraps."""
  module = Module("weave_ok store span")
  span = kernel["MacroTile1"] * int(writer.states.bpeCexternalGSU1)  # the weave store runs at GSU 1 (_weavePath)
  module.add(SMulHIU32(dst=sgpr(tmpSgpr), src0=_strideN(writer, kernel), src1=span, comment="MT1 x ldd x bpe (high)"))
  module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=0, comment="fits 32 bits ?"))
  return module


def _weaveEdgePrep(writer, kernel):
  """The weave store's N bound: SrdD num_records = bytes from the tile's first column to column N (BufferOOB when that
  does not fit), and an SGPR offset, 0, that the column steps add to instead of SrdD's base. Returns (code, sgpr)."""
  module = Module("WeaveNLL edge bounds")
  sOff = writer.sgprPool.checkOut(1, "weaveSoffsetD", preventOverflow=False)
  module.add(SMovB32(dst=sgpr(sOff), src=0, comment="%s: column offset of the store (SrdD's base stays)" % WEAVE_KEY))
  sizeN = sgpr("PackedSize1") if len(kernel["PackedC1IndicesX"]) > 1 else writer.sizeRef(kernel["ProblemType"]["Index1"])
  strideN = _strideN(writer, kernel)
  bpe = int(writer.states.bpeCexternal)
  with writer.allocTmpSgpr(2, alignment=2, tag="weaveEdgePrep") as tmp:
    t = tmp.idx
    module.add(SMulI32(dst=sgpr(t), src0=kernel["MacroTile1"], src1=sgpr("WorkGroup1"), comment="the tile's first column"))
    module.add(SSubU32(dst=sgpr(t), src0=sizeN, src1=sgpr(t), comment="columns from it to N"))
    module.add(SMulHIU32(dst=sgpr(t + 1), src0=sgpr(t), src1=strideN, comment="x column stride (high)"))
    module.add(SMulI32(dst=sgpr(t), src0=sgpr(t), src1=strideN, comment="x column stride (low)"))
    if bpe > 1:
      module.add(SLShiftLeftB64(dst=sgpr(t, 2), shiftHex=hex(bpe.bit_length() - 1), src=sgpr(t, 2), comment="bytes"))
    module.add(SCmpEQU32(src0=sgpr(t + 1), src1=0, comment="fits 32 bits ?"))
    module.add(SCSelectB32(dst=sgpr(t), src0=sgpr(t), src1="BufferOOB", comment="else no bound"))
    module.add(SMinU32(dst=sgpr("SrdD+2"), src0=sgpr(t), src1="BufferOOB", comment="%s: num_records ends at column N" % WEAVE_KEY))
  module.add(writer.shiftSrd("D"))
  return module, sOff


def _weaveOkCheck(writer, kernel, skipLabel, isLongBranch, epilogueOnly=False):
  """weave_ok: fall through when this workgroup takes the weave path, else branch to skipLabel. epilogueOnly (OptNLL):
  its guard holds the other terms."""
  module = Module("weave_ok")
  if epilogueOnly:
    module.addComment1("%s: weave_ok in OptNLL = no run-time epilogue (the OptNLL guard holds the rest)" % WEAVE_KEY)
    module.add(_weaveEpilogueOk(writer, kernel, skipLabel, isLongBranch))
    _releaseEpilogueRegs(writer, checkIn=False)
    return module
  module.addComment1("%s: weave_ok = no run-time epilogue, GSU == 1, beta == 0, alpha == 1, M %% store width == 0 and MT1 x ldd x bpe < 2^32 (not with TDMStoreInst), no K tail" % WEAVE_KEY)
  # First, on the registers loaded at the NLL start, which go back to the pool before the other terms take theirs.
  module.add(_weaveEpilogueOk(writer, kernel, skipLabel, isLongBranch))
  _releaseEpilogueRegs(writer, checkIn=False)  # weaveSplit returned them to the pool before the body
  with writer.allocTmpSgpr(4, tag="weaveOkCheck") as tmpSgprInfo:
    tmpSgpr = tmpSgprInfo.idx

    def branchScc0(comment):
      if isLongBranch:
        return writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment=comment)
      return SCBranchSCC0(labelName=skipLabel.getLabelName(), comment=comment)

    if kernel["GlobalSplitU"] != 0:
      module.add(SAndB32(dst=sgpr(tmpSgpr), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=1, comment="GSU == 1 ?"))
      if isLongBranch:
        module.add(writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment="branch if GSU != 1"))
      else:
        module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(), comment="branch if GSU != 1"))
    module.add(writer.checkIsBetaZero(kernel, tmpSgprInfo, skipLabel, isLongBranch=isLongBranch, posNeg=1))
    module.add(_alphaIsOne(kernel, tmpSgpr))
    if isLongBranch:
      module.add(writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment="alpha != 1: the weave store has no alpha multiply"))
    else:
      module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(), comment="alpha != 1: the weave store has no alpha multiply"))
    if not _edgeByTdm(kernel):
      module.add(_mAligned(writer, kernel, tmpSgpr))
      module.add(branchScc0("M % store width != 0: an edge store would straddle M"))
      module.add(_spanFits(writer, kernel, tmpSgpr))
      module.add(branchScc0("MT1 x ldd x bpe >= 2^32: the store offset would wrap"))
    if isPersistent(kernel):
      module.add(_persistentWeaveOk(writer, kernel, tmpSgpr, skipLabel, branchScc0))
    if not kernel["NoTailLoop"]:
      # Same test as the OptNLL guard: K % DepthU == 0.
      loopChar = writer.states.indexChars[kernel["ProblemType"]["IndicesSummation"][writer.states.unrollIdx]]
      module.add(scalarStaticDivideAndRemainder(tmpSgpr, tmpSgpr+1, "SizesSum+%u" % writer.states.unrollIdx,
                                                kernel["DepthU"], ContinuousRegister(tmpSgpr+2, 2), 2))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=0, comment="numIter%s == 0" % loopChar))
      if isLongBranch:
        module.add(writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment="skip if tail loop required"))
      else:
        module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(), comment="skip if tail loop required"))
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
  """Accumulator that holds what acc holds after the B-rotate un-swap: on SIMD pair 1, accumulator tile
  (i, j) holds C(i, (j + wt1 / 2) % wt1), so C(i, J) is in tile (i, (J + wt1 / 2) % wt1)."""
  accsPerTile, wt0, wt1 = _accTileLayout(kernel)
  t, r = divmod(acc, accsPerTile)
  j, i = divmod(t, wt0)
  return (((j + wt1 // 2) % wt1) * wt0 + i) * accsPerTile + r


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
      assert acc is not None and acc.name == "ValuC", "%s: WMMA accumulator %s" % (WEAVE_KEY, str(it.acc))
      pos[acc.getTotalOffsets() // accsPerTile] = n
      n += 1
  return pos


def _placeUnits(ready, numWmmas, window):
  """(stores left after the last WMMA, sum of the WMMA index each store follows) when _weave places store units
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
  """The weave copy of the last sub-iteration with its WMMAs in the order that lets the stores go earliest.

  Each store element reads a set of accumulator tiles (acc <-> arch map), so for any WMMA order its readiness is
  the position of the last WMMA writing one of them. Three tile orders are scored by placing the stores as _weave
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
  # Ties keep the generated order (rows ascending inside a tile); the SrdD steps follow any order.
  order = sorted(range(len(elements)), key=lambda k: (ready[k], k))
  for queue in queues:
    items = queue.items()
    per = len(items) // (len(elements) * gwvw)
    assert per * len(elements) * gwvw == len(items)
    queue.setItems([items[(k * gwvw + vi) * per + r] for k in order for vi in range(gwvw) for r in range(per)])
  return [elements[k] for k in order], [ready[k] for k in order]


# Match instructions by type, not by text: an instruction's text can start with the s_set_vgpr_msb that
# TensileLite prints in front of it.
def _isBufferStore(item) -> bool:
  """A store of a unit: a buffer_store of D, or with TDMStoreInst the ds_store that stages D in LDS (the weave
  store has no other DS store). The LDS no-op atomic (ds_or_b32) the flush runs after the last staging store
  belongs to the tail."""
  return isinstance(item, MUBUFStoreInstruction) or (isinstance(item, DSStoreInstruction) and not isinstance(item, DSOrB32))


def _writesSrdD(item, sOff=None) -> bool:
  """A step to the next store column: a write to SrdD, or to the store's SGPR offset sOff (edge store)."""
  dst = getattr(item, "dst", None)
  if not isinstance(item, Instruction) or isinstance(item, MUBUFStoreInstruction) or dst is None:
    return False
  if getattr(dst, "regName", None) is not None:
    return dst.regName.name == "SrdD"
  return sOff is not None and getattr(dst, "regType", None) == "s" and dst.regIdx == sOff


def _storeUnits(storeModule, numElements, sOff=None):
  """Split the store code into one unit per element: (units, tail). A unit is (compute, srdStep, stores): its
  VALU / SALU work, the SrdD step in front of its first store (with the stride the step adds), and its
  buffer_stores. An element wider than one store (e.g. f32 at StoreVectorWidth 8 = 2 x b128) has several."""
  items = storeModule.flatitems()
  storeIdx = [i for i, it in enumerate(items) if _isBufferStore(it)]
  assert numElements and len(storeIdx) % numElements == 0, \
    "%s: %u stores for %u elements" % (WEAVE_KEY, len(storeIdx), numElements)
  perElement = len(storeIdx) // numElements
  units, prev = [], 0
  for e in range(numElements):
    first, last = storeIdx[e * perElement], storeIdx[(e + 1) * perElement - 1]
    body = items[prev:first]
    step = []
    for i, it in enumerate(body):
      if _writesSrdD(it, sOff):
        # The stride it adds may come from a temp sgpr computed just before.
        src = str(it.srcs[1]) if len(it.srcs) > 1 else ""
        if i > 0 and getattr(body[i-1], "dst", None) is not None and str(body[i-1].dst) == src \
            and body[i-1] not in step:
          step.append(body[i-1])
        step.append(it)
    compute = [it for it in body if it not in step]
    units.append((compute, step, items[first:last + 1]))
    prev = last + 1
  return units, items[prev:]


def _storesEndBare(units, pending) -> bool:
  """Whether the stores of the pending window end with a buffer_store that no SrdD step follows."""
  last = pending[-1]
  return isinstance(units[last][2][-1], MUBUFStoreInstruction) and not (last + 1 < len(units) and units[last + 1][1])


def _vgprSpan(reg):
  """(lo, hi) of a numbered VGPR operand, "named" for a symbolic one, None for anything else."""
  if not isinstance(reg, RegisterContainer) or reg.regType != "v":
    return None
  return "named" if reg.regName is not None else (reg.regIdx, reg.regIdx + max(reg.regNum, 1) - 1)


def _canFollowStores(held, units, pending) -> bool:
  """Whether a VALU can move behind the pending stores: it writes no VGPR they read (symbolic = assumed to)."""
  if len(held) != 1 or isinstance(held[0], _WMMA) or not isinstance(held[0], CommonInstruction) \
     or not type(held[0]).__name__.startswith("V"):
    return False
  dst = _vgprSpan(getattr(held[0], "dst", None))
  if dst is None or dst == "named":
    return False
  for idx in pending:
    for st in units[idx][2]:
      for src in st.getParams():
        span = _vgprSpan(src)
        if span == "named" or (span is not None and not (dst[1] < span[0] or span[1] < dst[0])):
          return False
  return True


def _weaveWindow(numUnits, numWmmas):
  """Store units per WMMA: more stores than WMMAs (StoreVectorWidth < 8 on 16x16 WMMAs) puts several behind
  one WMMA."""
  return max(1, -(-numUnits // max(1, numWmmas)))


def _weave(kernel, copy, units, ready, tail, tag, window):
  """Place the store units between the WMMAs of the last sub-iteration.

  A unit stores one element and starts one WMMA after the last WMMA whose accumulators it reads (ready, from
  _storeReadyOrder; the units come sorted by it). Behind a WMMA goes a window of up to `window` units (the
  stores per WMMA, rounded up); what is left goes after the last WMMA, in windows of the same size.
  With copy None (unknown buffer layout) every unit follows the last WMMA."""
  module = Module("WeaveNLL woven sub-iteration")
  items = copy.flatitems() if copy is not None else []
  wmmaIdx = [i for i, it in enumerate(items) if isinstance(it, _WMMA)]
  assert len(ready) == len(units)

  # A window is the VALU of all its units, then the stores of the previous window back to back: one switch
  # from stores back to VALU per window (each costs ~40-65 clk after a store), and no store waits for its own
  # cvt. The data VGPRs of three windows are held (storeDataVgprRing). Each SrdD step goes right behind the
  # previous store (SA_SDST: not right in front of the next one).
  pending = []

  def flushStores():
    if not pending:
      return
    for idx in pending:
      for it in units[idx][2]:
        module.add(it)
      for it in (units[idx + 1][1] if idx + 1 < len(units) else []):
        module.add(it)
    pending.clear()

  def emitWindow(idxs):
    compute = []
    for idx in idxs:
      compute += units[idx][0] + (units[idx][1] if idx == 0 else [])
    # A buffer_store followed by a VGPR-MSB switch (the next WMMA) costs an s_wait_xcnt 0 (~60 clk); with no SrdD
    # step behind the last store, the window's last VALU (its cvt, same VGPR banks) goes there instead.
    held = compute[-1:] if pending and _storesEndBare(units, pending) \
      and _canFollowStores(compute[-1:], units, pending) else []
    for it in compute[:len(compute) - len(held)]:
      module.add(it)
    flushStores()
    for it in held:
      module.add(it)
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
  module.addComment0("%s: %u of %u stores after the last WMMA" % (WEAVE_KEY, len(units) - nextUnit, len(units)))
  while nextUnit < len(units):
    win = list(range(nextUnit, min(len(units), nextUnit + window)))
    nextUnit += len(win)
    emitWindow(win)
  flushStores()
  for it in tail:
    module.add(it)
  return module


def _persistentWeaveOk(writer, kernel, tmpSgpr, skipLabel, branchScc0):
  """The persistent part of weave_ok: the tile is real, and on StreamK this workgroup owns the whole tile
  (the post-loop store would take its SK_Store -> beta 0 -> NonEdge path): no parallel reduction, and the
  workgroup runs the tile from its first iteration to its last. Partials and fix-ups keep their path."""
  module = Module("weave_ok persistent")
  if persistentSpatialCluster(kernel):
    module.add(SCmpEQU32(src0=sgpr("PersistentPhantomTile"), src1=0, comment="phantom tile?"))
    module.add(branchScc0("phantom tiles skip the store"))
  if isStreamK(kernel):
    # Parallel reduction (the GSU0 store) = AddressFlags == 0 and skTiles != 1.
    notParallel = Label(writer.labels.getNameInc("WeaveNLL_NotParallelReduction"), "")
    module.add(SCmpEQU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="synchronizer?"))
    module.add(SCBranchSCC0(labelName=notParallel.getLabelName(), comment="AddressFlags != 0: not a parallel reduction"))
    sSkt = writer.acquirePersistentConstSgpr(kernel, "skTiles")
    module.add(writer.readbackPersistentConst(kernel, sSkt, "skTiles"))
    module.add(SCmpEQU32(src0=sgpr(sSkt), src1=1, comment="skTiles == 1 ?"))
    writer.releasePersistentConstSgpr(sSkt)
    module.add(branchScc0("parallel reduction: keep its store"))
    module.add(notParallel)
    module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
    module.add(branchScc0("not the first part of the tile"))
    sIpt = writer.acquirePersistentConstSgpr(kernel, "ItersPerTile")
    module.add(writer.readbackPersistentConst(kernel, sIpt, "ItersPerTile"))
    module.add(SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(sIpt), comment="does wg finish tile?"))
    writer.releasePersistentConstSgpr(sIpt)
    module.add(branchScc0("not the last part of the tile"))
  return module


def _alphaIsOne(kernel, tmpSgpr):
  """SCC = (alpha == 1): the OptNLL guard's compare in the compute type (complex is rejected)."""
  module = Module("WeaveNLL alpha == 1 ?")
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


def _weaveStore(writer, kernel, tPA, tPB, lastSubIter, copy, oddWave, edge, sOff):
  """The weave path after its prep: the woven copy of the last sub-iteration and the full-tile beta-0 store,
  without the alpha multiply (weave_ok holds alpha == 1). copy None: the copy went in front of the prep (unknown
  buffer layout), so every store follows its last WMMA. edge: the store bounds M / N edge tiles itself, column
  offset in SGPR sOff (see _weaveEdgePrep)."""
  module = Module("WeaveNLL store")
  writer.states.weaveEdgeStore = {"soffset": sOff, "addr": {}} if edge else None
  # TDMStoreInst: the store's setup (the barrier after every wave's last LDS read, the lane's address in the
  # staged tile) goes here, before the copy, which reads no LDS; GlobalWriteBatch fills it.
  tdmSetup = Module("WeaveNLL TDM store setup")
  module.add(tdmSetup)
  writer.states.weaveTdmSetup = tdmSetup if kernel["TDMStoreInst"] else None
  writer.states.weaveTdmFolds = {} if kernel["TDMStoreInst"] else None

  (fullVws, elements, fullVws_1, elements_1) = writer.notLocalFullTileElements(kernel)
  gwvw = fullVws_1[0]
  # WMMAs in the order the store needs their tiles, then the stores in the order the WMMAs finish them.
  numWmmas = sum(1 for it in lastSubIter.flatitems() if isinstance(it, _WMMA))
  window = _weaveWindow(len(elements_1[0]), numWmmas)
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
  # Every store is woven on its own, so no CompactLoopStore loop here (the ordinary path keeps it).
  kernel["CompactLoopStore"] = False
  # Three windows of data VGPRs: one being computed, one waiting to store, one in flight (_weave).
  writer.states.storeDataVgprRing = max(4, 3 * -(-window // kernel["NumElementsPerBatchStore"]))
  writer.states.weaveFullTileStore = True
  storeModule, _ = writer.globalWriteElements(kernel, tPA, tPB, [fullVws[0]], [gwvw], [elements[0]],
                                              [ordered], noGSUBranch=True, applyAlpha=False,
                                              betas=[False], edge=False)
  writer.states.weaveEdgeStore = None
  units, tail = _storeUnits(storeModule, len(ready), sOff)
  module.add(_weave(kernel, copy, units, ready, tail, "O" if oddWave else "E", window))
  writer.cleanupGlobalWrite(kernel)
  if isPersistent(kernel):
    # Next tile: the same loop close the post-loop store reaches.
    with writer.allocTmpSgpr(3, tag="weaveLoopClose") as tmpSgprInfo:
      module.add(SLongBranchPositive(Label("PersistentLoopClose", ""), tmpSgprInfo,
                                     comment="%s: next persistent tile" % WEAVE_KEY))
  else:
    module.add(writer.functionEnd(kernel, addLabel=False))
  return module


# The acc-read / alpha queues endSummation builds and the store pops (_storeReadyOrder reorders them in place).
_ACC_QUEUES = ("accVgprRead", "accVgprWrite", "mulAlphaMultipleBuffer", "mulAlphaOther")


def _weavePaths(writer, kernel, tPA, tPB, lastSubIter, tag=""):
  """The weave path: store prep, then its own copy of the last sub-iteration with the full-tile beta-0 store; with
  B-rotate one copy + store per SIMD pair after the one prep (it does not depend on the pair).

  Generated like the OptNLL store, in the GSU == 1 view of the kernel, on copies of the register pools so
  the ordinary path allocates as if this code did not exist. The prep (store sgprs, the SrdD start when the
  kernel has no shadow init, lane addresses, edge bounds) runs before the copy and only takes registers the copy
  does not read. tag keeps the labels of a second weave split (in OptNLL) apart."""
  module = Module("WeaveNLL paths")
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
    prep = Module("WeaveNLL store prep")
    endLabel = WEAVE_SUMMATION_END_LABEL + tag
    if dead is None:
      # Unknown buffer layout: everything the OptNLL store takes, so the store waits for the last WMMA.
      module.add(deepcopy(lastSubIter))
      prep.add(writer.endSummation(kernel, tPA, tPB, False, endLabel, isOptNLL=True))
    else:
      for start, size in dead:
        writer.vgprPool.add(start, size, "WeaveNLL: buffer the last sub-iteration does not read")
      prep.add(writer.endSummation(kernel, tPA, tPB, False, endLabel, isOptNLL=False))
    if not writer.states.doShadowInit:
      # No shadow init: SrdD is not set up yet. Beta is 0, so only D. The post-loop copy undefines.
      # weave_ok holds GSU == 1 and no StreamK parallel reduction, so no multiple / split buffer offset.
      prep.add(writer.globalWriteWorkGroupInit(kernel, skipUndefine=True, channels=["D"],
                                               labelSuffix="_WeaveNLL" + tag, noMultipleBuffer=True))
    with _withoutRuntimeEpilogue(writer, kernel):
      writer.states.weaveStorePrep = True
      try:
        prep.add(writer.notLocalSplitUGlobalWriteIndices(kernel))
        # OptNLL takes no edge tile; TDMStoreInst bounds the store by tensor_dim.
        edge = not _edgeByTdm(kernel) and tag != "_Opt"
        sOff = None
        if edge:
          edgePrep, sOff = _weaveEdgePrep(writer, kernel)
          prep.add(edgePrep)
        if kernel["TDMStoreInst"]:
          from .TDMStoreInst import emitTDMStoreWeavePrep  # TDMStoreInst imports through Components
          # The staged-tile address and the TDM descriptor read no accumulator: here, not after the last WMMA.
          tdmPrep, writer.states.weaveTdmPrep = emitTDMStoreWeavePrep(writer, kernel)
          prep.add(tdmPrep)
      finally:
        writer.states.weaveStorePrep = False
      module.add(prep)

      def store(oddWave):
        return _weaveStore(writer, kernel, tPA, tPB, lastSubIter, None if dead is None else deepcopy(lastSubIter),
                           oddWave, edge, sOff)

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
        oddLabel = Label(WEAVE_SKIP_LABEL + "_Odd" + tag, "")
        writer._emitTdmWaveParitySCCAuto(module, kernel, "%s: B-rotate SIMD pair 1 (odd wave)?" % WEAVE_KEY)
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
    writer.states.weaveFullTileStore = False
    writer.states.weaveTdmSetup = None
    writer.states.weaveTdmFolds = None
    writer.states.weaveTdmPrep = None
    writer.states.weaveEdgeStore = None
    writer.states.bpeCexternal = bpeBackup
    # Keep the larger pool size, as the OptNLL path does (swapBackGprPool).
    savedVgprPool.appendPool(writer.vgprPool.size())
    savedSgprPool.appendPool(writer.sgprPool.size())
    writer.vgprPool = savedVgprPool
    writer.sgprPool = savedSgprPool
    writer.sgprs = savedSgprNames
  return module


def _restoreSymbols(writer, body):
  """The weave block is skipped at run time but read in order by the assembler: put every symbol it .set
  back to its value from before the block, so the code after it assembles as if the block were absent."""
  module = Module("WeaveNLL symbols")
  names = []
  for it in body.flatitems():
    if isinstance(it, (RegSet, ValueSet)) and it.name not in names:
      names.append(it.name)
  for name in names:
    assert name.startswith("sgpr"), "%s: the weave block sets %s" % (WEAVE_KEY, name)
    key = name[len("sgpr"):]
    if key in writer.sgprs:
      module.add(RegSet("s", name, writer.sgprs[key]))
    else:
      module.add(ValueSet(name=name, value="UNDEF", format=-1))
  return module


def _weaveBody(writer, kernel, tPA, tPB, lastSubIter, tag=""):
  """The weave path(s) (tag: see _weavePaths)."""
  body = Module("WeaveNLL paths")
  body.add(_weavePaths(writer, kernel, tPA, tPB, lastSubIter, tag=tag))
  # The order chosen here is final (WMMAs, stores, SrdD steps, data VGPR ring): StinkyTofu's DAG scheduler leaves
  # these blocks as they are; its wait insertion and hazard passes still run on them.
  for it in body.flatitems():
    if isinstance(it, Instruction):
      it.keepOrder = True
  return body


def weaveSplit(writer, kernel, tPA, tPB, lastSubIter, where="ord"):
  """weave_ok check, the weave path, and the label the ordinary path resumes at.

  Emitted in front of the NLL's last sub-iteration; lastSubIter is that sub-iteration's code, which the weave path
  copies. where "opt" (OptNLL, generated first): only the run-time epilogue is checked; when the kernel has none
  every OptNLL tile weaves, and its own last sub-iteration and store are left out (weaveOptNllOnly)."""
  tag = "_Opt" if where == "opt" else ""
  module = Module("WeaveNLL split")
  skipLabel = Label(WEAVE_SKIP_LABEL + tag, "")
  # The epilogue kernargs are dead once weave_ok (emitted first) has compared them: the body may take their
  # registers, or its store kernargs miss the slots the ordinary path gives them.
  if writer.states.weaveEpilogueRegs:
    writer.sgprPool.checkIn(writer.states.weaveEpilogueRegs[0])
  if where == "opt":
    writer.states.weaveOptNll = True
    # weave_ok here = the run-time epilogue terms; none compiled in: every OptNLL tile weaves.
    writer.states.weaveOptNllOnly = not weaveEpilogueTerms(kernel)
  body = _weaveBody(writer, kernel, tPA, tPB, lastSubIter, tag=tag)
  isLongBranch = countInstruction(body) > _SHORT_BRANCH_MAX_INSTS
  module.add(_weaveOkCheck(writer, kernel, skipLabel, isLongBranch, epilogueOnly=(where == "opt")))
  module.add(body)
  module.add(_restoreSymbols(writer, body))
  module.add(skipLabel)
  return module


def weaveOptNllEnd(writer):
  """At the end of OptNLL (its register pools are swapped back): the lent SGPR variables OptNLL's split took back go to
  the pool again, and the ordinary NLL starts its own kernarg loads."""
  if writer.states.weaveOptNllLent is not None:
    writer.states.freeSgprVarPool = writer.states.weaveOptNllLent
    writer.states.weaveOptNllLent = None
  writer.states.weaveStoreSgprsLoaded = False
  writer.states.weaveEpilogueRegs = None
  writer.states.weaveOptNllOnly = False


# HalfPLR: no NLL. The weave path leaves the main loop in front of the last sub-iteration of its last k step.


def weaveHalfPlr(kernel) -> bool:
  return bool(kernel.get(WEAVE_KEY, False)) and bool(kernel["HalfPLR"])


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


def weaveHplrEpilogueLoad(writer, kernel):
  """Early in the prologue (once the kernarg SGPRs are defined): issue the run-time epilogue kernarg loads that
  weaveHplrInit checks in front of the main loop, so the prologue hides their latency."""
  if not weaveHalfPlr(kernel):
    return Module("WeaveNLL HalfPLR epilogue kernargs (none)")
  with _keepLentSgprVars(writer):
    return weaveEpilogueLoad(writer, kernel)


def _weaveOkValue(writer, kernel, sIter, okValue, failValue):
  """weave_ok as a value, without branches (HalfPLR): sIter = okValue when every term holds, else failValue. Each
  term sets SCC and an s_cselect folds it in; the terms are the ones _weaveOkCheck branches on."""
  assert not isPersistent(kernel), "%s: HalfPLR weave_ok is non-persistent only" % WEAVE_KEY
  module = Module("weave_ok value")
  module.addComment1("%s: weave_ok = no run-time epilogue, GSU == 1, beta == 0, alpha == 1, M %% store width == 0 and MT1 x ldd x bpe < 2^32 (not with TDMStoreInst), no K tail" % WEAVE_KEY)
  module.add(SMovB32(dst=sgpr(sIter), src=okValue, comment="%s: weave unless a term fails" % WEAVE_KEY))
  okIf = lambda c: SCSelectB32(dst=sgpr(sIter), src0=sgpr(sIter), src1=failValue, comment="fail unless " + c)
  failIf = lambda c: SCSelectB32(dst=sgpr(sIter), src0=failValue, src1=sgpr(sIter), comment="fail if " + c)
  if writer.states.weaveEpilogueRegs:
    base, regs = writer.states.weaveEpilogueRegs
    words = [(name, reg + d, d) for name, reg, n in regs for d in range(n)]
    acc = words[-1][1]
    module.add(SWaitCnt(kmcnt=0, comment="%s: epilogue kernargs (issued by weaveEpilogueLoad)" % WEAVE_KEY))
    for name, reg, d in words[:-1]:
      module.add(SOrB32(dst=sgpr(acc), src0=sgpr(reg), src1=sgpr(acc), comment="|= %s[%u]" % (name, d)))
    module.add(SCmpEQU32(src0=sgpr(acc), src1=0, comment="bias / ScaleAlphaVec null, activation none ?"))
    module.add(okIf("no run-time epilogue"))
  _releaseEpilogueRegs(writer)
  unused = Label("WeaveNLL_unused", "")  # the checks below emit their compare only (placeHolder)
  with writer.allocTmpSgpr(4, tag="weaveOkValue") as tmpSgprInfo:
    tmpSgpr = tmpSgprInfo.idx
    if kernel["GlobalSplitU"] != 0:
      module.add(SAndB32(dst=sgpr(tmpSgpr), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=1, comment="GSU == 1 ?"))
      module.add(okIf("GSU == 1"))
    if kernel["ProblemType"]["UseBeta"]:
      module.add(writer.checkIsBetaZero(kernel, tmpSgprInfo, unused, placeHolder="weave_ok beta"))
      module.add(okIf("beta == 0"))
    module.add(_alphaIsOne(kernel, tmpSgpr))
    module.add(okIf("alpha == 1"))
    if not _edgeByTdm(kernel):
      module.add(_mAligned(writer, kernel, tmpSgpr))
      module.add(okIf("M % store width == 0"))
      module.add(_spanFits(writer, kernel, tmpSgpr))
      module.add(okIf("MT1 x ldd x bpe < 2^32"))
    if not kernel["NoTailLoop"]:
      loopChar = writer.states.indexChars[kernel["ProblemType"]["IndicesSummation"][writer.states.unrollIdx]]
      module.add(scalarStaticDivideAndRemainder(tmpSgpr, tmpSgpr+1, "SizesSum+%u" % writer.states.unrollIdx,
                                                kernel["DepthU"], ContinuousRegister(tmpSgpr+2, 2), 2))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=0, comment="numIter%s == 0" % loopChar))
      module.add(okIf("no K tail (the tail loop runs after the last k step)"))
  return module


def weaveHplrInit(writer, kernel):
  """In front of the main loop, without branches:
    weaveExit = 1 when this workgroup weaves (weave_ok), else 0. The loop's exit tests compare LoopCounterL <=
      weaveExit in place of == 0 (KernelWriterAssembly._weaveLoopEnd), so a weaving workgroup leaves the loop one k
      step early, at a test the loop already has: the loop code and its schedule do not change.
    lastCopy = (k steps - 1) % 3: the loop copy that would have run the last k step (its register layout).
  Both stay checked out until weaveHplrBlock. The epilogue kernargs were loaded by weaveHplrEpilogueLoad."""
  copies = writer.states.unrollLoopCopies if writer.states.unrollLoopCopies else 3
  with _keepLentSgprVars(writer):
    sExit = writer.sgprPool.checkOut(1, "weaveExit", preventOverflow=False)
    sCopy = writer.sgprPool.checkOut(1, "weaveLastCopy", preventOverflow=False)
  writer.states.weaveIterSgpr = sExit
  writer.states.weaveHplrCopySgpr = sCopy
  writer.states.weaveHplrPrefixWmmas = 0
  writer.states.weaveHplrMac = None
  module = Module("WeaveNLL HalfPLR loop exit")
  module.add(_weaveOkValue(writer, kernel, sExit, 1, 0))
  with writer.allocTmpSgpr(4, tag="weaveLastCopy") as tmpSgprInfo:
    t = tmpSgprInfo.idx
    module.add(SSubU32(dst=sgpr(t), src0=sgpr("LoopCounterL"), src1=1, comment="k steps - 1"))
    module.add(scalarStaticDivideAndRemainder(t + 1, sCopy, t, copies, ContinuousRegister(t + 2, 2), 2))
    module.addComment0("%s: s%u = loop copy of the last k step" % (WEAVE_KEY, sCopy))
  return module


def _stubLabel(lc):
  return Label("WeaveNLL_Stub%u" % lc, "")


def weaveHplrCapture(writer, kernel, u, subIterCode, macIterCode):
  """Loop copy 0: count the WMMAs of sub-iterations 0 .. L-2 (StinkyTofu copies them into the weave block, as
  scheduled) and keep the last sub-iteration's MAC code (the woven one)."""
  if u < kernel["LoopIters"] - 1:
    writer.states.weaveHplrPrefixWmmas += sum(1 for it in subIterCode.flatitems() if isinstance(it, _WMMA))
  else:
    mac = Module("WeaveNLL HalfPLR last sub-iteration")
    for it in deepcopy(macIterCode).flatitems():
      if isinstance(it, (SWaitCnt, DSLoadInstruction, DSStoreInstruction)):
        continue
      mac.add(it)
    writer.states.weaveHplrMac = mac


def _hplrMoves(writer, kernel, lc, u):
  """Move the halved side's two groups from where loop copy lc's sub-iteration u reads them to where copy 0's reads
  them. Each move goes to a group no pending move still reads (the third group is free), so no temporary."""
  src = writer.getHalfPLRGroups(kernel, lc, u)
  dst = writer.getHalfPLRGroups(kernel, 0, u)
  pending = [(s, d) for s, d in zip(src, dst) if s != d]
  order = []
  while pending:
    move = next(m for m in pending if all(m[1] != o[0] for o in pending if o is not m))
    order.append(move)
    pending.remove(move)
  module = Module("WeaveNLL HalfPLR stub %u moves" % lc)
  for tc in ("A", "B"):
    if not kernel["HalfPLR%s" % tc]:
      continue
    st = writer.states.a if tc == "A" else writer.states.b
    half = st.numVgprValuPerBlock // 2
    wide = writer.states.asmCaps.get("v_mov_b64", False) and half % 2 == 0 and st.startVgprValu % 2 == 0
    for s, d in order:
      for i in range(0, half, 2 if wide else 1):
        comment = "G%u -> G%u" % (s, d) if i == 0 else ""
        if wide:
          module.add(VMovB64(dst=vgpr("Valu%s_G%u+%u" % (tc, d, i), 2), src=vgpr("Valu%s_G%u+%u" % (tc, s, i), 2),
                             comment=comment))
        else:
          module.add(VMovB32(dst=vgpr("Valu%s_G%u+%u" % (tc, d, i)), src=vgpr("Valu%s_G%u+%u" % (tc, s, i)),
                             comment=comment))
  return module


def weaveHplrBlock(writer, kernel, tPA, tPB, loopModule, loopExitCode):
  """After the main loop (label LoopEndL). A workgroup that weaves left the loop with LoopCounterL == 1, one k step
  early (weaveHplrInit); the others with 0 and branch over this block.

  Stub c (c = the loop copy that would have run the last k step) turns the loop's scheduling mode back as the loop
  exit does and moves the halved side's groups of sub-iteration 0 to copy 0's places. The shared block then runs copy
  0's last k step: sub-iterations 0 .. L-2 as the loop schedule has them (StinkyTofu copies them in after scheduling,
  WeavePrefixClonePass), then the last one with the D store woven in. The block is a Module("noLoadLoopBody"), so
  StinkyTofu schedules it and inserts its waits on every path into it."""
  mac = writer.states.weaveHplrMac
  assert mac is not None and countInstruction(mac), "%s: HalfPLR: no last sub-iteration captured" % WEAVE_KEY
  prefixWmmas = writer.states.weaveHplrPrefixWmmas
  assert prefixWmmas, "%s: HalfPLR: no WMMA counted in sub-iterations 0..L-2" % WEAVE_KEY
  sExit, sCopy = writer.states.weaveIterSgpr, writer.states.weaveHplrCopySgpr
  module = Module("WeaveNLL HalfPLR")
  skipLabel = Label(WEAVE_SKIP_LABEL, "")
  sharedLabel = Label(WEAVE_SHARED_LABEL, "")
  module.add(SCmpEQU32(src0=sgpr("LoopCounterL"), src1=0, comment="%s: the loop ran every k step?" % WEAVE_KEY))
  dispatch = Module("WeaveNLL HalfPLR dispatch")
  dispatch.add(deepcopy(loopExitCode))
  dispatch.add(SWaitCnt(dscnt=0, comment="%s: the local reads the loop issued for the last k step" % WEAVE_KEY))
  for lc in (1, 2):
    dispatch.add(SCmpEQU32(src0=sgpr(sCopy), src1=lc, comment="%s: loop copy %u would run it?" % (WEAVE_KEY, lc)))
    dispatch.add(SCBranchSCC1(labelName=_stubLabel(lc).getLabelName(), comment="%s: its register layout" % WEAVE_KEY))
  writer.sgprPool.checkIn(sExit)
  writer.sgprPool.checkIn(sCopy)
  writer.states.weaveIterSgpr = None
  writer.states.weaveHplrCopySgpr = None
  writer.states.weaveHplrMac = None
  shared = Module("WeaveNLL HalfPLR shared")
  shared.addComment1("%s: StinkyTofu puts loop copy 0's WMMAs 1..%u here, with their local reads, as scheduled "
                     "(sub-iterations 0..%u of the last k step)" % (WEAVE_KEY, prefixWmmas, kernel["LoopIters"] - 2))
  shared.addComment1("%s: sub-iteration %u of the last k step (woven)" % (WEAVE_KEY, kernel["LoopIters"] - 1))
  body = _weaveBody(writer, kernel, tPA, tPB, mac)
  stubs = Module("WeaveNLL HalfPLR stubs")
  for lc in (1, 2):
    stubs.add(_stubLabel(lc))
    stubs.add(_hplrMoves(writer, kernel, lc, 0))
    stubs.add(SBranch(labelName=sharedLabel.getLabelName(), comment="%s: weave path" % WEAVE_KEY))
  # s_cbranch reaches +-32K instructions; the copy adds about two instructions per WMMA.
  span = countInstruction(dispatch) + 2 * prefixWmmas + countInstruction(body) + countInstruction(stubs)
  if span > _SHORT_BRANCH_MAX_INSTS:
    with writer.allocTmpSgpr(3, tag="weaveSkip") as tmpSgprInfo:
      module.add(writer.longBranchScc1(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment="%s: ordinary path" % WEAVE_KEY))
  else:
    module.add(SCBranchSCC1(labelName=skipLabel.getLabelName(), comment="%s: ordinary path" % WEAVE_KEY))
  module.add(dispatch)
  module.add(sharedLabel)
  module.add(shared)
  module.add(body)
  module.add(stubs)
  module.add(_restoreSymbols(writer, body))
  module.add(skipLabel)
  # The region StinkyTofu schedules and inserts waits in: prologue through the last Module("noLoadLoopBody").
  region = Module("noLoadLoopBody")
  region.add(module)
  return region
