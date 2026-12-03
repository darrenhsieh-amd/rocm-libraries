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

weave_ok is decided at run time per workgroup: GSU == 1, beta == 0, the tile is not on an M or N edge,
and K needs no tail loop. Every other tile keeps today's path. The weave path replaces OptNLL, so the
solution turns OptNoLoadLoop off when the key is on.

The key is resolved by assignWeaveStoreInNll: it is turned off where the kernel has no NLL or the store
does not fit (weaveOffReason), and a solution asking for it in a configuration v1 does not implement is
rejected (weaveRejectReason).
"""

import copy as copy_module
import re
from contextlib import contextmanager
from copy import copy as shallowCopy, deepcopy

from rocisa import countInstruction
from rocisa.code import Label, Module, RegSet, ValueSet
from rocisa.container import ContinuousRegister, sgpr, vgpr
from rocisa.functions import scalarStaticDivideAndRemainder
from rocisa.instruction import DSStoreInstruction, Instruction, MFMAInstruction, MUBUFStoreInstruction, SAndB32, SBranch, SCBranchSCC0, \
  SCBranchSCC1, SCmpEQU32, SCmpEQU64, SLoadB32, SLongBranchPositive, SMovB32, SOrB32, SWaitCnt, VMovB32, VMulF32, \
  VReadfirstlaneB32

from ..Activation import ActivationType
from ..Common.Constants import WEAVE_STORE_IN_NLL
from ..Common import DataDirection, persistentSpatialCluster
from ..Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar
from ..ExecutionPolicy import hasStaticAssignment, isPersistent, isStreamK
from ..KernelWriterModules import accToArchMapper

WEAVE_KEY = WEAVE_STORE_IN_NLL

# endSummation label of the weave path; endSummation keeps the UNDEFs for the post-loop copy.
WEAVE_SUMMATION_END_LABEL = "Summation_End_WeaveNLL"
WEAVE_SKIP_LABEL = "WeaveNLL_End"
import os  # DEV-ONLY knobs for A/B experiments; remove before review.
_DEV_INTERLEAVE = os.environ.get("WEAVE_DEV_NO_INTERLEAVE") is None
_DEV_PREP_AFTER = os.environ.get("WEAVE_DEV_PREP_AFTER") is not None
# Dev override of the number of batches whose data VGPRs stay held (storeDataVgprRing; default from the window).
_DEV_RING = int(os.environ.get("WEAVE_DEV_RING", "0"))  # DEV-ONLY env override; remove before review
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
  if state["PrefetchGlobalRead"] < 1 or state["SuppressNoLoadLoop"]:
    return "no NLL (PrefetchGlobalRead 0, SuppressNoLoadLoop, HalfPLR or ReuseAcrossPersistent)"
  if weaveStoresPerWmma(state) > _MAX_STORES_PER_WMMA:
    return "%u stores per WMMA (StoreVectorWidth %u); weave measured up to %u" \
      % (weaveStoresPerWmma(state), state["StoreVectorWidth"], _MAX_STORES_PER_WMMA)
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
  """Resolve the key once derivation is done: turn it off where it cannot exist, reject what v1
  does not implement, and turn OptNLL off where it stays on (the weave path replaces it)."""
  if not state.get(WEAVE_KEY, False):
    state[WEAVE_KEY] = False
    return
  if weaveOffReason(state) is not None:
    state[WEAVE_KEY] = False
    return
  why = weaveRejectReason(state)
  if why is not None:
    reject(state, printRejectionReason, "%s: %s" % (WEAVE_KEY, why))
    return
  state["OptNoLoadLoop"] = 0


def weaveInThisNll(kernel, isOptNLL, isNGLL, NLLindex, NLLnum, useTailloopInNll) -> bool:
  """The weave split goes into the ordinary NLL only (not NGLL, OptNLL or a tail loop in the NLL)."""
  return bool(kernel.get(WEAVE_KEY, False)) and not (isOptNLL or isNGLL or useTailloopInNll) \
    and NLLindex == NLLnum - 1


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


def weaveScaleAlpha(kernel):
  """Inputs ("A", "B") whose scalar scale the ordinary store multiplies into alpha; the weave path does the
  same in its prep."""
  if not kernel.get(WEAVE_KEY, False):
    return []
  pt = kernel["ProblemType"]
  if pt["UseScaleAB"] != "Scalar":
    return []
  return [tc for tc in "AB" if pt["DataType%s" % tc].numRegisters() <= pt["MacDataType%s" % tc].numRegisters()]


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
    and not isPersistent(kernel) and writer.states.otherSummationLoops == 0 \
    and writer.states.actualSummationLoops == 1 and not writer.states.rapDeferSgprUndef \
    and not writer._plsinFusedFlagEligible(kernel)


def weaveEpilogueLoad(writer, kernel):
  """At the start of the NLL that holds the weave split, issue the kernarg loads weave_ok needs, without
  waiting; the NLL sub-iterations in front of the split hide the latency.

  Shared (weaveSharedStoreSgprs): release the main-loop SGPRs here instead of in endSummation and load all
  store kernargs into the SGPRs endSummation would have taken; neither endSummation (weave path, ordinary
  path) loads them again. Otherwise (a tail loop still reads main-loop SGPRs): load only the run-time
  epilogue kernargs into temporaries that go back to the pool after weave_ok."""
  writer.states.weaveEpilogueRegs = None
  if weaveSharedStoreSgprs(writer, kernel):
    module = Module("WeaveNLL store kernargs")
    module.addComment1("%s: store kernargs for weave_ok and both paths (no wait here)" % WEAVE_KEY)
    # The pool moves made between here and endSummation, so the store SGPRs land where they would have.
    writer.removeSgprVarFromPool("SrdWS")
    for tc in ("A", "B", "MXSA", "MXSB"):
      writer.removeSgprVarFromPool("GlobalReadIncs%s" % tc)
    module.add(writer.releasePostLoopSgprs(writer.postLoopKeptSgprs(kernel)))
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
    with writer.allocTmpSgpr(3 if isLongBranch else 1, tag="weaveEpilogueOk") as tmpSgprInfo:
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
  # three), so it adds none.
  if not writer.states.weaveEpilogueRegs:
    return module
  base, regs = writer.states.weaveEpilogueRegs
  words = [(name, reg + d, d) for name, reg, n in regs for d in range(n)]
  acc = words[-1][1]
  module.add(SWaitCnt(kmcnt=0, comment="%s: epilogue kernargs (issued at the NLL start)" % WEAVE_KEY))
  for name, reg, d in words[:-1]:
    module.add(SOrB32(dst=sgpr(acc), src0=sgpr(reg), src1=sgpr(acc), comment="|= %s[%u]" % (name, d)))
  module.add(SCmpEQU32(src0=sgpr(acc), src1=0, comment="bias / ScaleAlphaVec null, activation none ?"))
  if isLongBranch:
    assert len(words) >= 4 and base % 2 == 0
    module.add(writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=ContinuousRegister(base, 3),
                                     comment="the call uses a run-time epilogue"))
  else:
    module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(), comment="the call uses a run-time epilogue"))
  return module


def _releaseEpilogueRegs(writer):
  if writer.states.weaveEpilogueRegs:
    base, regs = writer.states.weaveEpilogueRegs
    writer.sgprPool.checkIn(base)
  writer.states.weaveEpilogueRegs = None


def _weaveAlpha(writer, kernel):
  """Weave path prep, after its store kernargs: alpha x scaleA x scaleB (VALU, as the ordinary store does it)
  into an SGPR the stores read as sgprAlpha. The symbol is restored after the weave block."""
  scales = weaveScaleAlpha(kernel)
  module = Module("WeaveNLL alpha")
  if not scales:
    return module
  module.add(SWaitCnt(kmcnt=0, comment="%s: store kernargs (scale pointers)" % WEAVE_KEY))
  sScale = writer.sgprPool.checkOut(len(scales), "weaveScale", preventOverflow=False)
  for i, tc in enumerate(scales):
    nullLabel = Label(writer.labels.getNameInc("WeaveNLL_Scale%sNull" % tc), "")
    module.add(SMovB32(dst=sgpr(sScale + i), src=1.0, comment="scale%s = 1 when its pointer is null" % tc))
    module.add(SCmpEQU64(src0=sgpr("AddressScale%s" % tc, 2), src1=0, comment="AddressScale%s == 0 ?" % tc))
    module.add(SCBranchSCC1(labelName=nullLabel.getLabelName(), comment="null: keep 1"))
    module.add(SLoadB32(dst=sgpr(sScale + i), base=sgpr("AddressScale%s" % tc, 2), soffset=0, comment="load scale%s" % tc))
    module.add(nullLabel)
  module.add(SWaitCnt(kmcnt=0, comment="%s: scale%s" % (WEAVE_KEY, " / scale".join(scales))))
  tmp = writer.vgprPool.checkOut(1, tag="weaveAlpha")
  module.add(VMovB32(dst=vgpr(tmp), src=sgpr("Alpha"), comment="alpha"))
  for i, tc in enumerate(scales):  # the ordinary store's order: alpha x scaleA x scaleB
    module.add(VMulF32(dst=vgpr(tmp), src0=vgpr(tmp), src1=sgpr(sScale + i), comment="x scale%s" % tc))
  module.add(VReadfirstlaneB32(dst=sgpr(sScale), src=vgpr(tmp), comment="alpha x scale"))
  writer.vgprPool.checkIn(tmp)
  # sScale stays checked out in the weave path's pool copy: the stores read it.
  module.add(RegSet("s", "sgprAlpha", sScale))
  return module


@contextmanager
def _withoutRuntimeEpilogue(writer, kernel):
  """Generate store code as if the kernel had no run-time epilogue: weave_ok has checked that bias and
  ScaleAlphaVec are null and the activation is none, and sgprAlpha already includes scaleA x scaleB."""
  pt = kernel["ProblemType"]
  if not (weaveEpilogueTerms(kernel) or pt["UseScaleAB"]):
    yield
    return
  saved = (pt, writer.states.useBias, kernel["ActivationFuncCall"], writer.states.FactorDim)
  pure = shallowCopy(pt)
  pure.state = dict(pt.state)
  pure["UseBias"] = 0
  pure["UseScaleAlphaVec"] = 0
  pure["ActivationType"] = ActivationType("none")
  pure["UseScaleAB"] = ""
  kernel["ProblemType"] = pure
  writer.states.useBias = DataDirection.NONE
  kernel["ActivationFuncCall"] = False
  writer.states.FactorDim = 0
  try:
    yield
  finally:
    kernel["ProblemType"], writer.states.useBias, kernel["ActivationFuncCall"], writer.states.FactorDim = saved


def _weaveOkCheck(writer, kernel, skipLabel, isLongBranch):
  """weave_ok: fall through when this workgroup takes the weave path, else branch to skipLabel."""
  module = Module("weave_ok")
  module.addComment1("%s: weave_ok = no run-time epilogue, GSU == 1, beta == 0, no M / N edge, no K tail" % WEAVE_KEY)
  # First, on the registers loaded at the NLL start, which go back to the pool before the other terms take theirs.
  module.add(_weaveEpilogueOk(writer, kernel, skipLabel, isLongBranch))
  _releaseEpilogueRegs(writer)
  with writer.allocTmpSgpr(4, tag="weaveOkCheck") as tmpSgprInfo:
    tmpSgpr = tmpSgprInfo.idx

    def branchScc0(comment):
      if isLongBranch:
        return writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment=comment)
      return SCBranchSCC0(labelName=skipLabel.getLabelName(), comment=comment)

    def branchScc1(comment):
      if isLongBranch:
        return writer.longBranchScc1(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment=comment)
      return SCBranchSCC1(labelName=skipLabel.getLabelName(), comment=comment)

    if kernel["GlobalSplitU"] != 0:
      module.add(SAndB32(dst=sgpr(tmpSgpr), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=1, comment="GSU == 1 ?"))
      if isLongBranch:
        module.add(writer.longBranchScc0(skipLabel, posNeg=1, tmpSgprInfo=tmpSgprInfo, comment="branch if GSU != 1"))
      else:
        module.add(SCBranchSCC0(labelName=skipLabel.getLabelName(), comment="branch if GSU != 1"))
    module.add(writer.checkIsBetaZero(kernel, tmpSgprInfo, skipLabel, isLongBranch=isLongBranch, posNeg=1))
    module.add(writer.checkIsEdge(kernel, tmpSgprInfo, skipLabel, kernel["MacroTile0"], isLongBranch=isLongBranch))
    module.add(writer.checkIsEdge(kernel, tmpSgprInfo, skipLabel, kernel["MacroTile1"], isSize1=True,
                                  isLongBranch=isLongBranch))
    if isPersistent(kernel):
      module.add(_persistentWeaveOk(writer, kernel, tmpSgpr, skipLabel, branchScc0, branchScc1))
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


_VALU_BLOCK_RE = re.compile(r"Valu([AB])_X(\d+)_I(\d+)")


def _valuBlocks(writer, kernel, tc):
  """{(buffer, innerUnroll): (firstVgpr, numVgpr)} of ValuA or ValuB, or None when the blocks are not laid
  out back to back (the layouts macroAndSet resets or grows)."""
  st = writer.states.a if tc == "A" else writer.states.b
  if st.numVgprValu == 0:
    return {}
  if kernel["DirectToVgpr%s" % tc] or kernel["ReuseAcrossPersistent"] or kernel.get("HalfPLR%s" % tc):
    return None
  bpe = kernel["ProblemType"]["DataType%s" % tc].numBytes()
  if getattr(writer.states, "lrvwTile%s" % tc) > 1 and bpe < 4 and not kernel["UnrollMajorLDS%s" % tc]:
    return None
  blk = st.numVgprValuPerBlock
  blocks, ri = {}, 0
  for bi in range(writer.states.numVgprBuffer):
    for iui in range(kernel["InnerUnroll"]):
      blocks[(bi, iui)] = (st.startVgprValu + ri, blk)
      ri += blk
  return blocks


def _deadVgprRanges(writer, kernel, lastSubIter):
  """VGPR ranges the last sub-iteration no longer reads: the ValuA / ValuB blocks of the other buffers.

  None when the layout is not known; the store then has to wait for the last WMMA."""
  text = str(lastSubIter)
  live = {(m.group(1), int(m.group(2)), int(m.group(3))) for m in _VALU_BLOCK_RE.finditer(text)}
  ranges = []
  for tc in ("A", "B"):
    blocks = _valuBlocks(writer, kernel, tc)
    if blocks is None:
      return None
    ranges += [rng for (bi, iui), rng in sorted(blocks.items()) if (tc, bi, iui) not in live]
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
    if isinstance(it, MFMAInstruction):
      acc = it.acc.regName
      assert acc is not None and acc.name == "ValuC", "%s: WMMA accumulator %s" % (WEAVE_KEY, str(it.acc))
      pos[acc.getTotalOffsets() // accsPerTile] = n
      n += 1
  return pos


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
  store has no other DS store)."""
  return isinstance(item, (MUBUFStoreInstruction, DSStoreInstruction))


def _writesSrdD(item) -> bool:
  dst = getattr(item, "dst", None)
  return isinstance(item, Instruction) and not isinstance(item, MUBUFStoreInstruction) \
    and dst is not None and getattr(dst, "regName", None) is not None and dst.regName.name == "SrdD"


def _storeUnits(storeModule, numElements):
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
      if _writesSrdD(it):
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
  wmmaIdx = [i for i, it in enumerate(items) if isinstance(it, MFMAInstruction)]
  assert len(ready) == len(units)

  # A window is the VALU of all its units, then the stores of the previous window back to back: one switch
  # from stores back to VALU per window (each costs ~40-65 clk after a store), and no store waits for its own
  # cvt. The data VGPRs of three windows are held (storeDataVgprRing). Each SrdD step goes right behind the
  # previous store (SA_SDST: not right in front of the next one).
  pending = []

  def emitCompute(idx):
    compute, step, _ = units[idx]
    for it in compute + (step if idx == 0 else []):
      module.add(it)

  def flushStores():
    if not pending:
      return
    for idx in pending:
      for it in units[idx][2]:
        module.add(it)
      for it in (units[idx + 1][1] if idx + 1 < len(units) else []):
        module.add(it)
    # A label closes the scheduler's region here, so the SALU step stays right behind the store. With a
    # WMMA there instead, its s_set_vgpr_msb right after the store costs an s_wait_xcnt (~60 clk a store).
    module.add(Label("WeaveNLL_%s_S%u" % (tag, pending[-1]), ""))
    pending.clear()

  def emitWindow(idxs):
    for idx in idxs:
      emitCompute(idx)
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
    while len(win) < window and _DEV_INTERLEAVE and nextUnit < len(units) and ready[nextUnit] < n:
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


def _persistentWeaveOk(writer, kernel, tmpSgpr, skipLabel, branchScc0, branchScc1):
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


def _weavePath(writer, kernel, tPA, tPB, lastSubIter, oddWave=False):
  """The weave path: store prep, its own copy of the last sub-iteration, then the full-tile beta-0 store.

  Generated like the OptNLL store, in the GSU == 1 view of the kernel, on copies of the register pools so
  the ordinary path allocates as if this code did not exist. The prep (store sgprs, the SrdD start when the
  kernel has no shadow init, lane addresses) runs before the copy and only takes registers the copy does
  not read. oddWave: the B-rotate copy for SIMD pair 1 (no un-swap; see _storeReadyOrder)."""
  module = Module("WeaveNLL path")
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
    copy = deepcopy(lastSubIter)
    suffix = "_Odd" if oddWave else ""
    dead = _deadVgprRanges(writer, kernel, lastSubIter) if not _DEV_PREP_AFTER else None
    prep = Module("WeaveNLL store prep")
    endLabel = WEAVE_SUMMATION_END_LABEL + suffix
    if dead is None:
      # Unknown buffer layout: everything the OptNLL store takes, so the store waits for the last WMMA.
      module.add(copy)
      copy = None
      prep.add(writer.endSummation(kernel, tPA, tPB, False, endLabel, isOptNLL=True))
    else:
      for start, size in dead:
        writer.vgprPool.add(start, size, "WeaveNLL: buffer the last sub-iteration does not read")
      prep.add(writer.endSummation(kernel, tPA, tPB, False, endLabel, isOptNLL=False))
    if not writer.states.doShadowInit:
      # No shadow init: SrdD is not set up yet. Beta is 0, so only D. The post-loop copy undefines.
      # weave_ok holds GSU == 1 and no StreamK parallel reduction, so no multiple / split buffer offset.
      prep.add(writer.globalWriteWorkGroupInit(kernel, skipUndefine=True, channels=["D"],
                                               labelSuffix="_WeaveNLL" + suffix, noMultipleBuffer=True))
    prep.add(_weaveAlpha(writer, kernel))
    with _withoutRuntimeEpilogue(writer, kernel):
      prep.add(writer.notLocalSplitUGlobalWriteIndices(kernel))
      module.add(prep)
      # TDMStoreInst: the store's setup (the barrier after every wave's last LDS read, the lane's address in the
      # staged tile) goes here, before the copy, which reads no LDS; GlobalWriteBatch fills it.
      tdmSetup = Module("WeaveNLL TDM store setup")
      module.add(tdmSetup)
      writer.states.weaveTdmSetup = tdmSetup if kernel["TDMStoreInst"] else None
      writer.states.weaveTdmFolds = {} if kernel["TDMStoreInst"] else None

      (fullVws, elements, fullVws_1, elements_1) = writer.notLocalFullTileElements(kernel)
      gwvw = fullVws_1[0]
      ordered, ready = _storeReadyOrder(writer, kernel, elements_1[0], gwvw,
                                        _wmmaAccTilePos(kernel, lastSubIter.flatitems()), oddWave)
      # One element per batch, so every store is its own unit (two for 16-bit inputs, which pack pairs).
      srcType = kernel["ProblemType"]["DataType"]
      kernel["NumElementsPerBatchStore"] = int(os.environ.get("WEAVE_DEV_NEPBS", "0")) or \
        (2 if (srcType.isHalf() or srcType.isBFloat16()) else 1)  # DEV-ONLY env override; remove before review
      # Every store is woven on its own, so no CompactLoopStore loop here (the ordinary path keeps it).
      kernel["CompactLoopStore"] = False
      # Three windows of data VGPRs: one being computed, one waiting to store, one in flight (_weave).
      window = _weaveWindow(len(ordered), sum(1 for it in lastSubIter.flatitems() if isinstance(it, MFMAInstruction)))
      writer.states.storeDataVgprRing = _DEV_RING or max(4, 3 * -(-window // kernel["NumElementsPerBatchStore"]))
      writer.states.weaveFullTileStore = True
      storeModule, _ = writer.globalWriteElements(kernel, tPA, tPB, [fullVws[0]], [gwvw], [elements[0]],
                                                  [ordered], noGSUBranch=True, applyAlpha=True,
                                                  betas=[False], edge=False)
    units, tail = _storeUnits(storeModule, len(ready))
    module.add(_weave(kernel, copy, units, ready, tail, "O" if oddWave else "E", window))
    writer.cleanupGlobalWrite(kernel)
    if isPersistent(kernel):
      # Next tile: the same loop close the post-loop store reaches.
      with writer.allocTmpSgpr(3, tag="weaveLoopClose") as tmpSgprInfo:
        module.add(SLongBranchPositive(Label("PersistentLoopClose", ""), tmpSgprInfo,
                                       comment="%s: next persistent tile" % WEAVE_KEY))
    else:
      module.add(writer.functionEnd(kernel, addLabel=False))
  finally:
    kernel["GlobalSplitU"] = gsuBackup
    kernel["_GlobalAccumulation"] = accumBackup
    kernel["NumElementsPerBatchStore"] = nepbsBackup
    kernel["CompactLoopStore"] = clsBackup
    writer.states.storeDataVgprRing = 0
    writer.states.weaveFullTileStore = False
    writer.states.weaveTdmSetup = None
    writer.states.weaveTdmFolds = None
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


def weaveSplit(writer, kernel, tPA, tPB, lastSubIter):
  """weave_ok check, the weave path, and the label the ordinary path resumes at.

  Emitted in front of the ordinary NLL's last sub-iteration; lastSubIter is that sub-iteration's code,
  which the weave path copies."""
  module = Module("WeaveNLL split")
  skipLabel = Label(WEAVE_SKIP_LABEL, "")
  body = Module("WeaveNLL paths")
  if kernel.get("LDSSegmentBRotate"):
    # B-rotate: SIMD pair 1 keeps its accumulators rotated and stores them in another order, so each pair
    # has its own copy (the WMMAs are the same).
    oddLabel = Label(WEAVE_SKIP_LABEL + "_Odd", "")
    writer._emitTdmWaveParitySCCAuto(body, kernel, "%s: B-rotate SIMD pair 1 (odd wave)?" % WEAVE_KEY)
    body.add(SCBranchSCC1(labelName=oddLabel.getLabelName(), comment="odd wave: rotated accumulators"))
    body.add(_weavePath(writer, kernel, tPA, tPB, lastSubIter))
    body.add(oddLabel)
    body.add(_weavePath(writer, kernel, tPA, tPB, lastSubIter, oddWave=True))
  else:
    body.add(_weavePath(writer, kernel, tPA, tPB, lastSubIter))
  isLongBranch = countInstruction(body) > _SHORT_BRANCH_MAX_INSTS
  module.add(_weaveOkCheck(writer, kernel, skipLabel, isLongBranch))
  module.add(body)
  module.add(_restoreSymbols(writer, body))
  module.add(skipLabel)
  return module
