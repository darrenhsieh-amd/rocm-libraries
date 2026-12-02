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

from copy import deepcopy

from rocisa import countInstruction
from rocisa.code import Label, Module
from rocisa.container import ContinuousRegister, sgpr
from rocisa.functions import scalarStaticDivideAndRemainder
from rocisa.instruction import SAndB32, SCBranchSCC0, SCmpEQU32

from ..Common.Constants import WEAVE_STORE_IN_NLL
from ..ExecutionPolicy import isPersistent

WEAVE_KEY = WEAVE_STORE_IN_NLL

# endSummation label of the weave path; endSummation keeps the UNDEFs for the post-loop copy.
WEAVE_SUMMATION_END_LABEL = "Summation_End_WeaveNLL"
WEAVE_SKIP_LABEL = "WeaveNLL_End"
# s_cbranch reaches +-32K instructions; past this size the skip branch goes long.
_SHORT_BRANCH_MAX_INSTS = 16384


def weaveWmmasPerSubIter(state) -> int:
  """WMMAs one wave issues in one sub-iteration of the NLL."""
  miwt = state["MIWaveTile"]
  return miwt[0] * miwt[1] * state["InnerUnroll"]


def weaveStoresPerWave(state) -> int:
  """buffer_stores one wave issues for its part of the D tile."""
  miwt = state["MIWaveTile"]
  outputsPerWmma = state["MatrixInstM"] * state["MatrixInstN"] * state["MatrixInstB"] // state["WavefrontSize"]
  return miwt[0] * miwt[1] * outputsPerWmma // max(1, state["StoreVectorWidth"])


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
  if weaveStoresPerWave(state) > weaveWmmasPerSubIter(state):
    return "%u stores per wave do not fit between the %u WMMAs of the last sub-iteration" \
      % (weaveStoresPerWave(state), weaveWmmasPerSubIter(state))
  return None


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
  if state["TDMStoreInst"]:
    return "TDMStoreInst is not supported"
  if state["StoreRemapVectorWidth"]:
    return "StoreRemapVectorWidth is not supported"
  if state["DirectToVgprA"] or state["DirectToVgprB"]:
    return "DirectToVgpr (two NLL copies) is not supported"
  if state["TailloopInNll"] or state["UseCustomMainLoopSchedule"] > 0:
    return "TailloopInNll and custom main-loop schedules are not supported"
  if pt.get("FusedA2A", "Disabled") != "Disabled":
    return "FusedA2A is not supported"
  if isPersistent(state):
    # TODO(weave step 4): StreamK owner tiles.
    return "persistent kernels are not implemented yet"
  if state.get("LDSSegmentBRotate"):
    # TODO(weave step 4): even / odd copies of the last sub-iteration.
    return "LDSSegmentBRotate is not implemented yet"
  if state["ForceDisableShadowInit"]:
    # TODO(weave step 4): the weave path computes SrdD itself.
    return "ForceDisableShadowInit is not implemented yet"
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


def _weaveOkCheck(writer, kernel, skipLabel, isLongBranch):
  """weave_ok: fall through when this workgroup takes the weave path, else branch to skipLabel."""
  module = Module("weave_ok")
  module.addComment1("%s: weave_ok = GSU == 1, beta == 0, no M / N edge, no K tail" % WEAVE_KEY)
  with writer.allocTmpSgpr(4, tag="weaveOkCheck") as tmpSgprInfo:
    tmpSgpr = tmpSgprInfo.idx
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


def _weavePath(writer, kernel, tPA, tPB, lastSubIter):
  """The weave path: its own copy of the last sub-iteration, then the full-tile beta-0 store.

  Generated like the OptNLL store, in the GSU == 1 view of the kernel, on copies of the register
  pools so the ordinary path allocates as if this code did not exist."""
  module = Module("WeaveNLL path")
  gsuBackup = kernel["GlobalSplitU"]
  accumBackup = kernel["_GlobalAccumulation"]
  bpeBackup = writer.states.bpeCexternal
  if gsuBackup != 0:
    kernel["GlobalSplitU"] = 1
    kernel["_GlobalAccumulation"] = None
    writer.states.bpeCexternal = writer.states.bpeCexternalGSU1
  savedVgprPool = deepcopy(writer.vgprPool)
  savedSgprPool = deepcopy(writer.sgprPool)
  try:
    module.add(deepcopy(lastSubIter))
    module.addComment0("%s: store after the last WMMA" % WEAVE_KEY)
    module.add(writer.endSummation(kernel, tPA, tPB, False, WEAVE_SUMMATION_END_LABEL, isOptNLL=True))
    module.add(writer.notLocalSplitUGlobalWriteIndices(kernel))
    (fullVws, elements, fullVws_1, elements_1) = writer.notLocalFullTileElements(kernel)
    storeModule, _ = writer.globalWriteElements(kernel, tPA, tPB, [fullVws[0]], [fullVws_1[0]], [elements[0]],
                                                [elements_1[0]], noGSUBranch=True, applyAlpha=True,
                                                betas=[False], edge=False)
    module.add(storeModule)
    writer.cleanupGlobalWrite(kernel)
    module.add(writer.functionEnd(kernel, addLabel=False))
  finally:
    kernel["GlobalSplitU"] = gsuBackup
    kernel["_GlobalAccumulation"] = accumBackup
    writer.states.bpeCexternal = bpeBackup
    # Keep the larger pool size, as the OptNLL path does (swapBackGprPool).
    savedVgprPool.appendPool(writer.vgprPool.size())
    savedSgprPool.appendPool(writer.sgprPool.size())
    writer.vgprPool = savedVgprPool
    writer.sgprPool = savedSgprPool
  return module


def weaveSplit(writer, kernel, tPA, tPB, lastSubIter):
  """weave_ok check, the weave path, and the label the ordinary path resumes at.

  Emitted in front of the ordinary NLL's last sub-iteration; lastSubIter is that sub-iteration's code,
  which the weave path copies."""
  module = Module("WeaveNLL split")
  skipLabel = Label(WEAVE_SKIP_LABEL, "")
  body = _weavePath(writer, kernel, tPA, tPB, lastSubIter)
  isLongBranch = countInstruction(body) > _SHORT_BRANCH_MAX_INSTS
  module.add(_weaveOkCheck(writer, kernel, skipLabel, isLongBranch))
  module.add(body)
  module.add(skipLabel)
  return module
