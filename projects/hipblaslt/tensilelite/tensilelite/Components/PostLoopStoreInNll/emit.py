# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll L2: the code of a PLSIN split, for any host (rocisa + writer).

  plsinSplit         the PLSIN guard check -> PLSIN path(s) -> symbols put back -> the label the ordinary path resumes
                     at; a host hands it the region (the code the PLSIN path copies and interleaves the store into)
                     and the VGPR ranges the region no longer reads (None: unknown, every store waits for the last
                     WMMA)
  plsinPathBody      store prep, then per wave variant (plan.plsinWaveVariants) a copy of the region with the store
                     placed by plan.planStoreWindows; all of it in keepOrder
  regionSeq          a region as plan's abstract sequence (plan.plsinRegion gives its split and LDS fence)
  plsinGuard         the PLSIN guard with branches; plsinGuardValue the same terms as a value (no branch)
  plsinEpilogueLoad  the kernarg loads the PLSIN guard and the store need; where the host puts them
  restoreSymbols     the .set symbols of a skipped block put back

How the units store D is the store backend's part (_StoreBackend). The one backend so far is TDMStoreInst.

Two register lifetimes stay here rather than in the host: plsinSplit's PLSIN guard compares the epilogue kernargs first
and gives their registers back (plsinGuard), and plsinGuardValue gives them back in front of its temporaries; the
ordinary path has to allocate as if they were not there, which only the emitter knows the point of.
"""

import copy as copy_module
import re
from contextlib import contextmanager, nullcontext
from copy import copy as shallowCopy, deepcopy

from rocisa import countInstruction
from rocisa.code import Label, Module, RegSet, ValueSet
from rocisa.container import ContinuousRegister, sgpr, vgpr
from rocisa.functions import scalarStaticDivideAndRemainder
from rocisa.instruction import BranchInstruction, DSLoadInstruction, DSOrB32, DSStoreInstruction, \
  MFMAInstruction, MXMFMAInstruction, SAndB32, SBranch, SCBranchSCC0, SCBranchSCC1, SCmpEQU32, SCmpEQU64, SCmpLgU64, \
  SCSelectB32, SMemLoadInstruction, SMovB32, SOrB32, SWaitCnt, SLongBranchPositive, VReadfirstlaneB32

from ...Activation import ActivationType
from ...Common import DataDirection, persistentSpatialCluster
from ...Common.Utilities import isPlsinOn
from ...ExecutionPolicy import isPersistent
from ...KernelWriterModules import accToArchMapper, mapAcctoArchRegs
from .plan import PLAIN, PLSIN_KEY, RING_WINDOWS, SEQ_LDS_READ, SEQ_OTHER, SEQ_WMMA, SeqItem, batchReadiness, \
  chooseWmmaOrder, \
  planStoreWindows, plsinWaveVariants, plsinWindow, rotateAcc, rotateAccTileMap, storeBackendName, storeReadiness, \
  wmmaTileAccs

# A WMMA: plain, or MX (scaled, its own instruction class).
_WMMA = (MFMAInstruction, MXMFMAInstruction)

# endSummation label of the PLSIN path; endSummation keeps the UNDEFs for the post-loop copy.
PLSIN_SUMMATION_END_LABEL = "Summation_End_PostLoopStore"
PLSIN_SKIP_LABEL = "PostLoopStore_End"
PLSIN_SHARED_LABEL = "PostLoopStore_Shared"
# s_cbranch reaches +-32K instructions; past this size the skip branch goes long. The hosts read it as
# emit._SHORT_BRANCH_MAX_INSTS, so one patch reaches every reader.
_SHORT_BRANCH_MAX_INSTS = 16384


class _StoreBackend:
  """How the PLSIN path stores D. The interleaving itself (unit order, windows, the SIMD pair split) does not depend on it.

  A unit's stores are the instructions isStore matches; everything else of the unit is its compute. The PLSIN guard has
  no M / N edge term, so a backend must bound edge tiles itself. Which backend a configuration takes and what it
  rejects: plan.storeBackendName."""

  @staticmethod
  def prep(writer, kernel) -> Module:
    """Store code that reads no accumulator, once per PLSIN split, in the store prep."""
    return Module("PostLoopStore store backend prep")

  @staticmethod
  def beginStore(writer, setup: Module):
    """In front of each interleaved region copy: setup takes what the store needs there."""

  @staticmethod
  def isStore(item) -> bool:
    raise NotImplementedError

  @staticmethod
  def end(writer):
    """Clear the writer state the backend set for the PLSIN path."""


class _TdmStoreBackend(_StoreBackend):
  """TDMStoreInst: the units stage D in LDS (ds_store) and one tensor_store_from_lds per wave stores the tile, bounded
  to D by tensor_dim (tdmStoreSinglePath), so an edge tile takes the PLSIN path with the code of an inner one. The outputs that
  keep edge masks there (E, Gradient, gate residual, AmaxD) are rejected by plan.plsinRejectReason."""

  @staticmethod
  def prep(writer, kernel) -> Module:
    from ..TDMStoreInst import emitTDMStorePlsinPrep  # TDMStoreInst imports through Components
    # The staged-tile address and the TDM descriptor read no accumulator: here, not after the last WMMA.
    module, writer.states.plsinTdmPrep = emitTDMStorePlsinPrep(writer, kernel)
    return module

  @staticmethod
  def beginStore(writer, setup: Module):
    # The barrier after every wave's last LDS read and the lane's address in the staged tile, in front of the
    # interleaved region, which reads no LDS; GlobalWriteBatch fills it.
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


_STORE_BACKENDS = {"TDMStoreInst": _TdmStoreBackend}


def _storeBackend(state):
  return _STORE_BACKENDS[storeBackendName(state)]


# Run-time epilogue: features a kernel carries but a call may leave off. The PLSIN path is generated without
# them; the PLSIN guard sends a workgroup whose call uses one to the ordinary path.


def plsinEpilogueTerms(kernel):
  """Store kernargs that must be 0 for the PLSIN path: the bias / ScaleAlphaVec pointers (null) and the
  run-time activation type (none)."""
  if not isPlsinOn(kernel):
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
  them, and be shared by the PLSIN guard and both paths. Needs every main-loop SGPR dead from the NLL start on: no
  tail loop, other summation loop or next persistent tile after this NLL."""
  return bool(writer.states.numStoreSgprToLoad) and kernel["NoTailLoop"] and not writer.states.tailloopInNll \
    and not kernel["HalfPLR"] and not isPersistent(kernel) and writer.states.otherSummationLoops == 0 \
    and writer.states.actualSummationLoops == 1 and not writer.states.rapDeferSgprUndef \
    and not writer._plsinFusedFlagEligible(kernel)


def _numIterZeroLoads(writer, loads):
  """The numIter == 0 jump in front of the main loop goes straight to PrefetchGlobalLastIterEnd, past this NLL start,
  and endSummation loads no store kernarg after it. Give that jump its own copy of the loads, between its
  "Only branch on scc1" branch and the long branch: only a tile with no k iteration (K == 0, or a GSU slice with
  none) runs it; the other tiles branch over it as before."""
  jumps, writer.states.numIterZeroJumps = writer.states.numIterZeroJumps, []
  for jump, tmpSgpr in jumps:
    # The RegSets stay at the NLL start (here they would rename the SGPR variables for the rest of the prologue),
    # so no copied instruction may name one; the labels get new names.
    items = [deepcopy(it) for it in loads.flatitems() if not isinstance(it, RegSet)]
    setNames = [it.name for it in loads.flatitems() if isinstance(it, RegSet)]
    renamed = {}
    for i, it in enumerate(items):
      if isinstance(it, Label):
        new = Label(writer.labels.getNameInc("%s_NumIterZero" % it.label), "")
        renamed[it.getLabelName()] = new.getLabelName()
        items[i] = new
    copyModule = Module("PostLoopStore store kernargs (numIter == 0)")
    copyModule.addComment1("%s: numIter == 0 skips the NLL start: load the store kernargs here" % PLSIN_KEY)
    for it in items:
      if isinstance(it, BranchInstruction) and it.labelName in renamed:
        it.labelName = renamed[it.labelName]
      text = str(it)
      assert not any(re.search(r"\b%s\b" % n, text) for n in setNames), \
        "%s: numIter == 0 store kernarg copy names an SGPR variable defined at the NLL start: %s" % (PLSIN_KEY, text)
      if isinstance(it, SMemLoadInstruction):
        dst = it.getParams()[0]
        assert dst.regName is None and not (dst.regIdx < tmpSgpr + 3 and tmpSgpr < dst.regIdx + dst.regNum), \
          "%s: numIter == 0 store kernarg load overlaps the long branch temporaries: %s" % (PLSIN_KEY, text)
      copyModule.add(it)
    copyModule.add(SWaitCnt(kmcnt=0, comment="%s: store kernargs (numIter == 0)" % PLSIN_KEY))
    jump.add(copyModule, 1)  # SCLongBranchScc1: [s_cbranch_scc0 NoBranch, long branch, NoBranch label]


def plsinEpilogueLoad(writer, kernel, where="ord"):
  """At the start of the NLL that holds the PLSIN split, issue the kernarg loads the PLSIN guard needs, without
  waiting; the NLL sub-iterations in front of the split hide the latency.

  Shared (plsinSharedStoreSgprs): release the main-loop SGPRs here instead of in endSummation and load all
  store kernargs into the SGPRs endSummation would have taken; neither endSummation (PLSIN path, ordinary
  path) loads them again. Otherwise (a tail loop still reads main-loop SGPRs): load only the run-time
  epilogue kernargs into temporaries that go back to the pool after the PLSIN guard.

  where "opt" (OptNLL, generated on copies of the register pools): no UNDEFs, the ordinary NLL follows in the file.
  where "prologue" (legacy.plsinPrologueEpilogueLoad): the run-time epilogue kernargs only, into temporaries; the NLL
  then loads none of them (plsinNoEpilogue holds them)."""
  writer.states.plsinEpilogueRegs = None
  if plsinSharedStoreSgprs(writer, kernel) and where != "prologue":
    module = Module("PostLoopStore store kernargs")
    module.addComment1("%s: store kernargs for the PLSIN guard and both paths (no wait here)" % PLSIN_KEY)
    # Make here the pool moves the ordinary path makes between this point and endSummation (SrdWS before it,
    # GlobalReadIncs* and the release in it), so the store SGPRs land where endSummation would put them.
    writer.removeSgprVarFromPool("SrdWS")
    for tc in ("A", "B", "MXSA", "MXSB"):
      writer.removeSgprVarFromPool("GlobalReadIncs%s" % tc)
    module.add(writer.releasePostLoopSgprs(writer.postLoopKeptSgprs(kernel), emit=(where != "opt")))
    loads = writer.loadStoreSgprs(kernel, noSkipLoad=False)
    if where == "ord":
      _numIterZeroLoads(writer, loads)
    module.addModuleAsFlatItems(loads)
    writer.states.plsinStoreSgprsLoaded = True
    return module
  terms = plsinEpilogueTerms(kernel)
  module = Module("PostLoopStore epilogue kernargs")
  if not terms or (writer.states.plsinNoEpilogueSgpr is not None and where != "prologue"):
    return module
  module.addComment1("%s: load %s for the PLSIN guard (no wait here)" % (PLSIN_KEY, ", ".join(terms)))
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
  """The PLSIN guard term: every run-time epilogue kernarg is 0 (plsinNoEpilogue, folded in the prologue, or in front of
  the persistent loop in a persistent kernel)."""
  module = Module("PLSIN guard epilogue")
  flag = writer.states.plsinNoEpilogueSgpr
  if flag is not None:
    module.add(SCmpEQU32(src0=sgpr(flag), src1=1, comment="plsinNoEpilogue (set in %s)"
                         % ("front of the persistent loop" if isPersistent(kernel) else "the prologue")))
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
  """Generate store code as if the kernel had no run-time epilogue: the PLSIN guard has checked that bias and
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


def plsinGuard(writer, kernel, skipLabel, isLongBranch, epilogueOnly=False):
  """The PLSIN guard: fall through when this workgroup takes the PLSIN path, else branch to skipLabel. epilogueOnly
  (OptNLL): its guard holds the other terms. A persistent kernel also needs the tile to be this workgroup's whole
  tile."""
  module = Module("PLSIN guard")
  persistent = isPersistent(kernel)
  if epilogueOnly:
    module.addComment1("%s: PLSIN guard in OptNLL = no run-time epilogue%s (the OptNLL guard holds the rest)"
                       % (PLSIN_KEY, ", a whole StreamK tile" if persistent else ""))
    module.add(_plsinEpilogueOk(writer, kernel, skipLabel, isLongBranch))
    _releaseEpilogueRegs(writer, checkIn=False)
    if persistent:
      with writer.allocTmpSgpr(4, tag="plsinGuard") as tmpSgprInfo:
        branchOut = _branchOut(writer, skipLabel, isLongBranch, tmpSgprInfo)
        module.add(_persistentNotParallel(branchOut))
        module.add(_persistentGuard(writer, kernel, branchOut))
    return module
  module.addComment1("%s: PLSIN guard = no run-time epilogue, GSU == 1, beta == 0, alpha == 1, no K tail%s "
                     "(the store bounds edge tiles)" % (PLSIN_KEY, ", a whole StreamK tile" if persistent else ""))
  # First, on the registers loaded at the NLL start, which go back to the pool before the other terms take theirs.
  module.add(_plsinEpilogueOk(writer, kernel, skipLabel, isLongBranch))
  _releaseEpilogueRegs(writer, checkIn=False)  # the host returned them to the pool before the body
  if writer.states.plsinNoEpilogueSgpr is not None and not persistent:
    # the last reader (OptNLL's check came first)
    writer.sgprPool.checkIn(writer.states.plsinNoEpilogueSgpr)
    writer.states.plsinNoEpilogueSgpr = None
  with writer.allocTmpSgpr(4, tag="plsinGuard") as tmpSgprInfo:
    tmpSgpr = tmpSgprInfo.idx
    branchOut = _branchOut(writer, skipLabel, isLongBranch, tmpSgprInfo)
    if persistent:
      # First: a parallel reduction overwrites Beta's SGPR (sgprSkPartialIdx), so the Beta term below reads Beta only
      # past this one.
      module.add(_persistentNotParallel(branchOut))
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
      module.add(_persistentGuard(writer, kernel, branchOut))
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


def _persistentNotParallel(branchOut):
  """The parallel-reduction term of the PLSIN guard: AddressFlags == 0 (no synchronizer) is a parallel reduction, which
  keeps its store (the partial goes to its workspace slot) and whose init overwrites Beta with the partial index
  (sgprSkPartialIdx aliases sgprBeta). It goes in front of the Beta term. The host never launches one with a split of
  1 (resolveStreamKSettings demotes it), so the whole of it leaves the PLSIN path; the ordinary store's split == 1
  case is never taken."""
  module = Module("PLSIN guard not a parallel reduction")
  module.add(SCmpLgU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="synchronizer?"))
  module.add(branchOut("AddressFlags == 0: a parallel reduction keeps its store"))
  return module


def _persistentGuard(writer, kernel, branchOut):
  """The StreamK whole-tile part of the PLSIN guard, after _persistentNotParallel: the tile the ordinary store sends to
  SK_Store (one workgroup ran it from its first k step to its last) and a real one (a phantom cluster peer skips the
  store). Partials and fix-ups keep their path. The phantom test has to be here: the PLSIN split comes before the
  one after Summation_End."""
  module = Module("PLSIN guard StreamK tile")
  if persistentSpatialCluster(kernel):
    module.add(SCmpEQU32(src0=sgpr("PersistentPhantomTile"), src1=0, comment="phantom tile?"))
    module.add(branchOut("phantom tiles skip the store"))
  module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
  module.add(branchOut("not the first part of the tile"))
  module.add(_persistentConstCmp(writer, kernel, "ItersPerTile",
                                 lambda s: SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(s),
                                                     comment="does wg finish tile?")))
  module.add(branchOut("not the last part of the tile"))
  return module


def _persistentGuardValue(writer, kernel, okIf):
  """The StreamK terms of the PLSIN guard as s_cselect folds (HalfPLR, in front of the main loop, where the tile's
  StreamK registers are set): the whole-tile terms of _persistentGuard, which hold for every peer of a spatial cluster
  alike (the cluster block is the work item). Not the phantom term: a phantom peer takes the PLSIN path with its
  cluster, so the peers leave the main loop together, one k step early, with the same cluster barriers; the TDM store
  flush skips its store (emitTDMStoreFlush)."""
  module = Module("PLSIN guard value StreamK tile")
  # Parallel reduction = AddressFlags == 0 (_persistentNotParallel). The fold ANDs every term, so the Beta term
  # (which reads the partial index there) cannot pass one.
  module.add(SCmpLgU64(src0=sgpr("AddressFlags", 2), src1=hex(0), comment="synchronizer?"))
  module.add(okIf("not a parallel reduction (it keeps its store)"))
  module.add(SCmpEQU32(src0=sgpr("StreamKLocalStart"), src1=0, comment="does wg start tile?"))
  module.add(okIf("the first part of the tile"))
  module.add(_persistentConstCmp(writer, kernel, "ItersPerTile",
                                 lambda s: SCmpEQU32(src0=sgpr("StreamKLocalEnd"), src1=sgpr(s),
                                                     comment="does wg finish tile?")))
  module.add(okIf("the last part of the tile"))
  return module


def plsinGuardValue(writer, kernel, sIter, okValue, failValue):
  """The PLSIN guard as a value, without branches: sIter = okValue when every term holds, else failValue. Each term sets
  SCC and an s_cselect folds it in; the terms are the ones plsinGuard branches on (StreamK: with the whole-tile terms,
  _persistentGuardValue; the epilogue term reads the kernel-wide flag legacy.plsinEpilogueFlag set)."""
  module = Module("PLSIN guard value")
  module.addComment1("%s: PLSIN guard = no run-time epilogue, GSU == 1, beta == 0, alpha == 1, no K tail%s "
                     "(the store bounds edge tiles)"
                     % (PLSIN_KEY, ", a whole StreamK tile" if isPersistent(kernel) else ""))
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
  with writer.allocTmpSgpr(4, tag="plsinGuardValue") as tmpSgprInfo:
    tmpSgpr = tmpSgprInfo.idx
    if kernel["GlobalSplitU"] != 0:
      module.add(SAndB32(dst=sgpr(tmpSgpr), src0=sgpr("GSU"), src1=writer.gsuMaskHex(kernel), comment="Restore GSU"))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr), src1=1, comment="GSU == 1 ?"))
      module.add(okIf("GSU == 1"))
    if kernel["ProblemType"]["UseBeta"]:
      module.add(writer.checkIsBetaZero(kernel, tmpSgprInfo, unused, placeHolder="PLSIN guard beta"))
      module.add(okIf("beta == 0"))
    module.add(_alphaIsOne(kernel, tmpSgpr))
    module.add(okIf("alpha == 1"))
    if not kernel["NoTailLoop"]:
      loopChar = writer.states.indexChars[kernel["ProblemType"]["IndicesSummation"][writer.states.unrollIdx]]
      module.add(scalarStaticDivideAndRemainder(tmpSgpr, tmpSgpr+1, "SizesSum+%u" % writer.states.unrollIdx,
                                                kernel["DepthU"], ContinuousRegister(tmpSgpr+2, 2), 2))
      module.add(SCmpEQU32(src0=sgpr(tmpSgpr+1), src1=0, comment="numIter%s == 0" % loopChar))
      module.add(okIf("no K tail (the tail loop runs after the k loop)"))
    if isPersistent(kernel):
      module.add(_persistentGuardValue(writer, kernel, okIf))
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


def _remapAccReads(kernel, queue, rot):
  """Point every ValuC source of the alpha / acc-read queue at its rotated accumulator (SIMD pair 1; rot =
  plan.rotateAccTileMap)."""
  for item in queue.items():
    for it in (item.flatitems() if isinstance(item, Module) else [item]):
      for k, src in enumerate(getattr(it, "srcs", []) or []):
        name = getattr(src, "regName", None)
        if name is not None and name.name == "ValuC":
          it.setSrc(k, vgpr("ValuC+%u" % rotateAcc(kernel, rot, name.getTotalOffsets()), src.regNum))


def _wmmaAccTilePos(kernel, items):
  """Accumulator tile -> position (0-based, among the WMMAs) of the last WMMA of items that writes it."""
  accsPerTile = wmmaTileAccs(kernel)
  pos, n = {}, 0
  for it in items:
    if isinstance(it, _WMMA):
      acc = it.acc.regName
      assert acc is not None and acc.name == "ValuC", "%s: WMMA accumulator %s" % (PLSIN_KEY, str(it.acc))
      pos[acc.getTotalOffsets() // accsPerTile] = n
      n += 1
  return pos


def _elementTiles(kernel, numElements, gwvw, rot):
  """The accumulator tiles each store element reads (acc <-> arch map; rot, SIMD pair 1 of A / B rotate: the tile map of
  its rotated accumulators, plan.rotateAccTileMap; None: as they are)."""
  acc2arch, arch2acc = accToArchMapper(kernel)
  accsPerTile = wmmaTileAccs(kernel)
  accOf = (lambda a: rotateAcc(kernel, rot, a)) if rot is not None else (lambda a: a)
  return [{accOf(arch2acc[k * gwvw + vi]) // accsPerTile for vi in range(gwvw)} for k in range(numElements)]


def _reorderWmmas(kernel, region, numElements, gwvw, window, rot=None):
  """The region copy with its WMMAs in the tile order plan.chooseWmmaOrder picks. Only the run from the first WMMA to
  the last moves, and only when nothing else sits in it, not even a label or text block (the waits for the region's
  operands come in front of it). WMMAs of one tile keep their order."""
  items = region.flatitems()
  idx = [n for n, it in enumerate(items) if isinstance(it, _WMMA)]
  if not idx or any(not isinstance(it, _WMMA) for it in items[idx[0]:idx[-1] + 1]):
    return region
  accsPerTile = wmmaTileAccs(kernel)
  wmmas = [it for it in items[idx[0]:idx[-1] + 1] if isinstance(it, _WMMA)]
  tileOf = [it.acc.regName.getTotalOffsets() // accsPerTile for it in wmmas]
  tiles = set(tileOf)
  need = [ts & tiles for ts in _elementTiles(kernel, numElements, gwvw, rot)]
  rank = chooseWmmaOrder(tileOf, need, window)
  module = Module(region.name)
  for it in items[:idx[0]]:
    module.add(it)
  for n in sorted(range(len(wmmas)), key=lambda n: (rank[tileOf[n]], n)):
    module.add(wmmas[n])
  for it in items[idx[-1] + 1:]:
    module.add(it)
  return module


def _reorderAccQueues(writer, kernel, elements, gwvw, wmmaPos, rot=None):
  """The store elements in plan.storeReadiness order, and the alpha / acc-read queues globalWriteBatch pops in element
  order with them. Returns (elements, ready). rot (A / B rotate, SIMD pair 1: plan.rotateAccTileMap): the stores
  read the rotated accumulators directly (no un-swap)."""
  queues = [q for q in (getattr(writer.codes, n, None) for n in ("mulAlphaOther", "mulAlphaMultipleBuffer",
                                                                 "accVgprRead")) if q is not None]
  if rot is not None:
    for q in queues:
      _remapAccReads(kernel, q, rot)
  order, ready = storeReadiness(_elementTiles(kernel, len(elements), gwvw, rot), wmmaPos)
  for queue in queues:
    items = queue.items()
    per = len(items) // (len(elements) * gwvw)
    assert per * len(elements) * gwvw == len(items)
    queue.setItems([items[(k * gwvw + vi) * per + r] for k in order for vi in range(gwvw) for r in range(per)])
  return [elements[k] for k in order], ready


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


def _interleaveStores(region, units, ready, tail, window, fence=0, setup=None):
  """Place the store units between the WMMAs of the region copy as plan.planStoreWindows says (each window: the VALU of
  its units, then the stores of the windows before it; the data VGPRs of RING_WINDOWS windows are held,
  storeDataVgprRing). With region None (unknown buffer layout) every unit follows the last WMMA.

  fence = plan.plsinRegion.fenceWmmas; setup = the store backend's setup when it waits for the fence: behind WMMA
  fence - 1, the first WMMA behind the region's last LDS read of the staging area, or behind the region when no WMMA
  follows that read (None: nothing is read, the caller put it in front of the region)."""
  module = Module("PostLoopStore interleaved sub-iteration")
  items = region.flatitems() if region is not None else []
  wmmaIdx = [i for i, it in enumerate(items) if isinstance(it, _WMMA)]
  assert len(ready) == len(units)
  assert (setup is None) == (fence == 0), "the setup goes in front of the region unless it waits for the fence"
  windows, left = planStoreWindows(ready, len(wmmaIdx), window, fence)

  def emitWindow(w):
    for idx in w.compute:
      for it in units[idx][0]:
        module.add(it)
    for idx in w.stores:
      for it in units[idx][1]:
        module.add(it)

  last = len(wmmaIdx) - 1
  byWmma = {w.n: w for w in windows if w.n < last}
  prev = 0
  for n, i in enumerate(wmmaIdx):
    for it in items[prev:i + 1]:
      module.add(it)
    prev = i + 1
    if setup is not None and n == fence - 1:
      module.add(setup)
    if n in byWmma:
      emitWindow(byWmma[n])
  for it in items[prev:]:
    module.add(it)
  if setup is not None and fence > len(wmmaIdx):
    module.add(setup)
  module.addComment0("%s: %u of %u stores after the last WMMA" % (PLSIN_KEY, left, len(units)))
  for w in windows:
    if w.n >= last:
      emitWindow(w)
  for it in tail:
    module.add(it)
  return module


def _plsinStore(writer, kernel, tPA, tPB, region, copy, oddWave, fence=0):
  """The PLSIN path after its prep: the interleaved copy of the region and the full-tile beta-0 store, without the
  alpha multiply (the PLSIN guard holds alpha == 1). copy None: the copy went in front of the prep (unknown buffer
  layout), so every store follows its last WMMA. fence = plan.plsinRegion.fenceWmmas: the store setup goes behind WMMA
  fence - 1 (_interleaveStores), in front of the region when 0."""
  module = Module("PostLoopStore store")
  backend = _storeBackend(kernel)
  setup = Module("PostLoopStore store setup")
  if fence == 0:
    module.add(setup)
  backend.beginStore(writer, setup)

  (fullVws, elements, fullVws_1, elements_1) = writer.notLocalFullTileElements(kernel)
  gwvw = fullVws_1[0]
  # WMMAs in the order the store needs their tiles, then the stores in the order the WMMAs finish them.
  numWmmas = sum(1 for it in region.flatitems() if isinstance(it, _WMMA))
  window = plsinWindow(len(elements_1[0]), numWmmas)
  # SIMD pair 1 of A / B rotate stores its accumulators where they are: the tiles the epilogue un-swap swaps back.
  rot = rotateAccTileMap(writer._rotateAccSwaps(kernel)) if oddWave else None
  if copy is not None:
    copy = _reorderWmmas(kernel, copy, len(elements_1[0]), gwvw, window, rot)
  if kernel["CompactLoopStore"]:
    # The acc-read code was built for the CompactLoopStore loop (v_movrelsd, M0-indexed). Unrolled, plain v_mov
    # copies let StinkyTofu forward the accumulators to the cvt / store that reads them.
    kernel["CompactLoopStore"] = False
    writer.codes.accVgprRead = mapAcctoArchRegs(kernel, writer.states.maxLimitAgprs, write=False)
  ordered, ready = _reorderAccQueues(writer, kernel, elements_1[0], gwvw,
                                     _wmmaAccTilePos(kernel, (copy or region).flatitems()), rot)
  # One element per batch, so every store is its own unit (two for 16-bit inputs, which pack pairs).
  srcType = kernel["ProblemType"]["DataType"]
  kernel["NumElementsPerBatchStore"] = 2 if (srcType.isHalf() or srcType.isBFloat16()) else 1
  ready = batchReadiness(ready, kernel["NumElementsPerBatchStore"])
  # RING_WINDOWS windows of data VGPRs: one being computed, one waiting to store, one in flight (_interleaveStores).
  writer.states.storeDataVgprRing = max(4, RING_WINDOWS * -(-window // kernel["NumElementsPerBatchStore"]))
  writer.states.plsinFullTileStore = True
  storeModule, _ = writer.globalWriteElements(kernel, tPA, tPB, [fullVws[0]], [gwvw], [elements[0]],
                                              [ordered], noGSUBranch=True, applyAlpha=False,
                                              betas=[False], edge=False)
  units, tail = _storeUnits(storeModule, len(ready), backend)
  module.add(_interleaveStores(copy, units, ready, tail, window, fence, None if fence == 0 else setup))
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


# The acc-read / alpha queues endSummation builds and the store pops (_reorderAccQueues reorders them in place).
_ACC_QUEUES = ("accVgprRead", "accVgprWrite", "mulAlphaMultipleBuffer", "mulAlphaOther")


def _plsinPaths(writer, kernel, tPA, tPB, region, deadRanges, tag, fence=0):
  """The PLSIN path: store prep, then its own copy of the region with the full-tile beta-0 store; with A / B rotate
  one copy + store per wave variant after the one prep (it does not depend on the variant).

  Generated like the OptNLL store, in the GSU == 1 view of the kernel, on copies of the register pools so
  the ordinary path allocates as if this code did not exist. The prep (store sgprs, the SrdD start when the
  kernel has no shadow init, lane addresses) runs before the copy and only takes registers the copy
  does not read (deadRanges). tag keeps the labels of a second PLSIN split apart; fence = the region's
  plan.plsinRegion.fenceWmmas (where the store setup goes, _interleaveStores)."""
  assert deadRanges is not None or fence == 0, "unknown buffer layout: the copy goes in front of the prep"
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
    prep = Module("PostLoopStore store prep")
    endLabel = PLSIN_SUMMATION_END_LABEL + tag
    if deadRanges is None:
      # Unknown buffer layout: everything the OptNLL store takes, so the store waits for the last WMMA.
      module.add(deepcopy(region))
      prep.add(writer.endSummation(kernel, tPA, tPB, False, endLabel, isOptNLL=True))
    else:
      for start, size in deadRanges:
        writer.vgprPool.add(start, size, "PostLoopStore: buffer the region does not read")
      prep.add(writer.endSummation(kernel, tPA, tPB, False, endLabel, isOptNLL=False))
    if not writer.states.doShadowInit:
      # No shadow init: SrdD is not set up yet. Beta is 0, so only D. The post-loop copy undefines.
      # The PLSIN guard holds GSU == 1, so no multiple / split buffer offset.
      prep.add(writer.globalWriteWorkGroupInit(kernel, skipUndefine=True, channels=["D"],
                                               labelSuffix="_PostLoopStore" + tag, noMultipleBuffer=True))
    with _withoutRuntimeEpilogue(writer, kernel):
      prep.add(writer.notLocalSplitUGlobalWriteIndices(kernel))
      prep.add(_storeBackend(kernel).prep(writer, kernel))
      module.add(prep)

      def store(oddWave):
        return _plsinStore(writer, kernel, tPA, tPB, region, None if deadRanges is None else deepcopy(region),
                           oddWave, fence)

      if plsinWaveVariants(kernel) == [PLAIN]:
        module.add(store(False))
      else:
        # A / B rotate: SIMD pair 1 keeps its accumulators rotated and stores them in another order, so each pair
        # has its own copy + store (the WMMAs are the same). Pair 1 starts from the state after the prep (the
        # store reorders the prep's acc-read queues in place).
        prepVgprPool = deepcopy(writer.vgprPool)
        prepSgprPool = deepcopy(writer.sgprPool)
        prepSgprNames = copy_module.copy(writer.sgprs)
        prepVgprs = deepcopy(writer.vgprs)
        prepCodes = {n: deepcopy(getattr(writer.codes, n)) for n in _ACC_QUEUES if hasattr(writer.codes, n)}
        oddLabel = Label(PLSIN_SKIP_LABEL + "_Odd" + tag, "")
        writer._emitTdmWaveParitySCCAuto(module, kernel, "%s: %s-rotate SIMD pair 1 (odd wave)?"
                                         % (PLSIN_KEY, "B" if kernel.get("LDSSegmentBRotate") else "A"))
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
        module.add(restoreSymbols(writer, evenStore))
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


def restoreSymbols(writer, body):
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


# StinkyTofu kKeepOrderGroupName: the rocisa Module whose instructions keep their program order.
KEEP_ORDER_GROUP = "keepOrder"


def regionSeq(region):
  """The region as plan's abstract sequence: its WMMAs, its LDS reads (each may read the staging area: the TDMStoreInst
  staging overlays the A / B buffers) and the rest."""
  return [SeqItem(SEQ_WMMA) if isinstance(it, _WMMA) else
          SeqItem(SEQ_LDS_READ, readsStaging=True) if isinstance(it, DSLoadInstruction) else SeqItem(SEQ_OTHER)
          for it in region.flatitems()]


def plsinPathBody(writer, kernel, tPA, tPB, region, deadRanges, tag="", fence=0):
  """The PLSIN path(s) of a region (see _plsinPaths), in keepOrder."""
  # The order chosen here is final (WMMAs, stores, data VGPR ring): every instruction of the keepOrder group (rocisa
  # instruction or logical leaf) carries StinkyTofu's KeepOrderData, so the DAG scheduler leaves these blocks as they
  # are; its wait insertion and hazard passes still run on them.
  body = Module(KEEP_ORDER_GROUP)
  body.add(_plsinPaths(writer, kernel, tPA, tPB, region, deadRanges, tag, fence))
  return body


def plsinSplit(writer, kernel, tPA, tPB, region, deadRanges, tag="", epilogueOnly=False, fence=0):
  """The PLSIN guard check, the PLSIN path, and the label the ordinary path resumes at; emitted in front of the region,
  which the PLSIN path copies. epilogueOnly: the host's own guard holds every term but the run-time epilogue (OptNLL).
  The host has given the epilogue kernarg registers back to the pool (the body may take them once the PLSIN guard,
  emitted first, has compared them). fence: see plsinPathBody."""
  module = Module("PostLoopStore split")
  skipLabel = Label(PLSIN_SKIP_LABEL + tag, "")
  body = plsinPathBody(writer, kernel, tPA, tPB, region, deadRanges, tag=tag, fence=fence)
  isLongBranch = countInstruction(body) > _SHORT_BRANCH_MAX_INSTS
  module.add(plsinGuard(writer, kernel, skipLabel, isLongBranch, epilogueOnly=epilogueOnly))
  module.add(body)
  module.add(restoreSymbols(writer, body))
  module.add(skipLabel)
  return module
