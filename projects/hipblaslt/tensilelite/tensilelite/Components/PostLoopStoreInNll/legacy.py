# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll L3 hosts of the KernelWriter loops: where the split goes, its region, and the VGPR ranges the
region no longer reads (_deadVgprRanges, from the ValuA / ValuB block names).

  NLL split (plan.NLL_SPLIT)       plsinNllSplit in front of the NLL's last sub-iteration (plsinInThisNll); OptNLL gets
                                   its own split with only the run-time epilogue checked (its guard holds the rest)
  HalfPLR early exit (EARLY_EXIT)  plsinHplrInit / plsinHplrCapture / plsinHplrBlock: the main loop's last k step, one
                                   PLSIN block per loop copy
"""

from contextlib import contextmanager
from copy import deepcopy
import re

from rocisa import countInstruction
from rocisa.code import Label, Module
from rocisa.container import ContinuousRegister, sgpr
from rocisa.functions import scalarStaticDivideAndRemainder
from rocisa.instruction import DSLoadInstruction, DSStoreInstruction, Instruction, SCBranchSCC1, SCmpEQU32, \
  SCSelectB32, SOrB32, SSubU32, SWaitCnt

from ...ExecutionPolicy import isPersistent
from . import emit
from .emit import _WMMA, PLSIN_SHARED_LABEL, PLSIN_SKIP_LABEL, _releaseEpilogueRegs, plsinEpilogueLoad, \
  plsinEpilogueTerms, plsinOkValue, plsinPathBody, plsinSplit, regionSeq, restoreSymbols
from .plan import EARLY_EXIT, NLL_SPLIT, PLSIN_KEY, plsinMode, plsinRegion

# HalfPLR unrolls the main loop into three copies (loopCopies): the last k step runs in copy (k steps - 1) % 3.
_HPLR_LOOP_COPIES = 3
# StinkyTofu reads registers from these instruction groups (rocisa Modules of the name; PlsinGroupTags.hpp): one loop
# exit compare `s_cmp_le_u32 LoopCounterL, plsinExit`, and the prologue SALUs whose last one writes lastCopy.
PLSIN_LOOP_EXIT_GROUP = "plsinLoopExit"
PLSIN_LAST_COPY_GROUP = "plsinLastCopy"


def plsinInThisNll(kernel, isOptNLL, isNGLL, NLLindex, NLLnum, useTailloopInNll):
  """Where this NLL takes a PLSIN split: "opt" (OptNLL: its tiles take the PLSIN store without alpha), "ord" (the ordinary NLL), or
  None (NGLL, a tail loop in the NLL, an NLL that is not the last)."""
  if plsinMode(kernel) != NLL_SPLIT or isNGLL or useTailloopInNll or NLLindex != NLLnum - 1:
    return None
  return "opt" if isOptNLL else "ord"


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


def _regionFence(region):
  """The LDS fence of a legacy region (plan.plsinRegion): the region is the last sub-iteration, whose local reads ran
  in the sub-iteration before it (PrefetchLocalRead >= 1; PLR 0 is rejected), so split = fence = its start and the
  store setup stays in front of it."""
  r = plsinRegion(regionSeq(region), stagingAliased=True)
  assert r.split == 0 and r.fence == 0, "%s: the last sub-iteration reads LDS (%s)" % (PLSIN_KEY, r)
  return r.fenceWmmas


def plsinNllEpilogueLoad(writer, kernel, where="ord"):
  """emit.plsinEpilogueLoad at the start of the NLL that holds the split. where "opt" (OptNLL): the set of lent SGPR
  variables is put back when OptNLL ends (plsinOptNllEnd)."""
  if where == "opt":
    writer.states.plsinOptNllLent = set(writer.states.freeSgprVarPool)
  return plsinEpilogueLoad(writer, kernel, where)


def plsinNllSplit(writer, kernel, tPA, tPB, lastSubIter, where="ord"):
  """The split in front of the NLL's last sub-iteration; lastSubIter is that sub-iteration's code, the region the
  PLSIN path copies. where "opt" (OptNLL, generated first): only the run-time epilogue is checked; when the kernel has
  none every OptNLL tile takes the PLSIN path, and its own last sub-iteration and store are left out
  (plsinOptNllOnly)."""
  # The epilogue kernargs are dead once plsin_ok (emitted first) has compared them: the body may take their
  # registers, or its store kernargs miss the slots the ordinary path gives them.
  if writer.states.plsinEpilogueRegs:
    writer.sgprPool.checkIn(writer.states.plsinEpilogueRegs[0])
  if where == "opt":
    writer.states.plsinOptNll = True
    # plsin_ok here = the run-time epilogue terms; none compiled in: every OptNLL tile takes the PLSIN path.
    writer.states.plsinOptNllOnly = not plsinEpilogueTerms(kernel)
  return plsinSplit(writer, kernel, tPA, tPB, lastSubIter, _deadVgprRanges(writer, kernel, lastSubIter),
                    tag="_Opt" if where == "opt" else "", epilogueOnly=(where == "opt"),
                    fence=_regionFence(lastSubIter))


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
  return plsinMode(kernel) == EARLY_EXIT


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
  module.add(plsinOkValue(writer, kernel, sExit, 1, 0))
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
    if len(flat) - i + 4 * copies + sum(sizes[:lc]) > emit._SHORT_BRANCH_MAX_INSTS:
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
  PostLoopPrefixClonePass, from loop copy c), then the last one (the region) with the D store interleaved in. The
  blocks are a Module("noLoadLoopBody"), so StinkyTofu schedules them and inserts its waits on every path into them."""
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
    body = plsinPathBody(writer, kernel, tPA, tPB, macs[lc], _deadVgprRanges(writer, kernel, macs[lc]),
                         tag="" if lc == 0 else "_C%u" % lc, fence=_regionFence(macs[lc]))
    block.add(body)
    # The next block (and the code after the last) assembles with the symbols from before this one.
    block.add(restoreSymbols(writer, body))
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
      if span > emit._SHORT_BRANCH_MAX_INSTS:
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
    if 4 * copies + sum(sizes[:lc]) > emit._SHORT_BRANCH_MAX_INSTS:
      with writer.allocTmpSgpr(3, tag="plsinCopy") as tmpSgprInfo:
        dispatch.add(writer.longBranchScc1(plsinCopyLabel(lc), posNeg=1, tmpSgprInfo=tmpSgprInfo,
                                           comment="%s: its PLSIN block" % PLSIN_KEY))
    else:
      dispatch.add(SCBranchSCC1(labelName=plsinCopyLabel(lc).getLabelName(),
                                comment="%s: its PLSIN block" % PLSIN_KEY))
  span = countInstruction(dispatch) + sum(sizes)
  if span > emit._SHORT_BRANCH_MAX_INSTS:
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
