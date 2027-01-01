# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""PostLoopStoreInNll: store D while the WMMAs that finish it still run, instead of after the k loop (gfx1250).

Without it, the D store of a tile runs after the k loop, behind its last WMMA. With it, a tile that can take the
simple store decides so at run time (the PLSIN guard) and runs its own copy of a region of the last WMMAs, with each D
store placed after the last WMMA that writes the accumulators it reads. In the no-load loop (NLL) the region is the
NLL's last sub-iteration:

  NLL sub-iterations 0 .. LoopIters-2          shared by both paths
  PLSIN guard ?  -- no -->  last sub-iteration, post-loop store (unchanged)
     | yes
  last sub-iteration copy + D store  -->  kernel end

The PLSIN guard is decided at run time per workgroup: GSU == 1, beta == 0, alpha == 1 and K needs no tail loop. Every
other tile keeps today's path. Edge tiles take the PLSIN path too: the store backend bounds them (emit._StoreBackend). A
kernel with a run-time epilogue (bias / ScaleAlphaVec / activation a call may leave off) loads those kernargs early in
the prologue and folds them into one SGPR, plsinNoEpilogue, in front of the first wait for the tensor loads
(plsinEpilogueFlag); the PLSIN guard reads it.

OptNLL stays. Its guard already holds GSU == 1, beta == 0, alpha == 1, no edge and no K tail, so it gets its own split
in front of its last sub-iteration, with only the run-time epilogue left to check; the rest keep the OptNLL store.
The split in the ordinary NLL checks every term and takes the alpha == 1 tiles OptNLL does not (edge tiles).

HalfPLR (1 or 2) has no NLL: the main loop's last k step plays its part. A workgroup that takes the PLSIN path leaves the loop one
k step early, at the loop's own entry / exit tests, so the loop code and its schedule do not change; the PLSIN block
after the loop runs that k step (plsinHplrBlock):

  prologue               plsinExit = guard ? 1 : 0;     lastCopy = (k steps - 1) % 3        (two SGPRs; in front of
                         the first wait for the tensor loads, where the wave idles)
  loop exits             LoopCounterL <= plsinExit   (== 0 before: the same test for every other workgroup; the entry
                         test keeps 0, so a single k step runs in the loop and takes the ordinary path). Loop copy c - 1
                         leaves straight for PLSIN block c's entry (the last copy falls through to LoopEndL, block 0's)
  block entries          LoopCounterL == 0 -> ordinary path; else PLSIN block c (one per loop copy, in that copy's
                         register layout): its sub-iterations 0 .. L-2 as the loop schedule has them (WMMAs and local
                         reads; StinkyTofu copies them in) -> its last sub-iteration with the D store interleaved in.
                         An exit too far for a short branch keeps a dispatch at LoopEndL on lastCopy instead.

StreamK (persistent): the PLSIN guard also asks for a whole, real tile (emit._persistentGuard; HalfPLR:
_persistentGuardValue, per tile in front of the main loop), the PLSIN path ends with a long branch to
PersistentLoopClose, and with HalfPLR the run-time epilogue term is one kernel-wide flag set in front of the persistent
loop (plsinEpilogueFlag). With a spatial cluster the HalfPLR PLSIN guard has no phantom term: the peers of a cluster
share the work item, so they leave the main loop together (a phantom peer on the ordinary path would run the loop's last
k step, with its cluster barrier, alone); the phantom peer's TDM store is skipped in the flush instead.

The key is resolved by assignPlsin: it is turned off where the kernel has no NLL or the store does not fit
(plsinOffReason), and a solution asking for it in a configuration the PLSIN store does not implement yet is
rejected (plsinRejectReason).

Layers:
  plan.py    L1  gates, which host splits (plsinMode), where the stores go (chooseWmmaOrder, storeReadiness,
                 planStoreWindows), wave variants; solution state and abstract sequences only
  emit.py    L2  the code of a split for any host: the PLSIN guard, store prep, the interleaved region copies,
                 store backends
  legacy.py  L3  the KernelWriter hosts: NLL / OptNLL split and the HalfPLR early exit, with their dead VGPR ranges
Tests import and patch the submodule that defines a name; the names below are for the kernel writers.
"""

from .plan import PLSIN_KEY, assignPlsin
from .emit import PLSIN_SUMMATION_END_LABEL
from .legacy import PLSIN_LOOP_EXIT_GROUP, plsinEpilogueFlag, plsinHalfPlr, \
  plsinHplrBlock, plsinHplrCapture, plsinHplrInit, plsinInThisNll, plsinNllEpilogueLoad, plsinNllSplit, \
  plsinOptNllEnd, plsinPrologueEpilogueLoad
