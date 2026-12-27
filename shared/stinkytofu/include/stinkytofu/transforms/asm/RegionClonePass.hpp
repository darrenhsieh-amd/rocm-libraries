// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/pipeline/CloneSpec.hpp"

namespace stinkytofu {
class Function;
class Pass;

/// Look up the numeric SGPR index bound to `sgprHiPrecParity` via `.set`, or -1 if absent.
STINKYTOFU_EXPORT int findHiPrecParitySgpr(Function& func);

/// Generic region-clone pass.
///
/// Each entry in `cloneList` declares one region-clone job:
///   - startLabel : BB label naming the region's first BB
///   - name       : recipe key dispatched to a per-kind post-clone transform
///                  inside the pass (e.g. "InitCIterWmma" -> zero acc2 on
///                  chain-head MFMAs in the clone)
///
/// The region end is computed in-pass as the last chain head (the last MFMA
/// whose src C acc first appears while scanning forward from startBB).
///
/// For each region the pass: splits the boundary BB after the end inst, clones
/// the [startBB .. boundary] region physically before startBB, rewrites
/// intra-region branches to cloned labels, applies the per-kind transform,
/// appends a branch from the cloned tail to the post-boundary BB, and reroutes
/// the pre-region forward entries to the cloned region. Returns
/// PreservedAnalyses::none(); a CFGBuilder pass should run after.
///
/// Empty cloneList -> no-op.
/// When running on a region-extracted Function (where `.set` directives live
/// in the outer entry Function), pass `hiPrecParitySgpr` from
/// `findHiPrecParitySgpr(*module.getEntryFunction())`.
///
/// `singleStep` (PostLoopStoreInNll + HalfPLR): when set, the InitCIterWmma clone of the loop at
/// `loopLabel` also gets a branch for a workgroup with a single k step that takes the PLSIN path
/// (`counterSgpr`, LoopCounterL, vs the `exitSgpr` the loop exit tests use). It goes from the
/// clone's tail into PLSIN block `blockLabel` right after the block's copy of the clone's last
/// WMMA, so the rest of that k step runs in the block. The branch is added only when the block's
/// copy matches the clone instruction for instruction, the block expects at least as many memory
/// ops in flight (local reads aside: the branch then goes through an s_wait_dscnt after the clone
/// tail), and nothing the clone wrote on its own is read past the join; otherwise the kernel keeps
/// the ordinary path.
struct PostLoopSingleStepSpec {
    std::string loopLabel;
    std::string blockLabel;
    int exitSgpr = -1;
    int counterSgpr = -1;
};

STINKYTOFU_EXPORT std::unique_ptr<Pass> createRegionClonePass(std::vector<CloneSpec> cloneList,
                                                              int hiPrecParitySgpr = -1,
                                                              int hiPrecHoistXors = 0,
                                                              PostLoopSingleStepSpec singleStep = {});

}  // namespace stinkytofu
