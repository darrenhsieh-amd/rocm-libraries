// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// TensileLite's labels of a PostLoopStoreInNll + HalfPLR kernel: the main loop, where its loop
/// copies leave it, and the PLSIN block of each loop copy.
inline constexpr const char* kPlsinLoopLabel = "label_LoopBeginL";
inline constexpr const char* kPlsinLoopEndLabel = "label_LoopEndL";

/// The PLSIN block of loop copy \p copy.
inline std::string plsinBlockLabel(int copy) {
    return copy == 0 ? "label_PostLoopStore_Shared"
                     : "label_PostLoopStore_Copy" + std::to_string(copy);
}

/// Where loop copy \p copy - 1 may leave the loop for PLSIN block \p copy (copy >= 1).
inline std::string plsinEntryLabel(int copy) {
    return "label_PostLoopStore_Entry" + std::to_string(copy);
}

/// PostLoopStoreInNll with HalfPLR: the PLSIN block runs the last k step of the main loop outside
/// the loop. Its first sub-iterations must run in the order the scheduler gave the loop, so this
/// pass copies them from the scheduled loop instead of TensileLite emitting its own copy.
///
/// For each PLSIN block c, the instructions of loop copy c up to and including its
/// `numWmmas`-th WMMA are copied to the start of the block. Loop copy 0 starts at
/// kPlsinLoopLabel, loop copy c after the c-th loop exit (a branch to kPlsinLoopEndLabel or to a
/// plsinEntryLabel). Only WMMAs, s_nops and the ds_loads the loop copy reads are copied; the rest
/// of that range serves later k steps (tensor loads, prefetches, pointer and counter updates, the
/// ds_loads of the next k step) or synchronises them (barriers). The copied ds_loads get an LDS
/// token no writer has: TensileLite waits for the buffer they read and syncs the workgroup before
/// the loop exit (the end of the loop copy before), so no tensorcnt wait is wanted. This pass does
/// not check that.
///
/// The scheduler may put some ds_loads that feed the last sub-iteration after the cut (it spreads
/// ds_loads evenly over the WMMAs). They are copied too, all of them, in scheduled order, right
/// after the copied sub-iterations (more than 9 prints a warning). A moved load must read the same
/// inputs at the cut and nothing between the cut and the load may read or write its destination.
///
/// Runs in the region pipeline after DAG scheduling and before wait insertion, so the copy has
/// the loop's order and wait insertion sees it on every path into the PLSIN block.
/// Fails the compile when the copy would not be equivalent: a copied instruction reads a register
/// a dropped one wrote, a dropped VALU feeds a WMMA, or a WMMA after the cut reads a register
/// last written after the cut by something other than a WMMA or a copyable late ds_load.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createPostLoopPrefixClonePass(int numWmmas);

}  // namespace stinkytofu
