// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;

/// PostLoopStoreInNll with HalfPLR: the PLSIN block runs the last k step of the main loop outside
/// the loop. Its first sub-iterations must run in the order the scheduler gave the loop, so this
/// pass copies them from the scheduled loop instead of TensileLite emitting its own copy.
///
/// From the block labelled `startLabel` (the first loop copy), the instructions up to and
/// including the `numWmmas`-th WMMA are copied to the start of the block labelled `insertLabel`.
/// Only WMMAs, ds_loads and s_nops are copied; the rest of that range serves later k steps
/// (tensor loads, prefetches, pointer and counter updates) or synchronises them (barriers).
/// The copied ds_loads get an LDS token no writer has: the buffer they read was synchronised
/// before the loop exit, exactly as for the loop copy, so no tensorcnt wait is wanted.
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
/// \p skipExits > 0 copies loop copy \p skipExits instead: it starts after the
/// \p skipExits-th loop exit, a branch to any label of \p exitLabel (comma separated: each loop
/// copy may leave the loop to its own place, e.g. the entry of the next copy's PLSIN block).
STINKYTOFU_EXPORT std::unique_ptr<Pass> createPostLoopPrefixClonePass(std::string startLabel,
                                                                      std::string insertLabel,
                                                                      int numWmmas,
                                                                      std::string exitLabel = "",
                                                                      int skipExits = 0);

}  // namespace stinkytofu
