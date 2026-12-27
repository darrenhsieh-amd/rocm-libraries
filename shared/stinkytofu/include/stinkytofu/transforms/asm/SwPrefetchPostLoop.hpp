// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <unordered_set>
#include <vector>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class BasicBlock;
class Function;
struct SwPrefetchRelPhase1Accum;

/// Post-loop instruction prefetch: which path a tile takes after the main loop is known before
/// the loop starts, so the code past the main loop is cut into nodes and each node is fetched on
/// its own, not by the kernel-entry window.
///
/// A node starts at a far jump target past the main loop and runs to the next one. A jump is far
/// when it comes from the main loop or the code before it, or lands more than
/// kSwPrefetchNearJumpBytes from the branch; short branches (a few hundred bytes) stay inside a
/// node. The first block past the main loop also starts a node.
inline constexpr int64_t kSwPrefetchNearJumpBytes = 1024;

struct SwPrefetchNode {
    BasicBlock* entry = nullptr;
    int64_t start = 0;  ///< layout bytes [start, end)
    int64_t end = 0;
    bool hasWmma = false;
    /// Blocks of the node that only run after its entry: reached from the entry inside the node,
    /// and not from any block the entry does not reach first.
    std::unordered_set<const BasicBlock*> covered;
    /// Every block of the node is covered: nothing but the entry's prefetches goes in it.
    bool wholeCovered = false;
    BasicBlock* next = nullptr;  ///< the next node's entry; nullptr for the last node
};

struct SwPrefetchNodePlan {
    /// One past the last byte of the main loop (the first innermost loop holding a matrix
    /// instruction); -1 when the kernel has none.
    int64_t mainLoopEnd = -1;
    std::vector<const BasicBlock*> mainLoopBlocks;
    BasicBlock* mainLoopHeader = nullptr;
    std::vector<SwPrefetchNode> nodes;  ///< layout order
};

/// Nodes from the CFG (long branches included) and \p layout; reads only.
STINKYTOFU_EXPORT SwPrefetchNodePlan findSwPrefetchNodes(Function& func,
                                                         const SwPrefetchRelPhase1Accum& layout);

/// Post-loop prefetch entry window bytes covering [0, \p mainLoopEnd) once its own hints (8 B each,
/// plus a possible s_wait_xcnt) push the loop back; at most \p maxBytes.
STINKYTOFU_EXPORT int64_t swPrefetchPostLoopEntryWindow(int64_t mainLoopEnd, int64_t maxBytes);

}  // namespace stinkytofu
