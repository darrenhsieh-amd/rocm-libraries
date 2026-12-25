// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class BasicBlock;
class Function;
enum class GfxArchID : uint32_t;
struct StinkyInstruction;
struct SwPrefetchRelPhase1Accum;

/// Two-stage instruction prefetch: which path a tile takes after the main loop is known before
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

/// Stage one: in the prologue's big window (before the first data wait that leads to the main
/// loop; per tile when an outer loop holds the main loop), one prefetch per node of the node's
/// first H bytes (4 KiB; 8 KiB, two prefetches, for a node with no matrix instruction), its
/// length picked by the conditions under which the tile runs that far into the node. A node
/// the tile does not run gets one line (the shortest prefetch). Conditions come from the scalar
/// compares the branches use when their operands still hold the same values at the window, and,
/// for PostLoopStoreInNll, from the group tags: the loop exit compare (plsinExit: 1 = the PLSIN
/// path) and lastCopy (the loop copy that runs the last k step; the loop's i-th exit reaches the
/// block of copy i + 1). A node with a condition that cannot be evaluated there gets none.
inline constexpr int64_t kSwPrefetchStageOneHeadBytes = 4096;
inline constexpr int64_t kSwPrefetchStageOneHeadBytesNoWmma = 8192;

struct SwPrefetchStageOneTags {
    std::optional<int> counter;  ///< LoopCounterL (plsinLoopExit group)
    std::optional<int> exit;     ///< plsinExit (plsinLoopExit group)
    /// The plsinLastCopy group's range, in order; it may hold scheduled-in instructions too.
    std::vector<StinkyInstruction*> lastCopyRange;
};

struct SwPrefetchStageOne {
    /// One select constant: an operand of a SALU holding "lines % 32" for the tile that runs
    /// to the end of \p until (nullptr: the whole 4 KiB).
    struct Constant {
        StinkyInstruction* inst = nullptr;
        unsigned srcIdx = 0;
        const BasicBlock* until = nullptr;
    };
    struct Prefetch {
        StinkyInstruction* inst = nullptr;
        BasicBlock* node = nullptr;  ///< the node entry it fetches from
        int part = 0;                ///< 0: from the node's first line; 1: 4 KiB on
        /// Without a length register: the fixed length runs to the end of fixedUntil.
        bool fixed = false;
        const BasicBlock* fixedUntil = nullptr;
        std::vector<Constant> constants;
    };
    std::vector<Prefetch> prefetches;
    /// Per node entry: bytes stage one fetches from the node's first line (stage two starts past).
    std::unordered_map<const BasicBlock*, int64_t> headBytes;
};

/// Plans stage one and inserts it (SALUs + prefetches, constants and offsets set later by
/// patchSwPrefetchStageOne). Returns nullopt when nothing went in.
STINKYTOFU_EXPORT std::optional<SwPrefetchStageOne> insertSwPrefetchStageOne(
    Function& func, const SwPrefetchNodePlan& plan, const SwPrefetchRelPhase1Accum& layout,
    const SwPrefetchStageOneTags& tags, GfxArchID archId, bool emitXnackWait, std::ostream* dbgOut);

/// Sets every stage-one prefetch offset and length from the final layout.
STINKYTOFU_EXPORT void patchSwPrefetchStageOne(const SwPrefetchStageOne& stageOne,
                                               const SwPrefetchRelPhase1Accum& finalLayout);

}  // namespace stinkytofu
