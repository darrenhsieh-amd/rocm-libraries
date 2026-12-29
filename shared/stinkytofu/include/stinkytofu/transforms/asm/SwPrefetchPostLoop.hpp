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

/// Post-loop instruction prefetch: which path a tile takes after the main loop is known before
/// the loop starts, so the code past the main loop is cut into nodes and each node is fetched on
/// its own, not by the kernel-entry window.
///
/// A node starts at a far jump target past the main loop and runs to the next one. A jump is far
/// when it comes from the main loop or the code before it, or lands more than
/// kSwPrefetchNearJumpBytes from the branch; short branches (a few hundred bytes) stay inside a
/// node. The first block past the main loop also starts a node.
inline constexpr int64_t kSwPrefetchNearJumpBytes = 1024;

/// Split rule (lead-only mode): a block past the main loop that branches two ways starts nodes at
/// its sides when they do not meet again inside its node (the post-dominator of the split, its
/// join, lies past the node or is the kernel's end). A side starts a node when it runs at least
/// kSwPrefetchSplitMinBytes for certain before the join (the bytes of the blocks that
/// post-dominate the side), and is not a stub into a node: no node starts within its first
/// kSwPrefetchSplitStubBytes. Repeated until no side is left: a node a cut makes shorter can lose
/// a join of its own. Then what a wave runs past a node's entry up to its first branch out is
/// certain, and its entry burst fetches nothing a wave may skip.
inline constexpr int64_t kSwPrefetchSplitMinBytes = 128;
inline constexpr int64_t kSwPrefetchSplitStubBytes = 64;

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
    /// The entry and the blocks that post-dominate it, in chain order, up to the first one outside
    /// the node: every wave that enters the node runs them.
    std::vector<const BasicBlock*> certain;
};

struct SwPrefetchNodePlan {
    /// One past the last byte of the main loop (the first innermost loop holding a matrix
    /// instruction); -1 when the kernel has none.
    int64_t mainLoopEnd = -1;
    std::vector<const BasicBlock*> mainLoopBlocks;
    BasicBlock* mainLoopHeader = nullptr;
    std::vector<SwPrefetchNode> nodes;  ///< layout order
};

/// Nodes from the CFG (long branches included) and \p layout; reads only. \p cutAtSplits: the
/// split rule adds node starts too.
STINKYTOFU_EXPORT SwPrefetchNodePlan findSwPrefetchNodes(Function& func,
                                                         const SwPrefetchRelPhase1Accum& layout,
                                                         bool cutAtSplits = false);

/// Post-loop prefetch entry window bytes covering [0, \p mainLoopEnd) once its own hints (8 B each,
/// plus a possible s_wait_xcnt) push the loop back; at most \p maxBytes.
STINKYTOFU_EXPORT int64_t swPrefetchPostLoopEntryWindow(int64_t mainLoopEnd, int64_t maxBytes);

/// Path head prefetch: a static decision tree in the prologue. Which way a tile goes after the main
/// loop follows from values the prologue already holds (plsinExit, lastCopy, the k step count,
/// kernel arguments, the wave id), so the tree branches on them, and each leaf - one execution path
/// - prefetches the head of every node that path runs: the bytes up to the last block it runs in
/// the node's first H bytes (4 KiB; 8 KiB, two prefetches, for a node without a matrix
/// instruction). Offsets and lengths are immediates set from the final layout; the run time
/// only branches, and a wave runs one root-to-leaf path.
///
/// A branch the tree cannot evaluate where it sits is opaque: a node whose entry depends on one
/// gets no path head prefetch (its entry burst fetches it whole); inside a node it counts both
/// ways. A node inside one line (a lone s_branch or s_endpgm) gets a one-line prefetch too: on a
/// path that skips its neighbours nothing else fetches it.
///
/// The entry window and the heads the path head prefetch fetches stay inside the 64 KiB I$: per
/// launch (one value of each branch every wave of the launch takes the same way), the window plus
/// every head some wave may fetch fits, else the largest heads lose a line at a time; a node's
/// burst starts past what the path head prefetch fetches of it.
inline constexpr int64_t kSwPrefetchPathHeadBytes = 4096;
inline constexpr int64_t kSwPrefetchPathHeadBytesNoWmma = 8192;
inline constexpr int64_t kSwPrefetchICacheBytes = 65536;

/// Where the tree goes. Window: in front of the first data wait that leads to the main loop (per
/// tile when an outer loop holds it). Early: at the start of the earliest block dominating the
/// window where every value the window's tree tests is final - the SALUs computing plsinExit and
/// lastCopy move there - else at the window.
enum class SwPrefetchPathHeadAnchor { Off = 0, Window = 1, Early = 2 };

/// PostLoopStoreInNll group tags (PlsinGroupTags.hpp).
struct SwPrefetchPathHeadTags {
    std::optional<int> counter;  ///< LoopCounterL (plsinLoopExit group)
    std::optional<int> exit;     ///< plsinExit (plsinLoopExit group)
    /// The plsinLastCopy group's range, in order; its last instruction writes lastCopy.
    std::vector<StinkyInstruction*> lastCopyRange;
};

struct SwPrefetchPathHead {
    /// One prefetch: from the first line of \p node (+ 4 KiB for part 1) to the end of \p until,
    /// at most 32 lines (\p until nullptr: all 32), and not past the head of \p endNode (the node
    /// \p until is in, when its head stops inside it).
    struct Prefetch {
        StinkyInstruction* inst = nullptr;
        const BasicBlock* node = nullptr;
        int part = 0;
        const BasicBlock* until = nullptr;
        const BasicBlock* endNode = nullptr;
    };
    std::vector<Prefetch> prefetches;
    /// Per node entry with path head prefetch: bytes from its first line that the path head
    /// prefetch covers; the node's entry burst starts past them.
    std::unordered_map<const BasicBlock*, int64_t> headBytes;
    /// Node entries whose head reaches the node end with a line to spare: the path head prefetch
    /// fetches the whole node, so the node gets no entry burst.
    std::unordered_set<const BasicBlock*> wholeNode;
    /// The entry window the I$ budget assumed (an upper bound of the one that goes in).
    int64_t windowBytes = 0;
};

/// Plans the path head prefetch and inserts it in front of the anchor (new blocks for the tree);
/// offsets and lengths are set later by patchSwPrefetchPathHead. Returns nullopt, with the IR
/// unchanged, when nothing goes in. \p entryWindowMaxBytes: the entry window's limit, for the I$
/// budget.
STINKYTOFU_EXPORT std::optional<SwPrefetchPathHead> insertSwPrefetchPathHead(
    Function& func, const SwPrefetchNodePlan& plan, const SwPrefetchRelPhase1Accum& layout,
    const SwPrefetchPathHeadTags& tags, SwPrefetchPathHeadAnchor anchor, GfxArchID archId,
    bool emitXnackWait, int64_t entryWindowMaxBytes, std::ostream* dbgOut);

/// Sets every path-head prefetch offset and length from the final layout.
STINKYTOFU_EXPORT void patchSwPrefetchPathHead(const SwPrefetchPathHead& pathHead,
                                               const SwPrefetchRelPhase1Accum& finalLayout);

}  // namespace stinkytofu
