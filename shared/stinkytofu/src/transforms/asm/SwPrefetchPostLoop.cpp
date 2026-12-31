// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/SwPrefetchPostLoop.hpp"

#include <algorithm>
#include <cstdlib>

#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchRelCommon.hpp"

namespace stinkytofu {
namespace {

bool hasMatrixInstruction(const BasicBlock& bb) {
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst != nullptr && isMatrixInstruction(*inst)) return true;
    }
    return false;
}

bool loopHasMatrixInstruction(const Loop& loop) {
    return std::any_of(loop.bodyBBs.begin(), loop.bodyBBs.end(),
                       [](const BasicBlock* bb) { return hasMatrixInstruction(*bb); });
}

int64_t blockEnd(const SwPrefetchRelPhase1Accum& layout, BasicBlock* bb) {
    return layout.layoutStart.at(bb) + layout.blockLocalBytes.at(bb);
}

/// The main loop: the innermost loop holding a matrix instruction that comes first in layout.
const Loop* findMainLoop(const std::vector<Loop>& loops, const SwPrefetchRelPhase1Accum& layout) {
    std::vector<const Loop*> matrixLoops;
    for (const Loop& loop : loops)
        if (loopHasMatrixInstruction(loop)) matrixLoops.push_back(&loop);
    const Loop* best = nullptr;
    for (const Loop* loop : matrixLoops) {
        const bool holdsAnother =
            std::any_of(matrixLoops.begin(), matrixLoops.end(), [&](const Loop* other) {
                return other != loop && other->bodyBBs.size() < loop->bodyBBs.size() &&
                       loop->contains(other->headerBB);
            });
        if (holdsAnother) continue;
        if (best == nullptr ||
            layout.layoutStart.at(loop->headerBB) < layout.layoutStart.at(best->headerBB))
            best = loop;
    }
    return best;
}

}  // namespace

SwPrefetchNodePlan findSwPrefetchNodes(Function& func, const SwPrefetchRelPhase1Accum& layout) {
    SwPrefetchNodePlan plan;
    const std::vector<Loop> loops = detectLoops(func);
    const Loop* mainLoop = findMainLoop(loops, layout);
    if (mainLoop == nullptr) return plan;
    plan.mainLoopHeader = mainLoop->headerBB;
    for (BasicBlock* bb : mainLoop->bodyBBs) {
        plan.mainLoopEnd = std::max(plan.mainLoopEnd, blockEnd(layout, bb));
        plan.mainLoopBlocks.push_back(bb);
    }

    // Node starts, in layout order.
    std::vector<BasicBlock*> starts;
    std::unordered_set<const BasicBlock*> isStart;
    for (BasicBlock& bb : func) {
        const int64_t start = layout.layoutStart.at(&bb);
        if (start < plan.mainLoopEnd) continue;
        bool far = starts.empty();
        for (BasicBlock* pred : bb.getPredecessors()) {
            const int64_t predStart = layout.layoutStart.at(pred);
            if (predStart < plan.mainLoopEnd ||
                std::llabs(start - blockEnd(layout, pred)) > kSwPrefetchNearJumpBytes)
                far = true;
        }
        if (!far) continue;
        starts.push_back(&bb);
        isStart.insert(&bb);
    }

    for (size_t i = 0; i < starts.size(); ++i) {
        SwPrefetchNode node;
        node.entry = starts[i];
        node.start = layout.layoutStart.at(starts[i]);
        node.end =
            i + 1 < starts.size() ? layout.layoutStart.at(starts[i + 1]) : layout.totalLayoutBytes;
        const auto inNode = [&](const BasicBlock* bb) {
            const int64_t s = layout.layoutStart.at(const_cast<BasicBlock*>(bb));
            return s >= node.start && s < node.end;
        };
        for (BasicBlock& bb : func)
            if (inNode(&bb) && hasMatrixInstruction(bb)) node.hasWmma = true;

        // Reached from the entry without leaving the node.
        std::unordered_set<const BasicBlock*> reached{node.entry};
        std::vector<BasicBlock*> work{node.entry};
        while (!work.empty()) {
            BasicBlock* bb = work.back();
            work.pop_back();
            for (BasicBlock* succ : bb->getSuccessors())
                if (isStart.count(succ) == 0 && inNode(succ) && reached.insert(succ).second)
                    work.push_back(succ);
        }
        // A block entered from outside that set (a short jump from another node) and what it
        // reaches also run without the entry.
        std::unordered_set<const BasicBlock*> bypassed;
        for (const BasicBlock* bb : reached) {
            if (bb == node.entry) continue;
            for (BasicBlock* pred : bb->getPredecessors())
                if (reached.count(pred) == 0) {
                    work.push_back(const_cast<BasicBlock*>(bb));
                    break;
                }
        }
        for (BasicBlock* bb : work) bypassed.insert(bb);
        while (!work.empty()) {
            BasicBlock* bb = work.back();
            work.pop_back();
            for (BasicBlock* succ : bb->getSuccessors())
                if (succ != node.entry && reached.count(succ) != 0 && bypassed.insert(succ).second)
                    work.push_back(succ);
        }
        for (const BasicBlock* bb : reached)
            if (bypassed.count(bb) == 0) node.covered.insert(bb);
        node.wholeCovered = true;
        for (BasicBlock& bb : func)
            if (inNode(&bb) && node.covered.count(&bb) == 0) node.wholeCovered = false;
        node.next = i + 1 < starts.size() ? starts[i + 1] : nullptr;
        plan.nodes.push_back(std::move(node));
    }
    return plan;
}

bool swPrefetchRelayMode() {
    const char* v = std::getenv("STINKYTOFU_SWPF_RELAY");
    return v != nullptr && v[0] == '1';
}

bool swPrefetchRelayFirstNode(const SwPrefetchNode& node, int64_t mainLoopEnd,
                              const SwPrefetchRelPhase1Accum& layout) {
    for (BasicBlock* pred : node.entry->getPredecessors())
        if (layout.layoutStart.at(pred) < mainLoopEnd) return true;
    return false;
}

int64_t swPrefetchPostLoopEntryWindow(int64_t mainLoopEnd, int64_t maxBytes) {
    constexpr int64_t kLineBytes = 128;
    constexpr int64_t kHintBytes = 8;
    constexpr int64_t kXcntBytes = 4;
    int64_t hints = 1;
    int64_t window = 0;
    for (;;) {
        window = (mainLoopEnd + kXcntBytes + hints * kHintBytes + kLineBytes - 1) / kLineBytes *
                 kLineBytes;
        const int64_t need = (window + kSwPrefetchSpacingBytes - 1) / kSwPrefetchSpacingBytes;
        if (need <= hints) break;
        hints = need;
    }
    return std::min(window, maxBytes);
}

}  // namespace stinkytofu
