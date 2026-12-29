// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/SwPrefetchPostLoop.hpp"

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <utility>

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

/// Immediate post-dominators: Cooper-Harvey-Kennedy on the reverse CFG, with one exit past every
/// block without successors. nullptr: the exit; a block that never reaches it has no entry.
std::unordered_map<const BasicBlock*, const BasicBlock*> postDominators(Function& func) {
    std::vector<const BasicBlock*> blocks;
    std::unordered_map<const BasicBlock*, int> id;
    for (BasicBlock& bb : func) {
        id[&bb] = static_cast<int>(blocks.size());
        blocks.push_back(&bb);
    }
    const int exit = static_cast<int>(blocks.size());
    std::vector<std::vector<int>> succ(exit + 1);
    std::vector<std::vector<int>> pred(exit + 1);
    for (int b = 0; b < exit; ++b) {
        for (const BasicBlock* s : blocks[b]->getSuccessors()) {
            auto it = id.find(s);
            if (it != id.end()) succ[b].push_back(it->second);
        }
        if (succ[b].empty()) succ[b].push_back(exit);
        for (int s : succ[b]) pred[s].push_back(b);
    }
    // Reverse post order of the reverse CFG, from the exit.
    std::vector<int> order;
    std::vector<char> seen(exit + 1, 0);
    std::vector<std::pair<int, size_t>> stack{{exit, 0}};
    seen[exit] = 1;
    while (!stack.empty()) {
        const int b = stack.back().first;
        const size_t k = stack.back().second++;
        if (k < pred[b].size()) {
            const int p = pred[b][k];
            if (seen[p] == 0) {
                seen[p] = 1;
                stack.push_back({p, 0});
            }
        } else {
            order.push_back(b);
            stack.pop_back();
        }
    }
    std::reverse(order.begin(), order.end());
    std::vector<int> num(exit + 1, -1);
    for (size_t i = 0; i < order.size(); ++i) num[order[i]] = static_cast<int>(i);
    std::vector<int> ipdom(exit + 1, -1);
    ipdom[exit] = exit;
    const auto intersect = [&](int a, int b) {
        while (a != b) {
            while (num[a] > num[b]) a = ipdom[a];
            while (num[b] > num[a]) b = ipdom[b];
        }
        return a;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = 1; i < order.size(); ++i) {
            const int b = order[i];
            int dom = -1;
            for (int s : succ[b])
                if (ipdom[s] != -1) dom = dom == -1 ? s : intersect(s, dom);
            if (dom != -1 && ipdom[b] != dom) {
                ipdom[b] = dom;
                changed = true;
            }
        }
    }
    std::unordered_map<const BasicBlock*, const BasicBlock*> out;
    for (int b = 0; b < exit; ++b)
        if (ipdom[b] != -1) out[blocks[b]] = ipdom[b] == exit ? nullptr : blocks[ipdom[b]];
    return out;
}

/// Adds the node starts the split rule asks for (SwPrefetchPostLoop.hpp), until none is left.
void cutAtSplitSides(Function& func, const SwPrefetchRelPhase1Accum& layout, int64_t mainLoopEnd,
                     const std::unordered_map<const BasicBlock*, const BasicBlock*>& ipdom,
                     std::vector<BasicBlock*>& starts,
                     std::unordered_set<const BasicBlock*>& isStart) {
    const auto at = [&](const BasicBlock* bb) {
        return layout.layoutStart.at(const_cast<BasicBlock*>(bb));
    };
    const auto up = [&](const BasicBlock* bb) -> const BasicBlock* {
        auto it = ipdom.find(bb);
        return it == ipdom.end() ? nullptr : it->second;
    };
    for (bool added = true; added;) {
        added = false;
        std::sort(starts.begin(), starts.end(),
                  [&](const BasicBlock* a, const BasicBlock* b) { return at(a) < at(b); });
        std::vector<BasicBlock*> fresh;
        for (BasicBlock& bb : func) {
            const int64_t pos = at(&bb);
            if (pos < mainLoopEnd) continue;
            std::vector<BasicBlock*> sides;
            for (BasicBlock* succ : bb.getSuccessors())
                if (std::find(sides.begin(), sides.end(), succ) == sides.end())
                    sides.push_back(succ);
            if (sides.size() < 2) continue;
            // The node the split is in: [nodeStart, nodeEnd).
            auto next = std::upper_bound(starts.begin(), starts.end(), pos,
                                         [&](int64_t p, const BasicBlock* s) { return p < at(s); });
            if (next == starts.begin()) continue;
            const int64_t nodeStart = at(*std::prev(next));
            const int64_t nodeEnd = next == starts.end() ? layout.totalLayoutBytes : at(*next);
            const BasicBlock* join = up(&bb);
            if (join != nullptr && at(join) >= nodeStart && at(join) < nodeEnd) continue;
            for (BasicBlock* side : sides) {
                if (at(side) <= pos || isStart.count(side) != 0) continue;
                int64_t certain = 0;
                bool stub = false;
                for (const BasicBlock* x = side; x != nullptr && x != join; x = up(x)) {
                    if (isStart.count(x) != 0 && certain < kSwPrefetchSplitStubBytes) {
                        stub = true;
                        break;
                    }
                    certain += layout.blockLocalBytes.at(const_cast<BasicBlock*>(x));
                }
                if (stub || certain < kSwPrefetchSplitMinBytes) continue;
                isStart.insert(side);
                fresh.push_back(side);
            }
        }
        added = !fresh.empty();
        starts.insert(starts.end(), fresh.begin(), fresh.end());
    }
}

}  // namespace

SwPrefetchNodePlan findSwPrefetchNodes(Function& func, const SwPrefetchRelPhase1Accum& layout,
                                       bool cutAtSplits) {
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
    const auto ipdom = postDominators(func);
    if (cutAtSplits && !starts.empty())
        cutAtSplitSides(func, layout, plan.mainLoopEnd, ipdom, starts, isStart);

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
        for (const BasicBlock* bb = node.entry; bb != nullptr && inNode(bb);) {
            node.certain.push_back(bb);
            auto it = ipdom.find(bb);
            bb = it == ipdom.end() ? nullptr : it->second;
        }
        plan.nodes.push_back(std::move(node));
    }
    return plan;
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
