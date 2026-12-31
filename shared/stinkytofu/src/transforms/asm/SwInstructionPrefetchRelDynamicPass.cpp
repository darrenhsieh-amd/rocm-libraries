// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/SwInstructionPrefetchRelDynamicPass.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/AsmSetSymbolMap.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/AccumulateInstructionSizePass.hpp"
#include "stinkytofu/transforms/asm/InstructionSizeCosting.hpp"
#include "stinkytofu/transforms/asm/PlsinGroupTags.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchPostLoop.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchRelCommon.hpp"

namespace stinkytofu {

class SwInstructionPrefetchRelDynamicPass : public StinkyInstPass {
   public:
    static char ID;

    const char* getName() const override {
        return "SwInstructionPrefetchRelDynamicPass";
    }

    PassID getPassID() const override {
        return &SwInstructionPrefetchRelDynamicPass::ID;
    }

    const SwPrefetchRelPhase1Accum& getPhase1Accum() const {
        return m_phase1;
    }

    void runOnBasicBlock(BasicBlock& bb, PassContext& passCtx) {
        const auto& archArr = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId =
            getGfxArchID(static_cast<uint32_t>(archArr[0]), static_cast<uint32_t>(archArr[1]),
                         static_cast<uint32_t>(archArr[2]));

        const int64_t blockGlobalStart = m_byteOffsetBase;
        BasicBlock* bp = &bb;
        const int64_t bbEntryAccum = m_phase1.accumByte.at(bp);
        // Phase 1 layout -> this block's Phase 2 position (every insert before it is counted).
        const int64_t layoutShift = blockGlobalStart - m_phase1.layoutStart.at(bp);
        placeEntryBursts(bb, layoutShift);
        // In a lead run the grid also goes into blocks the burst covers: its first prefetch sits
        // where the burst's reach is kLeadBytes + 4 KiB ahead.
        const EntryBurst* lead = leadRunAt(bb);
        const bool allowIns =
            (!m_skipSwPrefetchInNaturalLoopBodies || (findLoopForBB(m_loops, &bb) == nullptr)) &&
            (lead != nullptr ||
             !coveredByEntryBurst(bb, blockGlobalStart + m_phase1.blockLocalBytes.at(bp)));
        // XNACK replay is what the drain before a prefetch in an open replay group guards against;
        // where the driver has it off there is nothing to replay and nothing to pay for.
        const bool emitXnackWait = passCtx.getAsmCapsConfig().enableXnackReplay;
        int inserted = 0;
        if (m_usePerBbAnchorPrefetchGrid) {
            // Real first post-CP byte from Phase 1 (honors alignment gaps), shifted from pre-insert
            // layout into Phase 2's post-insert coordinates so the per-BB grid stays
            // aligned with this BB's actual emitted offsets.
            const int64_t firstPostCp = m_phase1.firstPostCpLayoutByte.at(bp);
            int64_t anchor = firstPostCp == kSwPrefetchNoPerBbGridAnchor
                                 ? kSwPrefetchNoPerBbGridAnchor
                                 : firstPostCp + layoutShift;
            // One grid across a lead run, from where the burst's reach is kLeadBytes + 4 KiB
            // ahead: each prefetch picks up where the last one stops (leadGridAhead).
            if (lead != nullptr && anchor != kSwPrefetchNoPerBbGridAnchor)
                anchor = lead->windowEnd - kLeadBytes - kSwPrefetchSpacingBytes;
            inserted = insertSwPrefetchLabelsDynamicPerBbAnchor(
                bb, blockGlobalStart, bbEntryAccum, anchor, 0, archId,
                m_debug ? m_debugStream : nullptr, &m_asmSetSymbols, emitXnackWait, allowIns,
                getName());
        } else {
            inserted = insertSwPrefetchLabelsDynamic(
                bb, blockGlobalStart, bbEntryAccum, 0, archId, m_debug ? m_debugStream : nullptr,
                &m_asmSetSymbols, emitXnackWait, allowIns, getName());
        }
        m_totalPrefetchInserted += inserted;

        int blockCount = 0;
        int64_t blockBytes = 0;
        if (m_debug) {
            *m_debugStream << "[" << getName() << "] Phase 2 BasicBlock: " << bb.getLabel()
                           << " inserted=" << inserted << "\n";
            *m_debugStream << "[" << getName() << "] IR after SW prefetch label insertion:\n";
            *m_debugStream << "\n";
        }
        m_totalCycles +=
            accumulateInstructionSize(bb, m_labelByteOffset, m_debug ? m_debugStream : nullptr,
                                      &blockCount, &blockBytes, m_byteOffsetBase, &m_asmSetSymbols);
        if (m_debug)
            debugPrintSwPrefetchGrid(*m_debugStream, bb.getLabel(), blockGlobalStart, blockBytes,
                                     getName());
        m_totalInstructionCount += blockCount;
        m_totalBytes += blockBytes;
        m_byteOffsetBase += blockBytes;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        m_asmSetSymbols.clear();
        collectAsmSetSymbolValues(func, m_asmSetSymbols);

        if (m_debug) {
            if (!m_debugOutputPath.empty()) {
                m_debugFile.open(m_debugOutputPath);
                m_debugStream = m_debugFile.is_open() ? &m_debugFile : &std::cerr;
            } else {
                m_debugStream = &std::cerr;
            }
        }

        const auto& archArr = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId =
            getGfxArchID(static_cast<uint32_t>(archArr[0]), static_cast<uint32_t>(archArr[1]),
                         static_cast<uint32_t>(archArr[2]));
        m_entryBursts.clear();
        m_pathHead.reset();
        m_relayPfs.clear();
        m_relayHeadBytes.clear();
        m_fetchedEnd = kSwPrefetchFirstGlobalByte;
        int64_t entryWindow = m_entryWindowBytes;
        SwPrefetchNodePlan nodePlan;
        if (m_postLoop && m_entryWindowBytes > 0) {
            SwPrefetchRelPhase1Accum before;
            computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, before, nullptr, getName(),
                                            m_usePerBbAnchorPrefetchGrid);
            // A kernel inside P(0) is all in the entry window already.
            if (before.totalLayoutBytes > kSwPrefetchFirstGlobalByte)
                nodePlan = findSwPrefetchNodes(func, before);
            if (!nodePlan.nodes.empty()) {
                insertPathHead(func, passCtx, nodePlan, before, archId);
                entryWindow =
                    swPrefetchPostLoopEntryWindow(nodePlan.mainLoopEnd, m_entryWindowBytes);
                if (m_debug && m_pathHead && entryWindow > m_pathHead->windowBytes)
                    *m_debugStream << "[" << getName() << "] post-loop prefetch: entry window "
                                   << entryWindow << " B past the " << m_pathHead->windowBytes
                                   << " B the I$ budget assumed\n";
                m_fetchedEnd = entryWindow / kICacheLineBytes * kICacheLineBytes;
            }
            if (m_debug) {
                *m_debugStream << "[" << getName() << "] post-loop prefetch: main loop end "
                               << nodePlan.mainLoopEnd << ", " << nodePlan.nodes.size()
                               << " node(s), entry window " << entryWindow << " B\n";
                for (const SwPrefetchNode& node : nodePlan.nodes)
                    *m_debugStream << "[" << getName() << "]   node \"" << node.entry->getLabel()
                                   << "\" [" << node.start << ", " << node.end << ")"
                                   << (node.hasWmma ? " wmma" : "") << ", " << node.covered.size()
                                   << " blocks covered\n";
            }
        }
        std::vector<StinkyInstruction*> hints;
        const int entryInserted =
            insertSwPrefetchEntryWindow(func, archId, entryWindow, &m_asmSetSymbols,
                                        passCtx.getAsmCapsConfig().enableXnackReplay,
                                        m_debug ? m_debugStream : nullptr, getName(), &hints);
        if (!nodePlan.nodes.empty()) extendEntryWindowToLoopEnd(func, nodePlan, hints);
        if (m_debug && entryWindow > 0)
            *m_debugStream << "[" << getName() << "] entry window " << entryWindow
                           << " B: inserted " << entryInserted << " hint(s)\n";

        if (!nodePlan.nodes.empty() && swPrefetchRelayMode()) planRelay(func, passCtx, nodePlan);
        if (!nodePlan.nodes.empty()) planNodeBursts(func, passCtx, nodePlan);

        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, m_phase1,
                                        m_debug ? m_debugStream : nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);

        if (m_phase1.totalLayoutBytes <= kSwPrefetchFirstGlobalByte) {
            if (m_debug) {
                *m_debugStream << "[" << getName() << "] no-op: totalLayoutBytes ("
                               << m_phase1.totalLayoutBytes
                               << ") <= first threshold P(0)=" << kSwPrefetchFirstGlobalByte
                               << " (CP preload only)\n";
            }
            if (m_debugFile.is_open()) m_debugFile.close();
            return entryInserted > 0 ? PreservedAnalyses::none() : PreservedAnalyses::all();
        }

        m_totalCycles = 0;
        m_totalInstructionCount = 0;
        m_totalBytes = 0;
        m_totalPrefetchInserted = 0;
        m_labelByteOffset.clear();
        m_byteOffsetBase = 0;
        m_loops = detectLoops(func);

        if (m_debug) {
            *m_debugStream << "[" << getName() << "] Phase 2 insert (CFG-gated), grid="
                           << (m_usePerBbAnchorPrefetchGrid ? "per-BB anchor" : "global P(k)")
                           << ", totalLayoutBytes=" << m_phase1.totalLayoutBytes
                           << " > P(0)=" << kSwPrefetchFirstGlobalByte << "\n";
        }

        std::unordered_set<const StinkyInstruction*> before;
        for (BasicBlock& bb : func)
            for (IRBase& node : bb)
                if (auto* inst = dyn_cast<StinkyInstruction>(&node))
                    if (inst->getUnifiedOpcode() == GFX::s_prefetch_inst_pc_rel)
                        before.insert(inst);
        for (BasicBlock& bb : func) runOnBasicBlock(bb, passCtx);
        if (std::any_of(m_entryBursts.begin(), m_entryBursts.end(),
                        [](const EntryBurst& b) { return b.lead; }))
            leadGridAhead(func, before);

        if (m_pathHead) {
            SwPrefetchRelPhase1Accum finalLayout;
            computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, finalLayout, nullptr, getName(),
                                            m_usePerBbAnchorPrefetchGrid);
            patchSwPrefetchPathHead(*m_pathHead, finalLayout);
        }
        if (!m_relayPfs.empty()) patchRelay(func);

        if (m_debug) {
            *m_debugStream << "[" << getName() << "] Phase 2 complete: totalPrefetchInserted="
                           << m_totalPrefetchInserted << "\n";
            *m_debugStream << "[" << getName()
                           << "] total instruction count = " << m_totalInstructionCount << "\n";
            *m_debugStream << "[" << getName() << "] total cycles = " << m_totalCycles << "\n";
            *m_debugStream << "[" << getName() << "] total size = " << m_totalBytes << " bytes\n";
            if (m_debugFile.is_open()) m_debugFile.close();
        }
        return PreservedAnalyses::none();
    }

    void setDebug(bool enable) {
        m_debug = enable;
    }

    void setDebugOutputPath(const std::string& path) {
        m_debugOutputPath = path;
    }

    /// When true (default), Phase 2 uses `insertSwPrefetchLabelsDynamicPerBbAnchor` and Phase 1
    /// debug preview matches. When false, uses global `32640 + k×4096` grid
    /// (`insertSwPrefetchLabelsDynamic`).
    void setUsePerBbAnchorPrefetchGrid(bool enable) {
        m_usePerBbAnchorPrefetchGrid = enable;
    }

    void setEntryWindowBytes(int64_t bytes) {
        m_entryWindowBytes = bytes;
    }

    /// Post-loop prefetch (see SwPrefetchPostLoop.hpp): the entry window stops at the main loop
    /// end, and each node past the loop gets a burst at its entry for its code. A block the burst
    /// fetches in full, and which only runs after the entry, gets no grid prefetch. Only for a
    /// kernel past P(0) with an entry window and a main loop; otherwise the pass is unchanged.
    void setPostLoop(bool enable) {
        m_postLoop = enable;
    }

    /// Post-loop prefetch only: where the path-head decision tree goes (SwPrefetchPostLoop.hpp).
    void setPathHead(SwPrefetchPathHeadAnchor anchor) {
        m_pathHeadAnchor = anchor;
    }

    /// The module whose PLSIN group tags the path head prefetch reads (may be null).
    void setModule(const StinkyAsmModule* module) {
        m_module = module;
    }

   private:
    /// 32 KiB: what the CP window preloads, so a burst plus that window fit the 64 KiB I$.
    static constexpr int kEntryBurstMaxPrefetches = 8;
    /// Sizing only: the burst and earlier bursts push the range back a little. What a burst
    /// covers is decided in Phase 2 from final addresses, so a short burst only leaves the grid.
    static constexpr int64_t kEntryBurstSizingSlackBytes = 256;
    static constexpr int64_t kICacheLineBytes = 128;
    static constexpr int64_t kSwPrefetchHintBytes = 8;
    /// How far ahead a lead grid prefetch fetches: a GL2 miss (~1450 cyc) at ~25 cyc per 128 B
    /// line the wave runs is about 7 KiB of code.
    static constexpr int64_t kLeadBytes = 8192;

    struct EntryBurst {
        BasicBlock* entry = nullptr;
        std::vector<StinkyInstruction*> prefetches;
        std::unordered_set<const BasicBlock*> covered;  // SwPrefetchNode::covered
        BasicBlock* next = nullptr;  // the next node's entry, nullptr = kernel end
        bool trim = false;           // the last prefetch stops at the node end
        int64_t windowEnd = -1;  // one past the fetched bytes; set when Phase 2 lays out the entry
        int64_t headBytes = 0;   // path head prefetch fetches [entry line, + headBytes)
        /// From the entry, the blocks every path through runs on to the last of (leadRun); lead:
        /// they reach past the burst (leadGridAhead). The grid goes only into those of them no
        /// branch skips (always).
        std::vector<BasicBlock*> run;
        std::unordered_set<const BasicBlock*> always;
        bool lead = false;
    };

    /// Path head prefetch goes in before the entry window is sized: its code sits in the prologue,
    /// so the main loop end moves.
    void insertPathHead(Function& func, PassContext& passCtx, SwPrefetchNodePlan& plan,
                        SwPrefetchRelPhase1Accum& layout, GfxArchID archId) {
        if (m_pathHeadAnchor == SwPrefetchPathHeadAnchor::Off) return;
        SwPrefetchPathHeadTags tags;
        if (m_module != nullptr) {
            if (auto exit = findPlsinLoopExitSgprs(*m_module)) {
                tags.counter = exit->counter;
                tags.exit = exit->exit;
            }
            if (auto range = m_module->findGroupRange(std::string(kPlsinLastCopyGroup)))
                for (auto it = range->first; it != range->second; ++it)
                    if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()))
                        tags.lastCopyRange.push_back(inst);
        }
        m_pathHead =
            insertSwPrefetchPathHead(func, plan, layout, tags, m_pathHeadAnchor, archId,
                                     passCtx.getAsmCapsConfig().enableXnackReplay,
                                     m_entryWindowBytes, m_debug ? m_debugStream : nullptr);
        if (!m_pathHead) return;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        int64_t loopEnd = 0;
        for (const BasicBlock* bb : plan.mainLoopBlocks) {
            BasicBlock* b = const_cast<BasicBlock*>(bb);
            loopEnd = std::max(loopEnd, layout.layoutStart.at(b) + layout.blockLocalBytes.at(b));
        }
        plan.mainLoopEnd = loopEnd;
        for (SwPrefetchNode& node : plan.nodes) {
            const int64_t shift = layout.layoutStart.at(node.entry) - node.start;
            node.start += shift;
            node.end += shift;
        }
    }

    int64_t pathHeadBytes(const BasicBlock* entry) const {
        int64_t relay = 0;
        if (auto r = m_relayHeadBytes.find(entry); r != m_relayHeadBytes.end()) relay = r->second;
        if (!m_pathHead) return relay;
        auto it = m_pathHead->headBytes.find(entry);
        return std::max(relay, it == m_pathHead->headBytes.end() ? 0 : it->second);
    }

    /// TEMP experiment (relay, not for PR; STINKYTOFU_SWPF_RELAY=1): at each node entry, after its
    /// own burst, prefetch the head (4 KiB, 8 KiB without a matrix instruction, clipped to the node)
    /// of every node a block of it jumps or falls into, but the nodes the main loop jumps to (the
    /// path head tree fetches those). The successor's burst starts past that head.
    struct RelayPf {
        StinkyInstruction* inst = nullptr;
        const BasicBlock* node = nullptr;
        const BasicBlock* next = nullptr;  // the node after it in layout, nullptr = kernel end
        int part = 0;
        int64_t headBytes = 0;
    };
    std::vector<RelayPf> m_relayPfs;
    std::unordered_map<const BasicBlock*, int64_t> m_relayHeadBytes;

    void planRelay(Function& func, PassContext& passCtx, const SwPrefetchNodePlan& plan) {
        const auto& archArr = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId =
            getGfxArchID(static_cast<uint32_t>(archArr[0]), static_cast<uint32_t>(archArr[1]),
                         static_cast<uint32_t>(archArr[2]));
        const bool emitXnackWait = passCtx.getAsmCapsConfig().enableXnackReplay;
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        // The plan's offsets predate the entry window hints: re-read them from this layout.
        std::vector<SwPrefetchNode> nodes = plan.nodes;
        for (SwPrefetchNode& n : nodes) {
            n.start = layout.layoutStart.at(n.entry);
            n.end = n.next != nullptr ? layout.layoutStart.at(n.next) : layout.totalLayoutBytes;
        }
        int64_t loopEnd = 0;
        for (const BasicBlock* bb : plan.mainLoopBlocks) {
            BasicBlock* b = const_cast<BasicBlock*>(bb);
            loopEnd = std::max(loopEnd, layout.layoutStart.at(b) + layout.blockLocalBytes.at(b));
        }
        std::unordered_map<const BasicBlock*, size_t> nodeOf;
        for (size_t i = 0; i < nodes.size(); ++i) nodeOf[nodes[i].entry] = i;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const SwPrefetchNode& node = nodes[i];
            std::vector<size_t> succs;
            for (BasicBlock& bb : func) {
                const int64_t s = layout.layoutStart.at(&bb);
                if (s < node.start || s >= node.end) continue;
                for (BasicBlock* succ : bb.getSuccessors()) {
                    auto it = nodeOf.find(succ);
                    if (it == nodeOf.end() || it->second == i) continue;
                    const SwPrefetchNode& to = nodes[it->second];
                    if (swPrefetchRelayFirstNode(to, loopEnd, layout)) continue;
                    if (std::find(succs.begin(), succs.end(), it->second) == succs.end())
                        succs.push_back(it->second);
                }
            }
            std::vector<std::pair<size_t, int>> parts;
            for (size_t j : succs) {
                const SwPrefetchNode& to = nodes[j];
                const int64_t lineStart = to.start / kICacheLineBytes * kICacheLineBytes;
                const int64_t head =
                    std::min(to.end, lineStart + (to.hasWmma ? kSwPrefetchPathHeadBytes
                                                             : kSwPrefetchPathHeadBytesNoWmma)) -
                    lineStart;
                if (head <= 0) continue;
                auto& hb = m_relayHeadBytes[to.entry];
                hb = std::max(hb, head);
                for (int k = 0; k * kSwPrefetchSpacingBytes < head; ++k) parts.push_back({j, k});
            }
            if (parts.empty()) continue;
            auto pfs = insertSwPrefetchInstPcRelAtBlockStart(
                *node.entry, static_cast<int>(parts.size()), archId, emitXnackWait);
            for (size_t k = 0; k < pfs.size(); ++k) {
                const SwPrefetchNode& to = nodes[parts[k].first];
                pfs[k]->addModifier<CommentData>(CommentData{
                    "relay head of " + to.entry->getLabel() + " part " +
                    std::to_string(parts[k].second)});
                m_relayPfs.push_back({pfs[k], to.entry, to.next, parts[k].second, 0});
            }
            if (m_debug)
                *m_debugStream << "[" << getName() << "] relay at \"" << node.entry->getLabel()
                               << "\": " << pfs.size() << " head prefetch(es) for "
                               << succs.size() << " successor node(s)\n";
        }
        for (RelayPf& pf : m_relayPfs) pf.headBytes = m_relayHeadBytes.at(pf.node);
    }

    void patchRelay(Function& func) {
        SwPrefetchRelPhase1Accum fl;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, fl, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        const auto start = [&](const BasicBlock* bb) {
            return fl.layoutStart.at(const_cast<BasicBlock*>(bb));
        };
        for (const RelayPf& pf : m_relayPfs) {
            const int64_t lineStart = start(pf.node) / kICacheLineBytes * kICacheLineBytes;
            const int64_t from = lineStart + pf.part * kSwPrefetchSpacingBytes;
            const int64_t nodeEnd = pf.next != nullptr ? start(pf.next) : fl.totalLayoutBytes;
            const int64_t end = std::min(nodeEnd, lineStart + pf.headBytes);
            const int64_t nextPc = fl.layoutGlobal.at(pf.inst) + getEffectiveBaseSizeInBytes(*pf.inst);
            setSwPrefetchInstPcRelOffset(*pf.inst, from - nextPc);
            setSwPrefetchInstPcRelLines(
                *pf.inst, std::clamp<int64_t>((end - from + kICacheLineBytes - 1) / kICacheLineBytes,
                                              1, kSwPrefetchSpacingBytes / kICacheLineBytes));
        }
    }

    /// The hints push the loop back, and an alignment ahead of it can move it further: once they
    /// are in, lengthen the last hint so the window still reaches the main loop end.
    void extendEntryWindowToLoopEnd(Function& func, const SwPrefetchNodePlan& plan,
                                    const std::vector<StinkyInstruction*>& hints) {
        if (hints.empty()) return;
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        int64_t loopEnd = 0;
        for (const BasicBlock* bb : plan.mainLoopBlocks) {
            BasicBlock* b = const_cast<BasicBlock*>(bb);
            loopEnd = std::max(loopEnd, layout.layoutStart.at(b) + layout.blockLocalBytes.at(b));
        }
        const int64_t need =
            std::min<int64_t>(m_entryWindowBytes, (loopEnd + kICacheLineBytes - 1) /
                                                      kICacheLineBytes * kICacheLineBytes);
        StinkyInstruction* last = hints.back();
        const int64_t lastStart = static_cast<int64_t>(hints.size() - 1) * kSwPrefetchSpacingBytes;
        const int64_t lines = std::clamp<int64_t>((need - lastStart) / kICacheLineBytes,
                                                  last->getSrcRegs()[2].getLiteralInt() + 1,
                                                  kSwPrefetchSpacingBytes / kICacheLineBytes);
        setSwPrefetchInstPcRelLines(*last, lines);
        m_fetchedEnd = lastStart + lines * kICacheLineBytes;
        if (m_debug && m_fetchedEnd < need)
            *m_debugStream << "[" << getName() << "] post-loop prefetch: entry window "
                           << m_fetchedEnd << " B short of the main loop end " << loopEnd << "\n";
    }

    /// Before Phase 1, so its layout already holds the bursts. Each node's burst is sized from the
    /// layout without bursts: one prefetch per 4 KiB of [max(fetched end, entry), node end).
    void planNodeBursts(Function& func, PassContext& passCtx, const SwPrefetchNodePlan& plan) {
        const auto& archArr = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId =
            getGfxArchID(static_cast<uint32_t>(archArr[0]), static_cast<uint32_t>(archArr[1]),
                         static_cast<uint32_t>(archArr[2]));
        const bool emitXnackWait = passCtx.getAsmCapsConfig().enableXnackReplay;
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        std::vector<BasicBlock*> order;
        std::unordered_map<const BasicBlock*, size_t> index;
        for (BasicBlock& bb : func) {
            index[&bb] = order.size();
            order.push_back(&bb);
        }
        for (size_t i = 0; i < plan.nodes.size(); ++i) {
            const SwPrefetchNode& node = plan.nodes[i];
            BasicBlock* entry = node.entry;
            const int64_t start = layout.layoutStart.at(entry);
            const int64_t headEnd =
                start / kICacheLineBytes * kICacheLineBytes + pathHeadBytes(entry);
            const int64_t first = std::max<int64_t>({m_fetchedEnd, start, headEnd});
            const int64_t last = i + 1 < plan.nodes.size()
                                     ? layout.layoutStart.at(plan.nodes[i + 1].entry)
                                     : layout.totalLayoutBytes;
            // Nothing past the line the entry sits in (or all fetched, or the path head prefetch
            // fetches the whole node): no burst, and no grid prefetch either.
            const bool wholeByHead = m_pathHead && m_pathHead->wholeNode.count(entry) != 0;
            if (wholeByHead ||
                last <= std::max({m_fetchedEnd, (start / kICacheLineBytes + 1) * kICacheLineBytes,
                                  headEnd})) {
                EntryBurst none;
                none.entry = entry;
                none.covered = node.covered;
                none.headBytes = pathHeadBytes(entry);
                m_entryBursts.push_back(std::move(none));
                continue;
            }
            const int n = static_cast<int>(std::min<int64_t>(
                kEntryBurstMaxPrefetches,
                (last - first + kEntryBurstSizingSlackBytes + kSwPrefetchSpacingBytes - 1) /
                    kSwPrefetchSpacingBytes));
            EntryBurst burst;
            leadRun(order, index, entry, node.next, burst);
            const int64_t runEnd = layout.layoutStart.at(burst.run.back()) +
                                   layout.blockLocalBytes.at(burst.run.back());
            burst.lead = runEnd + kICacheLineBytes > first + n * kSwPrefetchSpacingBytes;
            burst.entry = entry;
            burst.covered = node.covered;
            burst.next = node.next;
            burst.trim = node.wholeCovered;
            burst.headBytes = pathHeadBytes(entry);
            burst.prefetches =
                insertSwPrefetchInstPcRelAtBlockStart(*entry, n, archId, emitXnackWait);
            if (m_debug)
                *m_debugStream << "[" << getName() << "] node burst \"" << entry->getLabel()
                               << "\": " << burst.prefetches.size()
                               << " prefetches for layout bytes [" << first << ", " << last << "), "
                               << burst.covered.size() << " blocks covered\n";
            if (!burst.prefetches.empty()) m_entryBursts.push_back(std::move(burst));
        }
    }

    /// Phase 2, at a burst's entry block. Nothing goes in ahead of the burst (the entry is
    /// covered), so its prefetches sit at their Phase 1 address plus \p layoutShift. Prefetch k
    /// fetches the 4 KiB from S + k * 4 KiB, S = the first line past the burst (the line the burst
    /// runs in is already in the I$), or the end of what the entry window (or CP preload) fetches
    /// if that line is still inside it.
    void placeEntryBursts(const BasicBlock& bb, int64_t layoutShift) {
        for (EntryBurst& burst : m_entryBursts) {
            if (burst.entry != &bb) continue;
            if (burst.prefetches.empty()) {
                // A node inside its entry line: what runs after the entry is in that line.
                burst.windowEnd = std::max<int64_t>(
                    {m_fetchedEnd,
                     (m_byteOffsetBase + kICacheLineBytes) / kICacheLineBytes * kICacheLineBytes,
                     m_byteOffsetBase / kICacheLineBytes * kICacheLineBytes + burst.headBytes});
                continue;
            }
            const auto nextPc = [&](StinkyInstruction* prefetch) {
                return m_phase1.layoutGlobal.at(prefetch) + layoutShift +
                       getEffectiveBaseSizeInBytes(*prefetch);
            };
            // Both terms are non-negative: rounding up to a line is a divide.
            const int64_t windowStart =
                (std::max<int64_t>(
                     {m_fetchedEnd, nextPc(burst.prefetches.back()),
                      m_byteOffsetBase / kICacheLineBytes * kICacheLineBytes + burst.headBytes}) +
                 kICacheLineBytes - 1) /
                kICacheLineBytes * kICacheLineBytes;
            // A node with nothing inserted past its entry keeps its Phase 1 length: stop there.
            const int64_t nodeEnd = (burst.next != nullptr ? m_phase1.layoutStart.at(burst.next)
                                                           : m_phase1.totalLayoutBytes) +
                                    layoutShift;
            // No prefetch may start past the kernel's last line: an address past the code can be
            // unmapped, and the prefetch then faults. The burst is sized with slack, so its last
            // prefetch can land there; it fetches the last line instead (the instruction stays: the
            // layout is fixed). Inserts after this block only move the end later.
            const int64_t kernelLastLine =
                (m_phase1.totalLayoutBytes + layoutShift - 1) / kICacheLineBytes * kICacheLineBytes;
            for (size_t k = 0; k < burst.prefetches.size(); ++k) {
                const int64_t from =
                    windowStart + static_cast<int64_t>(k) * kSwPrefetchSpacingBytes;
                if (from > kernelLastLine) {
                    setSwPrefetchInstPcRelOffset(*burst.prefetches[k],
                                                 kernelLastLine - nextPc(burst.prefetches[k]));
                    setSwPrefetchInstPcRelLines(*burst.prefetches[k], 1);
                    if (m_debug)
                        *m_debugStream << "[" << getName() << "] entry burst at \"" << bb.getLabel()
                                       << "\": prefetch " << k << " would start at " << from
                                       << ", past the kernel's last line " << kernelLastLine
                                       << ": fetches that line\n";
                    continue;
                }
                setSwPrefetchInstPcRelOffset(*burst.prefetches[k],
                                             from - nextPc(burst.prefetches[k]));
                if (burst.trim)
                    setSwPrefetchInstPcRelLines(
                        *burst.prefetches[k],
                        std::clamp<int64_t>(
                            (nodeEnd - from + kICacheLineBytes - 1) / kICacheLineBytes, 1,
                            kSwPrefetchSpacingBytes / kICacheLineBytes));
            }
            burst.windowEnd = windowStart + static_cast<int64_t>(burst.prefetches.size()) *
                                                kSwPrefetchSpacingBytes;
            if (m_debug)
                *m_debugStream << "[" << getName() << "] entry burst at \"" << bb.getLabel()
                               << "\" fetches [" << windowStart << ", " << burst.windowEnd << ")\n";
        }
    }

    /// The longest layout run [entry, last] up to \p next in which every branch goes forward
    /// and stays inside: a wave that enters runs on to the last block. A block in it that no
    /// branch jumps over always runs.
    static void leadRun(const std::vector<BasicBlock*>& order,
                        const std::unordered_map<const BasicBlock*, size_t>& index,
                        BasicBlock* entry, const BasicBlock* next, EntryBurst& burst) {
        const size_t first = index.at(entry);
        size_t last = first;
        size_t reach = first;  // furthest successor of the blocks before k
        for (size_t k = first; k < order.size(); ++k) {
            if (k > first && (order[k] == next || reach < k)) break;
            if (reach <= k) last = k;
            bool forward = true;
            for (const BasicBlock* succ : order[k]->getSuccessors()) {
                const size_t to = index.at(succ);
                forward = forward && to > k;
                reach = std::max(reach, to);
            }
            if (!forward) break;
        }
        burst.run.assign(order.begin() + static_cast<std::ptrdiff_t>(first),
                         order.begin() + static_cast<std::ptrdiff_t>(last) + 1);
        for (size_t k = first; k <= last; ++k) {
            bool skipped = false;
            for (size_t u = first; u < k && !skipped; ++u)
                for (const BasicBlock* succ : order[u]->getSuccessors())
                    skipped = skipped || index.at(succ) > k;
            if (!skipped) burst.always.insert(order[k]);
        }
    }

    const EntryBurst* leadRunAt(const BasicBlock& bb) const {
        for (const EntryBurst& b : m_entryBursts)
            if (b.lead && !b.prefetches.empty() && b.windowEnd >= 0 && b.always.count(&bb) != 0)
                return &b;
        return nullptr;
    }

    /// Final layout, behind a lead burst: a grid prefetch fetches its own 4 KiB, so the wave
    /// waits a GL2 miss at every step. In the burst's run every grid prefetch (one not in
    /// \p before) at most kLeadBytes + 4 KiB behind what is fetched fetches the next 4 KiB
    /// instead: the burst starts the lead, each step keeps it. Offsets and lengths only, so no
    /// address moves.
    void leadGridAhead(Function& func, const std::unordered_set<const StinkyInstruction*>& before) {
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        const auto nextPc = [&](const StinkyInstruction* p) {
            return layout.layoutGlobal.at(const_cast<StinkyInstruction*>(p)) +
                   getEffectiveBaseSizeInBytes(*p);
        };
        const auto fetched = [&](const StinkyInstruction* p) {
            const std::vector<StinkyRegister>& src = p->getSrcRegs();
            const int64_t from = nextPc(p) + src.at(0).getLiteralInt();
            return std::pair<int64_t, int64_t>{
                from, from / kICacheLineBytes * kICacheLineBytes +
                          (src.at(2).getLiteralInt() + 1) * kICacheLineBytes};
        };
        for (const EntryBurst& burst : m_entryBursts) {
            if (!burst.lead || burst.prefetches.empty()) continue;
            const std::vector<BasicBlock*>& run = burst.run;
            const int64_t runEnd =
                layout.layoutStart.at(run.back()) + layout.blockLocalBytes.at(run.back());
            int64_t frontier = 0;
            for (const StinkyInstruction* p : burst.prefetches)
                frontier = std::max(frontier, fetched(p).second);
            int retargeted = 0;
            for (BasicBlock* bb : run)
                for (IRBase& node : *bb) {
                    if (burst.always.count(bb) == 0) break;
                    auto* p = dyn_cast<StinkyInstruction>(&node);
                    if (p == nullptr || p->getUnifiedOpcode() != GFX::s_prefetch_inst_pc_rel ||
                        before.count(p) != 0)
                        continue;
                    if (frontier >= runEnd) break;
                    if (frontier - fetched(p).first >
                        kLeadBytes + kSwPrefetchSpacingBytes + kICacheLineBytes)
                        continue;
                    const int64_t lines = std::min<int64_t>(
                        kSwPrefetchSpacingBytes / kICacheLineBytes,
                        (runEnd - frontier + kICacheLineBytes - 1) / kICacheLineBytes);
                    setSwPrefetchInstPcRelOffset(*p, frontier - nextPc(p));
                    setSwPrefetchInstPcRelLines(*p, lines);
                    frontier += lines * kICacheLineBytes;
                    ++retargeted;
                }
            if (m_debug)
                *m_debugStream << "[" << getName() << "] lead grid behind \""
                               << burst.entry->getLabel() << "\": " << run.size() << " block(s) to "
                               << runEnd << ", " << retargeted
                               << " grid prefetch(es) fetch ahead\n";
        }
    }

    /// True when a placed burst reaches \p bb and fetches all of it (\p blockEndGlobal is final:
    /// a covered block gets no insert).
    bool coveredByEntryBurst(const BasicBlock& bb, int64_t blockEndGlobal) const {
        for (const EntryBurst& burst : m_entryBursts)
            if (burst.windowEnd >= 0 && burst.covered.count(&bb) != 0 &&
                blockEndGlobal <= burst.windowEnd)
                return true;
        return false;
    }

    bool m_postLoop = false;
    SwPrefetchPathHeadAnchor m_pathHeadAnchor = SwPrefetchPathHeadAnchor::Off;
    const StinkyAsmModule* m_module = nullptr;
    std::optional<SwPrefetchPathHead> m_pathHead;
    /// One past the bytes fetched before the grid starts: P(0), or the post-loop prefetch entry
    /// window.
    int64_t m_fetchedEnd = kSwPrefetchFirstGlobalByte;
    std::vector<EntryBurst> m_entryBursts;

    SwPrefetchRelPhase1Accum m_phase1;
    int64_t m_totalCycles = 0;
    int m_totalInstructionCount = 0;
    int64_t m_totalBytes = 0;
    int m_totalPrefetchInserted = 0;
    int64_t m_byteOffsetBase = 0;
    std::vector<Loop> m_loops;
    std::unordered_map<std::string, int64_t> m_labelByteOffset;
    std::unordered_map<std::string, int64_t> m_asmSetSymbols;
    bool m_debug = false;
    bool m_skipSwPrefetchInNaturalLoopBodies = false;
    /// Default true: `P_bb(localK) = A(bb) + localK×4096` with `A` from phase 1.
    bool m_usePerBbAnchorPrefetchGrid = true;
    int64_t m_entryWindowBytes = 0;
    std::string m_debugOutputPath;
    std::ofstream m_debugFile;
    std::ostream* m_debugStream = &std::cerr;
};

char SwInstructionPrefetchRelDynamicPass::ID = 0;

std::unique_ptr<Pass> createSwInstructionPrefetchRelDynamicPass(const std::string& debugOutputPath,
                                                                bool usePerBbAnchorPrefetchGrid,
                                                                int entryWindowBytes,
                                                                bool postLoop) {
    auto p = std::make_unique<SwInstructionPrefetchRelDynamicPass>();
    p->setUsePerBbAnchorPrefetchGrid(usePerBbAnchorPrefetchGrid);
    p->setEntryWindowBytes(entryWindowBytes);
    p->setPostLoop(postLoop);
    p->setDebugOutputPath(debugOutputPath);
    if (!debugOutputPath.empty()) p->setDebug(true);
    return p;
}

std::unique_ptr<Pass> createSwInstructionPrefetchRelDynamicPass(StinkyAsmModule& module,
                                                                bool usePerBbAnchorPrefetchGrid) {
    auto p = std::make_unique<SwInstructionPrefetchRelDynamicPass>();
    p->setUsePerBbAnchorPrefetchGrid(usePerBbAnchorPrefetchGrid);
    p->setEntryWindowBytes(module.getModuleOptions().SwInstructionPrefetchEntryWindowBytes);
    p->setPostLoop(module.getModuleOptions().SwPrefetchPostLoop);
    p->setPathHead(static_cast<SwPrefetchPathHeadAnchor>(
        std::clamp(module.getModuleOptions().SwPrefetchPathHead, 0, 2)));
    p->setModule(&module);
    if (!module.getOutputDir().empty()) {
        const std::string costBasename =
            module.getOutputName().empty() ? module.getName() : module.getOutputName();
        std::filesystem::path dir = std::filesystem::path(module.getOutputDir()) / costBasename;
        std::filesystem::create_directories(dir);
        constexpr const char* kSwPrefetchDynamicPassDumpLeaf =
            "sw_inst_prefetch_rel_dynamic_pass.txt";
        const std::string path = (dir / kSwPrefetchDynamicPassDumpLeaf).string();
        p->setDebugOutputPath(path);
        p->setDebug(true);
    }
    return p;
}

}  // namespace stinkytofu
