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
        if (m_leadOnly) {
            // No grid: lead prefetches went in before Phase 1 (planLeadPrefetches).
        } else if (m_usePerBbAnchorPrefetchGrid) {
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
        m_fetchedEnd = kSwPrefetchFirstGlobalByte;
        int64_t entryWindow = m_entryWindowBytes;
        SwPrefetchNodePlan nodePlan;
        if (m_postLoop && m_entryWindowBytes > 0) {
            SwPrefetchRelPhase1Accum before;
            computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, before, nullptr, getName(),
                                            m_usePerBbAnchorPrefetchGrid);
            // A kernel inside P(0) is all in the entry window already.
            if (before.totalLayoutBytes > kSwPrefetchFirstGlobalByte)
                nodePlan = findSwPrefetchNodes(func, before, m_leadOnly);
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
                                   << " blocks covered, " << node.certain.size() << " certain\n";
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

        if (!nodePlan.nodes.empty()) planNodeBursts(func, passCtx, nodePlan);
        if (m_leadOnly && !nodePlan.nodes.empty()) planLeadPrefetches(func, passCtx);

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
        if (m_leadOnly) {
            placeLeadPrefetches(func);
        } else {
            if (std::any_of(m_entryBursts.begin(), m_entryBursts.end(),
                            [](const EntryBurst& b) { return b.lead; }))
                leadGridAhead(func, before);
            if (!nodePlan.nodes.empty()) trimGridAtNodeEnds(func, nodePlan, before);
        }

        if (m_pathHead) {
            SwPrefetchRelPhase1Accum finalLayout;
            computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, finalLayout, nullptr, getName(),
                                            m_usePerBbAnchorPrefetchGrid);
            patchSwPrefetchPathHead(*m_pathHead, finalLayout);
        }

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

    /// No per-BB grid anywhere: past each node's burst, lead prefetches (planLeadPrefetches).
    void setLeadOnly(bool enable) {
        m_leadOnly = enable;
    }

    /// The module whose PLSIN group tags the path head prefetch reads (may be null).
    void setModule(const StinkyAsmModule* module) {
        m_module = module;
    }

   private:
    /// 12 KiB. A node longer than that runs on behind a lead grid (leadGridAhead): a bigger burst
    /// lands all at once and evicts the node's own head, which the path head prefetch fetched.
    static constexpr int kEntryBurstMaxPrefetches = 3;
    /// Sizing only: the burst and earlier bursts push the range back a little. What a burst
    /// covers is decided in Phase 2 from final addresses, so a short burst only leaves the grid.
    static constexpr int64_t kEntryBurstSizingSlackBytes = 256;
    static constexpr int64_t kICacheLineBytes = 128;
    static constexpr int64_t kSwPrefetchHintBytes = 8;
    /// How far ahead a lead grid prefetch fetches: a GL2 miss (~1450 cyc) at ~25 cyc per 128 B
    /// line the wave runs is about 7 KiB of code.
    static constexpr int64_t kLeadBytes = 8192;
    /// Sizing only: a lead prefetch, with room for an s_wait_xcnt ahead of it.
    static constexpr int64_t kLeadPrefetchBytes = 12;
    /// s_getpc_b64 and the instructions after it that build an address from the PC it records
    /// (the grid's forward window).
    static constexpr unsigned kGetpcChainInsts = 4;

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
        /// Lead-only: the prefetches past the burst, in layout order (planLeadPrefetches).
        std::vector<StinkyInstruction*> ahead;
        /// Lead-only: the blocks every wave that enters the node runs (SwPrefetchNode::certain);
        /// the burst and the lead prefetches stop at the end of the one that ends last.
        std::unordered_set<const BasicBlock*> certain;
        const BasicBlock* certainLast = nullptr;
        /// Lead-only: the node the last certain block jumps to (an s_branch, or an s_setpc_b64
        /// to a label), and the prefetch kLeadBytes ahead of the jump that fetches its first
        /// certain bytes (up to 4 KiB; placeLeadPrefetches).
        BasicBlock* jumpTo = nullptr;
        StinkyInstruction* jumpAhead = nullptr;
    };

    /// Where a node's burst and lead prefetches stop in \p layout: the node end, or lead-only the
    /// end of its last certain block.
    int64_t fetchEnd(const EntryBurst& burst, const SwPrefetchRelPhase1Accum& layout) const {
        if (m_leadOnly && burst.certainLast != nullptr) {
            auto* bb = const_cast<BasicBlock*>(burst.certainLast);
            return layout.layoutStart.at(bb) + layout.blockLocalBytes.at(bb);
        }
        return burst.next != nullptr ? layout.layoutStart.at(burst.next) : layout.totalLayoutBytes;
    }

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
        if (!m_pathHead) return 0;
        auto it = m_pathHead->headBytes.find(entry);
        return it == m_pathHead->headBytes.end() ? 0 : it->second;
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
    /// layout without bursts: one prefetch per 4 KiB of [max(fetched end, entry), node end);
    /// lead-only up to the end of the node's last certain block instead, and the last prefetch
    /// stops there.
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
            EntryBurst burst;
            burst.entry = entry;
            burst.covered = node.covered;
            burst.next = node.next;
            burst.headBytes = pathHeadBytes(entry);
            if (m_leadOnly) {
                burst.certain.insert(node.certain.begin(), node.certain.end());
                for (const BasicBlock* bb : node.certain) {
                    auto* b = const_cast<BasicBlock*>(bb);
                    auto* l = const_cast<BasicBlock*>(burst.certainLast);
                    if (l == nullptr || layout.layoutStart.at(b) + layout.blockLocalBytes.at(b) >
                                            layout.layoutStart.at(l) + layout.blockLocalBytes.at(l))
                        burst.certainLast = bb;
                }
            }
            const int64_t last = fetchEnd(burst, layout);
            // Nothing past the line the entry sits in (or all fetched, or the path head prefetch
            // fetches the whole node): no burst, and no grid prefetch either.
            const bool wholeByHead = m_pathHead && m_pathHead->wholeNode.count(entry) != 0;
            if (wholeByHead ||
                last <= std::max({m_fetchedEnd, (start / kICacheLineBytes + 1) * kICacheLineBytes,
                                  headEnd})) {
                m_entryBursts.push_back(std::move(burst));
                continue;
            }
            const int n = static_cast<int>(std::min<int64_t>(
                kEntryBurstMaxPrefetches,
                (last - first + kEntryBurstSizingSlackBytes + kSwPrefetchSpacingBytes - 1) /
                    kSwPrefetchSpacingBytes));
            leadRun(order, index, entry, node.next, burst);
            const int64_t runEnd = layout.layoutStart.at(burst.run.back()) +
                                   layout.blockLocalBytes.at(burst.run.back());
            burst.lead =
                !m_leadOnly && runEnd + kICacheLineBytes > first + n * kSwPrefetchSpacingBytes;
            burst.trim = m_leadOnly || node.wholeCovered;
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
            // A node with nothing inserted past its entry keeps its Phase 1 length: stop there
            // (lead-only: at the end of its last certain block; the lead prefetches in between
            // went in before Phase 1).
            const int64_t nodeEnd = fetchEnd(burst, m_phase1) + layoutShift;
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
                if (m_leadOnly && from >= nodeEnd) {
                    // Sized with slack past the certain code: fetch its last line again, nothing
                    // a wave may skip.
                    setSwPrefetchInstPcRelOffset(
                        *burst.prefetches[k], (nodeEnd - 1) / kICacheLineBytes * kICacheLineBytes -
                                                  nextPc(burst.prefetches[k]));
                    setSwPrefetchInstPcRelLines(*burst.prefetches[k], 1);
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

    /// Final layout: a grid prefetch (one not in \p before) in a node fetches up to the node end
    /// and no further. The code past it is another node, which a wave here does not run next: its
    /// head is the path head prefetch's, and its own entry burst fetches the rest. When the node
    /// jumps or falls through into the next node, the grid keeps its length. Lengths only, so no
    /// address moves.
    void trimGridAtNodeEnds(Function& func, const SwPrefetchNodePlan& plan,
                            const std::unordered_set<const StinkyInstruction*>& before) {
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        int trimmed = 0;
        for (const SwPrefetchNode& node : plan.nodes) {
            if (node.next == nullptr) continue;  // the kernel end: placeEntryBursts' last-line rule
            const int64_t start = layout.layoutStart.at(node.entry);
            const int64_t end = layout.layoutStart.at(node.next);
            std::vector<BasicBlock*> blocks;
            bool runsOn = false;
            for (BasicBlock& bb : func) {
                const int64_t at = layout.layoutStart.at(&bb);
                if (at < start || at >= end) continue;
                blocks.push_back(&bb);
                for (const BasicBlock* succ : bb.getSuccessors())
                    runsOn = runsOn || succ == node.next;
            }
            if (runsOn) continue;
            for (BasicBlock* bb : blocks)
                for (IRBase& n : *bb) {
                    auto* p = dyn_cast<StinkyInstruction>(&n);
                    if (p == nullptr || p->getUnifiedOpcode() != GFX::s_prefetch_inst_pc_rel ||
                        before.count(p) != 0)
                        continue;
                    const std::vector<StinkyRegister>& src = p->getSrcRegs();
                    const int64_t from = layout.layoutGlobal.at(p) +
                                         getEffectiveBaseSizeInBytes(*p) +
                                         src.at(0).getLiteralInt();
                    const int64_t lines = src.at(2).getLiteralInt() + 1;
                    const int64_t fromLine = from / kICacheLineBytes * kICacheLineBytes;
                    if (from >= end || fromLine + lines * kICacheLineBytes <= end) continue;
                    const int64_t keep = (end - fromLine + kICacheLineBytes - 1) / kICacheLineBytes;
                    setSwPrefetchInstPcRelLines(*p, keep);
                    ++trimmed;
                    if (m_debug)
                        *m_debugStream << "[" << getName() << "] grid prefetch in \""
                                       << bb->getLabel() << "\" fetches from " << from << ": "
                                       << lines << " -> " << keep << " lines, node \""
                                       << node.entry->getLabel() << "\" ends at " << end << "\n";
                }
        }
        if (m_debug)
            *m_debugStream << "[" << getName() << "] " << trimmed
                           << " grid prefetch(es) stop at their node end\n";
    }

    /// Lead-only, after the bursts and before Phase 1 (which inserts nothing in this mode, so the
    /// layout here is final up to these prefetches). A node that runs on past what its burst
    /// fetches (from W) gets one prefetch per 4 KiB up to the end of its last certain block:
    /// prefetch k fetches the 4 KiB from W + k * 4 KiB and goes kLeadBytes + 4 KiB ahead of it, at
    /// the last instruction up to there in a certain block (one every wave that enters the node
    /// runs: what it fetches runs after it); a loop that starts in the node holds none (the
    /// prefetches before it fetch its body once). With no such instruction between
    /// the previous prefetch and that point, it goes right after the previous one. Offsets and
    /// lengths come from the final layout (placeLeadPrefetches).
    void planLeadPrefetches(Function& func, PassContext& passCtx) {
        const auto& archArr = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId =
            getGfxArchID(static_cast<uint32_t>(archArr[0]), static_cast<uint32_t>(archArr[1]),
                         static_cast<uint32_t>(archArr[2]));
        const bool emitXnackWait = passCtx.getAsmCapsConfig().enableXnackReplay;
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        const std::vector<Loop> loops = detectLoops(func);
        std::vector<BasicBlock*> order;
        std::unordered_map<const BasicBlock*, size_t> index;
        for (BasicBlock& bb : func) {
            index[&bb] = order.size();
            order.push_back(&bb);
        }
        const auto roundUp = [](int64_t b) {
            return (b + kICacheLineBytes - 1) / kICacheLineBytes * kICacheLineBytes;
        };
        std::unordered_map<const BasicBlock*, const EntryBurst*> byEntry;
        for (const EntryBurst& burst : m_entryBursts) byEntry[burst.entry] = &burst;
        for (EntryBurst& burst : m_entryBursts) {
            if (burst.prefetches.empty()) continue;
            const int64_t start = layout.layoutStart.at(burst.entry);
            const int64_t end = fetchEnd(burst, layout);
            const StinkyInstruction* last = burst.prefetches.back();
            const int64_t pastBurst = layout.layoutGlobal.at(const_cast<StinkyInstruction*>(last)) +
                                      getEffectiveBaseSizeInBytes(*last);
            // placeEntryBursts' reach, from this layout.
            const int64_t reach =
                roundUp(std::max<int64_t>(
                    {m_fetchedEnd, pastBurst,
                     start / kICacheLineBytes * kICacheLineBytes + burst.headBytes})) +
                static_cast<int64_t>(burst.prefetches.size()) * kSwPrefetchSpacingBytes;
            if (reach >= end) continue;
            // Each prefetch pushes the node end back by its own bytes.
            int count = 0;
            while (reach + count * kSwPrefetchSpacingBytes < end + count * kLeadPrefetchBytes)
                ++count;

            const auto [first, lastIdx] = nodeBlocks(burst, order, index, layout);
            std::unordered_set<const BasicBlock*> inLoop;
            for (const Loop& loop : loops) {
                auto h = index.find(loop.headerBB);
                if (h == index.end() || h->second < first || h->second > lastIdx) continue;
                for (const BasicBlock* b : loop.bodyBBs) inLoop.insert(b);
            }
            struct Spot {
                BasicBlock* bb;
                IRList::iterator it;
                int64_t pc;
            };
            std::vector<Spot> spots;
            for (size_t k = first; k <= lastIdx; ++k) {
                BasicBlock* bb = order[k];
                if (burst.certain.count(bb) == 0 || burst.covered.count(bb) == 0 ||
                    inLoop.count(bb) != 0)
                    continue;
                // Not inside an s_getpc_b64 chain: the prefetch would move the PC it records.
                unsigned chain = 0;
                for (auto it = bb->begin(); it != bb->end(); ++it) {
                    auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                    if (inst == nullptr || isPseudoInst(inst)) continue;
                    const bool inChain = chain > 0;
                    if (chain > 0) --chain;
                    if (inst->getUnifiedOpcode() == GFX::s_getpc_b64) chain = kGetpcChainInsts;
                    if (inChain) continue;
                    const int64_t pc = layout.layoutGlobal.at(inst);
                    if (pc >= pastBurst) spots.push_back({bb, it, pc});
                }
            }
            if (spots.empty()) {
                if (m_debug)
                    *m_debugStream << "[" << getName() << "] lead in \"" << burst.entry->getLabel()
                                   << "\": no certain block past the burst, [" << reach << ", "
                                   << end << ") is not fetched ahead\n";
                continue;
            }
            size_t pick = 0;
            int late = 0;
            for (int k = 0; k < count; ++k) {
                const int64_t want = reach + static_cast<int64_t>(k) * kSwPrefetchSpacingBytes -
                                     kLeadBytes - kSwPrefetchSpacingBytes;
                while (pick + 1 < spots.size() && spots[pick + 1].pc <= want) ++pick;
                if (spots[pick].pc > want) ++late;
                if (StinkyInstruction* p = insertSwPrefetchInstPcRelBeforeInst(
                        *spots[pick].bb, spots[pick].it, archId, emitXnackWait))
                    burst.ahead.push_back(p);
            }
            if (m_debug)
                *m_debugStream << "[" << getName() << "] lead in \"" << burst.entry->getLabel()
                               << "\": " << burst.ahead.size() << " prefetch(es) for layout bytes ["
                               << reach << ", " << end << "), " << late
                               << " later than kLeadBytes + 4 KiB ahead\n";
        }
        // After the lead prefetches: the spots skip the prefetches inserted since the layout.
        for (EntryBurst& burst : m_entryBursts)
            planJumpAhead(burst, byEntry, order, index, loops, layout, archId, emitXnackWait);
    }

    /// Lead-only: the node's blocks in layout order, from its entry up to the next node.
    static std::pair<size_t, size_t> nodeBlocks(
        const EntryBurst& burst, const std::vector<BasicBlock*>& order,
        const std::unordered_map<const BasicBlock*, size_t>& index,
        const SwPrefetchRelPhase1Accum& layout) {
        const int64_t nodeEnd =
            burst.next != nullptr ? layout.layoutStart.at(burst.next) : layout.totalLayoutBytes;
        const size_t first = index.at(burst.entry);
        size_t lastIdx = first;
        while (lastIdx + 1 < order.size() && order[lastIdx + 1] != burst.next &&
               layout.layoutStart.at(order[lastIdx + 1]) < nodeEnd)
            ++lastIdx;
        return {first, lastIdx};
    }

    /// Lead-only: when the node's last certain block ends in a jump to another node's entry (an
    /// s_branch, or an s_setpc_b64 whose one successor is that entry: a far jump through
    /// s_getpc_b64), one prefetch kLeadBytes ahead of the jump, in a certain block of the node,
    /// fetches that node's first certain bytes. The node's own burst and lead prefetches stop at
    /// its end, and the target's entry burst runs only once the jump is taken: a line the path
    /// head prefetch fetched at the kernel start can be gone by then.
    void planJumpAhead(EntryBurst& burst,
                       const std::unordered_map<const BasicBlock*, const EntryBurst*>& byEntry,
                       const std::vector<BasicBlock*>& order,
                       const std::unordered_map<const BasicBlock*, size_t>& index,
                       const std::vector<Loop>& loops, const SwPrefetchRelPhase1Accum& layout,
                       GfxArchID archId, bool emitXnackWait) {
        if (burst.certainLast == nullptr) return;
        auto* lastBb = const_cast<BasicBlock*>(burst.certainLast);
        if (lastBb->getSuccessors().size() != 1) return;
        BasicBlock* to = lastBb->getSuccessors().front();
        auto target = byEntry.find(to);
        if (target == byEntry.end() || target->second == &burst) return;
        StinkyInstruction* jump = nullptr;
        for (auto it = lastBb->begin(); it != lastBb->end(); ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                inst != nullptr && !isPseudoInst(inst))
                jump = inst;
        if (jump == nullptr || (jump->getUnifiedOpcode() != GFX::s_branch &&
                                jump->getUnifiedOpcode() != GFX::s_setpc_b64))
            return;
        // The target's first line already among what this node fetches (or right behind it).
        const int64_t toLine = layout.layoutStart.at(to) / kICacheLineBytes * kICacheLineBytes;
        const int64_t end = fetchEnd(burst, layout);
        if (toLine < (end + kICacheLineBytes - 1) / kICacheLineBytes * kICacheLineBytes &&
            toLine >= layout.layoutStart.at(burst.entry))
            return;
        const auto [first, lastIdx] = nodeBlocks(burst, order, index, layout);
        std::unordered_set<const BasicBlock*> inLoop;
        for (const Loop& loop : loops) {
            auto h = index.find(loop.headerBB);
            if (h == index.end() || h->second < first || h->second > lastIdx) continue;
            for (const BasicBlock* b : loop.bodyBBs) inLoop.insert(b);
        }
        const int64_t pastBurst = burst.prefetches.empty()
                                      ? layout.layoutStart.at(burst.entry)
                                      : layout.layoutGlobal.at(burst.prefetches.back()) +
                                            getEffectiveBaseSizeInBytes(*burst.prefetches.back());
        const int64_t want = layout.layoutGlobal.at(jump) - kLeadBytes;
        BasicBlock* spotBb = nullptr;
        IRList::iterator spotIt;
        int64_t spotPc = -1;
        bool late = false;
        for (size_t k = first; k <= lastIdx; ++k) {
            BasicBlock* bb = order[k];
            if (burst.certain.count(bb) == 0 || inLoop.count(bb) != 0) continue;
            unsigned chain = 0;
            for (auto it = bb->begin(); it != bb->end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr || isPseudoInst(inst)) continue;
                const bool inChain = chain > 0;
                if (chain > 0) --chain;
                if (inst->getUnifiedOpcode() == GFX::s_getpc_b64) chain = kGetpcChainInsts;
                auto at = layout.layoutGlobal.find(inst);
                if (inChain || inst == jump || at == layout.layoutGlobal.end()) continue;
                const int64_t pc = at->second;
                if (pc < pastBurst) continue;
                // The last spot at or before want; the first one when none is that early.
                if (spotPc < 0 || pc <= want) {
                    late = pc > want;
                    spotBb = bb;
                    spotIt = it;
                    spotPc = pc;
                }
            }
        }
        if (spotBb == nullptr) {
            if (m_debug)
                *m_debugStream << "[" << getName() << "] jump ahead in \""
                               << burst.entry->getLabel() << "\": no certain spot, \""
                               << to->getLabel() << "\" not fetched\n";
            return;
        }
        // Under a line ahead of the jump: about 25 cycles of code (kLeadBytes' rate), against a
        // ~270-cycle fetch even when the line is in GL2.
        if (layout.layoutGlobal.at(jump) - spotPc < kICacheLineBytes) {
            if (m_debug)
                *m_debugStream << "[" << getName() << "] jump ahead in \""
                               << burst.entry->getLabel() << "\": the last spot is "
                               << (layout.layoutGlobal.at(jump) - spotPc)
                               << " B before the jump, \"" << to->getLabel() << "\" not fetched\n";
            return;
        }
        burst.jumpTo = to;
        burst.jumpAhead =
            insertSwPrefetchInstPcRelBeforeInst(*spotBb, spotIt, archId, emitXnackWait);
        if (m_debug)
            *m_debugStream << "[" << getName() << "] jump ahead in \"" << burst.entry->getLabel()
                           << "\": "
                           << (jump->getUnifiedOpcode() == GFX::s_branch ? "s_branch"
                                                                         : "s_setpc_b64")
                           << " to \"" << to->getLabel() << "\", "
                           << (layout.layoutGlobal.at(jump) - spotPc) << " B before the jump"
                           << (late ? " (later than kLeadBytes)" : "") << "\n";
    }

    /// Lead-only, final layout: each lead prefetch fetches from where the burst and the lead
    /// prefetches before it stop (never the line it sits in), up to 4 KiB, to the end of the node's
    /// last certain block. One with nothing left fetches that block's last line.
    void placeLeadPrefetches(Function& func) {
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        const int64_t kernelLastLine =
            (layout.totalLayoutBytes - 1) / kICacheLineBytes * kICacheLineBytes;
        std::unordered_map<const BasicBlock*, const EntryBurst*> byEntry;
        for (const EntryBurst& burst : m_entryBursts) byEntry[burst.entry] = &burst;
        for (const EntryBurst& burst : m_entryBursts) {
            if (burst.jumpAhead != nullptr) {
                StinkyInstruction* p = burst.jumpAhead;
                const int64_t nextPc = layout.layoutGlobal.at(p) + getEffectiveBaseSizeInBytes(*p);
                const int64_t from =
                    layout.layoutStart.at(burst.jumpTo) / kICacheLineBytes * kICacheLineBytes;
                const int64_t to = std::max(from + kICacheLineBytes,
                                            std::min(fetchEnd(*byEntry.at(burst.jumpTo), layout),
                                                     from + kSwPrefetchSpacingBytes));
                setSwPrefetchInstPcRelOffset(*p, from - nextPc);
                setSwPrefetchInstPcRelLines(
                    *p, std::min<int64_t>(kSwPrefetchSpacingBytes / kICacheLineBytes,
                                          (to - from + kICacheLineBytes - 1) / kICacheLineBytes));
            }
            if (burst.ahead.empty()) continue;
            const int64_t end = fetchEnd(burst, layout);
            const int64_t endLine = (end - 1) / kICacheLineBytes * kICacheLineBytes;
            int64_t frontier = burst.windowEnd;
            int idle = 0;
            for (StinkyInstruction* p : burst.ahead) {
                const int64_t nextPc = layout.layoutGlobal.at(p) + getEffectiveBaseSizeInBytes(*p);
                const int64_t ownEnd =
                    (nextPc + kICacheLineBytes - 1) / kICacheLineBytes * kICacheLineBytes;
                int64_t from = std::max(frontier, ownEnd);
                int64_t lines = 1;
                if (from >= end) {
                    from = std::min(std::max(ownEnd, endLine), kernelLastLine);
                    ++idle;
                } else {
                    lines =
                        std::min<int64_t>(kSwPrefetchSpacingBytes / kICacheLineBytes,
                                          (end - from + kICacheLineBytes - 1) / kICacheLineBytes);
                    frontier = from + lines * kICacheLineBytes;
                }
                setSwPrefetchInstPcRelOffset(*p, from - nextPc);
                setSwPrefetchInstPcRelLines(*p, lines);
            }
            if (m_debug)
                *m_debugStream << "[" << getName() << "] lead behind \"" << burst.entry->getLabel()
                               << "\": " << burst.ahead.size() << " prefetch(es) fetch ["
                               << burst.windowEnd << ", " << frontier << "), fetch end " << end
                               << (idle > 0 ? ", " + std::to_string(idle) + " with nothing left"
                                            : std::string())
                               << "\n";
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
    bool m_leadOnly = false;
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
                                                                int entryWindowBytes, bool postLoop,
                                                                bool leadOnly) {
    auto p = std::make_unique<SwInstructionPrefetchRelDynamicPass>();
    p->setUsePerBbAnchorPrefetchGrid(usePerBbAnchorPrefetchGrid);
    p->setEntryWindowBytes(entryWindowBytes);
    p->setPostLoop(postLoop || leadOnly);
    p->setLeadOnly(leadOnly);
    p->setDebugOutputPath(debugOutputPath);
    if (!debugOutputPath.empty()) p->setDebug(true);
    return p;
}

std::unique_ptr<Pass> createSwInstructionPrefetchRelDynamicPass(StinkyAsmModule& module,
                                                                bool usePerBbAnchorPrefetchGrid) {
    auto p = std::make_unique<SwInstructionPrefetchRelDynamicPass>();
    p->setUsePerBbAnchorPrefetchGrid(usePerBbAnchorPrefetchGrid);
    p->setEntryWindowBytes(module.getModuleOptions().SwInstructionPrefetchEntryWindowBytes);
    p->setPostLoop(module.getModuleOptions().SwPrefetchPostLoop ||
                   module.getModuleOptions().SwPrefetchLeadOnly);
    p->setLeadOnly(module.getModuleOptions().SwPrefetchLeadOnly);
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
