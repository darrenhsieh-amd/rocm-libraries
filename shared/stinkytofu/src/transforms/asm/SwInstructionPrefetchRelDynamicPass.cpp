// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/SwInstructionPrefetchRelDynamicPass.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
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
        const bool allowIns =
            (!m_skipSwPrefetchInNaturalLoopBodies || (findLoopForBB(m_loops, &bb) == nullptr)) &&
            !coveredByEntryBurst(bb, blockGlobalStart + m_phase1.blockLocalBytes.at(bp));
        // XNACK replay is what the drain before a prefetch in an open replay group guards against;
        // where the driver has it off there is nothing to replay and nothing to pay for.
        const bool emitXnackWait = passCtx.getAsmCapsConfig().enableXnackReplay;
        int inserted = 0;
        if (m_usePerBbAnchorPrefetchGrid) {
            // Real first post-CP byte from Phase 1 (honors alignment gaps), shifted from pre-insert
            // layout into Phase 2's post-insert coordinates so the per-BB grid stays
            // aligned with this BB's actual emitted offsets.
            const int64_t firstPostCp = m_phase1.firstPostCpLayoutByte.at(bp);
            const int64_t anchor = firstPostCp == kSwPrefetchNoPerBbGridAnchor
                                       ? kSwPrefetchNoPerBbGridAnchor
                                       : firstPostCp + layoutShift;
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
        const int entryInserted =
            insertSwPrefetchEntryWindow(func, archId, m_entryWindowBytes, &m_asmSetSymbols,
                                        passCtx.getAsmCapsConfig().enableXnackReplay,
                                        m_debug ? m_debugStream : nullptr, getName());
        if (m_debug && m_entryWindowBytes > 0)
            *m_debugStream << "[" << getName() << "] entry window " << m_entryWindowBytes
                           << " B: inserted " << entryInserted << " hint(s)\n";

        m_entryBursts.clear();
        if (!m_entryLabels.empty()) planEntryBursts(func, passCtx);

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

        for (BasicBlock& bb : func) runOnBasicBlock(bb, passCtx);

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

    /// Entry bursts: the code from an entry label up to its end label runs once, straight through,
    /// after the path into it is decided (e.g. a PostLoopStoreInNll block). The entry block gets
    /// one prefetch per 4 KiB of that code past the CP window, so the rest arrives while the entry
    /// runs instead of when the wave reaches it. A block the CFG reaches from the entry before the
    /// end, and which the burst fetches in full, gets no grid prefetch of its own; any other block
    /// keeps the grid. Both lists are comma separated and pair up in order; empty = off.
    void setEntryBursts(std::string entryLabels, std::string endLabels) {
        m_entryLabels = std::move(entryLabels);
        m_endLabels = std::move(endLabels);
    }

   private:
    /// 32 KiB: what the CP window preloads, so a burst plus that window fit the 64 KiB I$.
    static constexpr int kEntryBurstMaxPrefetches = 8;
    /// Sizing only: the burst and earlier bursts push the range back a little. What a burst
    /// covers is decided in Phase 2 from final addresses, so a short burst only leaves the grid.
    static constexpr int64_t kEntryBurstSizingSlackBytes = 256;
    static constexpr int64_t kICacheLineBytes = 128;

    struct EntryBurst {
        BasicBlock* entry = nullptr;
        std::vector<StinkyInstruction*> prefetches;
        std::unordered_set<const BasicBlock*> reachable;  // from the entry, the end block excluded
        int64_t windowEnd = -1;  // one past the fetched bytes; set when Phase 2 lays out the entry
    };

    static BasicBlock* findBlockByLabel(Function& func, const std::string& label) {
        for (BasicBlock& bb : func)
            if (bb.getLabel() == label) return &bb;
        return nullptr;
    }

    static std::vector<std::string> splitLabels(const std::string& list) {
        std::vector<std::string> out;
        for (size_t pos = 0; pos <= list.size();) {
            size_t comma = list.find(',', pos);
            if (comma == std::string::npos) comma = list.size();
            if (comma > pos) out.push_back(list.substr(pos, comma - pos));
            pos = comma + 1;
        }
        return out;
    }

    /// Blocks the CFG (CFGBuilderPass; long branches included) reaches from \p entry without
    /// passing through \p end.
    static std::unordered_set<const BasicBlock*> reachableBefore(BasicBlock& entry,
                                                                 const BasicBlock& end) {
        std::unordered_set<const BasicBlock*> seen{&entry};
        std::vector<BasicBlock*> work{&entry};
        while (!work.empty()) {
            BasicBlock* bb = work.back();
            work.pop_back();
            for (BasicBlock* succ : bb->getSuccessors())
                if (succ != &end && seen.insert(succ).second) work.push_back(succ);
        }
        return seen;
    }

    /// Before Phase 1, so its layout already holds the bursts. Each burst is sized from the
    /// layout without bursts: one prefetch per 4 KiB of [max(P(0), entry), end).
    void planEntryBursts(Function& func, PassContext& passCtx) {
        const std::vector<std::string> entries = splitLabels(m_entryLabels);
        const std::vector<std::string> ends = splitLabels(m_endLabels);
        const auto& archArr = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId =
            getGfxArchID(static_cast<uint32_t>(archArr[0]), static_cast<uint32_t>(archArr[1]),
                         static_cast<uint32_t>(archArr[2]));
        const bool emitXnackWait = passCtx.getAsmCapsConfig().enableXnackReplay;
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, layout, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        for (size_t i = 0; i < entries.size() && i < ends.size(); ++i) {
            BasicBlock* entry = findBlockByLabel(func, entries[i]);
            BasicBlock* end = findBlockByLabel(func, ends[i]);
            if (entry == nullptr || end == nullptr) continue;
            const int64_t first =
                std::max<int64_t>(kSwPrefetchFirstGlobalByte, layout.layoutStart.at(entry));
            const int64_t last = layout.layoutStart.at(end);
            if (last <= first) continue;  // all of it is in the CP window
            const int n = static_cast<int>(std::min<int64_t>(
                kEntryBurstMaxPrefetches,
                (last - first + kEntryBurstSizingSlackBytes + kSwPrefetchSpacingBytes - 1) /
                    kSwPrefetchSpacingBytes));
            // The entry block must lie inside its own burst, or a grid prefetch would go in
            // ahead of the burst and move it.
            if (layout.blockLocalBytes.at(entry) + kICacheLineBytes > n * kSwPrefetchSpacingBytes)
                continue;
            EntryBurst burst;
            burst.entry = entry;
            burst.reachable = reachableBefore(*entry, *end);
            burst.prefetches =
                insertSwPrefetchInstPcRelAtBlockStart(*entry, n, archId, emitXnackWait);
            if (m_debug)
                *m_debugStream << "[" << getName() << "] entry burst " << entries[i] << ".."
                               << ends[i] << ": " << burst.prefetches.size()
                               << " prefetches for layout bytes [" << first << ", " << last << "), "
                               << burst.reachable.size() << " blocks reachable\n";
            if (!burst.prefetches.empty()) m_entryBursts.push_back(std::move(burst));
        }
    }

    /// Phase 2, at a burst's entry block. Nothing goes in ahead of the burst (the entry is
    /// covered), so its prefetches sit at their Phase 1 address plus \p layoutShift. Prefetch k
    /// fetches the 4 KiB from S + k * 4 KiB, S = the first line past the burst (the line the burst
    /// runs in is already in the I$), or P(0) if that line is still in the CP window.
    void placeEntryBursts(const BasicBlock& bb, int64_t layoutShift) {
        for (EntryBurst& burst : m_entryBursts) {
            if (burst.entry != &bb) continue;
            const auto nextPc = [&](StinkyInstruction* prefetch) {
                return m_phase1.layoutGlobal.at(prefetch) + layoutShift +
                       getEffectiveBaseSizeInBytes(*prefetch);
            };
            // Both terms are non-negative: rounding up to a line is a divide.
            const int64_t windowStart =
                (std::max<int64_t>(kSwPrefetchFirstGlobalByte, nextPc(burst.prefetches.back())) +
                 kICacheLineBytes - 1) /
                kICacheLineBytes * kICacheLineBytes;
            for (size_t k = 0; k < burst.prefetches.size(); ++k)
                setSwPrefetchInstPcRelOffset(*burst.prefetches[k],
                                             windowStart +
                                                 static_cast<int64_t>(k) * kSwPrefetchSpacingBytes -
                                                 nextPc(burst.prefetches[k]));
            burst.windowEnd = windowStart + static_cast<int64_t>(burst.prefetches.size()) *
                                                kSwPrefetchSpacingBytes;
            if (m_debug)
                *m_debugStream << "[" << getName() << "] entry burst at \"" << bb.getLabel()
                               << "\" fetches [" << windowStart << ", " << burst.windowEnd << ")\n";
        }
    }

    /// True when a placed burst reaches \p bb and fetches all of it (\p blockEndGlobal is final:
    /// a covered block gets no insert).
    bool coveredByEntryBurst(const BasicBlock& bb, int64_t blockEndGlobal) const {
        for (const EntryBurst& burst : m_entryBursts)
            if (burst.windowEnd >= 0 && burst.reachable.count(&bb) != 0 &&
                blockEndGlobal <= burst.windowEnd)
                return true;
        return false;
    }

    std::string m_entryLabels;
    std::string m_endLabels;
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
                                                                const std::string& entryLabels,
                                                                const std::string& entryEndLabels) {
    auto p = std::make_unique<SwInstructionPrefetchRelDynamicPass>();
    p->setUsePerBbAnchorPrefetchGrid(usePerBbAnchorPrefetchGrid);
    p->setEntryWindowBytes(entryWindowBytes);
    p->setEntryBursts(entryLabels, entryEndLabels);
    p->setDebugOutputPath(debugOutputPath);
    if (!debugOutputPath.empty()) p->setDebug(true);
    return p;
}

std::unique_ptr<Pass> createSwInstructionPrefetchRelDynamicPass(StinkyAsmModule& module,
                                                                bool usePerBbAnchorPrefetchGrid) {
    auto p = std::make_unique<SwInstructionPrefetchRelDynamicPass>();
    p->setUsePerBbAnchorPrefetchGrid(usePerBbAnchorPrefetchGrid);
    p->setEntryWindowBytes(module.getModuleOptions().SwInstructionPrefetchEntryWindowBytes);
    p->setEntryBursts(module.getModuleOptions().SwPrefetchEntryLabel,
                      module.getModuleOptions().SwPrefetchEntryEndLabel);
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
