// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/SwInstructionPrefetchRelDynamicPass.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/AsmSetSymbolMap.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/AccumulateInstructionSizePass.hpp"
#include "stinkytofu/transforms/asm/Gfx1250ReplayGroup.hpp"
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
        const bool allowIns =
            (!m_skipSwPrefetchInNaturalLoopBodies || (findLoopForBB(m_loops, &bb) == nullptr)) &&
            m_entryCovered.count(&bb) == 0;
        // XNACK replay is what the drain before a prefetch in an open replay group guards against;
        // where the driver has it off there is nothing to replay and nothing to pay for.
        const bool emitXnackWait = passCtx.getAsmCapsConfig().enableXnackReplay;
        int inserted = 0;
        if (m_usePerBbAnchorPrefetchGrid) {
            // Real first post-CP byte from Phase 1 (honors alignment gaps), shifted from pre-insert
            // layout into Phase 2's post-insert coordinates so the per-BB grid stays
            // aligned with this BB's actual emitted offsets.
            const int64_t firstPostCp = m_phase1.firstPostCpLayoutByte.at(bp);
            const int64_t anchor =
                firstPostCp == kSwPrefetchNoPerBbGridAnchor
                    ? kSwPrefetchNoPerBbGridAnchor
                    : firstPostCp + (blockGlobalStart - m_phase1.layoutStart.at(bp));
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

        m_entryCovered.clear();
        m_entryBurst.clear();
        if (!m_entryLabel.empty()) insertEntryBurst(func, passCtx);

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
            return PreservedAnalyses::all();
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
        if (!m_entryBurst.empty()) patchEntryBurst(func);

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

    /// Entry burst: the code from \p entryLabel up to \p endLabel runs once, straight through, after
    /// the path into it is decided (e.g. the WeaveStoreInNll block). Its first block gets one
    /// prefetch per 4 KiB of that code past the CP window, so the rest is fetched while the block
    /// runs instead of when the wave reaches it; blocks reachable from the entry inside that range
    /// get no grid prefetch of their own. Off when \p entryLabel is empty.
    void setEntryBurst(std::string entryLabel, std::string endLabel) {
        m_entryLabel = std::move(entryLabel);
        m_endLabel = std::move(endLabel);
    }

   private:
    static constexpr int kEntryBurstMax = 8;  // 32 KiB, the CP window's size again

    static BasicBlock* findBlockByLabel(Function& func, const std::string& label) {
        for (BasicBlock& bb : func)
            if (bb.getLabel() == label) return &bb;
        return nullptr;
    }

    /// Successors from the block's last real instruction (layout order fall-through).
    static std::vector<BasicBlock*> successorsOf(Function& func, BasicBlock& bb) {
        const StinkyInstruction* last = nullptr;
        for (IRBase& node : bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst != nullptr && !isPseudoInst(inst)) last = inst;
        }
        std::vector<BasicBlock*> out;
        if (last != nullptr && isEndOfFunction(*last)) return out;
        if (last != nullptr && isBranch(*last))
            for (const std::string& t : getBranchTargets(*last))
                if (BasicBlock* tb = findBlockByLabel(func, t)) out.push_back(tb);
        if (last == nullptr || !isBranch(*last) || isConditionalBranch(*last))
            if (BasicBlock* next = bb.getNext()) out.push_back(next);
        return out;
    }

    void insertEntryBurst(Function& func, PassContext& passCtx) {
        BasicBlock* entry = findBlockByLabel(func, m_entryLabel);
        BasicBlock* end = m_endLabel.empty() ? nullptr : findBlockByLabel(func, m_endLabel);
        if (entry == nullptr || end == nullptr) return;
        SwPrefetchRelPhase1Accum pristine;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, pristine, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        const int64_t first = std::max<int64_t>(kSwPrefetchFirstGlobalByte,
                                                pristine.layoutStart.at(entry));
        const int64_t last = pristine.layoutStart.at(end);
        if (last <= first) return;
        // +256 B: the burst itself and the stub-start prefetches move the range a little.
        const int n = std::min<int>(kEntryBurstMax,
                                    static_cast<int>((last - first + 256 + kSwPrefetchSpacingBytes -
                                                      1) / kSwPrefetchSpacingBytes));
        // Blocks the burst covers: reachable from the entry and overlapping [first, last).
        std::vector<BasicBlock*> work{entry};
        std::set<BasicBlock*> seen{entry};
        while (!work.empty()) {
            BasicBlock* b = work.back();
            work.pop_back();
            const int64_t s = pristine.layoutStart.at(b);
            const int64_t e = s + pristine.blockLocalBytes.at(b);
            if (e > first && s < last) m_entryCovered.insert(b);
            for (BasicBlock* nb : successorsOf(func, *b))
                if (nb != end && seen.insert(nb).second) work.push_back(nb);
        }
        const auto& archArr = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId =
            getGfxArchID(static_cast<uint32_t>(archArr[0]), static_cast<uint32_t>(archArr[1]),
                         static_cast<uint32_t>(archArr[2]));
        const HwInstDesc* pfMc = getMCIDByUOp(GFX::s_prefetch_inst_pc_rel, archId);
        if (pfMc == nullptr) return;
        IRList::iterator pos = entry->begin();
        while (pos != entry->end()) {
            auto* inst = dyn_cast<StinkyInstruction>(pos.getNodePtr());
            if (inst != nullptr && !isPseudoInst(inst)) break;
            ++pos;
        }
        AsmIRBuilder builder(*entry, archId);
        // Same XNACK replay rule as the grid prefetches: drain address translations when an SMEM
        // replay group is still open here.
        if (passCtx.getAsmCapsConfig().enableXnackReplay &&
            gfx1250::smemReplayGroupOpenBefore(*entry, pos)) {
            if (const HwInstDesc* xcntMc = getMCIDByUOp(GFX::s_wait_xcnt, archId)) {
                StinkyInstruction* xcnt = builder.create(xcntMc);
                xcnt->addSrcReg(StinkyRegister(0));
                entry->insertIR(pos, xcnt);
            }
        }
        for (int k = 0; k < n; ++k) {
            StinkyInstruction* pf = builder.create(pfMc);
            pf->addSrcReg(StinkyRegister(0));  // koffset: set by patchEntryBurst
            pf->addSrcReg(StinkyRegister("null"));
            pf->addSrcReg(StinkyRegister(kSwPrefetchPcRelKlengthImm));
            entry->insertIR(pos, pf);
            m_entryBurst.push_back(pf);
        }
        if (m_debug)
            *m_debugStream << "[" << getName() << "] entry burst " << m_entryLabel << ".."
                           << m_endLabel << ": " << n << " prefetches for bytes [" << first << ", "
                           << last << "), " << m_entryCovered.size() << " blocks covered\n";
    }

    /// The burst's offsets from the final layout: prefetch k fetches the 4 KiB from
    /// first + k * 4 KiB (first = max(CP window end, the byte after the burst)).
    void patchEntryBurst(Function& func) {
        SwPrefetchRelPhase1Accum fin;
        computeSwPrefetchRelPhase1Accum(func, &m_asmSetSymbols, fin, nullptr, getName(),
                                        m_usePerBbAnchorPrefetchGrid);
        const int64_t afterBurst = fin.layoutGlobal.at(m_entryBurst.back()) + 8;
        const int64_t first = std::max<int64_t>(kSwPrefetchFirstGlobalByte, afterBurst) & ~int64_t(127);
        for (size_t k = 0; k < m_entryBurst.size(); ++k) {
            const int64_t pc = fin.layoutGlobal.at(m_entryBurst[k]);
            const int64_t off = first + static_cast<int64_t>(k) * kSwPrefetchSpacingBytes - (pc + 8);
            m_entryBurst[k]->setSrcReg(0, StinkyRegister(static_cast<int32_t>(off)));
        }
    }

    std::string m_entryLabel;
    std::string m_endLabel;
    std::set<BasicBlock*> m_entryCovered;
    std::vector<StinkyInstruction*> m_entryBurst;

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
    std::string m_debugOutputPath;
    std::ofstream m_debugFile;
    std::ostream* m_debugStream = &std::cerr;
};

char SwInstructionPrefetchRelDynamicPass::ID = 0;

std::unique_ptr<Pass> createSwInstructionPrefetchRelDynamicPass(const std::string& debugOutputPath,
                                                                bool usePerBbAnchorPrefetchGrid) {
    auto p = std::make_unique<SwInstructionPrefetchRelDynamicPass>();
    p->setUsePerBbAnchorPrefetchGrid(usePerBbAnchorPrefetchGrid);
    p->setDebugOutputPath(debugOutputPath);
    if (!debugOutputPath.empty()) p->setDebug(true);
    return p;
}

std::unique_ptr<Pass> createSwInstructionPrefetchRelDynamicPass(StinkyAsmModule& module,
                                                                bool usePerBbAnchorPrefetchGrid) {
    auto p = std::make_unique<SwInstructionPrefetchRelDynamicPass>();
    p->setUsePerBbAnchorPrefetchGrid(usePerBbAnchorPrefetchGrid);
    p->setEntryBurst(module.getModuleOptions().SwPrefetchEntryLabel,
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
