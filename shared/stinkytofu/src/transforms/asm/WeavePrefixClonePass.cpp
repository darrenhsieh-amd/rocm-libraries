// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/WeavePrefixClonePass.hpp"

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"

// `StinkyTofuDebugPass: "WeavePrefixClonePass"` in YAML prints what was copied and dropped.
#define DEBUG_TYPE "WeavePrefixClonePass"

namespace {
using namespace stinkytofu;

// LDS token of the copied ds_loads. No writer defines it (see the header).
constexpr int kCloneLdsToken = 1 << 20;

const char* mnemonicOf(const StinkyInstruction& inst) {
    const HwInstDesc* desc = inst.getHwInstDesc();
    return desc && desc->mnemonic ? desc->mnemonic : "?";
}

// One 32-bit register: (type, index). Pseudo registers are not tracked.
using RegUnit = std::pair<RegType, uint32_t>;

template <typename Fn>
void forEachUnit(const std::vector<StinkyRegister>& regs, Fn&& fn) {
    for (const StinkyRegister& r : regs) {
        if (!r.isRegister() || isPseudoReg(r)) continue;
        for (uint32_t i = 0; i < r.reg.num; ++i) fn(RegUnit{r.reg.type, r.reg.idx + i});
    }
}

std::string unitText(const RegUnit& unit) {
    return regTypeToString(unit.first) + std::to_string(unit.second);
}

bool keepInCopy(const StinkyInstruction& inst) {
    return isMatrixInstruction(inst) || isDSRead(inst) || inst.getUnifiedOpcode() == GFX::s_nop;
}

BasicBlock* findBlock(Function& func, const std::string& label) {
    for (BasicBlock& bb : func)
        if (bb.getLabel() == label) return &bb;
    return nullptr;
}

// The copied ds_loads read the buffer the loop copy reads; keep them LDS readers (no untagged
// fallback drain) on a token no writer has.
void retagLdsReads(StinkyInstruction& inst) {
    if (!isDSRead(inst)) return;
    for (size_t i = 0; i < inst.getSrcRegs().size(); ++i)
        if (isLdsPseudoReg(inst.getSrcRegs()[i]))
            inst.setSrcReg(i, StinkyRegister(RegType::LDS, kCloneLdsToken, 1));
    if (auto* token = inst.getModifier<MemTokenData>()) token->tokens = {kCloneLdsToken};
}

class WeavePrefixClonePass : public StinkyInstPass {
   public:
    static char ID;

    WeavePrefixClonePass(std::string startLabel, std::string insertLabel, int numWmmas)
        : startLabel_(std::move(startLabel)),
          insertLabel_(std::move(insertLabel)),
          numWmmas_(numWmmas) {}

    const char* getName() const override {
        return "WeavePrefixClonePass";
    }

    PassID getPassID() const override {
        return &WeavePrefixClonePass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& /*passCtx*/,
                          AnalysisManager& /*AM*/) override {
        if (numWmmas_ <= 0) return preserveCFGAnalyses();
        BasicBlock* start = findBlock(func, startLabel_);
        BasicBlock* insert = findBlock(func, insertLabel_);
        if (start == nullptr || insert == nullptr)
            report_fatal_error("WeavePrefixClonePass: block '" +
                               (start == nullptr ? startLabel_ : insertLabel_) +
                               "' is not in the scheduled region");
        if (hasGirFrameContract(func))
            report_fatal_error("WeavePrefixClonePass: the GIR frame pipeline is not supported");

        // The first loop copy in program order, up to its first branch (the copy's exit test).
        std::vector<StinkyInstruction*> copy;
        size_t cut = 0;
        int wmmas = 0;
        for (BasicBlock* bb = start; bb != nullptr; bb = bb->getNext()) {
            bool branched = false;
            for (IRBase& node : *bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr || isPseudoInst(inst)) continue;
                if (isBranch(*inst)) {
                    branched = true;
                    break;
                }
                copy.push_back(inst);
                if (isMatrixInstruction(*inst) && ++wmmas == numWmmas_) cut = copy.size();
            }
            if (branched) break;
        }
        if (cut == 0)
            report_fatal_error("WeavePrefixClonePass: '" + startLabel_ + "' has " +
                               std::to_string(wmmas) + " WMMAs before its first branch, " +
                               std::to_string(numWmmas_) + " wanted");

        // Who last wrote each register, walking the copy in order.
        std::map<RegUnit, size_t> lastWriter;
        std::map<std::string, int> dropped;
        std::vector<StinkyInstruction*> kept;
        const auto fail = [&](size_t at, const RegUnit& unit, size_t writer, const char* why) {
            report_fatal_error("WeavePrefixClonePass: " + std::string(mnemonicOf(*copy[at])) +
                               " (#" + std::to_string(at) + ") reads " + unitText(unit) +
                               " written by " + mnemonicOf(*copy[writer]) + " (#" +
                               std::to_string(writer) + "): " + why);
        };
        for (size_t i = 0; i < copy.size(); ++i) {
            StinkyInstruction& inst = *copy[i];
            const bool inPrefix = i < cut;
            forEachUnit(inst.getSrcRegs(), [&](const RegUnit& unit) {
                auto w = lastWriter.find(unit);
                if (w == lastWriter.end()) return;
                const size_t writer = w->second;
                const bool writerKept = writer < cut && keepInCopy(*copy[writer]);
                if (inPrefix && keepInCopy(inst) && !writerKept)
                    fail(i, unit, writer, "the copy would drop the writer");
                // A WMMA after the cut is the woven sub-iteration's; its operands must be loaded
                // by the copy (or before the loop exit), not after the cut.
                if (!inPrefix && isMatrixInstruction(inst) && writer >= cut &&
                    !isMatrixInstruction(*copy[writer]))
                    fail(i, unit, writer,
                         "the last sub-iteration's operand is loaded after the cut");
                if (isMatrixInstruction(inst) && writer < cut && !writerKept)
                    fail(i, unit, writer, "a WMMA operand comes from a dropped instruction");
            });
            forEachUnit(inst.getDestRegs(), [&](const RegUnit& unit) { lastWriter[unit] = i; });
            if (!inPrefix) continue;
            if (keepInCopy(inst))
                kept.push_back(&inst);
            else
                ++dropped[mnemonicOf(inst)];
        }

        // Copy to the start of the insert block, after its label.
        auto pos = insert->begin();
        while (pos != insert->end()) {
            auto* inst = dyn_cast<StinkyInstruction>(pos.getNodePtr());
            if (inst == nullptr || !isPseudoInst(inst)) break;
            ++pos;
        }
        bool first = true;
        for (StinkyInstruction* inst : kept) {
            StinkyInstruction* cloned = inst->clone();
            retagLdsReads(*cloned);
            if (first) {
                const std::string note = "WeaveStoreInNll: " + startLabel_ + " WMMAs 1.." +
                                         std::to_string(numWmmas_) + " as scheduled";
                if (auto* comment = cloned->getModifier<CommentData>())
                    comment->comment = note + "; " + comment->comment;
                else
                    cloned->addModifier<CommentData>(CommentData{note});
                first = false;
            }
            insert->insertIR(pos, cloned);
        }

        PASS_DEBUG({
            std::cerr << "[WeavePrefixClone] " << startLabel_ << " -> " << insertLabel_ << ": "
                      << kept.size() << " copied of " << cut << " (cut after WMMA " << numWmmas_
                      << "); dropped:";
            for (const auto& [name, n] : dropped) std::cerr << " " << name << " " << n;
            std::cerr << "\n";
        });
        return preserveCFGAnalyses();
    }

   private:
    std::string startLabel_;
    std::string insertLabel_;
    int numWmmas_;
};

char WeavePrefixClonePass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createWeavePrefixClonePass(std::string startLabel, std::string insertLabel,
                                                 int numWmmas) {
    return std::make_unique<WeavePrefixClonePass>(std::move(startLabel), std::move(insertLabel),
                                                  numWmmas);
}
}  // namespace stinkytofu
