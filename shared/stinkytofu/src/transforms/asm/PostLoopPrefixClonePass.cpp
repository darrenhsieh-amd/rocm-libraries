// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/PostLoopPrefixClonePass.hpp"

#include <cstdint>
#include <iostream>
#include <map>
#include <set>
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

// `StinkyTofuDebugPass: "PostLoopPrefixClonePass"` in YAML prints what was copied and dropped.
#define DEBUG_TYPE "PostLoopPrefixClonePass"

namespace {
using namespace stinkytofu;

// LDS token of the copied ds_loads. No writer defines it (see the header).
constexpr int kCloneLdsToken = 0x100000;

// ds_loads the scheduler put after the cut that still feed the last sub-iteration are copied right
// after the copied sub-iterations, all of them. More than this many issue as one burst there, so a
// warning reports it.
constexpr size_t kLateLoadsWarn = 9;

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
        if (isPseudoReg(inst.getSrcRegs()[i]))
            inst.setSrcReg(i, StinkyRegister(RegType::LDS, kCloneLdsToken, 1));
    if (auto* token = inst.getModifier<MemTokenData>()) token->tokens = {kCloneLdsToken};
}

class PostLoopPrefixClonePass : public StinkyInstPass {
   public:
    static char ID;

    PostLoopPrefixClonePass(std::string startLabel, std::string insertLabel, int numWmmas,
                            std::string exitLabel, int skipExits)
        : startLabel_(std::move(startLabel)),
          insertLabel_(std::move(insertLabel)),
          numWmmas_(numWmmas),
          skipExits_(skipExits) {
        for (size_t pos = 0; pos <= exitLabel.size();) {
            size_t comma = exitLabel.find(',', pos);
            if (comma == std::string::npos) comma = exitLabel.size();
            if (comma > pos) exitLabels_.insert(exitLabel.substr(pos, comma - pos));
            pos = comma + 1;
        }
    }

    const char* getName() const override {
        return "PostLoopPrefixClonePass";
    }

    PassID getPassID() const override {
        return &PostLoopPrefixClonePass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& /*passCtx*/,
                          AnalysisManager& /*AM*/) override {
        if (numWmmas_ <= 0) return preserveCFGAnalyses();
        BasicBlock* start = findBlock(func, startLabel_);
        BasicBlock* insert = findBlock(func, insertLabel_);
        if (start == nullptr || insert == nullptr)
            report_fatal_error("PostLoopPrefixClonePass: block '" +
                               (start == nullptr ? startLabel_ : insertLabel_) +
                               "' is not in the scheduled region");
        if (hasGirFrameContract(func))
            report_fatal_error("PostLoopPrefixClonePass: the GIR frame pipeline is not supported");

        // Loop copy skipExits_ in program order (it starts after the skipExits_-th branch to one
        // of exitLabels_, the loop exit of the copy before it), up to its first branch.
        std::vector<StinkyInstruction*> copy;
        size_t cut = 0;
        int wmmas = 0;
        int exitsSeen = 0;
        for (BasicBlock* bb = start; bb != nullptr; bb = bb->getNext()) {
            bool branched = false;
            for (IRBase& node : *bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr || isPseudoInst(inst)) continue;
                if (exitsSeen < skipExits_) {
                    if (isBranch(*inst) && exitLabels_.count(getBranchTarget(*inst)) != 0)
                        ++exitsSeen;
                    continue;
                }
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
            report_fatal_error("PostLoopPrefixClonePass: '" + startLabel_ + "' has " +
                               std::to_string(wmmas) + " WMMAs before its first branch, " +
                               std::to_string(numWmmas_) + " wanted");

        // Who last wrote each register, walking the copy in order.
        std::map<RegUnit, size_t> lastWriter;
        std::map<std::string, int> dropped;
        std::vector<StinkyInstruction*> kept;
        std::set<size_t> late;  // ds_loads after the cut that a WMMA after the cut reads
        const auto fail = [&](size_t at, const RegUnit& unit, size_t writer, const char* why) {
            report_fatal_error("PostLoopPrefixClonePass: " + std::string(mnemonicOf(*copy[at])) +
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
                // A WMMA after the cut is the interleaved sub-iteration's; an operand loaded after
                // the cut is copied as a late load (checked below), anything else written there
                // fails.
                if (!inPrefix && isMatrixInstruction(inst) && writer >= cut &&
                    !isMatrixInstruction(*copy[writer])) {
                    if (!isDSRead(*copy[writer]))
                        fail(i, unit, writer,
                             "the last sub-iteration's operand is written after the cut");
                    late.insert(writer);
                }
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

        // Late loads move up to the cut: their inputs must hold the same value there (not written
        // after the cut, not by a dropped instruction), and between the cut and the load nothing
        // may read or write their destination (moving the load would change what it sees).
        if (late.size() > kLateLoadsWarn) {
            std::cerr << "Warning: PostLoopPrefixClonePass: " << late.size()
                      << " ds_loads after the cut feed the last sub-iteration; copied after WMMA "
                      << numWmmas_ << " (more than " << kLateLoadsWarn << ")\n";
            std::cerr.flush();
        }
        if (!late.empty()) {
            std::map<RegUnit, size_t> writerAt;
            std::set<RegUnit> readAfterCut;
            const auto lateFail = [&](size_t at, const RegUnit& unit, const std::string& why) {
                report_fatal_error("PostLoopPrefixClonePass: late " +
                                   std::string(mnemonicOf(*copy[at])) + " (#" + std::to_string(at) +
                                   ") " + unitText(unit) + ": " + why);
            };
            for (size_t i = 0; i < copy.size(); ++i) {
                StinkyInstruction& inst = *copy[i];
                if (late.count(i)) {
                    forEachUnit(inst.getSrcRegs(), [&](const RegUnit& unit) {
                        auto w = writerAt.find(unit);
                        if (w == writerAt.end()) return;
                        if (w->second >= cut) lateFail(i, unit, "input written after the cut");
                        if (!keepInCopy(*copy[w->second]))
                            lateFail(i, unit, "input written by a dropped instruction");
                    });
                    forEachUnit(inst.getDestRegs(), [&](const RegUnit& unit) {
                        if (readAfterCut.count(unit))
                            lateFail(i, unit, "read between the cut and the load");
                        auto w = writerAt.find(unit);
                        if (w != writerAt.end() && w->second >= cut)
                            lateFail(i, unit, "written between the cut and the load");
                    });
                }
                if (i >= cut)
                    forEachUnit(inst.getSrcRegs(),
                                [&](const RegUnit& unit) { readAfterCut.insert(unit); });
                forEachUnit(inst.getDestRegs(), [&](const RegUnit& unit) { writerAt[unit] = i; });
            }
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
                const std::string note = "PostLoopStoreInNll: " + startLabel_ + " WMMAs 1.." +
                                         std::to_string(numWmmas_) + " as scheduled";
                if (auto* comment = cloned->getModifier<CommentData>())
                    comment->comment = note + "; " + comment->comment;
                else
                    cloned->addModifier<CommentData>(CommentData{note});
                first = false;
            }
            insert->insertIR(pos, cloned);
        }
        // The late loads, in their scheduled order, after the copied sub-iterations.
        first = true;
        for (size_t i : late) {
            StinkyInstruction* cloned = copy[i]->clone();
            retagLdsReads(*cloned);
            if (first) {
                const std::string note =
                    "PostLoopStoreInNll: " + std::to_string(late.size()) +
                    " ds_loads of the last sub-iteration the schedule put after WMMA " +
                    std::to_string(numWmmas_);
                if (auto* comment = cloned->getModifier<CommentData>())
                    comment->comment = note + "; " + comment->comment;
                else
                    cloned->addModifier<CommentData>(CommentData{note});
                first = false;
            }
            insert->insertIR(pos, cloned);
        }

        PASS_DEBUG({
            std::cerr << "[PostLoopPrefixClone] " << startLabel_ << " -> " << insertLabel_ << ": "
                      << kept.size() << " copied of " << cut << " (cut after WMMA " << numWmmas_
                      << "), " << late.size() << " late ds_loads; dropped:";
            for (const auto& [name, n] : dropped) std::cerr << " " << name << " " << n;
            std::cerr << "\n";
        });
        return preserveCFGAnalyses();
    }

   private:
    std::string startLabel_;
    std::string insertLabel_;
    int numWmmas_;
    std::set<std::string> exitLabels_;
    int skipExits_;
};

char PostLoopPrefixClonePass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createPostLoopPrefixClonePass(std::string startLabel, std::string insertLabel,
                                                    int numWmmas, std::string exitLabel,
                                                    int skipExits) {
    return std::make_unique<PostLoopPrefixClonePass>(std::move(startLabel), std::move(insertLabel),
                                                     numWmmas, std::move(exitLabel), skipExits);
}
}  // namespace stinkytofu
