// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/PostLoopPrefixClonePass.hpp"

#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/support/ErrorHandling.hpp"
#include "stinkytofu/transforms/asm/RegUnitLiveness.hpp"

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

// Clones of insts in front of pos, the first with note in front of its comment.
void insertClones(BasicBlock& block, BasicBlock::iterator pos,
                  const std::vector<StinkyInstruction*>& insts, const std::string& note) {
    for (StinkyInstruction* inst : insts) {
        StinkyInstruction* cloned = inst->clone();
        retagLdsReads(*cloned);
        if (inst == insts.front()) {
            if (auto* comment = cloned->getModifier<CommentData>())
                comment->comment = note + "; " + comment->comment;
            else
                cloned->addModifier<CommentData>(CommentData{note});
        }
        block.insertIR(pos, cloned);
    }
}

class PostLoopPrefixClonePass : public StinkyInstPass {
   public:
    static char ID;

    explicit PostLoopPrefixClonePass(int numWmmas) : numWmmas_(numWmmas) {}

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
        // One PLSIN block per loop copy.
        std::vector<BasicBlock*> blocks;
        for (int c = 0; BasicBlock* bb = findBlock(func, plsinBlockLabel(c)); ++c)
            blocks.push_back(bb);
        if (start == nullptr || blocks.empty())
            report_fatal_error("PostLoopPrefixClonePass: block '" +
                               (start == nullptr ? startLabel_ : plsinBlockLabel(0)) +
                               "' is not in the scheduled region");
        if (hasGirFrameContract(func))
            report_fatal_error("PostLoopPrefixClonePass: the GIR frame pipeline is not supported");

        const int copies = static_cast<int>(blocks.size());
        const std::vector<StinkyInstruction*> copyStarts = loopCopyStarts(start, copies);
        for (int c = 0; c < copies; ++c)
            copyPrefix(copyStarts[c], c, blocks[c], plsinBlockLabel(c));
        return preserveCFGAnalyses();
    }

   private:
    // The first instruction of each loop copy. Loop copy 0 starts the loop, loop copy c right
    // after the c-th loop exit, so the main loop must branch only where its loop copies leave it:
    // copy c - 1 to kPlsinLoopEndLabel or plsinEntryLabel(c), then the branch back to the loop.
    // Any other branch, or an exit more or less, fails the compile.
    std::vector<StinkyInstruction*> loopCopyStarts(BasicBlock* start, int copies) const {
        std::vector<StinkyInstruction*> starts;
        bool next = true;  // the next instruction starts a loop copy
        for (BasicBlock* bb = start; bb != nullptr; bb = bb->getNext()) {
            for (IRBase& node : *bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst == nullptr || isPseudoInst(inst)) continue;
                if (next) starts.push_back(inst);
                next = false;
                if (!isBranch(*inst)) continue;
                const std::string target = getBranchTarget(*inst);
                const int exits = static_cast<int>(starts.size());
                if (target == startLabel_) {
                    if (exits == copies) return starts;
                    report_fatal_error("PostLoopPrefixClonePass: the main loop has " +
                                       std::to_string(exits - 1) + " loop exits, " +
                                       std::to_string(copies - 1) + " wanted (" +
                                       std::to_string(copies) + " PLSIN blocks)");
                }
                if (exits >= copies ||
                    (target != kPlsinLoopEndLabel && target != plsinEntryLabel(exits)))
                    report_fatal_error("PostLoopPrefixClonePass: branch " + std::to_string(exits) +
                                       " of the main loop goes to '" + target +
                                       "', not a loop exit of loop copy " +
                                       std::to_string(exits - 1));
                next = true;
            }
        }
        report_fatal_error("PostLoopPrefixClonePass: no branch back to '" + startLabel_ + "'");
    }

    // Loop copy c's sub-iterations 0..L-2 to the start of PLSIN block insert.
    void copyPrefix(StinkyInstruction* first, int c, BasicBlock* insert,
                    const std::string& insertLabel) {
        // Loop copy c in program order, from its first instruction up to its loop exit.
        std::vector<StinkyInstruction*> copy;
        size_t cut = 0;
        int wmmas = 0;
        for (BasicBlock* bb = first->getParent(); bb != nullptr; bb = bb->getNext()) {
            auto it = bb == first->getParent() ? BasicBlock::iterator(first) : bb->begin();
            bool branched = false;
            for (; it != bb->end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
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
            report_fatal_error("PostLoopPrefixClonePass: loop copy " + std::to_string(c) + " of '" +
                               startLabel_ + "' has " + std::to_string(wmmas) +
                               " WMMAs before its first branch, " + std::to_string(numWmmas_) +
                               " wanted");

        // Who last wrote each register, walking the copy in order.
        std::map<RegUnit, size_t> lastWriter;
        std::vector<bool> read(copy.size(), false);  // something in the loop copy reads it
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
                read[writer] = true;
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
        }
        // A ds_load nothing in the loop copy reads loads for the next k step: not copied.
        for (size_t i = 0; i < cut; ++i) {
            if (keepInCopy(*copy[i]) && (read[i] || !isDSRead(*copy[i])))
                kept.push_back(copy[i]);
            else
                ++dropped[mnemonicOf(*copy[i])];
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
        // The copied sub-iterations, then the late loads in their scheduled order.
        std::vector<StinkyInstruction*> lateLoads;
        for (size_t i : late) lateLoads.push_back(copy[i]);
        insertClones(*insert, pos, kept,
                     "PostLoopStoreInNll: " + startLabel_ + " WMMAs 1.." +
                         std::to_string(numWmmas_) + " as scheduled");
        insertClones(*insert, pos, lateLoads,
                     "PostLoopStoreInNll: " + std::to_string(late.size()) +
                         " ds_loads of the last sub-iteration the schedule put after WMMA " +
                         std::to_string(numWmmas_));

        PASS_DEBUG({
            std::cerr << "[PostLoopPrefixClone] " << startLabel_ << " -> " << insertLabel << ": "
                      << kept.size() << " copied of " << cut << " (cut after WMMA " << numWmmas_
                      << "), " << late.size() << " late ds_loads; dropped:";
            for (const auto& [name, n] : dropped) std::cerr << " " << name << " " << n;
            std::cerr << "\n";
        });
    }

    const std::string startLabel_ = kPlsinLoopLabel;
    int numWmmas_;
};

char PostLoopPrefixClonePass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createPostLoopPrefixClonePass(int numWmmas) {
    return std::make_unique<PostLoopPrefixClonePass>(numWmmas);
}
}  // namespace stinkytofu
