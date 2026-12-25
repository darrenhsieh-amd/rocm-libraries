// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/RegionClonePass.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/AsmSetSymbolMap.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterBudget.hpp"
#include "stinkytofu/transforms/asm/waitcnt/WaitDataflow.hpp"

// Enable per-pass debug logging via PassManagerDebugConfig::addDebugOnly("RegionClonePass")
// or `StinkyTofuDebugPass: "RegionClonePass"` in YAML.
#define DEBUG_TYPE "RegionClonePass"

namespace {
using namespace stinkytofu;

// src2 (acc / src C) slot in WMMA/MFMA srcRegs. Update if MFMA layout changes.
constexpr size_t kAcc2SrcIdx = 2;

/// True for an MFMA whose src C (acc) is a real accumulator operand.
bool isMfmaWithAcc(const StinkyInstruction* inst) {
    return inst && inst->getModifier<MFMAModifiers>() && inst->getSrcRegs().size() > kAcc2SrcIdx;
}

/// True if bb's terminator branches to label (the loop back-edge to startLabel).
bool terminatorBranchesTo(BasicBlock* bb, const std::string& label) {
    auto* term = dyn_cast<StinkyInstruction>(bb->getTerminator());
    if (!term) return false;
    for (const auto& src : term->getSrcRegs()) {
        if (src.dataType == StinkyRegister::Type::LiteralString &&
            src.getLiteralString() == label) {
            return true;
        }
    }
    if (auto* ld = term->getModifier<LabelData>()) return ld->label == label;
    return false;
}

/// InsertClusterBarrierPass names wave 0's head `<start>_CBWave0` and points
/// the latch there. The dispatch label itself is no longer the back-edge target.
bool terminatorClosesLoop(BasicBlock* bb, const std::string& startLabel) {
    return terminatorBranchesTo(bb, startLabel) ||
           terminatorBranchesTo(bb, startLabel + "_CBWave0");
}

constexpr int kClusterBarrierId = -3;
constexpr const char* kWaveIdxSymbol = "sgprWaveIdx";
constexpr const char* kSkipLabelPrefix = "label_skipCBPreSignal_";
constexpr const char* kWave0HeadSuffix = "_CBWave0";

StinkyRegister makeSymbolicSgpr(const std::string& symbolicName) {
    StinkyRegister reg(RegType::S, /*regIdx=*/0u, /*regNum=*/1u);
    reg.setSymbolicName(symbolicName);
    return reg;
}

bool isClusterSignalInst(const StinkyInstruction& inst) {
    if (!isBarrierSignal(inst)) return false;
    const auto& srcs = inst.getSrcRegs();
    return !srcs.empty() && srcs[0].dataType == StinkyRegister::Type::LiteralInt &&
           srcs[0].getLiteralInt() == kClusterBarrierId;
}

/// The entrance block of a wave-split loop: compare, branch to the other copy,
/// and the next block is the wave-0 head. It must not be part of the init clone,
/// or a non-zero wave would leave the zero-acc prefix immediately.
bool isWaveDispatchBlock(BasicBlock* bb, BasicBlock* next) {
    if (bb == nullptr || next == nullptr) return false;
    if (next->getLabel() != bb->getLabel() + kWave0HeadSuffix) return false;
    auto* term = dyn_cast<StinkyInstruction>(bb->getTerminator());
    if (term == nullptr || !isBranch(*term)) return false;
    return getBranchTarget(*term).rfind(kSkipLabelPrefix, 0) == 0;
}

BasicBlock* findBlockByLabel(Function& func, const std::string& label) {
    for (BasicBlock& block : func) {
        if (block.getLabel() == label) return &block;
    }
    return nullptr;
}

/// Real instructions, skipping the bare cluster signal that only wave 0 has,
/// so a wave-0 prefix and its copy stay in step.
bool countsForWaveAlign(const StinkyInstruction& inst) {
    if (isPseudoInst(&inst)) return false;
    return !isClusterSignalInst(inst);
}

/// Index of \p marker in the counted stream, or of the next counted instruction
/// when \p marker itself is a wave-0-only signal.
int continuationAlignIndex(BasicBlock* start, const StinkyInstruction* marker) {
    bool seen = false;
    int index = 0;
    for (BasicBlock* bb = start; bb != nullptr; bb = bb->getNext()) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr) continue;
            if (inst == marker) seen = true;
            if (!countsForWaveAlign(*inst)) continue;
            if (seen) return index;
            ++index;
        }
    }
    return -1;
}

StinkyInstruction* alignInstAt(BasicBlock* start, int index) {
    int seen = 0;
    for (BasicBlock* bb = start; bb != nullptr; bb = bb->getNext()) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || !countsForWaveAlign(*inst)) continue;
            if (seen == index) return inst;
            ++seen;
        }
    }
    return nullptr;
}

/// Wrap each bare `s_barrier_signal -3` so the shared init clone, which every
/// wave executes, still lets only wave 0 post the signal.
bool gateBareClusterSignals(const std::vector<BasicBlock*>& blocks, GfxArchID archId,
                            int& gateSerial) {
    std::vector<StinkyInstruction*> bare;
    for (BasicBlock* bb : blocks) {
        StinkyInstruction* prevReal = nullptr;
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (isClusterSignalInst(*inst)) {
                const bool gated = prevReal != nullptr &&
                                   prevReal->getUnifiedOpcode() == GFX::s_cbranch_scc0 &&
                                   getBranchTarget(*prevReal).rfind(kSkipLabelPrefix, 0) == 0;
                if (!gated) bare.push_back(inst);
            }
            prevReal = inst;
        }
    }
    if (bare.empty()) return false;

    static const HwInstDesc labelMCID{
        GFX::LABEL, GFX::LABEL, 0, 0, 0, 0, "LABEL", makeFlagSet({InstFlag::IF_HasSideEffect})};
    const HwInstDesc* cmpDesc = getMCIDByUOp(GFX::s_cmp_eq_u32, archId);
    const HwInstDesc* brDesc = getMCIDByUOp(GFX::s_cbranch_scc0, archId);
    if (cmpDesc == nullptr || brDesc == nullptr) return false;

    for (StinkyInstruction* signal : bare) {
        BasicBlock* parent = signal->getParent();
        if (parent == nullptr) continue;
        const std::string skip =
            std::string(kSkipLabelPrefix) + "init" + std::to_string(gateSerial++);
        AsmIRBuilder builder(*parent, archId);
        auto nextIt = std::next(BasicBlock::iterator(signal));
        IRBase* after = (nextIt == parent->end()) ? nullptr : nextIt.getNodePtr();
        StinkyInstruction* skipLbl =
            (after != nullptr) ? builder.create(&labelMCID, after) : builder.create(&labelMCID);
        skipLbl->addModifier<LabelData>(LabelData{skip, /*alignment=*/1});

        StinkyInstruction* brInst = builder.create(brDesc, signal);
        brInst->addSrcReg(StinkyRegister(skip));
        brInst->addModifier<LabelData>(LabelData{skip});
        brInst->addModifier<CommentData>(
            CommentData{"Execute cluster barrier signal for waveID 0"});

        StinkyInstruction* cmpInst = builder.create(cmpDesc, brInst);
        cmpInst->addDestReg(StinkyRegister::getSCCRegister());
        cmpInst->addSrcReg(makeSymbolicSgpr(kWaveIdxSymbol));
        cmpInst->addSrcReg(StinkyRegister(0));
        cmpInst->addModifier<CommentData>(CommentData{"Check for waveID 0"});
    }
    return true;
}

//----------------------------------------------------------------------
// Region discovery: collect startBBs, then compute the region end in-pass.
//----------------------------------------------------------------------

struct RegionRange {
    BasicBlock* startBB;
    BasicBlock* markerBB;
    StinkyInstruction* endInst;
};

/// Find every region matching the spec: collect BBs named startLabel, then
/// compute the end boundary as the last chain head — the last MFMA whose src C
/// (acc) first appears. The scan is bounded to the unrolled-loop body: it stops
/// at the back-edge (the terminator branching back to startLabel).
std::vector<RegionRange> findRegions(Function& func, const std::string& startLabel) {
    std::vector<RegionRange> out;

    std::vector<BasicBlock*> startBBs;
    for (BasicBlock& bb : func) {
        if (bb.getLabel() == startLabel) startBBs.push_back(&bb);
    }

    for (BasicBlock* startBB : startBBs) {
        std::unordered_set<StinkyRegister> seenAccs;
        BasicBlock* boundaryBB = nullptr;
        StinkyInstruction* boundaryInst = nullptr;
        for (BasicBlock* bb = startBB; bb; bb = bb->getNext()) {
            // The entrance compare is not part of the cloned body.
            if (isWaveDispatchBlock(bb, bb->getNext())) {
                if (terminatorClosesLoop(bb, startLabel)) break;
                continue;
            }
            for (IRBase& node : *bb) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (!isMfmaWithAcc(inst)) continue;
                if (!seenAccs.insert(inst->getSrcRegs()[kAcc2SrcIdx]).second) continue;
                boundaryBB = bb;
                boundaryInst = inst;
            }
            if (terminatorClosesLoop(bb, startLabel)) break;
        }
        if (boundaryInst) out.push_back({startBB, boundaryBB, boundaryInst});
    }
    return out;
}

/// Collect BBs from startBB through endBB (inclusive) in physical order.
std::vector<BasicBlock*> collectRegionBBs(BasicBlock* startBB, BasicBlock* endBB) {
    std::vector<BasicBlock*> region;
    for (BasicBlock* bb = startBB; bb; bb = bb->getNext()) {
        region.push_back(bb);
        if (bb == endBB) return region;
    }
    return {};  // endBB not reachable from startBB; caller skips.
}

//----------------------------------------------------------------------
// BB / label / branch helpers
//----------------------------------------------------------------------

/// Split bb at splitPoint into (prefix, suffix); suffix inherits the
/// successors, prefix falls through to suffix.
std::pair<BasicBlock*, BasicBlock*> splitBBAt(Function& func, BasicBlock* bb,
                                              BasicBlock::iterator splitPoint,
                                              const std::string& newLabel) {
    BasicBlock* bb2 = func.createBasicBlockAfter(bb, newLabel);

    auto it = splitPoint;
    while (it != bb->end()) {
        IRBase* node = it.getNodePtr();
        auto next = std::next(it);
        bb->removeIR(node);
        bb2->appendIR(node);
        it = next;
    }

    // Transfer bb's successors to bb2, then add bb -> bb2 fall-through.
    const std::vector<BasicBlock*> oldSuccessors = bb->getSuccessors();
    func.removeSuccessorEdges(*bb);
    for (BasicBlock* succ : oldSuccessors) func.addEdge(bb2, succ);
    func.addEdge(bb, bb2);

    return {bb, bb2};
}

/// Emit a LABEL inst at the start of bb so AsmEmitter prints `labelName:` first.
void insertLabelAtStart(BasicBlock& bb, const std::string& labelName, GfxArchID archId) {
    AsmIRBuilder builder(bb, archId);
    StinkyInstruction* labelInst = builder.createLabel(labelName, /*alignment=*/1);
    if (bb.size() > 1) {
        bb.removeIR(labelInst);
        bb.insertIR(bb.begin(), labelInst);
    }
}

/// Append `s_branch targetLabel` at end of bb and connect the CFG edge.
void appendBranchTo(Function& func, BasicBlock& bb, BasicBlock* targetBB,
                    const std::string& targetLabel, GfxArchID archId) {
    AsmIRBuilder builder(bb, archId);
    StinkyInstruction* br = builder.create(getMCIDByUOp(GFX::s_branch, archId));
    br->addSrcReg(StinkyRegister(targetLabel));
    func.addEdge(&bb, targetBB);
}

//----------------------------------------------------------------------
// Region cloning
//----------------------------------------------------------------------

struct CloneResult {
    std::vector<BasicBlock*> clonedBBs;
    std::map<std::string, std::string> labelMap;  // origLabel -> clonedLabel
};

/// Build the cloned label name for an origin label.
std::string makeClonedLabel(const std::string& specName, const std::string& origLabel,
                            size_t jobIdx) {
    return "label_" + specName + "_" + origLabel + "_" + std::to_string(jobIdx);
}

/// Clone the region into ONE flat BB before insertBeforeBB. A multi-BB origin
/// (e.g. ClusterBarrier handshake) is flattened — safe because the clone runs
/// once and is never re-scheduled, and it avoids intra-clone edge maintenance.
/// Returns labelMap (origLabel -> clonedLabel) for the branch rewrite.
CloneResult cloneRegion(Function& func, const std::vector<BasicBlock*>& origBBs,
                        const std::string& specName, size_t jobIdx, BasicBlock* insertBeforeBB,
                        GfxArchID archId) {
    CloneResult res;
    // startBB must be named (we found it by name in findRegions).
    assert(!origBBs.empty() && !origBBs.front()->getLabel().empty() &&
           "region start BB must have a name");

    const std::string headerLabel = makeClonedLabel(specName, origBBs.front()->getLabel(), jobIdx);
    res.labelMap[origBBs.front()->getLabel()] = headerLabel;
    BasicBlock* clonedBB = func.createBasicBlockBefore(insertBeforeBB, headerLabel);
    insertLabelAtStart(*clonedBB, headerLabel, archId);

    AsmIRBuilder builder(*clonedBB, archId);
    for (size_t i = 0; i < origBBs.size(); ++i) {
        // BB[0]'s label is the header; later BBs' labels become internal
        // (renamed) labels so intra-region branches resolve.
        if (i > 0 && !origBBs[i]->getLabel().empty()) {
            const std::string cl = makeClonedLabel(specName, origBBs[i]->getLabel(), jobIdx);
            res.labelMap[origBBs[i]->getLabel()] = cl;
            builder.createLabel(cl, /*alignment=*/1);
        }
        for (IRBase& node : *origBBs[i]) {
            // Labels are re-emitted via getLabel() above; skip pseudo insts
            // (LABEL/PHI/FENCE) when copying the body.
            if (auto* inst = dyn_cast<StinkyInstruction>(&node)) {
                if (isPseudoInst(inst)) continue;
            }
            IRBase* cloned = node.clone();
            if (cloned) clonedBB->appendIR(cloned);
        }
    }
    res.clonedBBs.push_back(clonedBB);
    return res;
}

/// Redirect intra-region branches in the flat clone to the cloned labels
/// (escaping branches keep their targets). Scans every inst, not just the
/// terminator, because the flat clone can hold mid-block branches.
void rewriteInternalBranches(const std::vector<BasicBlock*>& clonedBBs,
                             const std::map<std::string, std::string>& labelMap) {
    for (BasicBlock* bb : clonedBBs) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!inst) continue;
            // Branch label may sit at any srcReg (e.g. SCC takes srcReg[0]).
            for (size_t s = 0; s < inst->getSrcRegs().size(); ++s) {
                const auto& src = inst->getSrcRegs()[s];
                if (src.dataType != StinkyRegister::Type::LiteralString) continue;
                auto it = labelMap.find(src.getLiteralString());
                if (it != labelMap.end()) {
                    inst->setSrcReg(s, StinkyRegister(it->second));
                }
            }
            // Some rocisa branches carry the label in a LabelData modifier.
            if (auto* ld = inst->getModifier<LabelData>()) {
                auto it = labelMap.find(ld->label);
                if (it != labelMap.end()) ld->label = it->second;
            }
        }
    }
}

/// Rewrite the terminator's label operand oldLabel -> newLabel in `bb`.
void rewriteLabelRefsInBB(BasicBlock& bb, const std::string& oldLabel,
                          const std::string& newLabel) {
    IRBase* term = bb.getTerminator();
    if (!term) return;
    auto* inst = dyn_cast<StinkyInstruction>(term);
    if (!inst) return;
    for (size_t s = 0; s < inst->getSrcRegs().size(); ++s) {
        const auto& src = inst->getSrcRegs()[s];
        if (src.dataType == StinkyRegister::Type::LiteralString &&
            src.getLiteralString() == oldLabel) {
            inst->setSrcReg(s, StinkyRegister(newLabel));
        }
    }
    if (auto* ld = inst->getModifier<LabelData>()) {
        if (ld->label == oldLabel) ld->label = newLabel;
    }
}

/// Redirect pre-region forward entries from origStartBB to firstClonedBB.
/// Loop-back branches (from BBs after origStartBB) are intentionally untouched.
void rerouteEntryPredToClonedRegion(Function& func, BasicBlock* origStartBB,
                                    BasicBlock* firstClonedBB, BasicBlock* prevPhysicalPred,
                                    const std::string& origStartLabel,
                                    const std::string& firstClonedLabel) {
    if (!prevPhysicalPred) return;

    for (BasicBlock* bb = prevPhysicalPred; bb; bb = bb->getPrev()) {
        rewriteLabelRefsInBB(*bb, origStartLabel, firstClonedLabel);
    }

    prevPhysicalPred->removeSuccessor(origStartBB);
    origStartBB->removePredecessor(prevPhysicalPred);
    func.addEdge(prevPhysicalPred, firstClonedBB);
}

//----------------------------------------------------------------------
// Per-spec post-clone transforms
//----------------------------------------------------------------------

/// InitCIterWmma: zero src C on each chain head (first MFMA whose src C acc is
/// seen); later writes to the same acc keep accumulating.
void initCIterWmma_zeroChainHeads(const std::vector<BasicBlock*>& clonedBBs) {
    std::unordered_set<StinkyRegister> seenAccs;
    for (BasicBlock* bb : clonedBBs) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (!isMfmaWithAcc(inst)) continue;
            if (!seenAccs.insert(inst->getSrcRegs()[kAcc2SrcIdx]).second) continue;
            inst->setSrcReg(kAcc2SrcIdx, StinkyRegister(0));
        }
    }
}

using PostCloneFn = void (*)(const std::vector<BasicBlock*>&);

/// spec.name -> per-kind post-clone transform. Adding a new kind = add one entry.
PostCloneFn postCloneFor(const std::string& specName) {
    static const std::unordered_map<std::string, PostCloneFn> kRecipes = {
        {"InitCIterWmma", &initCIterWmma_zeroChainHeads},
    };
    auto it = kRecipes.find(specName);
    return it == kRecipes.end() ? nullptr : it->second;
}

//----------------------------------------------------------------------
// PostLoopStoreInNll + HalfPLR, single k step: InitC clone tail -> PLSIN block
//----------------------------------------------------------------------
//
// With one k step the loop's only step is also its first, so it runs in the InitC clone (sub-iter
// 0, src C = 0) and the loop, and the workgroup takes the ordinary store path. The PLSIN block of
// loop copy 0 starts with a copy of the same scheduled sub-iterations (PostLoopPrefixClonePass:
// WMMAs, ds_loads and s_nops only), so after the clone the step can go on in the block right
// after the block's copy of the clone's last WMMA. Each check below is one condition that jump
// needs; when one fails the jump is not added and nothing in the kernel changes.

using RegUnit = std::pair<RegType, uint32_t>;
constexpr RegUnit kSccUnit{RegType::SCC, 0};
constexpr int kUnknownInFlight = std::numeric_limits<int>::max();
using InFlight = std::array<int, waitcnt::CK_Count>;

void forEachUnit(const std::vector<StinkyRegister>& regs,
                 const std::function<void(const RegUnit&)>& fn) {
    for (const StinkyRegister& reg : regs) {
        if (!reg.isRegister() || isPseudoReg(reg)) continue;
        if (reg.reg.type == RegType::SCC) {
            fn(kSccUnit);
            continue;
        }
        for (uint32_t i = 0; i < std::max<uint32_t>(1, reg.reg.num); ++i)
            fn(RegUnit{reg.reg.type, reg.reg.idx + i});
    }
}

bool readsUnit(const StinkyInstruction& inst, const RegUnit& unit) {
    if (unit == kSccUnit && inst.is(InstFlag::IF_ImplicitReadSCC)) return true;
    bool found = false;
    forEachUnit(inst.getSrcRegs(), [&](const RegUnit& u) { found = found || u == unit; });
    return found;
}

bool writesUnit(const StinkyInstruction& inst, const RegUnit& unit) {
    if (unit == kSccUnit && inst.is(InstFlag::IF_ImplicitWriteSCC)) return true;
    bool found = false;
    forEachUnit(inst.getDestRegs(), [&](const RegUnit& u) { found = found || u == unit; });
    return found;
}

/// A read that cannot tell the unit's two possible values apart and then overwrites the unit:
/// given the reading instruction's position, true ends the path there.
using NeutralRead = std::function<bool(BasicBlock*, BasicBlock::iterator)>;

/// Can \p unit be read, before it is written, on some path from \p pos? Follows the CFG; a call,
/// a register-target s_setpc or a block with no successor short of s_endpgm count as a read. A
/// read \p neutral accepts does not count and ends the path. A write to \p guard before the path
/// ends counts as a read (the neutral read relies on the guard's value).
bool isUnitLiveFrom(BasicBlock* bb, BasicBlock::iterator pos, const RegUnit& unit,
                    const NeutralRead& neutral = nullptr, std::string* why = nullptr,
                    std::optional<RegUnit> guard = std::nullopt) {
    std::vector<std::pair<BasicBlock*, BasicBlock::iterator>> work{{bb, pos}};
    std::unordered_set<BasicBlock*> queued;
    while (!work.empty()) {
        auto [block, it] = work.back();
        work.pop_back();
        bool pathEnds = false;
        for (; it != block->end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (isCall(*inst)) {
                if (why != nullptr) *why = "a call in " + block->getLabel();
                return true;
            }
            if (readsUnit(*inst, unit)) {
                if (neutral && neutral(block, it)) {
                    pathEnds = true;
                    break;
                }
                if (why != nullptr) {
                    const HwInstDesc* desc = inst->getHwInstDesc();
                    *why = std::string(desc && desc->mnemonic ? desc->mnemonic : "?") + " in " +
                           block->getLabel();
                }
                return true;
            }
            if (guard && writesUnit(*inst, *guard)) {
                if (why != nullptr) *why = "a write of the flip register in " + block->getLabel();
                return true;
            }
            if (inst->getUnifiedOpcode() == GFX::s_endpgm || writesUnit(*inst, unit)) {
                pathEnds = true;
                break;
            }
            if (isEndOfFunction(*inst)) {
                if (why != nullptr) *why = "a register-target branch in " + block->getLabel();
                return true;
            }
        }
        if (pathEnds) continue;
        if (block->getSuccessors().empty()) {
            if (why != nullptr) *why = "the end of " + block->getLabel() + ", no successor";
            return true;
        }
        for (BasicBlock* succ : block->getSuccessors())
            if (queued.insert(succ).second) work.push_back({succ, succ->begin()});
    }
    return false;
}

/// Memory ops in flight per counter after \p insts, from an unknown start.
InFlight inFlightAfter(const std::vector<StinkyInstruction*>& insts) {
    InFlight count;
    count.fill(kUnknownInFlight);
    for (const StinkyInstruction* inst : insts) {
        const waitcnt::CounterKind kind = waitcnt::classifyMemOp(*inst);
        if (kind != waitcnt::CK_Count && count[kind] != kUnknownInFlight) ++count[kind];
        int drains[waitcnt::CK_Count];
        if (waitcnt::observedWaitDrains(*inst, drains))
            for (int c = 0; c < waitcnt::CK_Count; ++c)
                if (drains[c] >= 0) count[c] = std::min(count[c], drains[c]);
    }
    return count;
}

/// The symbol the instructions give SGPR \p idx (empty when they use the bare register).
std::string sgprSymbol(const std::vector<StinkyInstruction*>& insts, uint32_t idx) {
    for (const StinkyInstruction* inst : insts)
        for (const auto* regs : {&inst->getSrcRegs(), &inst->getDestRegs()})
            for (const StinkyRegister& reg : *regs)
                if (reg.isRegister() && reg.reg.type == RegType::S && reg.reg.idx == idx &&
                    std::max<uint32_t>(1, reg.reg.num) == 1 && !reg.getSymbolicName().empty())
                    return reg.getSymbolicName();
    return {};
}

/// An integer literal operand (VALU literals can arrive as text, e.g. "0x20000").
std::optional<uint32_t> literalValue(const StinkyRegister& reg) {
    if (reg.dataType == StinkyRegister::Type::LiteralInt)
        return static_cast<uint32_t>(reg.getLiteralInt());
    if (reg.dataType != StinkyRegister::Type::LiteralString) return std::nullopt;
    const std::string text = reg.getLiteralString();
    if (text.empty()) return std::nullopt;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(text.c_str(), &end, 0);
    if (end == nullptr || *end != '\0' || value > std::numeric_limits<uint32_t>::max())
        return std::nullopt;
    return static_cast<uint32_t>(value);
}

/// `v_xor_b32 u, C, u` / `v_and_b32 u, C, u` on a single VGPR: C, else nothing.
std::optional<uint32_t> selfOpLiteral(const StinkyInstruction& inst, uint16_t opcode,
                                      const RegUnit& unit) {
    if (inst.getUnifiedOpcode() != opcode) return std::nullopt;
    std::vector<const StinkyRegister*> dsts;
    std::vector<const StinkyRegister*> srcs;
    for (const StinkyRegister& reg : inst.getDestRegs())
        if (!isPseudoReg(reg) && !isImplicitDest(reg, inst)) dsts.push_back(&reg);
    for (const StinkyRegister& reg : inst.getSrcRegs())
        if (!isPseudoReg(reg) && !isImplicitSrc(reg, inst)) srcs.push_back(&reg);
    if (dsts.size() != 1 || srcs.size() != 2) return std::nullopt;
    const StinkyRegister& dst = *dsts[0];
    if (!dst.isRegister() || dst.reg.type != unit.first || dst.reg.idx != unit.second ||
        std::max<uint32_t>(1, dst.reg.num) != 1)
        return std::nullopt;
    std::optional<uint32_t> literal;
    bool self = false;
    for (const StinkyRegister* srcPtr : srcs) {
        const StinkyRegister& src = *srcPtr;
        if (auto value = literalValue(src))
            literal = value;
        else if (src.isRegister() && src.reg.type == unit.first && src.reg.idx == unit.second)
            self = true;
    }
    return self ? literal : std::nullopt;
}

/// `v_xor_b32 u, r, u` on a single VGPR u, r another single register: r, else nothing.
std::optional<RegUnit> selfOpRegister(const StinkyInstruction& inst, uint16_t opcode,
                                      const RegUnit& unit) {
    if (inst.getUnifiedOpcode() != opcode) return std::nullopt;
    std::vector<RegUnit> dsts;
    std::vector<RegUnit> srcs;
    bool wide = false;
    for (const StinkyRegister& reg : inst.getDestRegs())
        if (reg.isRegister() && !isPseudoReg(reg) && !isImplicitDest(reg, inst)) {
            wide = wide || std::max<uint32_t>(1, reg.reg.num) != 1;
            dsts.push_back({reg.reg.type, reg.reg.idx});
        }
    for (const StinkyRegister& reg : inst.getSrcRegs()) {
        if (isPseudoReg(reg) || isImplicitSrc(reg, inst)) continue;
        if (!reg.isRegister()) return std::nullopt;
        wide = wide || std::max<uint32_t>(1, reg.reg.num) != 1;
        srcs.push_back({reg.reg.type, reg.reg.idx});
    }
    if (wide || dsts.size() != 1 || dsts[0] != unit || srcs.size() != 2) return std::nullopt;
    if (srcs[0] == unit && srcs[1] != unit) return srcs[1];
    if (srcs[1] == unit && srcs[0] != unit) return srcs[0];
    return std::nullopt;
}

bool isIntegerMinMax(const StinkyInstruction& inst) {
    const HwInstDesc* desc = inst.getHwInstDesc();
    if (desc == nullptr || desc->mnemonic == nullptr) return false;
    const std::string m = desc->mnemonic;
    return (m.rfind("v_min_", 0) == 0 || m.rfind("v_max_", 0) == 0) &&
           (m.find("_i32") != std::string::npos || m.find("_u32") != std::string::npos);
}

/// The read of \p unit at \p it cannot tell u from u ^ C and overwrites u:
///   literal C: `v_and_b32 u, M, u` with M & C == 0;
///   register C: `v_xor_b32 t, C, u` then, in the same block with nothing else touching u, t or C,
///   `v_min/max u, u, t` (min / max of u and u ^ C is the same either way), t dead after it.
bool isNeutralRead(BasicBlock* block, BasicBlock::iterator it, const RegUnit& unit,
                   std::optional<uint32_t> literal, std::optional<RegUnit> reg) {
    const auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
    if (inst == nullptr) return false;
    if (literal) {
        const auto mask = selfOpLiteral(*inst, GFX::v_and_b32, unit);
        return mask && (*mask & *literal) == 0;
    }
    if (!reg || inst->getUnifiedOpcode() != GFX::v_xor_b32) return false;
    std::vector<RegUnit> dsts;
    std::vector<RegUnit> srcs;
    forEachUnit(inst->getDestRegs(), [&](const RegUnit& u) { dsts.push_back(u); });
    for (const StinkyRegister& r : inst->getSrcRegs())
        if (!isImplicitSrc(r, *inst))
            forEachUnit({r}, [&](const RegUnit& u) { srcs.push_back(u); });
    if (dsts.size() != 1 || srcs.size() != 2) return false;
    const RegUnit temp = dsts[0];
    if (temp == unit || temp == *reg) return false;
    if (!((srcs[0] == unit && srcs[1] == *reg) || (srcs[1] == unit && srcs[0] == *reg)))
        return false;
    for (auto next = std::next(it); next != block->end(); ++next) {
        auto* use = dyn_cast<StinkyInstruction>(next.getNodePtr());
        if (use == nullptr || isPseudoInst(use)) continue;
        std::vector<RegUnit> useDsts;
        std::vector<RegUnit> useSrcs;
        forEachUnit(use->getDestRegs(), [&](const RegUnit& u) { useDsts.push_back(u); });
        for (const StinkyRegister& r : use->getSrcRegs())
            if (!isImplicitSrc(r, *use))
                forEachUnit({r}, [&](const RegUnit& u) { useSrcs.push_back(u); });
        const bool sameTwo = useSrcs.size() == 2 && ((useSrcs[0] == unit && useSrcs[1] == temp) ||
                                                     (useSrcs[1] == unit && useSrcs[0] == temp));
        if (isIntegerMinMax(*use) && useDsts.size() == 1 && useDsts[0] == unit && sameTwo)
            return !isUnitLiveFrom(block, std::next(next), temp, nullptr, nullptr, std::nullopt);
        if (readsUnit(*use, unit) || writesUnit(*use, unit) || readsUnit(*use, temp) ||
            writesUnit(*use, temp) || writesUnit(*use, *reg) || isBranch(*use))
            return false;
    }
    return false;
}

bool isZeroLiteral(const StinkyRegister& reg) {
    return reg.dataType == StinkyRegister::Type::LiteralInt && reg.getLiteralInt() == 0;
}

/// The clone's instruction and the block's copy of it: same opcode, registers and LDS offsets.
/// A chain head's src C is 0 in the clone only. Pseudo operands (memory tokens) are not compared.
bool sameCopiedInst(const StinkyInstruction& clone, const StinkyInstruction& copy) {
    if (clone.getUnifiedOpcode() != copy.getUnifiedOpcode()) return false;
    auto sameRegs = [](const std::vector<StinkyRegister>& a, const std::vector<StinkyRegister>& b,
                       bool zeroAccOk) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i) {
            if (isPseudoReg(a[i]) && isPseudoReg(b[i])) continue;
            if (a[i] == b[i]) continue;
            if (zeroAccOk && i == kAcc2SrcIdx && isZeroLiteral(a[i])) continue;
            return false;
        }
        return true;
    };
    if (!sameRegs(clone.getDestRegs(), copy.getDestRegs(), false)) return false;
    if (!sameRegs(clone.getSrcRegs(), copy.getSrcRegs(), isMfmaWithAcc(&clone))) return false;
    const auto* dsA = clone.getModifier<DSModifiers>();
    const auto* dsB = copy.getModifier<DSModifiers>();
    if ((dsA == nullptr) != (dsB == nullptr)) return false;
    return dsA == nullptr || (dsA->offset == dsB->offset && dsA->offset0 == dsB->offset0 &&
                              dsA->offset1 == dsB->offset1);
}

/// A and B of a matrix instruction, as SetMatrixReusePass reads them.
std::pair<const StinkyRegister*, const StinkyRegister*> matrixAB(const StinkyInstruction& inst) {
    const StinkyRegister* a = nullptr;
    const StinkyRegister* b = nullptr;
    if (const HwInstDesc* desc = inst.getHwInstDesc()) {
        size_t srcIdx = 0;
        for (const auto& field : desc->operandFields) {
            if (field.isDest || field.isReadWrite) continue;
            if (srcIdx >= inst.getSrcRegs().size()) break;
            if (field.encodeField == EncodeField::src0) a = &inst.getSrcRegs()[srcIdx];
            if (field.encodeField == EncodeField::src1) b = &inst.getSrcRegs()[srcIdx];
            ++srcIdx;
        }
    }
    if ((a == nullptr || b == nullptr) && inst.getSrcRegs().size() >= 2) {
        a = &inst.getSrcRegs()[0];
        b = &inst.getSrcRegs()[1];
    }
    return {a, b};
}

/// First matrix instruction at or after \p it in physical order.
StinkyInstruction* nextMatrixInst(BasicBlock* bb, BasicBlock::iterator it) {
    for (; bb != nullptr; bb = bb->getNext()) {
        for (; it != bb->end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst != nullptr && !isPseudoInst(inst) && isMatrixInstruction(*inst)) return inst;
        }
        if (bb->getNext() != nullptr) it = bb->getNext()->begin();
    }
    return nullptr;
}

/// A dropped instruction (not copied into the block) whose memory effect the block cannot see.
bool hasUnseenMemoryEffect(const StinkyInstruction& inst) {
    return isDSWrite(inst) || isDSAtomic(inst) || isGlobalMemStore(inst) ||
           isGlobalMemAtomic(inst) || isTensorStore(inst);
}

/// Reports why the single k step jump is not added; always false.
bool skipSingleStep(const std::string& why) {
    PASS_DEBUG(std::cerr << "[RegionClonePass] single k step jump not added: " << why << "\n");
    (void)why;
    return false;
}

/// Adds the single-k-step branch from the InitC clone tail \p cloneTail (ending in the branch to
/// \p continuation) into PLSIN block \p spec.blockLabel. Returns false, changing nothing, when a
/// condition does not hold.
bool addSingleStepJump(Function& func, BasicBlock& cloneTail, BasicBlock* continuation,
                       const PostLoopSingleStepSpec& spec, GfxArchID archId) {
    BasicBlock* block = findBlockByLabel(func, spec.blockLabel);
    if (block == nullptr) return skipSingleStep("no block " + spec.blockLabel);

    // The clone, without the branch back into the loop.
    std::vector<StinkyInstruction*> clone;
    for (IRBase& node : cloneTail) {
        auto* inst = dyn_cast<StinkyInstruction>(&node);
        if (inst != nullptr && !isPseudoInst(inst)) clone.push_back(inst);
    }
    if (clone.empty() || !isUnconditionalBranch(*clone.back()))
        return skipSingleStep("clone tail is not a branch");
    StinkyInstruction* tailBranch = clone.back();
    clone.pop_back();
    const size_t numWmmas = static_cast<size_t>(
        std::count_if(clone.begin(), clone.end(), [](auto* i) { return isMatrixInstruction(*i); }));
    if (numWmmas == 0) return skipSingleStep("clone has no WMMA");

    // The block's copy, up to its numWmmas-th WMMA (the join).
    std::vector<StinkyInstruction*> copy;
    StinkyInstruction* join = nullptr;
    size_t seen = 0;
    for (BasicBlock* bb = block; bb != nullptr && join == nullptr; bb = bb->getNext()) {
        for (IRBase& node : *bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (isBranch(*inst)) return skipSingleStep("branch before the join");
            copy.push_back(inst);
            if (isMatrixInstruction(*inst) && ++seen == numWmmas) {
                join = inst;
                break;
            }
        }
    }
    if (join == nullptr) return skipSingleStep("block has fewer WMMAs than the clone");
    BasicBlock* joinBB = join->getParent();
    const BasicBlock::iterator afterJoin = std::next(BasicBlock::iterator(join));

    // 1. Same WMMAs and ds_loads in the same order.
    auto kept = [](const std::vector<StinkyInstruction*>& insts) {
        std::vector<StinkyInstruction*> out;
        for (StinkyInstruction* inst : insts)
            if (isMatrixInstruction(*inst) || isDSRead(*inst)) out.push_back(inst);
        return out;
    };
    const auto keptClone = kept(clone);
    const auto keptCopy = kept(copy);
    if (keptClone.size() != keptCopy.size())
        return skipSingleStep("different WMMA / ds_load count");
    for (size_t i = 0; i < keptClone.size(); ++i)
        if (!sameCopiedInst(*keptClone[i], *keptCopy[i]))
            return skipSingleStep("instruction " + std::to_string(i) + " differs");

    // 2. No more memory ops in flight than the block's waits assume (in-order queues: the clone's
    //    in-flight ops are then a tail of the block's). More local reads only: the jump waits for
    //    the oldest first (the block's waits can be looser than the clone, e.g. when only one loop
    //    exit reaches the block).
    const InFlight cloneInFlight = inFlightAfter(clone);
    const InFlight copyInFlight = inFlightAfter(copy);
    std::optional<int> drainDs;
    for (int c = 0; c < waitcnt::CK_Count; ++c) {
        if (cloneInFlight[c] <= copyInFlight[c]) continue;
        if (c != waitcnt::CK_DS)
            return skipSingleStep("counter " + std::to_string(c) + " has more in flight");
        drainDs = copyInFlight[c];
    }

    // 3. What only the clone does is not observed past the join: registers its dropped
    //    instructions write, SCC (the branch's compare), and memory it writes.
    const RegUnit counterUnit{RegType::S, static_cast<uint32_t>(spec.counterSgpr)};
    const RegUnit exitUnit{RegType::S, static_cast<uint32_t>(spec.exitSgpr)};

    std::set<RegUnit> cloneOnly{kSccUnit};
    int counterDecs = 0;
    for (StinkyInstruction* inst : clone) {
        if (isMatrixInstruction(*inst) || isDSRead(*inst) || inst->getUnifiedOpcode() == GFX::s_nop)
            continue;
        if (hasUnseenMemoryEffect(*inst))
            return skipSingleStep("clone writes memory the block cannot see");
        forEachUnit(inst->getDestRegs(), [&](const RegUnit& u) { cloneOnly.insert(u); });
        if (inst->is(InstFlag::IF_ImplicitWriteSCC)) cloneOnly.insert(kSccUnit);
        if (writesUnit(*inst, exitUnit)) return skipSingleStep("clone writes the exit SGPR");
        if (writesUnit(*inst, counterUnit)) {
            const auto& srcs = inst->getSrcRegs();
            const bool dec = inst->getUnifiedOpcode() == GFX::s_sub_u32 && srcs.size() == 2 &&
                             srcs[1].dataType == StinkyRegister::Type::LiteralInt &&
                             srcs[1].getLiteralInt() == 1 && readsUnit(*inst, counterUnit);
            if (!dec || ++counterDecs > 1)
                return skipSingleStep("clone writes LoopCounterL other than one decrement");
        }
    }
    // A register the clone only flips (`v_xor_b32 u, C, u`: the LDS buffer swap, C a literal or a
    // register) may still be read past the join by a sequence that gives the same result either
    // way (the next tile's reset). C must hold its value up to that read.
    struct Flip {
        std::optional<uint32_t> literal;
        std::optional<RegUnit> reg;
        bool other = false;
    };
    std::map<RegUnit, Flip> flips;
    for (StinkyInstruction* inst : clone)
        forEachUnit(inst->getDestRegs(), [&](const RegUnit& u) {
            Flip& flip = flips[u];
            if (auto c = selfOpLiteral(*inst, GFX::v_xor_b32, u)) {
                flip.literal = flip.literal.value_or(0) | *c;
            } else if (auto r = selfOpRegister(*inst, GFX::v_xor_b32, u);
                       r && (!flip.reg || *flip.reg == *r) && !cloneOnly.count(*r)) {
                flip.reg = std::move(r);
            } else {
                flip.other = true;
            }
        });
    for (const RegUnit& unit : cloneOnly) {
        NeutralRead neutral = nullptr;
        std::optional<RegUnit> guard;
        const auto flipIt = flips.find(unit);
        if (flipIt != flips.end() && !flipIt->second.other &&
            (flipIt->second.literal.has_value() != flipIt->second.reg.has_value())) {
            const Flip flip = flipIt->second;
            guard = flip.reg;
            neutral = [unit, flip](BasicBlock* block, BasicBlock::iterator it) {
                return isNeutralRead(block, it, unit, flip.literal, flip.reg);
            };
        }
        std::string reader;
        if (isUnitLiveFrom(joinBB, afterJoin, unit, neutral, &reader, guard))
            return skipSingleStep("a register only the clone writes is live at the join: " +
                                  regTypeToString(unit.first) + std::to_string(unit.second) +
                                  " (read by " + reader + ")");
    }

    // 4. Reuse hints: SetMatrixReusePass compares the clone's last WMMA with the WMMA after it in
    //    physical order; the jump must reach a WMMA that agrees on every operand it would reuse.
    StinkyInstruction* last = keptClone.back();
    if (isMatrixInstruction(*last)) {
        StinkyInstruction* physNext = nextMatrixInst(
            cloneTail.getNext(),
            cloneTail.getNext() != nullptr ? cloneTail.getNext()->begin() : cloneTail.end());
        StinkyInstruction* jumpNext = nextMatrixInst(joinBB, afterJoin);
        if (physNext != nullptr) {
            if (jumpNext == nullptr) return skipSingleStep("no WMMA after the join");
            const auto [la, lb] = matrixAB(*last);
            const auto [pa, pb] = matrixAB(*physNext);
            const auto [ja, jb] = matrixAB(*jumpNext);
            if (la && pa && ja && *la == *pa && !(*la == *ja))
                return skipSingleStep("reuse A would differ after the jump");
            if (lb && pb && jb && *lb == *pb && !(*lb == *jb))
                return skipSingleStep("reuse B would differ after the jump");
        }
    }

    // 5. SCC: the loop may still need the clone's compare past the branch; keep it in a free SGPR.
    const bool saveScc = isUnitLiveFrom(continuation, continuation->begin(), kSccUnit);
    std::optional<uint32_t> spill;
    if (saveScc) {
        const uint32_t used = highestRegisterCount(func, RegType::S);
        for (uint32_t idx = 0; idx < used && !spill; ++idx) {
            const RegUnit u{RegType::S, idx};
            if (u == counterUnit || u == exitUnit) continue;
            if (isUnitLiveFrom(continuation, continuation->begin(), u) ||
                isUnitLiveFrom(joinBB, afterJoin, u))
                continue;
            spill = idx;
        }
        if (!spill) return skipSingleStep("no free SGPR to keep SCC");
    }

    // Every condition holds: label the join and branch to it.
    const std::string joinLabel = spec.blockLabel + "_SingleStep";
    auto [_head, joinTail] = splitBBAt(func, joinBB, afterJoin, joinLabel);
    (void)_head;
    insertLabelAtStart(*joinTail, joinLabel, archId);

    // LoopCounterL after the clone is N - counterDecs; the jump takes N == 1 and exit == 1.
    AsmIRBuilder builder(cloneTail, archId);
    if (spill) {
        StinkyInstruction* save =
            builder.create(getMCIDByUOp(GFX::s_cselect_b32, archId), tailBranch);
        save->addDestReg(StinkyRegister("s", *spill, 1));
        save->addSrcReg(StinkyRegister(1));
        save->addSrcReg(StinkyRegister(0));
        save->addSrcReg(StinkyRegister::getSCCRegister());
        save->addModifier<CommentData>(CommentData{"keep SCC across the single k step test"});
    }
    StinkyInstruction* cmp = builder.create(
        getMCIDByUOp(counterDecs == 1 ? GFX::s_cmp_lt_u32 : GFX::s_cmp_le_u32, archId), tailBranch);
    cmp->addDestReg(StinkyRegister::getSCCRegister());
    for (const RegUnit& unit : {counterUnit, exitUnit}) {
        StinkyRegister reg("s", unit.second, 1);
        const std::string symbol = sgprSymbol(clone, unit.second);
        if (!symbol.empty()) reg.setSymbolicName(symbol);
        cmp->addSrcReg(reg);
    }
    cmp->addModifier<CommentData>(
        CommentData{"PostLoopStoreInNll: single k step on the PLSIN path?"});
    // With local reads to drain, the jump goes through a wait placed after the clone tail (reached
    // only by the jump, so the path into the loop does not wait).
    const std::string target = drainDs ? joinLabel + "_Wait" : joinLabel;
    StinkyInstruction* br = builder.create(getMCIDByUOp(GFX::s_cbranch_scc1, archId), tailBranch);
    br->addSrcReg(StinkyRegister(target));
    br->addModifier<LabelData>(LabelData{target});
    br->addModifier<CommentData>(
        CommentData{"PostLoopStoreInNll: rest of the k step in the block"});
    if (drainDs) {
        BasicBlock* drain = func.createBasicBlockAfter(&cloneTail, target);
        insertLabelAtStart(*drain, target, archId);
        AsmIRBuilder drainBuilder(*drain, archId);
        StinkyInstruction* wait = drainBuilder.create(getMCIDByUOp(GFX::s_wait_dscnt, archId));
        wait->addSrcReg(StinkyRegister(*drainDs));
        SWaitCntData data;
        data.dlcnt = *drainDs;
        wait->addModifier<SWaitCntData>(data);
        wait->addModifier<CommentData>(
            CommentData{"PostLoopStoreInNll: the block's waits allow fewer local reads"});
        appendBranchTo(func, *drain, joinTail, joinLabel, archId);
        func.addEdge(&cloneTail, drain);
    } else {
        func.addEdge(&cloneTail, joinTail);
    }
    if (spill) {
        StinkyInstruction* restore =
            builder.create(getMCIDByUOp(GFX::s_cmp_eq_u32, archId), tailBranch);
        restore->addDestReg(StinkyRegister::getSCCRegister());
        restore->addSrcReg(StinkyRegister("s", *spill, 1));
        restore->addSrcReg(StinkyRegister(1));
        restore->addModifier<CommentData>(CommentData{"restore SCC"});
    }
    PASS_DEBUG(std::cerr << "[RegionClonePass] single k step jump to " << joinLabel << " after "
                         << numWmmas << " WMMAs" << (spill ? ", SCC kept" : "")
                         << (drainDs ? ", local reads drained" : "") << "\n");
    return true;
}

//----------------------------------------------------------------------
// Per-region driver
//----------------------------------------------------------------------

/// Clone one region into a stage placed before it, then reroute pre-region
/// entries through the clone. Returns false if skipped (logged inline).
bool cloneOneRegion(Function& func, const CloneSpec& spec, size_t jobIdx, const RegionRange& region,
                    GfxArchID archId, bool& insertedSymbolic, int& gateSerial,
                    const PostLoopSingleStepSpec& singleStep) {
    // 1. Re-derive boundaryBB (an earlier job's split may have moved this inst).
    BasicBlock* boundaryBB = region.endInst->getParent();
    if (!boundaryBB) return false;

    const std::string targetLabel = "label_" + spec.name + "_target_" + std::to_string(jobIdx);

    // 2. Split after the boundary; the suffix (targetLabel) is where the clone
    //    tail branches to (step 8), so first entry skips the origin region.
    BasicBlock::iterator splitPoint(region.endInst);
    ++splitPoint;
    auto [_unused, bb2] = splitBBAt(func, boundaryBB, splitPoint, targetLabel);
    (void)_unused;  // == boundaryBB
    insertLabelAtStart(*bb2, targetLabel, archId);

    // 3. Collect region BBs (startBB..boundaryBB). A wave-split entrance is only
    // the compare/branch, so the clone starts at the wave-0 body. Leaving the
    // branch in the clone would send every non-zero wave out of the zero-acc
    // prefix.
    auto origRegion = collectRegionBBs(region.startBB, boundaryBB);
    BasicBlock* wave0BB = nullptr;
    BasicBlock* loop1BB = nullptr;
    if (origRegion.size() >= 2 && isWaveDispatchBlock(origRegion[0], origRegion[1])) {
        wave0BB = origRegion[1];
        if (auto* term = dyn_cast<StinkyInstruction>(origRegion[0]->getTerminator()))
            loop1BB = findBlockByLabel(func, getBranchTarget(*term));
        origRegion.erase(origRegion.begin());
    }
    if (origRegion.empty()) {
        PASS_DEBUG(std::cerr << "  job " << jobIdx << " (" << spec.name
                             << "): empty region; skip\n");
        return false;
    }

    // 4. Snapshot pre-region predecessor + start label before cloning shifts
    //    physical order (getPrev would change).
    BasicBlock* prevPhysicalPred = region.startBB->getPrev();
    const std::string origStartLabel = region.startBB->getLabel();

    // 5. Clone the region into a flat BB placed before startBB.
    CloneResult cr = cloneRegion(func, origRegion, spec.name, jobIdx, region.startBB, archId);
    if (cr.clonedBBs.empty()) return false;

    // 6. Inside the clone, redirect intra-region branches to cloned labels.
    rewriteInternalBranches(cr.clonedBBs, cr.labelMap);

    // 7. Per-kind post-clone transform (e.g. InitCIterWmma zeroes chain heads).
    if (PostCloneFn fn = postCloneFor(spec.name)) {
        fn(cr.clonedBBs);
    }

    // The shared init clone runs for every wave. A bare signal copied from the
    // wave-0 body has to grow its check back, and the tail has to send non-zero
    // waves into the other copy instead of back into wave 0.
    if (gateBareClusterSignals(cr.clonedBBs, archId, gateSerial)) insertedSymbolic = true;

    std::string waveNzTail;
    if (wave0BB != nullptr && loop1BB != nullptr) {
        StinkyInstruction* continuation = nullptr;
        for (IRBase& node : *bb2) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst != nullptr && !isPseudoInst(inst)) {
                continuation = inst;
                break;
            }
        }
        if (continuation == nullptr && bb2->getNext() != nullptr) {
            for (IRBase& node : *bb2->getNext()) {
                auto* inst = dyn_cast<StinkyInstruction>(&node);
                if (inst != nullptr && !isPseudoInst(inst)) {
                    continuation = inst;
                    break;
                }
            }
        }
        const int index =
            (continuation != nullptr) ? continuationAlignIndex(wave0BB, continuation) : -1;
        StinkyInstruction* parallel = (index >= 0) ? alignInstAt(loop1BB, index) : nullptr;
        if (parallel != nullptr && parallel->getParent() != nullptr) {
            waveNzTail = targetLabel + "_waveNz";
            AsmIRBuilder nzBuilder(*parallel->getParent(), archId);
            static const HwInstDesc labelMCID{
                GFX::LABEL, GFX::LABEL, 0,       0,
                0,          0,          "LABEL", makeFlagSet({InstFlag::IF_HasSideEffect})};
            StinkyInstruction* nzLbl = nzBuilder.create(&labelMCID, parallel);
            nzLbl->addModifier<LabelData>(LabelData{waveNzTail, /*alignment=*/1});
            // The label sits mid-block until the next CFG build. Point the edge at
            // the block that contains it so the branch is not a dangling target.
            func.addEdge(cr.clonedBBs.back(), parallel->getParent());
        }
    }

    // 8. Branch the clone tail to targetLabel (skip origin on first entry).
    //    A wave-split loop sends wave 0 there and every other wave to the
    //    matching point in the copied body.
    BasicBlock& cloneTail = *cr.clonedBBs.back();
    if (!waveNzTail.empty()) {
        AsmIRBuilder tailBuilder(cloneTail, archId);
        const HwInstDesc* cmpDesc = getMCIDByUOp(GFX::s_cmp_eq_u32, archId);
        const HwInstDesc* brDesc = getMCIDByUOp(GFX::s_cbranch_scc0, archId);
        const HwInstDesc* jumpDesc = getMCIDByUOp(GFX::s_branch, archId);
        if (cmpDesc != nullptr && brDesc != nullptr && jumpDesc != nullptr) {
            StinkyInstruction* cmpInst = tailBuilder.create(cmpDesc);
            cmpInst->addDestReg(StinkyRegister::getSCCRegister());
            cmpInst->addSrcReg(makeSymbolicSgpr(kWaveIdxSymbol));
            cmpInst->addSrcReg(StinkyRegister(0));
            cmpInst->addModifier<CommentData>(CommentData{"Check for waveID 0"});

            StinkyInstruction* brInst = tailBuilder.create(brDesc);
            brInst->addSrcReg(StinkyRegister(waveNzTail));
            brInst->addModifier<LabelData>(LabelData{waveNzTail});
            brInst->addModifier<CommentData>(
                CommentData{"Execute cluster barrier signal for waveID 0"});

            StinkyInstruction* jump = tailBuilder.create(jumpDesc);
            jump->addSrcReg(StinkyRegister(targetLabel));
            jump->addModifier<LabelData>(LabelData{targetLabel});
            func.addEdge(&cloneTail, bb2);
            insertedSymbolic = true;
        } else {
            appendBranchTo(func, cloneTail, bb2, targetLabel, archId);
        }
    } else {
        appendBranchTo(func, cloneTail, bb2, targetLabel, archId);
    }

    // 8b. PostLoopStoreInNll + HalfPLR: a single k step goes on in the PLSIN block.
    if (spec.name == "InitCIterWmma" && singleStep.exitSgpr >= 0 && waveNzTail.empty() &&
        origStartLabel == singleStep.loopLabel)
        addSingleStepJump(func, cloneTail, bb2, singleStep, archId);

    // 9. Reroute pre-region forward entries to land in the clone.
    const std::string& firstClonedLabel = cr.labelMap.count(origStartLabel)
                                              ? cr.labelMap[origStartLabel]
                                              : cr.clonedBBs.front()->getLabel();
    rerouteEntryPredToClonedRegion(func, region.startBB, cr.clonedBBs.front(), prevPhysicalPred,
                                   origStartLabel, firstClonedLabel);

    PASS_DEBUG(std::cerr << "  job " << jobIdx << " (" << spec.name << "): cloned "
                         << origRegion.size() << " BB(s) (region from [" << origStartLabel
                         << "])\n");
    return true;
}

//----------------------------------------------------------------------
// Pass driver
//----------------------------------------------------------------------

class RegionClonePass : public StinkyInstPass {
   public:
    static char ID;

    RegionClonePass(std::vector<CloneSpec> cloneList, PostLoopSingleStepSpec singleStep)
        : cloneList_(std::move(cloneList)), singleStep_(std::move(singleStep)) {}

    const char* getName() const override {
        return "RegionClonePass";
    }

    PassID getPassID() const override {
        return &RegionClonePass::ID;
    }

    PreservedAnalyses run(Function& func, PassContext& passCtx, AnalysisManager& /*AM*/) override {
        if (cloneList_.empty()) return preserveCFGAnalyses();

        const auto& arch = passCtx.getGemmTileConfig().arch;
        const GfxArchID archId = getGfxArchID(arch[0], arch[1], arch[2]);

        bool mutated = false;
        bool insertedSymbolic = false;
        // Per-run, not process-lifetime: a static serial survives into the next
        // kernel compiled in this process and makes otherwise identical emits differ.
        int gateSerial = 0;
        size_t jobIdx = 0;
        for (const CloneSpec& spec : cloneList_) {
            const auto regions = findRegions(func, spec.startLabel);
            if (regions.empty()) continue;

            PASS_DEBUG(std::cerr << "[RegionClonePass] spec '" << spec.name << "' (from "
                                 << spec.startLabel << "): " << regions.size() << " region(s)\n");

            for (const auto& region : regions) {
                if (cloneOneRegion(func, spec, jobIdx++, region, archId, insertedSymbolic,
                                   gateSerial, singleStep_)) {
                    mutated = true;
                }
            }
        }

        if (insertedSymbolic) {
            std::vector<SymbolicOperandFix> fixes;
            resolveSymbolicOperands(func, fixes);
        }

        return mutated ? PreservedAnalyses::none() : preserveCFGAnalyses();
    }

   private:
    std::vector<CloneSpec> cloneList_;
    PostLoopSingleStepSpec singleStep_;
};

char RegionClonePass::ID = 0;
}  // namespace

namespace stinkytofu {
std::unique_ptr<Pass> createRegionClonePass(std::vector<CloneSpec> cloneList,
                                            PostLoopSingleStepSpec singleStep) {
    return std::make_unique<RegionClonePass>(std::move(cloneList), std::move(singleStep));
}
}  // namespace stinkytofu
