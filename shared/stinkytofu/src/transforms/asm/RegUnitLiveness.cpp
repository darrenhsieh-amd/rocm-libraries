// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/RegUnitLiveness.hpp"

#include <algorithm>
#include <unordered_set>

#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/Casting.hpp"

namespace stinkytofu {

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

bool isUnitLiveFrom(BasicBlock* bb, BasicBlock::iterator pos, const RegUnit& unit,
                    const NeutralRead& neutral, std::string* why, std::optional<RegUnit> guard,
                    const IgnoredInst& ignore) {
    std::vector<std::pair<BasicBlock*, BasicBlock::iterator>> work{{bb, pos}};
    std::unordered_set<BasicBlock*> queued;
    while (!work.empty()) {
        auto [block, it] = work.back();
        work.pop_back();
        bool pathEnds = false;
        for (; it != block->end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr || isPseudoInst(inst) || (ignore && ignore(*inst))) continue;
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

}  // namespace stinkytofu
