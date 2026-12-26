// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "stinkytofu/transforms/asm/PlsinGroupTags.hpp"

#include <string>

#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

namespace stinkytofu {

namespace {

/// Index of a single SGPR operand, or nullopt.
std::optional<int> singleSgpr(const StinkyRegister& reg) {
    if (!reg.isRegister() || reg.reg.type != RegType::S || reg.reg.num > 1) return std::nullopt;
    return static_cast<int>(reg.reg.idx);
}

/// The last instruction of a group (its range may end on a directive: walk back to one).
const StinkyInstruction* lastInstruction(const StinkyAsmModule& module, std::string_view group) {
    auto range = module.findGroupRange(std::string(group));
    if (!range) return nullptr;
    const StinkyInstruction* last = nullptr;
    for (auto it = range->first; it != range->second; ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr())) last = inst;
    return last;
}

}  // namespace

std::optional<PlsinLoopExitSgprs> findPlsinLoopExitSgprs(const StinkyAsmModule& module) {
    const StinkyInstruction* cmp = lastInstruction(module, kPlsinLoopExitGroup);
    if (cmp == nullptr || cmp->getUnifiedOpcode() != GFX::s_cmp_le_u32) return std::nullopt;
    const auto& srcs = cmp->getSrcRegs();
    if (srcs.size() != 2) return std::nullopt;
    auto counter = singleSgpr(srcs[0]);
    auto exit = singleSgpr(srcs[1]);
    if (!counter || !exit) return std::nullopt;
    return PlsinLoopExitSgprs{*counter, *exit};
}

std::optional<int> findPlsinLastCopySgpr(const StinkyAsmModule& module) {
    const StinkyInstruction* last = lastInstruction(module, kPlsinLastCopyGroup);
    if (last == nullptr || last->getDestRegs().size() != 1) return std::nullopt;
    return singleSgpr(last->getDestRegs()[0]);
}

}  // namespace stinkytofu
