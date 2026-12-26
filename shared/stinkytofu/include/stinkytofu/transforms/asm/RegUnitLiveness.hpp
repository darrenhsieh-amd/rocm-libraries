// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/Export.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/ir/asm/StinkyRegister.hpp"

namespace stinkytofu {
struct StinkyInstruction;

/// One register unit after RA: a single SGPR / VGPR / ... index, or SCC.
using RegUnit = std::pair<RegType, uint32_t>;
inline constexpr RegUnit kSccUnit{RegType::SCC, 0};

/// Calls \p fn on every unit \p regs name (pseudo registers and literals skipped).
STINKYTOFU_EXPORT void forEachUnit(const std::vector<StinkyRegister>& regs,
                                   const std::function<void(const RegUnit&)>& fn);

/// \p inst reads / writes \p unit (SCC counts implicit reads and writes).
STINKYTOFU_EXPORT bool readsUnit(const StinkyInstruction& inst, const RegUnit& unit);
STINKYTOFU_EXPORT bool writesUnit(const StinkyInstruction& inst, const RegUnit& unit);

/// A read that cannot tell the unit's two possible values apart and then overwrites the unit:
/// given the reading instruction's position, true ends the path there.
using NeutralRead = std::function<bool(BasicBlock*, BasicBlock::iterator)>;

/// Instructions a liveness query treats as not there (they neither read nor write).
using IgnoredInst = std::function<bool(const StinkyInstruction&)>;

/// Can \p unit be read, before it is written, on some path from \p pos? Follows the CFG; a call,
/// a register-target s_setpc or a block with no successor short of s_endpgm count as a read. A
/// read \p neutral accepts does not count and ends the path. A write to \p guard before the path
/// ends counts as a read (the neutral read relies on the guard's value). Instructions \p ignore
/// accepts are skipped.
STINKYTOFU_EXPORT bool isUnitLiveFrom(BasicBlock* bb, BasicBlock::iterator pos, const RegUnit& unit,
                                      const NeutralRead& neutral = nullptr,
                                      std::string* why = nullptr,
                                      std::optional<RegUnit> guard = std::nullopt,
                                      const IgnoredInst& ignore = nullptr);

}  // namespace stinkytofu
