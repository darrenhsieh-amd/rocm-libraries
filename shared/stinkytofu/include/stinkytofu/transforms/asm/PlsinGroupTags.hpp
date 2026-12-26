// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <string_view>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class StinkyAsmModule;

/// PostLoopStoreInNll + HalfPLR: TensileLite hands registers to StinkyTofu as instruction groups
/// (rocisa Modules of these names), never as SGPR numbers, so RA and later passes keep them right.
///
/// kPlsinLoopExitGroup: one loop exit compare, `s_cmp_le_u32 LoopCounterL, plsinExit` (plsinExit is
/// 1 when the workgroup takes the PLSIN path).
/// kPlsinLastCopyGroup: the prologue SALUs computing lastCopy = (k steps - 1) % 3, the loop copy
/// that runs the last k step; the last one writes it.
inline constexpr std::string_view kPlsinLoopExitGroup = "plsinLoopExit";
inline constexpr std::string_view kPlsinLastCopyGroup = "plsinLastCopy";

struct PlsinLoopExitSgprs {
    int counter;  ///< LoopCounterL
    int exit;     ///< plsinExit
};

/// The SGPRs the tagged loop exit compare reads; nullopt without the tag or when it is not an
/// s_cmp_le_u32 of two single SGPRs.
STINKYTOFU_EXPORT std::optional<PlsinLoopExitSgprs> findPlsinLoopExitSgprs(
    const StinkyAsmModule& module);

/// The SGPR the last instruction of the lastCopy group writes; nullopt without the tag or when it
/// writes no single SGPR.
STINKYTOFU_EXPORT std::optional<int> findPlsinLastCopySgpr(const StinkyAsmModule& module);

}  // namespace stinkytofu
