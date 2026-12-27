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
inline constexpr std::string_view kPlsinLoopExitGroup = "plsinLoopExit";

struct PlsinLoopExitSgprs {
    int counter;  ///< LoopCounterL
    int exit;     ///< plsinExit
};

/// The SGPRs the tagged loop exit compare reads; nullopt without the tag or when it is not an
/// s_cmp_le_u32 of two single SGPRs.
STINKYTOFU_EXPORT std::optional<PlsinLoopExitSgprs> findPlsinLoopExitSgprs(
    const StinkyAsmModule& module);

}  // namespace stinkytofu
