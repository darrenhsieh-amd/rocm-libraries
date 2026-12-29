// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>
#include <string>

#include "stinkytofu/Export.hpp"

namespace stinkytofu {
class Pass;
class StinkyAsmModule;

/// CFG-aware PC-rel SW prefetch: Phase 1 accumulate + Phase 2 CFG-gated insert.
/// Gated at P(0) = 32640. Shares enable with static pass
/// (`EnableSwInstructionPrefetchRelStatic`).
///
/// \p usePerBbAnchorPrefetchGrid When true (default), Phase 2 uses per-BB anchor grid
/// (`insertSwPrefetchLabelsDynamicPerBbAnchor`). When false, uses global `32640 + k×4096`.
/// \p entryWindowBytes: 0 = off.
///
/// \p postLoop Post-loop prefetch past the main loop (SwPrefetchPostLoop.hpp): the entry window
/// stops at the main loop end and each node past it is fetched on its own. Needs an entry window.
///
/// \p leadOnly No per-BB grid anywhere in the kernel (it fetches the 4 KiB it sits in, so the
/// wave waits for it): the entry window, the path head prefetch and the node entry bursts stay,
/// and the rest of each node is fetched by lead prefetches ahead of the wave. Nodes are also cut at
/// splits (SwPrefetchPostLoop.hpp), and the bursts and lead prefetches fetch only code every wave
/// that enters the node runs. Turns on \p postLoop.
STINKYTOFU_EXPORT std::unique_ptr<Pass> createSwInstructionPrefetchRelDynamicPass(
    const std::string& debugOutputPath, bool usePerBbAnchorPrefetchGrid = true,
    int entryWindowBytes = 0, bool postLoop = false, bool leadOnly = false);

/// Reads `SwInstructionPrefetchEntryWindowBytes`, `SwPrefetchPostLoop`, `SwPrefetchPathHead` and
/// `SwPrefetchLeadOnly` from the module options. Debug output:
/// `<outputDir>/<kernel_basename>/sw_inst_prefetch_rel_dynamic_pass.txt`
STINKYTOFU_EXPORT std::unique_ptr<Pass> createSwInstructionPrefetchRelDynamicPass(
    StinkyAsmModule& module, bool usePerBbAnchorPrefetchGrid = true);

}  // namespace stinkytofu
