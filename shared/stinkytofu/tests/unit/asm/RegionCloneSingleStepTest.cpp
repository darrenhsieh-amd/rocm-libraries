// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <string>
#include <utility>
#include <vector>

#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/serialization/asm/IRConverter.hpp"
#include "stinkytofu/transforms/asm/CFGBuilderPass.hpp"
#include "stinkytofu/transforms/asm/RegionClonePass.hpp"

using namespace stinkytofu;

namespace {

// RegionClonePass, PostLoopStoreInNll + HalfPLR single k step: each case breaks one condition of
// the jump from the InitC clone into PLSIN block 0, so the jump must not be added. The accepted
// shapes are FileCheck tests (filecheck/region_clone_single_step*.stir).
class RegionCloneSingleStepTest : public ::testing::Test {
   protected:
    std::array<int, 3> arch{12, 5, 0};

    /// True when the pass added the jump (the block got its join label).
    bool jumps(const std::string& ir) {
        StinkyIRConverter converter(arch);
        Function* func = converter.convertToFunction(ir);
        EXPECT_NE(func, nullptr);
        if (func == nullptr) return false;
        PassManager pm;
        GemmTileConfig config;
        config.arch = arch;
        pm.setGemmTileConfig(config);
        PostLoopSingleStepSpec spec{"label_LoopBeginL", "label_PostLoopStore_Shared", 5, 14};
        pm.addPass(createCFGBuilderPass());
        pm.addPass(createRegionClonePass({CloneSpec{"InitCIterWmma", "label_LoopBeginL"}},
                                         /*hiPrecParitySgpr=*/-1, /*hiPrecHoistXors=*/0, spec));
        pm.run(*func);
        for (BasicBlock& bb : *func)
            if (bb.getLabel() == "label_PostLoopStore_Shared_SingleStep") return true;
        return false;
    }
};

std::string wmma(const std::string& acc, const std::string& a, const std::string& b) {
    return "  v[" + acc + "] = \"st.v_wmma_f32_16x16x32_bf16\"(v[" + a + "], v[" + b + "], v[" +
           acc +
           "]) { issueCycles = 8, latencyCycles = 16, mod.mfma = { reuseA = false, reuseB "
           "= false } }\n";
}

std::string dsLoad(int offset, unsigned token) {
    return "  v[100:103] = \"st.ds_load_b128\"(v200) { issueCycles = 1, latencyCycles = 56, "
           "mod.ds = { na = 1, offset = " +
           std::to_string(offset) + ", gds = false }, mod.memtoken = { tokens = [" +
           std::to_string(token) + "] } }\n";
}

std::string salu(const std::string& text) {
    return "  " + text + " { issueCycles = 1, latencyCycles = 1 }\n";
}

/// Loop copy 0: sub-iteration 0 (two chain heads, the clone) and 1; PLSIN block 0 with the same
/// sub-iteration 0; a tile restart that resets LoopCounterL. \p loopExtra goes into the clone's
/// range, \p blockOffset is the block copy's ds_load offset, \p restart into the tile restart.
std::string kernel(const std::string& loopExtra = "", int blockOffset = 64,
                   const std::string& restart = "", const std::string& secondA = "40:47") {
    return "label_tile_start:\n" + salu("s14 = \"st.s_mov_b32\"(4)") + restart + "pre_loop:\n" +
           salu("s5 = \"st.s_mov_b32\"(1)") + "label_LoopBeginL:\n" + dsLoad(64, 0) +
           wmma("0:7", "8:15", "16:23") + salu("s14 = \"st.s_sub_u32\"(s14, 1)") + loopExtra +
           wmma("24:31", secondA, "32:39") + wmma("0:7", "100:107", "16:23") +
           salu("SCC0 = \"st.s_cmp_le_u32\"(s14, s5)") +
           salu("\"st.s_cbranch_scc1\"(label_LoopEndL, SCC0)") +
           salu("\"st.s_branch\"(label_LoopBeginL)") + "label_LoopEndL:\n" +
           salu("SCC1 = \"st.s_cmp_eq_u32\"(s14, 0)") +
           salu("\"st.s_cbranch_scc1\"(label_PostLoopStore_End, SCC1)") +
           "label_PostLoopStore_Shared:\n" + dsLoad(blockOffset, 1U << 20U) +
           wmma("0:7", "8:15", "16:23") + wmma("24:31", secondA, "32:39") +
           wmma("0:7", "100:107", "16:23") + salu("\"st.s_branch\"(label_PostLoopStore_End)") +
           "label_PostLoopStore_End:\n" + salu("SCC2 = \"st.s_cmp_eq_u32\"(s20, 0)") +
           salu("\"st.s_cbranch_scc0\"(label_tile_start, SCC2)") + salu("\"st.s_endpgm\"()");
}

const std::string kFlip =
    "  v60 = \"st.v_xor_b32\"(0x20000, v60) { issueCycles = 1, latencyCycles = 5 }\n";

TEST_F(RegionCloneSingleStepTest, BaseJumps) {
    EXPECT_TRUE(jumps(kernel()));
    EXPECT_TRUE(jumps(kernel(kFlip, 64,
                             "  v60 = \"st.v_and_b32\"(0x1ffff, v60) { issueCycles = 1, "
                             "latencyCycles = 5 }\n")));
}

TEST_F(RegionCloneSingleStepTest, BlockCopyDiffers) {
    EXPECT_FALSE(jumps(kernel("", 96)));
}

TEST_F(RegionCloneSingleStepTest, CloneOnlyRegisterReadPastJoin) {
    // The clone's v60 is read whole by the next tile.
    EXPECT_FALSE(jumps(kernel(kFlip, 64,
                              "  v61 = \"st.v_add_nc_u32\"(1, v60) { issueCycles = 1, "
                              "latencyCycles = 5 }\n")));
    // The reset keeps the flipped bit.
    EXPECT_FALSE(jumps(kernel(kFlip, 64,
                              "  v60 = \"st.v_and_b32\"(0x3ffff, v60) { issueCycles = 1, "
                              "latencyCycles = 5 }\n")));
    // LoopCounterL is not reset before the next tile reads it.
    std::string noReset = kernel();
    noReset.replace(noReset.find("  s14 = \"st.s_mov_b32\"(4)"),
                    std::string("  s14 = \"st.s_mov_b32\"(4)").size(),
                    "  s15 = \"st.s_mov_b32\"(4)");
    EXPECT_FALSE(jumps(noReset));
}

TEST_F(RegionCloneSingleStepTest, RegisterFlipReadPastJoin) {
    const std::string flip =
        "  v60 = \"st.v_xor_b32\"(v61, v60) { issueCycles = 1, latencyCycles = 5 }\n";
    auto reset = [](const std::string& combine, const std::string& after) {
        return "  v0 = \"st.v_xor_b32\"(v61, v60) { issueCycles = 1, latencyCycles = 5 }\n"
               "  v60 = \"st." +
               combine + "\"(v60, v0) { issueCycles = 1, latencyCycles = 5 }\n" + after;
    };
    const std::string killTemp =
        "  v0 = \"st.v_mov_b32\"(0) { issueCycles = 1, latencyCycles = 5 }\n";
    EXPECT_TRUE(jumps(kernel(flip, 64, reset("v_min_i32", killTemp))));
    // An add of the two offsets differs between them.
    EXPECT_FALSE(jumps(kernel(flip, 64, reset("v_add_nc_u32", killTemp))));
    // The temporary (the other offset) is read afterwards.
    EXPECT_FALSE(jumps(kernel(
        flip, 64,
        reset("v_min_i32",
              "  v72 = \"st.v_add_nc_u32\"(1, v0) { issueCycles = 1, latencyCycles = 5 }\n"))));
    // The flip register changes before the reset reads it.
    EXPECT_FALSE(
        jumps(kernel(flip, 64,
                     "  v61 = \"st.v_mov_b32\"(4) { issueCycles = 1, latencyCycles = 5 }\n" +
                         reset("v_min_i32", killTemp))));
}

TEST_F(RegionCloneSingleStepTest, ReuseWouldChange) {
    // The clone's last WMMA shares A with the loop's first, which the jump does not reach next.
    EXPECT_FALSE(jumps(kernel("", 64, "", "8:15")));
}

TEST_F(RegionCloneSingleStepTest, CloneWritesMemory) {
    EXPECT_FALSE(
        jumps(kernel("  \"st.ds_store_b32\"(v201, v202) { issueCycles = 1, latencyCycles = 1, "
                     "mod.ds = { na = 1, offset = 0, gds = false }, mod.memtoken = { tokens = "
                     "[2] } }\n")));
}

/// kernel() with the loop's SCC write moved into the clone (in front of its last chain head), so
/// SCC is live past the clone: the jump's own compare overwrites it, and the pass must issue the
/// SCC write again behind the jump.
std::string sccLiveKernel(const std::string& sccWrite, const std::string& after = "") {
    std::string ir = kernel(salu(sccWrite) + after);
    const std::string exitCompare = salu("SCC0 = \"st.s_cmp_le_u32\"(s14, s5)");
    ir.erase(ir.rfind(exitCompare), exitCompare.size());
    return ir;
}

TEST_F(RegionCloneSingleStepTest, SccLivePastTheClone) {
    // The loop exit compare: moved behind the jump (FileCheck region_clone_single_step_keep_scc).
    EXPECT_TRUE(jumps(sccLiveKernel("SCC0 = \"st.s_cmp_le_u32\"(s14, s5)")));
    // Read again inside the clone: issued again behind the jump instead of moved.
    EXPECT_TRUE(jumps(sccLiveKernel("SCC0 = \"st.s_cmp_le_u32\"(s14, s5)",
                                    salu("s7 = \"st.s_cselect_b32\"(1, 0, SCC0)"))));
    // Not a compare: nothing to issue again.
    EXPECT_FALSE(jumps(sccLiveKernel("s7 = \"st.s_and_b32\"(s14, s5)")));
    // A source changes after the compare: issued again it would give another SCC.
    EXPECT_FALSE(jumps(
        sccLiveKernel("SCC0 = \"st.s_cmp_le_u32\"(s14, s6)", salu("s6 = \"st.s_mov_b32\"(2)"))));
}

std::string dsWait(int count) {
    return salu("\"st.s_wait_dscnt\"(" + std::to_string(count) + ")");
}

/// \p n ds_loads into v[120...] (four VGPRs each), none of which a WMMA reads.
std::string dsLoads(int n) {
    std::string ir;
    for (int i = 0; i < n; ++i)
        ir += "  v[" + std::to_string(120 + 4 * i) + ":" + std::to_string(123 + 4 * i) +
              "] = \"st.ds_load_b128\"(v201) { issueCycles = 1, latencyCycles = 56, mod.ds = { na "
              "= 1, offset = " +
              std::to_string(16 * i) + ", gds = false }, mod.memtoken = { tokens = [0] } }\n";
    return ir;
}

/// kernel() with \p cloneExtra in the clone and \p blockExtra at the same place of the block's
/// copy (after its first WMMA).
std::string inFlightKernel(const std::string& cloneExtra, const std::string& blockExtra) {
    std::string ir = kernel(cloneExtra);
    const std::string blockWmma = wmma("0:7", "8:15", "16:23");
    const size_t at = ir.find(blockWmma, ir.find("label_PostLoopStore_Shared:")) + blockWmma.size();
    return ir.insert(at, blockExtra);
}

TEST_F(RegionCloneSingleStepTest, MemoryOpsInFlightAtTheJoin) {
    // The block waits for its local reads before the join, the clone does not: the block's waits
    // past the join would not hold on the jump.
    EXPECT_FALSE(jumps(inFlightKernel(dsWait(0) + dsLoads(2), dsWait(0) + dsLoads(2) + dsWait(0))));
    // 64 ds_loads after a full drain in the clone, the block's s_wait_dscnt 63 after them: DScnt
    // holds at most 63 (the 64th issue stalls), so both leave 63 in flight.
    EXPECT_TRUE(
        jumps(inFlightKernel(dsWait(0) + dsLoads(64), dsWait(0) + dsLoads(64) + dsWait(63))));
}

TEST_F(RegionCloneSingleStepTest, CounterAndExitWrites) {
    EXPECT_FALSE(jumps(kernel(salu("s14 = \"st.s_sub_u32\"(s14, 1)"))));
    EXPECT_FALSE(jumps(kernel(salu("s5 = \"st.s_mov_b32\"(0)"))));
}

}  // namespace
