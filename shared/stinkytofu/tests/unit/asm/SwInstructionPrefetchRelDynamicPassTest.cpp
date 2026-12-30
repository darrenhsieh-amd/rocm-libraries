// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Unit tests for SwInstructionPrefetchRelDynamicPass (Phase 1 + Phase 2).

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "TestHelpers.hpp"
#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/HwReg.hpp"
#include "stinkytofu/ir/asm/StinkyAsmDirectives.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/transforms/asm/InstructionSizeCosting.hpp"
#include "stinkytofu/transforms/asm/SwInstructionPrefetchRelDynamicPass.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchPostLoop.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchRelCommon.hpp"

using namespace stinkytofu;
using stinkytofu::test::createVAddInBlock;
using stinkytofu::test::setFunctionArch;

namespace {
void appendAlignDirective(BasicBlock* bb, int64_t alignBytes) {
    AsmDirective* d = IRBase::createIR<AsmDirective>();
    d->kind = AsmDirectiveKind::ALIGN;
    d->name = ".align";
    d->symbol = std::to_string(alignBytes);
    d->intValue = alignBytes;
    bb->appendIR(d);
}

StinkyInstruction* createVWmmaBf16InBlock(BasicBlock* bb, GfxArchID arch) {
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::v_wmma_f32_16x16x32_bf16, arch));
    inst->addDestReg(StinkyRegister("a", 0, 8));
    inst->addSrcReg(StinkyRegister("v", 8, 8));
    inst->addSrcReg(StinkyRegister("v", 16, 8));
    inst->addSrcReg(StinkyRegister("a", 0, 8));
    return inst;
}

/// Mirror sw_instruction_prefetch_rel_static.stir @at_p0_k0_wmma layout: P(0) inside 8 B WMMA.
/// Pre-insert total is exactly P(0)=32640 (pass no-op threshold).
void buildAtP0WmmaExactEndKernel(BasicBlock* bb, GfxArchID arch) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 32632);
    createVWmmaBf16InBlock(bb, arch);
}

/// Same anchor as @at_p0_k0_wmma but totalLayoutBytes > P(0) so Phase 2 runs.
void buildAboveP0WmmaKernel(BasicBlock* bb, GfxArchID arch) {
    buildAtP0WmmaExactEndKernel(bb, arch);
    createVAddInBlock(bb, arch, 3, 4, 5);
}

StinkyInstruction* createSLoadB32InBlock(BasicBlock* bb, GfxArchID arch, int dstReg, int addrReg) {
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* inst = builder.create(getMCIDByUOp(GFX::s_load_b32, arch));
    inst->addDestReg(StinkyRegister("s", dstReg, 1));
    inst->addSrcReg(StinkyRegister("s", addrReg, 2));
    return inst;
}

/// Same layout as buildAboveP0WmmaKernel, but with s_load_b32 as the first instruction, so an SMEM
/// replay group is still open at the insertion site, and as the 8 B P(0) anchor.
void buildAboveP0OpenSmemGroupKernel(BasicBlock* bb, GfxArchID arch) {
    createSLoadB32InBlock(bb, arch, 4, 0);
    appendAlignDirective(bb, 32632);
    createSLoadB32InBlock(bb, arch, 5, 2);
    createVAddInBlock(bb, arch, 3, 4, 5);
}

int parsePlanInsertCount(const std::string& text) {
    const std::string key = "PLAN_INSERT=";
    const auto pos = text.find(key);
    if (pos == std::string::npos) return -1;
    return std::atoi(text.c_str() + pos + key.size());
}

int countPrefetchInstPcRel(const BasicBlock& bb) {
    int c = 0;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const IRBase* n = it.getNodePtr();
        if (n->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(n);
        const char* m = inst.getHwInstDesc() ? inst.getHwInstDesc()->mnemonic : nullptr;
        if (m && std::strcmp(m, "s_prefetch_inst_pc_rel") == 0) ++c;
    }
    return c;
}

int countSWaitXcnt(const BasicBlock& bb) {
    int c = 0;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const IRBase* n = it.getNodePtr();
        if (n->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(n);
        const char* m = inst.getHwInstDesc() ? inst.getHwInstDesc()->mnemonic : nullptr;
        if (m && std::strcmp(m, "s_wait_xcnt") == 0) ++c;
    }
    return c;
}
}  // namespace

class SwInstructionPrefetchRelDynamicPassTest : public ::testing::Test {
   protected:
    void SetUp() override {
        arch = getGfxArchID(12, 5, 0);
        func = std::make_unique<Function>("sw_prefetch_dynamic_test");
        bb = func->createBasicBlock("entry");
        setFunctionArch(*func, arch);

        gemmConfig.arch = {12, 5, 0};
        gemmConfig.NumWaves = 1;
        gemmConfig.TileA0 = 16;
        gemmConfig.TileB0 = 16;
        gemmConfig.TileM0 = 16;
        gemmConfig.NumGRA = 1;
        gemmConfig.NumGRB = 1;
        gemmConfig.NumGRM = 1;
    }

    GfxArchID arch{};
    std::unique_ptr<Function> func;
    BasicBlock* bb{};
    GemmTileConfig gemmConfig{};
};

TEST_F(SwInstructionPrefetchRelDynamicPassTest, SmallBlock_BelowThreshold_NoPrefetchInserted) {
    for (int i = 0; i < 8; ++i) createVAddInBlock(bb, arch, 0, 1, 2);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, DebugFile_ContainsBelowThresholdMessage) {
    createVAddInBlock(bb, arch, 0, 1, 2);

    std::random_device rd;
    const std::filesystem::path outPath =
        std::filesystem::path(::testing::TempDir()) /
        ("st_sw_prefetch_dynamic_debug_" + std::to_string(rd()) + ".txt");

    {
        PassManager pm;
        registerAllAnalyses(pm.getAnalysisManager());
        pm.setGemmTileConfig(gemmConfig);
        pm.addPass(createSwInstructionPrefetchRelDynamicPass(outPath.string()));
        pm.run(*func);
    }

    std::ifstream in(outPath);
    ASSERT_TRUE(in) << "expected debug file at " << outPath;
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();
    std::error_code ec;
    std::filesystem::remove(outPath, ec);

    EXPECT_NE(text.find("[SwInstructionPrefetchRelDynamicPass]"), std::string::npos);
    EXPECT_NE(text.find("planned insert sites"), std::string::npos);
    EXPECT_NE(text.find("Phase 1 accumulate"), std::string::npos);
    EXPECT_NE(text.find("layoutGlobal="), std::string::npos);
    EXPECT_NE(text.find("blockLocalBytesPostCp="), std::string::npos);
    EXPECT_NE(text.find("accumExit="), std::string::npos);
    EXPECT_NE(text.find("accumBeforeGlobal="), std::string::npos);
    EXPECT_NE(text.find("accumAfterGlobal="), std::string::npos);
    EXPECT_NE(text.find("gateBefore="), std::string::npos);
    EXPECT_NE(text.find("no-op"), std::string::npos);
    EXPECT_NE(text.find("32640"), std::string::npos);
    EXPECT_NE(text.find("P(0)"), std::string::npos);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, Phase1Accum_LayoutGlobalPerInstruction) {
    for (int i = 0; i < 4; ++i) createVAddInBlock(bb, arch, 0, 1, 2);

    SwPrefetchRelPhase1Accum phase1;
    // No .set directives in this kernel; nullptr avoids linking collectAsmSetSymbolValues.
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);

    EXPECT_EQ(phase1.layoutStart[bb], 0);
    EXPECT_EQ(phase1.layoutGlobal.size(), 4u);
    EXPECT_EQ(phase1.accumByte[bb], 0);
    EXPECT_EQ(phase1.accumExit[bb], phase1.blockLocalBytesPostCp[bb]);
    EXPECT_EQ(phase1.blockLocalBytesPostCp[bb], 0);
    EXPECT_LT(phase1.totalLayoutBytes, kSwPrefetchFirstGlobalByte);

    int64_t expectedOffset = 0;
    for (auto it = bb->begin(); it != bb->end(); ++it) {
        if (it.getNodePtr()->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(it.getNodePtr());
        if (inst.getUnifiedOpcode() == GFX::PHI || inst.getUnifiedOpcode() == GFX::LABEL) continue;
        auto found = phase1.layoutGlobal.find(const_cast<StinkyInstruction*>(&inst));
        ASSERT_NE(found, phase1.layoutGlobal.end());
        EXPECT_EQ(found->second, expectedOffset);
        expectedOffset += getEffectiveBaseSizeInBytes(inst);
    }
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, ExactP0End_NoPrefetchInserted) {
    buildAtP0WmmaExactEndKernel(bb, arch);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);
    EXPECT_EQ(phase1.totalLayoutBytes, kSwPrefetchFirstGlobalByte);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, AboveP0Wmma_InsertsOnePrefetch) {
    buildAboveP0WmmaKernel(bb, arch);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
}

// The drain follows AsmCapsConfig::enableXnackReplay. These two go through the
// PassManager rather than calling the insert helper directly, so the capability
// is read the way a real run reads it. The kernel leaves an SMEM replay group
// open at the insertion site, so the relative prefetch there needs the drain.
TEST_F(SwInstructionPrefetchRelDynamicPassTest, XnackReplayOn_OpenSmemGroup_EmitsTheDrain) {
    buildAboveP0OpenSmemGroupKernel(bb, arch);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    AsmCapsConfig caps;
    caps.enableXnackReplay = true;
    pm.setAsmCapsConfig(caps);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
    EXPECT_EQ(countSWaitXcnt(*bb), 1);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       XnackReplayOff_OpenSmemGroup_KeepsThePrefetchAndDropsTheDrain) {
    buildAboveP0OpenSmemGroupKernel(bb, arch);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    AsmCapsConfig caps;
    caps.enableXnackReplay = false;
    pm.setAsmCapsConfig(caps);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    // Only the wait goes: dropping it must not cost the prefetch it guarded.
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
    EXPECT_EQ(countSWaitXcnt(*bb), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, AboveP0Wmma_PlanInsertMatchesIrCount) {
    buildAboveP0WmmaKernel(bb, arch);

    std::random_device rd;
    const std::filesystem::path outPath =
        std::filesystem::path(::testing::TempDir()) /
        ("st_sw_prefetch_dynamic_plan_" + std::to_string(rd()) + ".txt");

    {
        PassManager pm;
        registerAllAnalyses(pm.getAnalysisManager());
        pm.setGemmTileConfig(gemmConfig);
        pm.addPass(createSwInstructionPrefetchRelDynamicPass(outPath.string()));
        pm.run(*func);
    }

    std::ifstream in(outPath);
    ASSERT_TRUE(in) << "expected debug file at " << outPath;
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();
    std::error_code ec;
    std::filesystem::remove(outPath, ec);

    const int planInsert = parsePlanInsertCount(text);
    ASSERT_GE(planInsert, 0) << "missing PLAN_INSERT= in debug output";
    EXPECT_EQ(countPrefetchInstPcRel(*bb), planInsert);
    EXPECT_EQ(planInsert, 1);
    EXPECT_NE(text.find("Phase 2 complete"), std::string::npos);
    EXPECT_NE(text.find("totalPrefetchInserted=1"), std::string::npos);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       InsertSwPrefetchLabelsDynamic_BelowThreshold_ReturnsZero) {
    for (int i = 0; i < 8; ++i) createVAddInBlock(bb, arch, 0, 1, 2);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);

    const int inserted = insertSwPrefetchLabelsDynamic(
        *bb, phase1.layoutStart.at(bb), phase1.accumByte.at(bb), 0, arch, nullptr, nullptr,
        /*emitXnackWait=*/true, /*allowSwPrefetchInsertion=*/true);
    EXPECT_EQ(inserted, 0);
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
}

// A small post-CP block reached via a large alignment gap: the only post-CP byte is at layout
// 50000. The layoutStart-based anchor estimate returns P(0)=32640 (assumes contiguous fill), so its
// 4 KiB grid lands at ...,49024,53120 and misses [50000,50004). Phase 1 must record the *actual*
// first post-CP byte (50000) so the per-BB anchor grid still inserts here.
TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       PerBbAnchor_SmallPostCpBlockViaAlignmentGap_Inserts) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 50000);
    createVAddInBlock(bb, arch, 3, 4, 5);

    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(gemmConfig);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}));
    pm.run(*func);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
}

// A long fully-post-CP block (reached via alignment, so bbEntryAccum=0 diverges from the layout
// offset 35616) must get interior prefetches every 4 KiB (anchor, anchor+4096, ...), not one at the
// block start and one coalesced to the block end. This pins the layout-coordinate gating fix: the
// per-BB grid steps exactly 4096 B inside the block.
TEST_F(SwInstructionPrefetchRelDynamicPassTest, InteriorPerBbGridSteps4KiB) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 35616);
    for (int i = 0; i < 1400; ++i) createVAddInBlock(bb, arch, 0, 1, 2);  // 4 B each => ~5600 B

    const std::filesystem::path outPath =
        std::filesystem::temp_directory_path() / "st_perbb_interior_step.txt";
    {
        PassManager pm;
        registerAllAnalyses(pm.getAnalysisManager());
        pm.setGemmTileConfig(gemmConfig);
        pm.addPass(createSwInstructionPrefetchRelDynamicPass(outPath.string()));
        pm.run(*func);
    }
    std::ifstream in(outPath);
    std::stringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();

    // Anchor at the first post-CP byte (35616) and an interior point exactly +4096, both inserted
    // before a real instruction (never coalesced to the block end).
    EXPECT_NE(text.find("localK=0 P=35616"), std::string::npos);
    EXPECT_NE(text.find("localK=1 P=39712"), std::string::npos);
    EXPECT_EQ(text.find("bb_end_append action=PLAN_INSERT"), std::string::npos)
        << "interior grid point was wrongly coalesced to the block tail";
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 2);
}

// Phase 1 records the real first post-CP layout byte (honoring the alignment gap), not the
// contiguous layoutStart estimate of 32640.
TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       Phase1Accum_FirstPostCpLayoutByteHonorsAlignmentGap) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 50000);
    createVAddInBlock(bb, arch, 3, 4, 5);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);
    EXPECT_EQ(phase1.firstPostCpLayoutByte.at(bb), 50000);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       InsertSwPrefetchLabelsDynamicPerBbAnchor_InvalidAnchor_ReturnsZero) {
    for (int i = 0; i < 8; ++i) createVAddInBlock(bb, arch, 0, 1, 2);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);

    const int inserted = insertSwPrefetchLabelsDynamicPerBbAnchor(
        *bb, phase1.layoutStart.at(bb), phase1.accumByte.at(bb), kSwPrefetchNoPerBbGridAnchor, 0,
        arch, nullptr, nullptr, /*emitXnackWait=*/true, /*allowSwPrefetchInsertion=*/true);
    EXPECT_EQ(inserted, 0);
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       InsertSwPrefetchLabelsDynamicPerBbAnchor_AboveP0Wmma_InsertsPrefetch) {
    buildAboveP0WmmaKernel(bb, arch);

    SwPrefetchRelPhase1Accum phase1;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, phase1);

    const int64_t anchor = phase1.firstPostCpLayoutByte.at(bb);
    ASSERT_NE(anchor, kSwPrefetchNoPerBbGridAnchor);

    const int inserted = insertSwPrefetchLabelsDynamicPerBbAnchor(
        *bb, phase1.layoutStart.at(bb), phase1.accumByte.at(bb), anchor, 0, arch, nullptr, nullptr,
        /*emitXnackWait=*/true,
        /*allowSwPrefetchInsertion=*/true);
    EXPECT_GE(inserted, 1);
    EXPECT_EQ(countPrefetchInstPcRel(*bb), inserted);
}

namespace {
std::vector<std::pair<std::string, int>> realInsts(const BasicBlock& bb) {
    std::vector<std::pair<std::string, int>> out;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const IRBase* n = it.getNodePtr();
        if (n->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(n);
        if (inst.getUnifiedOpcode() == GFX::LABEL) continue;
        const char* m = inst.getHwInstDesc() ? inst.getHwInstDesc()->mnemonic : nullptr;
        if (m == nullptr) continue;
        int lit = 0;
        if (std::strcmp(m, "s_prefetch_inst_pc_rel") == 0) lit = inst.getSrcReg(0).literalInt;
        out.emplace_back(m, lit);
    }
    return out;
}

std::vector<int> prefetchKlengths(const BasicBlock& bb) {
    std::vector<int> out;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        const IRBase* n = it.getNodePtr();
        if (n->getType() != IRBase::IRType::StinkyTofu) continue;
        const StinkyInstruction& inst = *cast<StinkyInstruction>(n);
        const char* m = inst.getHwInstDesc() ? inst.getHwInstDesc()->mnemonic : nullptr;
        if (m != nullptr && std::strcmp(m, "s_prefetch_inst_pc_rel") == 0)
            out.push_back(inst.getSrcReg(2).literalInt);
    }
    return out;
}

int runRelDynamic(Function& func, const GemmTileConfig& cfg, int entryWindow) {
    PassManager pm;
    registerAllAnalyses(pm.getAnalysisManager());
    pm.setGemmTileConfig(cfg);
    pm.addPass(createSwInstructionPrefetchRelDynamicPass(std::string{}, true, entryWindow));
    pm.run(func);
    int c = 0;
    for (BasicBlock& b : func) c += countPrefetchInstPcRel(b);
    return c;
}
}  // namespace

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_LargeKernel_Covers255Lines) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 40000);

    runRelDynamic(*func, gemmConfig, 32640);
    const auto insts = realInsts(*bb);
    ASSERT_GE(insts.size(), 8u);
    for (int k = 0; k < 8; ++k) {
        EXPECT_EQ(insts[k].first, "s_prefetch_inst_pc_rel");
        EXPECT_EQ(insts[k].second, 4096 * k - 8 * (k + 1)) << "hint " << k;
    }
    const auto kl = prefetchKlengths(*bb);
    ASSERT_GE(kl.size(), 8u);
    for (int k = 0; k < 7; ++k) EXPECT_EQ(kl[k], 31) << "hint " << k;
    EXPECT_EQ(kl[7], 30);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_GoesBeforeFirstInstruction) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    const auto insts = realInsts(*bb);
    ASSERT_GE(insts.size(), 2u);
    EXPECT_EQ(insts[0].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[0].second, -8);
    EXPECT_EQ(insts[1].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[1].second, 4096 - 16);
    EXPECT_EQ(prefetchKlengths(*bb), (std::vector<int>{31, 31}));
}

namespace {
void createSetregInBlock(BasicBlock* bb, GfxArchID arch, uint16_t id, uint16_t offset,
                         uint16_t size, int value) {
    AsmIRBuilder builder(*bb, arch);
    StinkyInstruction* setreg = builder.create(getMCIDByUOp(GFX::s_setreg_IMM32_b32, arch));
    setreg->addDestReg(StinkyRegister::Hwreg(id, offset, size));
    setreg->addSrcReg(StinkyRegister(value));
}

std::vector<int> prefetchLiterals(const BasicBlock& bb) {
    std::vector<int> out;
    for (const auto& [mnemonic, lit] : realInsts(bb))
        if (mnemonic == "s_prefetch_inst_pc_rel") out.push_back(lit);
    return out;
}
}  // namespace

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_SkipsLeadingScalarPrefetchEnable) {
    const HwReg::SubField en = HwReg::modeScalarPrefetchEn(arch);
    createSetregInBlock(bb, arch, HwReg::ID_MODE, en.offset, en.size, 1);
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    const auto insts = realInsts(*bb);
    ASSERT_GE(insts.size(), 4u);
    EXPECT_EQ(insts[0].first, "s_setreg_IMM32_b32");
    EXPECT_EQ(insts[1].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[2].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[3].first, "v_add_f32");
    EXPECT_LT(insts[1].second, -8);
    EXPECT_EQ(insts[2].second - insts[1].second, 4096 - 8);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_DoesNotSkipOtherSetreg) {
    createSetregInBlock(bb, arch, HwReg::ID_MODE, 25, 1, 1);
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    const auto insts = realInsts(*bb);
    ASSERT_GE(insts.size(), 3u);
    EXPECT_EQ(insts[0].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[1].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[2].first, "s_setreg_IMM32_b32");
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       EntryWindow_ScalarPrefetchEnable_RunningTwiceInsertsOneSet) {
    const HwReg::SubField en = HwReg::modeScalarPrefetchEn(arch);
    createSetregInBlock(bb, arch, HwReg::ID_MODE, en.offset, en.size, 1);
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    EXPECT_EQ(prefetchLiterals(*bb).size(), 2u);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest,
       EntryWindow_EmptyEntryBlock_FollowsEnableSetregInBodyBlock) {
    const HwReg::SubField en = HwReg::modeScalarPrefetchEn(arch);
    BasicBlock* body = func->createBasicBlock("body");
    createVAddInBlock(body, arch, 0, 1, 2);
    createSetregInBlock(body, arch, HwReg::ID_SCHED_MODE_GFX12, 0, 2, 2);
    createSetregInBlock(body, arch, HwReg::ID_MODE, en.offset, en.size, 1);
    createVAddInBlock(body, arch, 3, 4, 5);
    appendAlignDirective(body, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    EXPECT_EQ(countPrefetchInstPcRel(*bb), 0);
    const auto insts = realInsts(*body);
    ASSERT_GE(insts.size(), 6u);
    EXPECT_EQ(insts[0].first, "v_add_f32");
    EXPECT_EQ(insts[1].first, "s_setreg_IMM32_b32");
    EXPECT_EQ(insts[2].first, "s_setreg_IMM32_b32");
    EXPECT_EQ(insts[3].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[4].first, "s_prefetch_inst_pc_rel");
    EXPECT_EQ(insts[5].first, "v_add_f32");
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_SmallKernel_IsClampedToTheKernel) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 1000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 32640), 1);
    EXPECT_EQ(prefetchKlengths(*bb), std::vector<int>{6});
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_KernelSmallerThanOneLine_HasNoHints) {
    for (int i = 0; i < 10; ++i) createVAddInBlock(bb, arch, 0, 1, 2);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 32640), 0);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_RunningTwiceInsertsOneSet) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    appendAlignDirective(bb, 12000);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 8192), 2);
}

TEST_F(SwInstructionPrefetchRelDynamicPassTest, EntryWindow_ZeroIsOff) {
    for (int i = 0; i < 10; ++i) createVAddInBlock(bb, arch, 0, 1, 2);
    EXPECT_EQ(runRelDynamic(*func, gemmConfig, 0), 0);
}

TEST(SwInstructionPrefetchRelDynamicDefaults, ModuleOptionsDefaultToOff) {
    const StinkyAsmModule::ModuleOptions opts{};
    EXPECT_EQ(opts.SwInstructionPrefetchEntryWindowBytes, 0);
    EXPECT_FALSE(opts.SwPrefetchPostLoop);
    EXPECT_FALSE(opts.SwPrefetchLeadOnly);
}

// ---------------------------------------------------------------------------------------------
// Post-loop prefetch. The kernel is a 4 B prologue, a main loop (a WMMA and 2 KiB of VALU, a
// self loop), and the code past it. Successors are wired the way the IR converter does, so nodes
// and reachability come from the CFG, not from layout fall-through.
namespace {
void addVAdds(BasicBlock* bb, GfxArchID arch, int count) {
    for (int i = 0; i < count; ++i) createVAddInBlock(bb, arch, 0, 1, 2);  // 4 B each
}

void wire(BasicBlock* from, BasicBlock* to) {
    from->addSuccessor(to);
    to->addPredecessor(from);
}

std::vector<StinkyInstruction*> prefetchesIn(BasicBlock& bb) {
    std::vector<StinkyInstruction*> out;
    for (auto it = bb.begin(); it != bb.end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst != nullptr && inst->getUnifiedOpcode() == GFX::s_prefetch_inst_pc_rel)
            out.push_back(inst);
    }
    return out;
}
}  // namespace

class SwPrefetchPostLoopTest : public SwInstructionPrefetchRelDynamicPassTest {
   protected:
    /// Prologue + main loop; returns the loop block (ends at 2012 B).
    BasicBlock* addMainLoop() {
        createVAddInBlock(bb, arch, 0, 1, 2);
        BasicBlock* loop = func->createBasicBlock("loop");
        createVWmmaBf16InBlock(loop, arch);
        addVAdds(loop, arch, 500);
        wire(bb, loop);
        wire(loop, loop);
        return loop;
    }

    BasicBlock* addBlock(const char* name, int vadds) {
        BasicBlock* block = func->createBasicBlock(name);
        addVAdds(block, arch, vadds);
        return block;
    }

    void run(bool postLoop, bool xnackReplay = false, bool leadOnly = false) {
        PassManager pm;
        registerAllAnalyses(pm.getAnalysisManager());
        pm.setGemmTileConfig(gemmConfig);
        AsmCapsConfig caps;
        caps.enableXnackReplay = xnackReplay;
        pm.setAsmCapsConfig(caps);
        pm.addPass(createSwInstructionPrefetchRelDynamicPass(
            std::string{}, true, static_cast<int>(kSwPrefetchFirstGlobalByte), postLoop, leadOnly));
        pm.run(*func);
    }

    void expectLeadAcross(const std::vector<BasicBlock*>& run);
    void expectLeadOnly(const std::vector<BasicBlock*>& node);

    /// Byte the k-th prefetch of \p burst fetches from, in the final layout.
    int64_t target(const std::vector<StinkyInstruction*>& burst, size_t k) {
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
        return layout.layoutGlobal.at(burst[k]) + getEffectiveBaseSizeInBytes(*burst[k]) +
               burst[k]->getSrcRegs()[0].getLiteralInt();
    }
};

// Nodes start at the first block past the main loop and at far jump targets (10 KiB away); a
// fall-through stays in its node. Each node covers what its entry reaches inside it.
TEST_F(SwPrefetchPostLoopTest, NodesStartAtFarJumpTargets) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* a = addBlock("a", 2500);
    BasicBlock* b = addBlock("b", 2500);
    BasicBlock* c = addBlock("c", 3000);
    wire(loop, a);
    wire(a, b);
    wire(a, c);
    wire(b, c);

    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    const SwPrefetchNodePlan plan = findSwPrefetchNodes(*func, layout);

    EXPECT_EQ(plan.mainLoopEnd, layout.layoutStart.at(a));
    ASSERT_EQ(plan.nodes.size(), 2u);
    EXPECT_EQ(plan.nodes[0].entry, a);
    EXPECT_EQ(plan.nodes[0].end, layout.layoutStart.at(c));
    EXPECT_EQ(plan.nodes[0].covered, (std::unordered_set<const BasicBlock*>{a, b}));
    EXPECT_EQ(plan.nodes[1].entry, c);
    EXPECT_EQ(plan.nodes[1].end, layout.totalLayoutBytes);
    EXPECT_FALSE(plan.nodes[0].hasWmma);
}

// A short jump (under 1 KiB) into a node from another node does not start a node, but the block
// it lands on, and what that block reaches, runs without the node's entry: not covered.
TEST_F(SwPrefetchPostLoopTest, BlockEnteredFromAnotherNodeIsNotCovered) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* a = addBlock("a", 2500);
    BasicBlock* c = addBlock("c", 50);  // 200 B: a -> d is a short jump past it
    BasicBlock* d = addBlock("d", 2500);
    BasicBlock* e = addBlock("e", 2500);
    BasicBlock* far = addBlock("far", 2000);
    wire(loop, a);
    wire(loop, c);  // from the main loop: far
    wire(a, d);
    wire(a, far);
    wire(c, d);
    wire(d, e);

    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    const SwPrefetchNodePlan plan = findSwPrefetchNodes(*func, layout);

    ASSERT_EQ(plan.nodes.size(), 3u);
    EXPECT_EQ(plan.nodes[1].entry, c);
    EXPECT_EQ(plan.nodes[1].covered, (std::unordered_set<const BasicBlock*>{c}));
    EXPECT_EQ(plan.nodes[2].entry, far);
}

// Split rule: a -> b (fall-through) or c, and b -> c; the join c starts a node past a's, so b
// (10 KiB a wave may skip) starts a node too. Each node's certain blocks: its entry, then the
// blocks post-dominating it inside the node. Without the rule b stays in a's node.
TEST_F(SwPrefetchPostLoopTest, SplitSideJoiningPastTheNodeStartsANode) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* a = addBlock("a", 2500);
    BasicBlock* b = addBlock("b", 2500);
    BasicBlock* c = addBlock("c", 3000);
    wire(loop, a);
    wire(a, b);
    wire(a, c);
    wire(b, c);

    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    ASSERT_EQ(findSwPrefetchNodes(*func, layout).nodes.size(), 2u);
    const SwPrefetchNodePlan plan = findSwPrefetchNodes(*func, layout, true);

    ASSERT_EQ(plan.nodes.size(), 3u);
    EXPECT_EQ(plan.nodes[0].entry, a);
    EXPECT_EQ(plan.nodes[0].end, layout.layoutStart.at(b));
    EXPECT_EQ(plan.nodes[0].next, b);
    EXPECT_EQ(plan.nodes[0].certain, (std::vector<const BasicBlock*>{a}));
    EXPECT_EQ(plan.nodes[1].entry, b);
    EXPECT_EQ(plan.nodes[1].certain, (std::vector<const BasicBlock*>{b}));
    EXPECT_EQ(plan.nodes[2].entry, c);
}

// Split rule: a side that joins again inside the node (a short skip, load C or not) stays in it,
// and so does a side that is a stub into a node (an s_branch: under 64 B to the node start) even
// when the node behind it is long. mid, 2 KiB up to the join far, starts a node.
TEST_F(SwPrefetchPostLoopTest, SplitSidesThatRejoinOrStubStayInTheNode) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* a = addBlock("a", 2500);
    BasicBlock* loadC = addBlock("loadC", 250);  // a -> d past it is a short jump
    BasicBlock* d = addBlock("d", 1000);
    BasicBlock* stub = addBlock("stub", 2);
    BasicBlock* mid = addBlock("mid", 500);  // stub -> far jumps over it: far
    BasicBlock* far = addBlock("far", 2500);
    wire(loop, a);
    wire(a, loadC);
    wire(a, d);
    wire(loadC, d);
    wire(d, stub);
    wire(d, mid);
    wire(stub, far);
    wire(mid, far);

    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    const SwPrefetchNodePlan plan = findSwPrefetchNodes(*func, layout, true);

    ASSERT_EQ(plan.nodes.size(), 3u);
    EXPECT_EQ(plan.nodes[0].entry, a);
    EXPECT_EQ(plan.nodes[0].certain, (std::vector<const BasicBlock*>{a, d}));
    EXPECT_EQ(plan.nodes[1].entry, mid);
    EXPECT_EQ(plan.nodes[2].entry, far);
}

// With post-loop prefetch the entry window stops at the main loop end (one 4 KiB hint instead of
// eight); each node's burst fetches its code from the first line past the burst up to
// the node end (at most 12 KiB), and the blocks it fetches get no grid prefetch.
TEST_F(SwPrefetchPostLoopTest, EntryWindowStopsAtTheLoopAndNodesFetchThemselves) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* a = addBlock("a", 900);
    BasicBlock* b = addBlock("b", 900);
    BasicBlock* c = addBlock("c", 6000);
    wire(loop, a);
    wire(a, b);
    wire(a, c);
    wire(b, c);

    run(true);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
    EXPECT_EQ(countPrefetchInstPcRel(*loop), 0);
    const std::vector<StinkyInstruction*> burstA = prefetchesIn(*a);
    const std::vector<StinkyInstruction*> burstC = prefetchesIn(*c);
    ASSERT_EQ(burstA.size(), 2u);  // a + b: 7.2 KB
    ASSERT_EQ(burstC.size(), 3u);  // 24 KB, capped at 12 KiB
    EXPECT_EQ(countPrefetchInstPcRel(*b), 0);

    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    const int64_t pastBurst =
        layout.layoutGlobal.at(burstA.back()) + getEffectiveBaseSizeInBytes(*burstA.back());
    EXPECT_EQ(target(burstA, 0), (pastBurst + 127) / 128 * 128);
    for (size_t k = 1; k < burstA.size(); ++k)
        EXPECT_EQ(target(burstA, k), target(burstA, 0) + static_cast<int64_t>(k) * 4096);
    // The last prefetch stops at the node end (c), the others fetch 32 lines.
    const int64_t left = layout.layoutStart.at(c) - target(burstA, burstA.size() - 1);
    const int64_t lines = burstA.back()->getSrcRegs()[2].getLiteralInt() + 1;
    EXPECT_GE(lines * 128, left);
    EXPECT_LT((lines - 1) * 128, left);
    EXPECT_EQ(burstA.front()->getSrcRegs()[2].getLiteralInt(), 31);
}

// A node inside the line its entry sits in gets neither a burst nor a grid prefetch: the wave
// is in that line already.
TEST_F(SwPrefetchPostLoopTest, NodeInsideItsEntryLineHasNoPrefetch) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* a = addBlock("a", 2500);
    BasicBlock* b = addBlock("b", 6000);
    BasicBlock* tiny = addBlock("tiny", 1);
    wire(loop, a);
    wire(a, b);
    wire(a, tiny);

    run(true);

    EXPECT_EQ(prefetchesIn(*a).size(), 3u);  // the cap
    EXPECT_EQ(countPrefetchInstPcRel(*tiny), 0);
}

// No prefetch starts past the kernel's last line: an address past the code can be unmapped. A
// burst is sized with slack, so for a last node a little under 4 KiB past the burst its second
// prefetch would start past the kernel end; it fetches the last line instead. Swept over node
// sizes, with the node wholly covered by its entry (prefetches trimmed to the node) and not (a
// block entered by a short jump from another node: 32 lines each). The kernel is past P(0).
TEST_F(SwPrefetchPostLoopTest, NoPrefetchStartsPastTheKernelEnd) {
    int clamped = 0;
    for (bool covered : {true, false}) {
        for (int vadds = 940; vadds <= 1040; vadds += 4) {
            SetUp();
            BasicBlock* loop = addMainLoop();
            BasicBlock* a = addBlock("a", 8000);  // 32 KB: the last node is past P(0)
            wire(loop, a);
            if (covered) {
                BasicBlock* c = addBlock("c", vadds);
                wire(a, c);  // far
            } else {
                BasicBlock* c = addBlock("c", 50);
                BasicBlock* d = addBlock("d", vadds);
                wire(loop, c);  // far
                wire(a, d);     // a short jump past c: d is not covered by c's entry
                wire(c, d);
            }

            run(true);

            SwPrefetchRelPhase1Accum layout;
            computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
            const int64_t lastLine = (layout.totalLayoutBytes - 1) / 128 * 128;
            for (BasicBlock& block : *func)
                for (StinkyInstruction* hint : prefetchesIn(block)) {
                    const int64_t from = target({hint}, 0);
                    EXPECT_LE(from / 128 * 128, lastLine)
                        << "covered=" << covered << " vadds=" << vadds << " in "
                        << block.getLabel();
                    if (from == lastLine && hint->getSrcRegs()[2].getLiteralInt() == 0) ++clamped;
                }
        }
    }
    EXPECT_GT(clamped, 0);  // the sweep reaches the case
}

// The hints can push the main loop past an alignment ahead of it (here 256 B more): the window
// still reaches the loop end in the final layout.
TEST_F(SwPrefetchPostLoopTest, EntryWindowFollowsTheLoopAcrossAnAlignment) {
    addVAdds(bb, arch, 62);  // 248 B: one 8 B hint crosses the 256 B alignment
    appendAlignDirective(bb, 256);
    BasicBlock* loop = func->createBasicBlock("loop");
    createVWmmaBf16InBlock(loop, arch);
    addVAdds(loop, arch, 1000);
    wire(bb, loop);
    wire(loop, loop);
    BasicBlock* a = addBlock("a", 8000);
    wire(loop, a);

    run(true);

    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    const int64_t loopEnd = layout.layoutStart.at(a);
    int64_t fetched = 0;
    for (StinkyInstruction* hint : prefetchesIn(*bb))
        fetched = std::max(fetched, target({hint}, 0) +
                                        (hint->getSrcRegs()[2].getLiteralInt() + 1) * int64_t{128});
    EXPECT_GE(fetched, loopEnd);
    EXPECT_LT(fetched - loopEnd, 128);
}

// Behind a lead burst (its node runs on past what it fetches, here through \p run): the burst
// goes first; every line past its reach is fetched by a prefetch at least 8 KiB ahead of it; the
// fetched ranges leave no gap to the run end; no grid prefetch repeats the burst; and what
// fetches ahead stops at the run end (the run ends at a branch).
void SwPrefetchPostLoopTest::expectLeadAcross(const std::vector<BasicBlock*>& run) {
    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    std::vector<StinkyInstruction*> pf;
    for (BasicBlock* b : run)
        for (StinkyInstruction* p : prefetchesIn(*b)) pf.push_back(p);
    constexpr size_t kBurst = 3;  // 12 KiB, the cap
    ASSERT_GT(pf.size(), kBurst);
    const int64_t start = layout.layoutStart.at(run.front());
    const int64_t end = layout.layoutStart.at(run.back()) + layout.blockLocalBytes.at(run.back());
    for (size_t k = 0; k < kBurst; ++k) EXPECT_EQ(layout.layoutGlobal.at(pf[k]), start + 8 * k);
    struct Range {
        int64_t pc, from, to;
        bool ahead;  // fetches past its own 4 KiB
    };
    std::vector<Range> ranges;
    for (StinkyInstruction* p : pf) {
        const int64_t from = target({p}, 0);
        const int64_t pc = layout.layoutGlobal.at(p);
        ranges.push_back(
            {pc, from, from / 128 * 128 + (p->getSrcRegs()[2].getLiteralInt() + 1) * int64_t{128},
             from > pc + 8});
    }
    int64_t burstEnd = 0;
    for (size_t k = 0; k < kBurst; ++k) burstEnd = std::max(burstEnd, ranges[k].to);
    // From the first line the burst fetches (the burst's own line is where the wave already is).
    for (int64_t line = ranges[0].from / 128 * 128; line < end; line += 128) {
        int64_t firstPc = -1;
        for (const Range& r : ranges)
            if (r.from <= line && line < r.to && (firstPc < 0 || r.pc < firstPc)) firstPc = r.pc;
        ASSERT_GE(firstPc, 0) << "line " << line << " is not fetched";
        if (line >= burstEnd) {
            EXPECT_LE(firstPc, line - 8192) << "line " << line;
        }
    }
    for (size_t k = kBurst; k < ranges.size(); ++k)
        EXPECT_GE(ranges[k].pc, burstEnd - int64_t{12} * 1024 - 128);
    for (const Range& r : ranges)
        if (r.ahead) {
            EXPECT_LE(r.to, (end + 127) / 128 * 128);
        }
}

// The node's entry block is longer than the burst (48 KiB).
TEST_F(SwPrefetchPostLoopTest, GridBehindALongEntryBlockFetchesAhead) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* before = addBlock("before", 9000);  // 36 KiB: big starts past P(0), like real code
    BasicBlock* big = addBlock("big", 12000);
    BasicBlock* x = addBlock("x", 2500);
    BasicBlock* y = addBlock("y", 2500);
    wire(loop, before);
    wire(before, big);
    wire(loop, big);
    wire(big, x);
    wire(big, y);
    wire(x, y);

    run(true);

    expectLeadAcross({big});
}

// A short entry block with a long block that always follows it (its only successor): one grid
// runs across both, starting in the block the burst covers.
TEST_F(SwPrefetchPostLoopTest, GridAcrossBlocksThatAlwaysFollowFetchesAhead) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* before = addBlock("before", 9000);
    BasicBlock* head = addBlock("head", 1000);
    BasicBlock* body = addBlock("body", 11000);
    BasicBlock* x = addBlock("x", 2500);
    BasicBlock* y = addBlock("y", 2500);
    wire(loop, before);
    wire(before, head);
    wire(loop, head);
    wire(head, body);
    wire(body, x);
    wire(body, y);
    wire(x, y);

    run(true);

    expectLeadAcross({head, body});
}

// A short branch that skips a small block (load C or not) and joins: the run goes on past it,
// and no grid prefetch goes into the block the branch can skip.
TEST_F(SwPrefetchPostLoopTest, GridRunsOnPastAForwardBranchThatJoins) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* before = addBlock("before", 9000);
    BasicBlock* head = addBlock("head", 10);
    BasicBlock* loadC = addBlock("loadC", 50);
    BasicBlock* body = addBlock("body", 12000);
    BasicBlock* x = addBlock("x", 2500);
    BasicBlock* y = addBlock("y", 2500);
    wire(loop, before);
    wire(before, head);
    wire(loop, head);
    wire(head, loadC);
    wire(head, body);
    wire(loadC, body);
    wire(body, x);
    wire(body, y);
    wire(x, y);

    run(true);

    std::vector<StinkyInstruction*> grid = prefetchesIn(*loadC);
    EXPECT_TRUE(grid.empty());
    std::vector<BasicBlock*> always{head, body};
    expectLeadAcross(always);
}

// A grid prefetch near a node's end stops there: past it is the next node, which a wave in this
// node does not run next (here node a ends in s_endpgm; c is entered from the main loop). When the
// node runs on into the next node, the grid keeps its 32 lines. The lead run stops at the inner
// loop, so the block past it gets the per-BB grid; swept over its size, so the grid's last
// prefetch lands at every distance from the node end.
TEST_F(SwPrefetchPostLoopTest, GridStopsAtTheNodeEnd) {
    int trimmed = 0;
    int kept = 0;
    for (bool runsOn : {false, true}) {
        for (int vadds = 2500; vadds < 3500; vadds += 100) {
            SetUp();
            BasicBlock* loop = addMainLoop();
            BasicBlock* before = addBlock("before", 9000);  // 36 KiB: the grid starts past P(0)
            BasicBlock* a = addBlock("a", 1000);
            BasicBlock* inner = addBlock("inner", 100);
            BasicBlock* tail = addBlock("tail", vadds);
            BasicBlock* c = addBlock("c", 6000);
            wire(loop, before);
            wire(before, a);
            wire(loop, a);
            wire(loop, c);  // far
            wire(a, inner);
            wire(inner, inner);
            wire(inner, tail);
            if (runsOn) wire(tail, c);

            run(true);

            SwPrefetchRelPhase1Accum layout;
            computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
            const int64_t end = layout.layoutStart.at(c);
            for (StinkyInstruction* p : prefetchesIn(*tail)) {
                const int64_t from = target({p}, 0);
                const int64_t lines = p->getSrcRegs()[2].getLiteralInt() + 1;
                const int64_t to = from / 128 * 128 + lines * 128;
                if (from / 128 * 128 + 32 * 128 <= end) continue;  // never reached the end
                if (runsOn) {
                    EXPECT_EQ(lines, 32) << "vadds=" << vadds;
                    ++kept;
                } else {
                    EXPECT_GE(to, end) << "vadds=" << vadds;
                    EXPECT_LT(to - end, 128) << "vadds=" << vadds;
                    ++trimmed;
                }
            }
        }
    }
    EXPECT_GT(trimmed, 0);  // the sweep reaches the case
    EXPECT_GT(kept, 0);
}

// Off, the same kernel keeps the 32 KiB entry window, no node bursts, and the grid past P(0).
TEST_F(SwPrefetchPostLoopTest, OffKeepsTheEntryWindowAndTheGrid) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* a = addBlock("a", 2500);
    BasicBlock* b = addBlock("b", 2500);
    BasicBlock* c = addBlock("c", 3000);
    wire(loop, a);
    wire(a, b);
    wire(a, c);
    wire(b, c);

    run(false);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 8);
    EXPECT_EQ(countPrefetchInstPcRel(*a), 0);
    EXPECT_GE(countPrefetchInstPcRel(*c), 1);
}

// A kernel inside P(0) is in the entry window already: post-loop prefetch changes nothing.
TEST_F(SwPrefetchPostLoopTest, KernelInsideTheEntryWindowIsUnchanged) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* a = addBlock("a", 2500);
    BasicBlock* c = addBlock("c", 2500);
    wire(loop, a);
    wire(a, c);

    run(true);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 6);  // 22 KiB
    EXPECT_EQ(countPrefetchInstPcRel(*a), 0);
    EXPECT_EQ(countPrefetchInstPcRel(*c), 0);
}

// Without a main loop there are no nodes: the pass runs as without post-loop prefetch.
TEST_F(SwPrefetchPostLoopTest, NoMainLoopNoNodes) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    BasicBlock* a = addBlock("a", 4000);
    BasicBlock* c = addBlock("c", 5000);
    wire(bb, a);
    wire(a, c);

    run(true);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 8);
    EXPECT_EQ(countPrefetchInstPcRel(*a), 0);
    EXPECT_GE(countPrefetchInstPcRel(*c), 1);
}

// A node burst follows the grid's XNACK rule: an SMEM replay group open across the fall-through
// into the node gets one s_wait_xcnt 0 ahead of the burst, and none when replay is off.
TEST_F(SwPrefetchPostLoopTest, BurstFollowsTheGridXnackRule) {
    for (bool replay : {true, false}) {
        SetUp();
        BasicBlock* loop = addMainLoop();
        createSLoadB32InBlock(loop, arch, 4, 0);
        BasicBlock* a = addBlock("a", 7500);
        BasicBlock* b = addBlock("b", 1000);
        wire(loop, a);
        wire(a, b);

        run(true, replay);

        // The burst, and the lead grid behind it.
        EXPECT_GE(prefetchesIn(*a).size(), 3u) << "replay=" << replay;
        EXPECT_EQ(countSWaitXcnt(*a), replay ? 1 : 0) << "replay=" << replay;
    }
}

// Lead-only (no per-BB grid), over the blocks of one node: no prefetch fetches the line it sits in;
// the burst goes first; every line from the burst's first line to the node end is fetched, those
// past the burst's reach by a prefetch at least 8 KiB ahead of them; a lead prefetch fetches no
// more than kLeadBytes + 4 KiB ahead, plus the 1 KiB a block it cannot go in (skipped, or a
// loop) spans at most in these kernels; and nothing is fetched past the node end.
void SwPrefetchPostLoopTest::expectLeadOnly(const std::vector<BasicBlock*>& node) {
    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    struct Range {
        int64_t pc, from, to;
    };
    std::vector<Range> ranges;
    for (BasicBlock* b : node)
        for (StinkyInstruction* p : prefetchesIn(*b)) {
            const int64_t from = target({p}, 0);
            ranges.push_back(
                {layout.layoutGlobal.at(p), from,
                 from / 128 * 128 + (p->getSrcRegs()[2].getLiteralInt() + 1) * int64_t{128}});
        }
    constexpr size_t kBurst = 3;
    ASSERT_GT(ranges.size(), kBurst);
    const int64_t start = layout.layoutStart.at(node.front());
    const int64_t end = layout.layoutStart.at(node.back()) + layout.blockLocalBytes.at(node.back());
    for (size_t k = 0; k < kBurst; ++k) EXPECT_EQ(ranges[k].pc, start + 8 * int64_t(k));
    int64_t burstEnd = 0;
    for (size_t k = 0; k < kBurst; ++k) burstEnd = std::max(burstEnd, ranges[k].to);
    for (size_t k = kBurst; k < ranges.size(); ++k)
        EXPECT_LE(ranges[k].from - ranges[k].pc, 12 * 1024 + 1024 + 128)
            << "the prefetch at " << ranges[k].pc;
    for (const Range& r : ranges) {
        EXPECT_GT(r.from / 128, r.pc / 128) << "the prefetch at " << r.pc;
        EXPECT_LE(r.to, (end + 127) / 128 * 128) << "the prefetch at " << r.pc;
    }
    for (int64_t line = ranges[0].from / 128 * 128; line < end; line += 128) {
        int64_t firstPc = -1;
        for (const Range& r : ranges)
            if (r.from / 128 * 128 <= line && line < r.to && (firstPc < 0 || r.pc < firstPc))
                firstPc = r.pc;
        ASSERT_GE(firstPc, 0) << "line " << line << " is not fetched";
        if (line >= burstEnd) {
            EXPECT_LE(firstPc, line - 8192) << "line " << line;
        }
    }
}

// Lead-only: each node is fetched ahead up to its end, and the kernel gets no grid anywhere: the
// prologue holds only the entry window, the main loop nothing. big -> y is a far jump (y is a node
// of its own) and joins x there, past big's node: x, which a wave may skip, starts a node (split
// rule) and gets a burst of its own; nothing in big fetches it.
TEST_F(SwPrefetchPostLoopTest, LeadOnlyFetchesAheadToTheNodeEnd) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* before = addBlock("before", 9000);
    BasicBlock* big = addBlock("big", 12000);
    BasicBlock* x = addBlock("x", 2500);
    BasicBlock* y = addBlock("y", 2500);
    wire(loop, before);
    wire(before, big);
    wire(loop, big);
    wire(big, x);
    wire(big, y);
    wire(x, y);

    run(true, false, true);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 1);
    EXPECT_EQ(countPrefetchInstPcRel(*loop), 0);
    expectLeadOnly({before});
    expectLeadOnly({big});
    EXPECT_EQ(countPrefetchInstPcRel(*x), 3);  // 10 KB: the burst fetches it all
    EXPECT_EQ(countPrefetchInstPcRel(*y), 3);
}

// Lead-only: a short branch that skips a small block (load C or not) and joins: the block it can
// skip holds no prefetch, and the node is fetched ahead past it.
TEST_F(SwPrefetchPostLoopTest, LeadOnlySkippedBlockHoldsNoPrefetch) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* before = addBlock("before", 9000);
    BasicBlock* head = addBlock("head", 10);
    BasicBlock* loadC = addBlock("loadC", 250);  // 1000 B: head -> body stays a short jump
    BasicBlock* body = addBlock("body", 12000);
    wire(loop, before);
    wire(before, head);
    wire(loop, head);
    wire(head, loadC);
    wire(head, body);
    wire(loadC, body);

    run(true, false, true);

    EXPECT_EQ(countPrefetchInstPcRel(*loadC), 0);
    expectLeadOnly({head, loadC, body});
}

// Lead-only: a branch out of the node (to another node, like an activation that runs elsewhere):
// the long block after it, which a wave may skip, starts a node (split rule) and is fetched ahead
// from its own entry; head, inside one line, gets nothing. Without lead-only the run stops at that
// branch and the long block gets the grid.
TEST_F(SwPrefetchPostLoopTest, LeadOnlyBranchOutOfTheNodeStartsANode) {
    for (bool leadOnly : {true, false}) {
        SetUp();
        BasicBlock* loop = addMainLoop();
        BasicBlock* before = addBlock("before", 9000);
        BasicBlock* head = addBlock("head", 10);
        BasicBlock* body = addBlock("body", 12000);
        BasicBlock* other = addBlock("other", 3000);
        wire(loop, before);
        wire(before, head);
        wire(loop, head);
        wire(head, other);  // far: a node of its own
        wire(head, body);
        wire(loop, other);

        run(true, false, leadOnly);

        if (leadOnly) {
            EXPECT_EQ(countPrefetchInstPcRel(*head), 0);
            expectLeadOnly({body});
            continue;
        }
        int ownCode = 0;  // grid prefetches fetching the 4 KiB they sit in
        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
        for (StinkyInstruction* p : prefetchesIn(*body))
            ownCode += target({p}, 0) / 128 == layout.layoutGlobal.at(p) / 128;
        EXPECT_GT(ownCode, 0);
    }
}

// Lead-only: head branches to a node far away or runs on into tail, under a line (too short to
// start a node). Only head runs for certain: the burst stops at its last line, short of tail's.
TEST_F(SwPrefetchPostLoopTest, LeadOnlyBurstStopsAtTheLastCertainLine) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* before = addBlock("before", 9000);
    BasicBlock* head = addBlock("head", 1500);
    BasicBlock* tail = addBlock("tail", 31);
    BasicBlock* far = addBlock("far", 3000);
    wire(loop, before);
    wire(before, head);
    wire(loop, head);
    wire(head, tail);
    wire(head, far);
    wire(loop, far);

    run(true, false, true);

    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    const auto lineEnd = [&](BasicBlock* b) {
        return (layout.layoutStart.at(b) + layout.blockLocalBytes.at(b) + 127) / 128 * 128;
    };
    ASSERT_GT(lineEnd(tail), lineEnd(head));
    const std::vector<StinkyInstruction*> burst = prefetchesIn(*head);
    ASSERT_FALSE(burst.empty());
    int64_t reach = 0;
    for (size_t k = 0; k < burst.size(); ++k) {
        const int64_t from = target(burst, k);
        const int64_t to = from / 128 * 128 + (burst[k]->getSrcRegs()[2].getLiteralInt() + 1) * 128;
        EXPECT_LE(to, lineEnd(head)) << "prefetch " << k;
        reach = std::max(reach, to);
    }
    EXPECT_EQ(reach, lineEnd(head));
}

// Lead-only: a node whose last certain block ends in a jump to another node (an activation
// jumping to its join block far away): one prefetch about kLeadBytes ahead of the jump fetches the
// target's first line. The target's own burst runs only once the jump is taken. A node that only
// branches there (no jump instruction at its end), or one under a line long (no spot a line ahead
// of the jump), gets no such prefetch.
TEST_F(SwPrefetchPostLoopTest, LeadOnlyJumpToAnotherNodeFetchesItsHeadAhead) {
    struct Case {
        bool jump;
        int vadds;
        int fetching;
    };
    for (const Case c : {Case{true, 5000, 1}, Case{false, 5000, 0}, Case{true, 20, 0}}) {
        const bool jump = c.jump;
        SetUp();
        BasicBlock* loop = addMainLoop();
        BasicBlock* act = addBlock("act", c.vadds);   // 20 KB, or 80 B
        BasicBlock* other = addBlock("other", 9000);  // the kernel past the CP preload's 32 KB
        BasicBlock* join = addBlock("join", 10);
        if (jump) {
            AsmIRBuilder builder(*act, arch);
            builder.create(getMCIDByUOp(GFX::s_branch, arch))->addModifier(LabelData("join"));
        }
        wire(loop, act);
        wire(act, join);
        wire(loop, other);
        wire(other, join);

        run(true, false, true);

        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
        const int64_t joinLine = layout.layoutStart.at(join) / 128 * 128;
        int64_t jumpPc = -1;
        for (auto it = act->begin(); it != act->end(); ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                inst != nullptr && inst->getUnifiedOpcode() == GFX::s_branch)
                jumpPc = layout.layoutGlobal.at(inst);
        int fetching = 0;
        const std::vector<StinkyInstruction*> pfs = prefetchesIn(*act);
        for (size_t k = 0; k < pfs.size(); ++k) {
            if (target(pfs, k) / 128 * 128 != joinLine) continue;
            ++fetching;
            // kLeadBytes ahead in the layout it is planned in; lead prefetches placed after it
            // in front of the jump push the jump a few bytes further.
            EXPECT_GE(jumpPc - layout.layoutGlobal.at(pfs[k]), 8192) << "jump=" << jump;
            EXPECT_LT(jumpPc - layout.layoutGlobal.at(pfs[k]), 8192 + 1024) << "jump=" << jump;
        }
        EXPECT_EQ(fetching, c.fetching) << "jump=" << jump << " vadds=" << c.vadds;
    }
}

// Lead-only: a loop inside the node (its back branch is short) holds no prefetch; the prefetches
// before it fetch its body, and the code past it is fetched ahead as before.
TEST_F(SwPrefetchPostLoopTest, LeadOnlyLoopInTheNodeHoldsNoPrefetch) {
    BasicBlock* loop = addMainLoop();
    BasicBlock* before = addBlock("before", 9000);
    BasicBlock* a = addBlock("a", 4000);
    BasicBlock* inner = addBlock("inner", 200);
    BasicBlock* tail = addBlock("tail", 8000);
    wire(loop, before);
    wire(before, a);
    wire(loop, a);
    wire(a, inner);
    wire(inner, inner);
    wire(inner, tail);

    run(true, false, true);

    EXPECT_EQ(countPrefetchInstPcRel(*inner), 0);
    expectLeadOnly({a, inner, tail});
}

// Lead-only without a main loop: no nodes, and no grid either; only the entry window.
TEST_F(SwPrefetchPostLoopTest, LeadOnlyWithoutNodesHasOnlyTheEntryWindow) {
    createVAddInBlock(bb, arch, 0, 1, 2);
    BasicBlock* a = addBlock("a", 4000);
    BasicBlock* c = addBlock("c", 5000);
    wire(bb, a);
    wire(a, c);

    run(true, false, true);

    EXPECT_EQ(countPrefetchInstPcRel(*bb), 8);
    EXPECT_EQ(countPrefetchInstPcRel(*a), 0);
    EXPECT_EQ(countPrefetchInstPcRel(*c), 0);
}
