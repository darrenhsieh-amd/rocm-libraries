// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Two-stage instruction prefetch, stage one: the prologue prefetches each node's head with a
// length the tile picks from the window's values.

#include <gtest/gtest.h>

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/serialization/asm/IRConverter.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/transforms/asm/CFGBuilderPass.hpp"
#include "stinkytofu/transforms/asm/InstructionSizeCosting.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchRelCommon.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchTwoStage.hpp"

using namespace stinkytofu;

namespace {

std::string salu(const std::string& text) {
    return "  " + text + " { issueCycles = 1, latencyCycles = 1 }\n";
}

std::string wmma() {
    return "  v[0:7] = \"st.v_wmma_f32_16x16x32_bf16\"(v[8:15], v[16:23], v[0:7]) { issueCycles = "
           "8, latencyCycles = 16, mod.mfma = { reuseA = false, reuseB = false } }\n";
}

/// \p kib KiB of 4 B VALU.
std::string pad(int kib) {
    std::string out;
    for (int i = 0; i < kib * 256; ++i)
        out += "  v2 = \"st.v_add_f32\"(2.0, v1) { issueCycles = 1, latencyCycles = 5 }\n";
    return out;
}

std::string loopCopy(const std::string& label, const std::string& exitBranch) {
    return label + ":\n" + wmma() + pad(1) + salu("s14 = \"st.s_sub_u32\"(s14, 1)") +
           salu("SCC0 = \"st.s_cmp_le_u32\"(s14, s6)") + salu(exitBranch);
}

/// A PostLoopStoreInNll shape: plsinExit s6 and LoopCounterL s14 set before the window, lastCopy
/// s64 after it (an s_mul: no SCC write); three loop copies, the i-th exit to the node of copy i +
/// 1; LoopEndL then picks a branch on s30 (a VALU result: not known at the window) and jumps to
/// End. \p beforeWindow / \p afterWindow go right around the window. With \p edge, End tests
/// (s20 & 255) > 0 (s20 set before the kernel, like a kernarg) and jumps to a far Edge node.
std::string kernel(const std::string& beforeWindow = "", const std::string& afterWindow = "",
                   bool edge = false) {
    const std::string end =
        edge ? pad(1) + salu("s40 = \"st.s_and_b32\"(s20, 255)") +
                   salu("SCC3 = \"st.s_cmp_gt_u32\"(s40, 0)") +
                   salu("\"st.s_cbranch_scc1\"(label_Edge, SCC3)") + "label_NonEdge:\n" + pad(4) +
                   salu("\"st.s_endpgm\"()") + "label_Edge:\n" + pad(8) + salu("\"st.s_endpgm\"()")
             : pad(10) + salu("\"st.s_endpgm\"()");
    return "label_start:\n" + salu("s6 = \"st.s_mov_b32\"(1)") + salu("s14 = \"st.s_mov_b32\"(7)") +
           "  s30 = \"st.v_readfirstlane_b32\"(v1) { issueCycles = 1, latencyCycles = 5 }\n" +
           pad(1) + beforeWindow + salu("\"st.s_wait_tensorcnt\"(0)") + afterWindow +
           salu("s64 = \"st.s_mul_i32\"(s14, 3)") +
           loopCopy("label_LoopBeginL", "\"st.s_cbranch_scc1\"(label_Entry1, SCC0)") +
           loopCopy("label_L1", "\"st.s_cbranch_scc1\"(label_Entry2, SCC0)") +
           loopCopy("label_L2", "\"st.s_cbranch_scc0\"(label_LoopBeginL, SCC0)") +
           "label_LoopEndL:\n" + salu("SCC1 = \"st.s_cmp_eq_u32\"(s30, 0)") +
           salu("\"st.s_cbranch_scc1\"(label_End, SCC1)") + "label_LoopEndL_rest:\n" + pad(2) +
           salu("\"st.s_branch\"(label_End)") + "label_Entry1:\n" + pad(8) +
           salu("\"st.s_branch\"(label_End)") + "label_Entry2:\n" + pad(8) +
           salu("\"st.s_branch\"(label_End)") + "label_End:\n" + end;
}

class SwPrefetchStageOneTest : public ::testing::Test {
   protected:
    std::array<int, 3> archArr{12, 5, 0};
    GfxArchID arch = getGfxArchID(12, 5, 0);
    std::unique_ptr<StinkyIRConverter> converter;
    Function* func = nullptr;
    std::optional<SwPrefetchStageOne> stageOne;
    std::ostringstream dbg;

    BasicBlock* block(const std::string& label) {
        for (BasicBlock& bb : *func)
            if (bb.getLabel() == label) return &bb;
        return nullptr;
    }

    StinkyInstruction* find(BasicBlock* bb, uint16_t op, int nth = 0) {
        for (auto it = bb->begin(); it != bb->end(); ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                inst && inst->getUnifiedOpcode() == op && nth-- == 0)
                return inst;
        return nullptr;
    }

    void build(const std::string& ir, bool tags = true) {
        converter = std::make_unique<StinkyIRConverter>(archArr);  // owns func
        func = converter->convertToFunction(ir);
        ASSERT_NE(func, nullptr);
        PassManager pm;
        GemmTileConfig config;
        config.arch = archArr;
        pm.setGemmTileConfig(config);
        pm.addPass(createCFGBuilderPass());
        pm.run(*func);

        SwPrefetchRelPhase1Accum layout;
        computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
        const SwPrefetchNodePlan plan = findSwPrefetchNodes(*func, layout);
        SwPrefetchStageOneTags t;
        if (tags) {
            t.counter = 14;
            t.exit = 6;
            t.lastCopyRange = {find(block("label_start"), GFX::s_mul_i32)};
        }
        stageOne = insertSwPrefetchStageOne(*func, plan, layout, t, arch, false, &dbg);
        if (!stageOne) return;
        SwPrefetchRelPhase1Accum finalLayout;
        computeSwPrefetchRelPhase1Accum(*func, nullptr, finalLayout);
        patchSwPrefetchStageOne(*stageOne, finalLayout);
    }

    /// Lines \p pf fetches when the window sees \p regs: runs the stage-one SALUs in front of it.
    int lines(const SwPrefetchStageOne::Prefetch& pf, std::map<std::string, int> regs) {
        const auto& srcs = pf.inst->getSrcRegs();
        const int klength = srcs[2].getLiteralInt();
        if (!srcs[1].isRegister()) return klength + 1;
        static const std::set<uint16_t> kOps = {
            GFX::s_mov_b32,    GFX::s_cselect_b32, GFX::s_cmp_eq_u32, GFX::s_cmp_lg_u32,
            GFX::s_cmp_le_u32, GFX::s_cmp_gt_u32,  GFX::s_cmp_ge_u32, GFX::s_and_b32,
            GFX::s_or_b32,     GFX::s_add_u32,     GFX::s_bitcmp1_b32, GFX::s_prefetch_inst_pc_rel};
        // Back to the first stage-one SALU (lastCopy's s_mul stops it).
        IRBase* node = pf.inst;
        while (node->getPrev() != nullptr) {
            auto* prev = dyn_cast<StinkyInstruction>(node->getPrev());
            if (prev == nullptr || kOps.count(prev->getUnifiedOpcode()) == 0) break;
            node = prev;
        }
        const auto value = [&](const StinkyRegister& r) -> uint32_t {
            if (!r.isRegister()) return static_cast<uint32_t>(r.getLiteralInt());
            return static_cast<uint32_t>(regs.at("s" + std::to_string(r.reg.idx)));
        };
        bool scc = false;
        for (; node != pf.inst; node = node->getNext()) {
            auto* inst = cast<StinkyInstruction>(node);
            const auto& s = inst->getSrcRegs();
            const auto dst = [&] { return "s" + std::to_string(inst->getDestRegs()[0].reg.idx); };
            const auto set = [&](uint32_t v) { regs[dst()] = static_cast<int>(v); };
            switch (inst->getUnifiedOpcode()) {
                case GFX::s_cmp_eq_u32:
                    scc = value(s[0]) == value(s[1]);
                    break;
                case GFX::s_cmp_lg_u32:
                    scc = value(s[0]) != value(s[1]);
                    break;
                case GFX::s_cmp_le_u32:
                    scc = value(s[0]) <= value(s[1]);
                    break;
                case GFX::s_cmp_gt_u32:
                    scc = value(s[0]) > value(s[1]);
                    break;
                case GFX::s_cmp_ge_u32:
                    scc = value(s[0]) >= value(s[1]);
                    break;
                case GFX::s_bitcmp1_b32:
                    scc = ((value(s[0]) >> value(s[1])) & 1) != 0;
                    break;
                case GFX::s_mov_b32:
                    set(value(s[0]));
                    break;
                case GFX::s_cselect_b32:
                    set(scc ? value(s[0]) : value(s[1]));
                    break;
                case GFX::s_and_b32:
                    set(value(s[0]) & value(s[1]));
                    scc = (value(s[0]) & value(s[1])) != 0;
                    break;
                case GFX::s_or_b32:
                    set(value(s[0]) | value(s[1]));
                    break;
                case GFX::s_add_u32:
                    set(value(s[0]) + value(s[1]));
                    break;
                default:
                    break;
            }
        }
        return static_cast<int>(((value(srcs[1]) + static_cast<uint32_t>(klength)) & 31) + 1);
    }

    const SwPrefetchStageOne::Prefetch* prefetch(const std::string& node, int part = 0) {
        for (const auto& pf : stageOne->prefetches)
            if (pf.node->getLabel() == node && pf.part == part) return &pf;
        return nullptr;
    }
};

// Each loop exit's node gets its head (4 KiB, a second 4 KiB with no WMMA) when lastCopy says the
// tile leaves the loop there, one line otherwise. lastCopy, computed past the window, moves in
// front of it. A later branch on a VALU result is not known at the window: inside a node it
// counts as both ways, and both its arms joining again leave the condition as it was.
TEST_F(SwPrefetchStageOneTest, LoopExitNodesFollowLastCopy) {
    build(kernel());
    ASSERT_TRUE(stageOne.has_value()) << dbg.str();
    BasicBlock* start = block("label_start");
    StinkyInstruction* wait = find(start, GFX::s_wait_tensorcnt);
    StinkyInstruction* lastCopy = find(start, GFX::s_mul_i32);
    ASSERT_NE(wait, nullptr);
    // lastCopy and every stage-one instruction sit in front of the window.
    bool pastWait = false;
    for (auto it = start->begin(); it != start->end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == wait) pastWait = true;
        if (inst == lastCopy || (inst && inst->getUnifiedOpcode() == GFX::s_prefetch_inst_pc_rel))
            EXPECT_FALSE(pastWait);
    }

    SwPrefetchRelPhase1Accum layout;
    computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
    const std::map<std::string, std::pair<int, int>> want = {
        // node -> copy whose exit reaches it (lastCopy value)
        {"label_LoopEndL", {0, 0}},
        {"label_Entry1", {1, 1}},
        {"label_Entry2", {2, 2}}};
    for (const auto& [label, lc] : want) {
        const auto* pf = prefetch(label);
        ASSERT_NE(pf, nullptr) << label << "\n" << dbg.str();
        const int64_t start = layout.layoutStart.at(block(label)) / 128 * 128;
        EXPECT_EQ(layout.layoutGlobal.at(pf->inst) + getEffectiveBaseSizeInBytes(*pf->inst) +
                      pf->inst->getSrcRegs()[0].getLiteralInt(),
                  start);
        for (int v = 0; v < 3; ++v) {
            const int got = lines(*pf, {{"s6", 1}, {"s14", 7}, {"s64", v}});
            if (v != lc.first)
                EXPECT_EQ(got, 1) << label << " lastCopy " << v;
            else
                EXPECT_GT(got, 1) << label << " lastCopy " << v;
        }
    }
    // Entry1 is 8 KiB of VALU: both heads, 32 lines each, for lastCopy 1.
    const auto* second = prefetch("label_Entry1", 1);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(lines(*second, {{"s6", 1}, {"s14", 7}, {"s64", 1}}), 32);
    EXPECT_EQ(stageOne->headBytes.at(block("label_Entry1")), 8192);
    // LoopEndL runs to its end (2 KiB + its first block) for lastCopy 0, the s30 branch either way.
    const int64_t loopEndLen = layout.layoutStart.at(block("label_Entry1")) -
                               layout.layoutStart.at(block("label_LoopEndL")) / 128 * 128;
    EXPECT_EQ(lines(*prefetch("label_LoopEndL"), {{"s6", 1}, {"s14", 7}, {"s64", 0}}),
              (loopEndLen + 127) / 128);
    // Every path reaches End (the s30 branch either jumps there or falls through to it): a
    // fixed full head, no select.
    for (int part = 0; part < 2; ++part) {
        const auto* end = prefetch("label_End", part);
        ASSERT_NE(end, nullptr);
        EXPECT_FALSE(end->inst->getSrcRegs()[1].isRegister() &&
                     end->inst->getSrcRegs()[1].reg.type == RegType::S);
        EXPECT_EQ(lines(*end, {}), 32);
    }
}

// A branch whose compare reads an SGPR its own block computes, from one that holds the same value
// at the window (a kernarg): the window repeats the SALU into a scratch SGPR and the compare, so
// the far node it selects (an edge tile's store) gets its head only when the tile takes it.
TEST_F(SwPrefetchStageOneTest, RecomputedCompareSelectsTheNode) {
    build(kernel("", "", true));
    ASSERT_TRUE(stageOne.has_value()) << dbg.str();
    const auto* edge = prefetch("label_Edge");
    ASSERT_NE(edge, nullptr) << dbg.str();
    // End runs on every path; Edge only when (s20 & 255) > 0.
    const std::map<std::string, int> base = {{"s6", 1}, {"s14", 7}, {"s64", 0}};
    auto with = [&](int s20) {
        auto r = base;
        r["s20"] = s20;
        return r;
    };
    EXPECT_EQ(lines(*edge, with(0x100)), 1);
    EXPECT_EQ(lines(*edge, with(0x101)), 32);
    // The repeated s_and writes a scratch SGPR: s40 keeps no write in front of the window.
    BasicBlock* start = block("label_start");
    for (auto it = start->begin(); it != start->end(); ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()))
            for (const StinkyRegister& d : inst->getDestRegs())
                EXPECT_FALSE(d.isRegister() && d.reg.type == RegType::S && d.reg.idx == 40);
}

// Without the group tags nothing tells the loop exits apart: no node gets stage one, and the
// IR is left as it was.
TEST_F(SwPrefetchStageOneTest, NoTagsNoStageOne) {
    build(kernel(), false);
    EXPECT_FALSE(stageOne.has_value());
    BasicBlock* start = block("label_start");
    EXPECT_EQ(find(start, GFX::s_prefetch_inst_pc_rel), nullptr);
}

// SCC live across the window (set before it, read after it): its writer moves past the stage-one
// code, right in front of the window, so the reader still sees its value.
TEST_F(SwPrefetchStageOneTest, SccWriterMovesPastTheStageOneCode) {
    build(kernel(salu("SCC2 = \"st.s_cmp_eq_u32\"(s14, 0)"),
                 salu("s20 = \"st.s_cselect_b32\"(1, 0, SCC2)")));
    ASSERT_TRUE(stageOne.has_value()) << dbg.str();
    BasicBlock* start = block("label_start");
    StinkyInstruction* wait = find(start, GFX::s_wait_tensorcnt);
    ASSERT_NE(wait, nullptr);
    // The writer is the last instruction in front of the window, after every stage-one prefetch.
    auto* before = dyn_cast<StinkyInstruction>(wait->getPrev());
    ASSERT_NE(before, nullptr);
    EXPECT_EQ(before->getUnifiedOpcode(), GFX::s_cmp_eq_u32);
    EXPECT_EQ(before->getSrcRegs()[0].reg.idx, 14u);
}

// The SCC writer cannot move when something between it and the window reads what it writes: no
// stage one, and lastCopy stays where the scheduler put it.
TEST_F(SwPrefetchStageOneTest, SccLiveAtTheWindowLeavesTheIrAlone) {
    build(kernel(salu("s20 = \"st.s_and_b32\"(s14, 1)") + salu("s21 = \"st.s_mov_b32\"(s20)"),
                 salu("s22 = \"st.s_cselect_b32\"(1, 0, SCC2)")));
    EXPECT_FALSE(stageOne.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("SCC is live at the window"), std::string::npos) << dbg.str();
    BasicBlock* start = block("label_start");
    EXPECT_EQ(find(start, GFX::s_prefetch_inst_pc_rel), nullptr);
    // lastCopy is still past the window.
    bool pastWait = false;
    for (auto it = start->begin(); it != start->end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst && inst->getUnifiedOpcode() == GFX::s_wait_tensorcnt) pastWait = true;
        if (inst && inst->getUnifiedOpcode() == GFX::s_mul_i32) EXPECT_TRUE(pastWait);
    }
}

// A VALU write between the window and lastCopy that lastCopy reads: it cannot move, so the
// loop exits cannot be told apart.
TEST_F(SwPrefetchStageOneTest, LastCopyThatCannotMoveIsNotUsed) {
    build(kernel(
        "", "  s14 = \"st.v_readfirstlane_b32\"(v3) { issueCycles = 1, latencyCycles = 5 }\n"));
    EXPECT_NE(dbg.str().find("lastCopy unusable"), std::string::npos) << dbg.str();
    if (stageOne) EXPECT_EQ(prefetch("label_Entry1"), nullptr);
}

}  // namespace
