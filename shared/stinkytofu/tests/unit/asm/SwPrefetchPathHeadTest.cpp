// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Path head prefetch (post-loop instruction prefetch): a decision tree in front of the window
// prefetches the head of every node the tile's path runs past the main loop.

#include <gtest/gtest.h>

#include <array>
#include <functional>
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
#include "stinkytofu/ir/asm/StinkySignature.hpp"
#include "stinkytofu/serialization/asm/IRConverter.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/transforms/asm/CFGBuilderPass.hpp"
#include "stinkytofu/transforms/asm/InstructionSizeCosting.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchPostLoop.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchRelCommon.hpp"

using namespace stinkytofu;

namespace {

constexpr int64_t kLine = 128;

std::string salu(const std::string& text) {
    return "  " + text + " { issueCycles = 1, latencyCycles = 1 }\n";
}

std::string wmma() {
    return "  v[0:7] = \"st.v_wmma_f32_16x16x32_bf16\"(v[8:15], v[16:23], v[0:7]) { issueCycles = "
           "8, latencyCycles = 16, mod.mfma = { reuseA = false, reuseB = false } }\n";
}

/// \p lines 128 B lines of 4 B VALU.
std::string pad(int lines) {
    std::string out;
    for (int i = 0; i < lines * 32; ++i)
        out += "  v2 = \"st.v_add_f32\"(2.0, v1) { issueCycles = 1, latencyCycles = 5 }\n";
    return out;
}

std::string branch(const std::string& op, const std::string& label, const std::string& scc) {
    return salu("\"st." + op + "\"(" + label + ", " + scc + ")");
}

std::string loopCopy(const std::string& label, const std::string& exitBranch) {
    return label + ":\n" + wmma() + pad(8) + salu("s14 = \"st.s_sub_u32\"(s14, 1)") +
           salu("SCC0 = \"st.s_cmp_le_u32\"(s14, s6)") + exitBranch;
}

/// A PostLoopStoreInNll shape. In front of the window: plsinExit s6 = (GSU s41 == 1),
/// LoopCounterL s14, an opaque s30 (a VALU result). Past it: lastCopy s64 = s15 (tagged). Three
/// loop copies; the exit of copy i reaches the node of copy i + 1 (Entry1, Entry2, LoopEndL).
/// Past the loop:
///   LoopEndL: plsinExit? -> Plsin (far). Orig: wave parity (s5 bit 0) picks a 1-line or a 4-line
///   block, then edge = (s20 & 255) > 0 (through an s_mov of 0) -> Edge (far); NonEdge holds an
///   opaque diamond (both ways) and an opaque jump to Opaque (far).
///   Plsin: parity -> a 2-line or a 20-line block. Entry1 (WMMA, 40 lines) and Entry2 (10 lines)
///   jump to Plsin. Edge: 70 lines, no WMMA (an 8 KiB head). Opaque: 2 lines.
/// \p beforeWindow / \p afterWindow go right around the window.
// The kernel's first data load: early anchors go behind it.
const std::string kFirstLoad =
    "  \"st.tensor_load_to_lds\"(s[0:3], s[10:17]) { issueCycles = 1, latencyCycles = 1 }\n";

std::string kernel(const std::string& beforeWindow = "", const std::string& afterWindow = "") {
    return "label_start:\n" + salu("s6 = \"st.s_mov_b32\"(1)") + kFirstLoad +
           salu("SCC1 = \"st.s_cmp_eq_u32\"(s41, 1)") +
           salu("s6 = \"st.s_cselect_b32\"(s6, 0, SCC1)") + salu("s14 = \"st.s_mov_b32\"(7)") +
           "  s30 = \"st.v_readfirstlane_b32\"(v1) { issueCycles = 1, latencyCycles = 5 }\n" +
           pad(2) + beforeWindow + salu("\"st.s_wait_tensorcnt\"(0)") + afterWindow +
           salu("s64 = \"st.s_mul_i32\"(s15, 1)") +
           loopCopy("label_LoopBeginL", branch("s_cbranch_scc1", "label_Entry1", "SCC0")) +
           loopCopy("label_L1", branch("s_cbranch_scc1", "label_Entry2", "SCC0")) +
           loopCopy("label_L2", branch("s_cbranch_scc0", "label_LoopBeginL", "SCC0")) +
           "label_LoopEndL:\n" + pad(1) + salu("SCC2 = \"st.s_cmp_lg_u32\"(s6, 0)") +
           branch("s_cbranch_scc1", "label_Plsin", "SCC2") +  //
           "label_Orig:\n" + salu("SCC3 = \"st.s_bitcmp1_b32\"(s5, 0)") +
           branch("s_cbranch_scc1", "label_OrigOdd", "SCC3") +  //
           "label_OrigEven:\n" + pad(1) + salu("\"st.s_branch\"(label_OrigStore)") +
           "label_OrigOdd:\n" + pad(4) +  //
           "label_OrigStore:\n" + salu("s40 = \"st.s_and_b32\"(s20, 255)") +
           salu("s42 = \"st.s_mov_b32\"(0)") + salu("SCC4 = \"st.s_cmp_gt_u32\"(s40, s42)") +
           branch("s_cbranch_scc1", "label_Edge", "SCC4") +  //
           "label_NonEdge:\n" + salu("SCC6 = \"st.s_cmp_eq_u32\"(s30, 1)") +
           branch("s_cbranch_scc1", "label_NonEdgeB", "SCC6") + "label_NonEdgeA:\n" + pad(3) +
           "label_NonEdgeB:\n" + pad(2) + salu("SCC7 = \"st.s_cmp_eq_u32\"(s30, 2)") +
           branch("s_cbranch_scc1", "label_Opaque", "SCC7") + "label_NonEdgeEnd:\n" +
           salu("\"st.s_endpgm\"()") +  //
           "label_Plsin:\n" + salu("SCC5 = \"st.s_bitcmp1_b32\"(s5, 0)") +
           branch("s_cbranch_scc1", "label_PlsinOdd", "SCC5") + "label_PlsinEven:\n" + pad(2) +
           salu("\"st.s_endpgm\"()") + "label_PlsinOdd:\n" + pad(20) + salu("\"st.s_endpgm\"()") +
           "label_Entry1:\n" + wmma() + pad(40) + salu("\"st.s_branch\"(label_Plsin)") +
           "label_Entry2:\n" + pad(10) + salu("\"st.s_branch\"(label_Plsin)") +  //
           "label_Edge:\n" + pad(70) + salu("\"st.s_endpgm\"()") +               //
           "label_Opaque:\n" + pad(2) + salu("\"st.s_endpgm\"()");
}

/// \p ir with the first \p from replaced by \p to (which must be there).
std::string replaceOnce(std::string ir, const std::string& from, const std::string& to) {
    const size_t at = ir.find(from);
    EXPECT_NE(at, std::string::npos) << from;
    if (at != std::string::npos) ir.replace(at, from.size(), to);
    return ir;
}

/// Register state of the interpreter: unknown values (a VALU result) are nullopt.
struct State {
    std::map<uint32_t, std::optional<uint32_t>> sgpr;
    std::optional<bool> scc;
};

class SwPrefetchPathHeadTest : public ::testing::Test {
   protected:
    std::array<int, 3> archArr{12, 5, 0};
    GfxArchID arch = getGfxArchID(12, 5, 0);
    std::unique_ptr<StinkyIRConverter> converter;
    Function* func = nullptr;
    std::optional<SwPrefetchPathHead> pathHead;
    std::ostringstream dbg;
    SwPrefetchRelPhase1Accum layout;    // after path head prefetch
    SwPrefetchNodePlan nodes;           // over that layout
    int64_t windowMax = 0;              // the entry window's limit (0: no window in the I$ budget)
    std::optional<uint64_t> userSgprs;  // the kernel descriptor's user SGPR count, if any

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

    int count(uint16_t op) {
        int n = 0;
        for (BasicBlock& bb : *func)
            for (auto it = bb.begin(); it != bb.end(); ++it)
                if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                    inst && inst->getUnifiedOpcode() == op)
                    ++n;
        return n;
    }

    void build(const std::string& ir,
               SwPrefetchPathHeadAnchor anchor = SwPrefetchPathHeadAnchor::Window,
               bool tags = true) {
        converter = std::make_unique<StinkyIRConverter>(archArr);  // owns func
        func = converter->convertToFunction(ir);
        ASSERT_NE(func, nullptr);
        if (userSgprs) func->setMetaData(kSigUserSgprsMetaKey, *userSgprs);
        PassManager pm;
        GemmTileConfig config;
        config.arch = archArr;
        pm.setGemmTileConfig(config);
        pm.addPass(createCFGBuilderPass());
        pm.run(*func);

        SwPrefetchRelPhase1Accum before;
        computeSwPrefetchRelPhase1Accum(*func, nullptr, before);
        const SwPrefetchNodePlan plan = findSwPrefetchNodes(*func, before);
        SwPrefetchPathHeadTags t;
        if (tags) {
            t.counter = 14;
            t.exit = 6;
            for (BasicBlock& bb : *func)
                if (auto* lastCopy = find(&bb, GFX::s_mul_i32)) t.lastCopyRange = {lastCopy};
        }
        pathHead =
            insertSwPrefetchPathHead(*func, plan, before, t, anchor, arch, false, windowMax, &dbg);
        computeSwPrefetchRelPhase1Accum(*func, nullptr, layout);
        if (pathHead) patchSwPrefetchPathHead(*pathHead, layout);
        nodes = findSwPrefetchNodes(*func, layout);
    }

    int64_t start(const BasicBlock* bb) {
        return layout.layoutStart.at(const_cast<BasicBlock*>(bb));
    }
    int64_t end(const BasicBlock* bb) {
        return start(bb) + layout.blockLocalBytes.at(const_cast<BasicBlock*>(bb));
    }

    /// Runs \p inst on \p st; false at s_endpgm. \p taken: the branch target, if it jumps.
    bool step(const StinkyInstruction& inst, State& st, std::optional<std::string>& taken,
              bool& fork) {
        const auto& s = inst.getSrcRegs();
        const auto value = [&](const StinkyRegister& r) -> std::optional<uint32_t> {
            if (r.dataType == StinkyRegister::Type::LiteralInt)
                return static_cast<uint32_t>(r.getLiteralInt());
            if (r.isRegister() && r.reg.type == RegType::S) return st.sgpr[r.reg.idx];
            return std::nullopt;
        };
        const auto dest = [&]() -> std::optional<uint32_t> {
            for (const StinkyRegister& d : inst.getDestRegs())
                if (d.isRegister() && d.reg.type == RegType::S) return d.reg.idx;
            return std::nullopt;
        };
        const auto set = [&](std::optional<uint32_t> v) {
            if (auto d = dest()) st.sgpr[*d] = v;
        };
        const auto both = [&](auto fn) -> std::optional<uint32_t> {
            const auto a = value(s[0]);
            const auto b = value(s[1]);
            if (!a || !b) return std::nullopt;
            return fn(*a, *b);
        };
        const auto cmp = [&](auto fn) {
            const auto r = both([&](uint32_t a, uint32_t b) { return uint32_t(fn(a, b)); });
            st.scc = r ? std::optional<bool>(*r != 0) : std::nullopt;
        };
        taken.reset();
        fork = false;
        switch (inst.getUnifiedOpcode()) {
            case GFX::s_endpgm:
                return false;
            case GFX::s_mov_b32:
                set(value(s[0]));
                break;
            case GFX::s_mul_i32:
                set(both([](uint32_t a, uint32_t b) { return a * b; }));
                break;
            case GFX::s_sub_u32:
                set(both([](uint32_t a, uint32_t b) { return a - b; }));
                break;
            case GFX::s_add_u32:
                set(both([](uint32_t a, uint32_t b) { return a + b; }));
                break;
            case GFX::s_and_b32:
                set(both([](uint32_t a, uint32_t b) { return a & b; }));
                break;
            case GFX::s_cselect_b32:
                set(st.scc ? value(s[*st.scc ? 0 : 1]) : std::nullopt);
                break;
            case GFX::s_cmp_eq_u32:
                cmp([](uint32_t a, uint32_t b) { return a == b; });
                break;
            case GFX::s_cmp_lg_u32:
                cmp([](uint32_t a, uint32_t b) { return a != b; });
                break;
            case GFX::s_cmp_le_u32:
                cmp([](uint32_t a, uint32_t b) { return a <= b; });
                break;
            case GFX::s_cmp_lt_u32:
                cmp([](uint32_t a, uint32_t b) { return a < b; });
                break;
            case GFX::s_cmp_ge_u32:
                cmp([](uint32_t a, uint32_t b) { return a >= b; });
                break;
            case GFX::s_cmp_gt_u32:
                cmp([](uint32_t a, uint32_t b) { return a > b; });
                break;
            case GFX::s_bitcmp1_b32:
                cmp([](uint32_t a, uint32_t b) { return ((a >> b) & 1U) != 0; });
                break;
            case GFX::v_readfirstlane_b32:
                set(std::nullopt);
                break;
            case GFX::s_branch:
                taken = s[0].getLiteralString();
                break;
            case GFX::s_cbranch_scc0:
            case GFX::s_cbranch_scc1:
                if (!st.scc)
                    fork = true;
                else if (*st.scc == (inst.getUnifiedOpcode() == GFX::s_cbranch_scc1))
                    taken = s[0].getLiteralString();
                break;
            default:
                break;
        }
        return true;
    }

    BasicBlock* next(BasicBlock* bb) {
        for (auto it = func->begin(); it != func->end(); ++it)
            if (&*it == bb) return ++it == func->end() ? nullptr : &*it;
        return nullptr;
    }

    /// Walks from \p from with \p st until s_endpgm or \p stop; a branch on an unknown value takes
    /// both ways. Calls \p visit on every block run and \p onInst on every instruction.
    void walk(BasicBlock* from, State st, const std::string& stop,
              const std::function<void(BasicBlock*)>& visit,
              const std::function<void(StinkyInstruction*)>& onInst = {}) {
        for (BasicBlock* bb = from; bb != nullptr && bb->getLabel() != stop;) {
            visit(bb);
            BasicBlock* to = next(bb);
            for (auto it = bb->begin(); it != bb->end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr) continue;
                if (onInst) onInst(inst);
                std::optional<std::string> taken;
                bool fork = false;
                if (!step(*inst, st, taken, fork)) return;
                if (fork)
                    walk(block(inst->getSrcRegs()[0].getLiteralString()), st, stop, visit, onInst);
                if (taken) {
                    to = block(*taken);
                    break;
                }
            }
            bb = to;
        }
    }

    State inputs(uint32_t gsu, uint32_t lastCopy, uint32_t wave, uint32_t sizeI) {
        State st;
        st.sgpr = {{41, gsu}, {15, lastCopy}, {5, wave}, {20, sizeI}};
        return st;
    }

    /// The lines (line index) the path-head tree prefetches for \p st, and the instructions it
    /// runs there.
    std::set<int64_t> fetched(const State& st, int* instructions = nullptr) {
        std::set<int64_t> lines;
        int n = 0;
        bool inTree = false;
        walk(
            block("label_start"), st, "label_PrefetchPathHead_End",
            [&](BasicBlock* bb) {
                inTree = inTree || bb->getLabel().rfind("label_PrefetchPathHead_", 0) == 0;
            },
            [&](StinkyInstruction* inst) {
                if (inTree && !isPseudoInst(inst)) ++n;
                if (inst->getUnifiedOpcode() != GFX::s_prefetch_inst_pc_rel) return;
                const auto& s = inst->getSrcRegs();
                const int64_t from = layout.layoutGlobal.at(inst) +
                                     getEffectiveBaseSizeInBytes(*inst) + s[0].getLiteralInt();
                EXPECT_EQ(from % kLine, 0);
                for (int64_t k = 0; k <= s[2].getLiteralInt(); ++k) lines.insert(from / kLine + k);
            });
        if (instructions != nullptr) *instructions = n;
        return lines;
    }

    const SwPrefetchNode* nodeOf(const BasicBlock* bb) {
        for (const SwPrefetchNode& node : nodes.nodes)
            if (start(bb) >= node.start && start(bb) < node.end) return &node;
        return nullptr;
    }

    int64_t headEnd(const SwPrefetchNode& node) {
        return std::min(node.end, node.start / kLine * kLine + (node.hasWmma ? 4096 : 8192));
    }

    /// Every line any path-head prefetch fetches.
    std::set<int64_t> allFetched() {
        std::set<int64_t> lines;
        for (const auto& pf : pathHead->prefetches) {
            const auto& s = pf.inst->getSrcRegs();
            const int64_t from = layout.layoutGlobal.at(pf.inst) +
                                 getEffectiveBaseSizeInBytes(*pf.inst) + s[0].getLiteralInt();
            for (int64_t k = 0; k <= s[2].getLiteralInt(); ++k) lines.insert(from / kLine + k);
        }
        return lines;
    }

    int64_t headOf(const std::string& label) {
        return pathHead->headBytes.at(block(label));
    }

    const SwPrefetchPathHead::Prefetch* prefetchOf(const std::string& node) {
        for (const auto& pf : pathHead->prefetches)
            if (pf.node->getLabel() == node) return &pf;
        return nullptr;
    }
};

// For every input, the tree fetches the heads of the nodes the tile runs: every line the path runs
// in a node's head, and past that (or in a node the path does not run) at most the one line a
// variable left unsplit adds. A node entered under a branch the window cannot evaluate gets none.
TEST_F(SwPrefetchPathHeadTest, TreeFetchesTheHeadsOfThePath) {
    build(kernel());
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    const std::map<uint32_t, std::string> exitNode = {
        {0, "label_LoopEndL"}, {1, "label_Entry1"}, {2, "label_Entry2"}};
    int most = 0;
    for (uint32_t gsu : {1u, 2u})
        for (uint32_t lastCopy : {0u, 1u, 2u})
            for (uint32_t wave : {0u, 1u})
                for (uint32_t sizeI : {0x100u, 0x101u}) {
                    const State st = inputs(gsu, lastCopy, wave, sizeI);
                    const std::string what =
                        "gsu " + std::to_string(gsu) + " lastCopy " + std::to_string(lastCopy) +
                        " wave " + std::to_string(wave) + " sizeI " + std::to_string(sizeI);
                    // What the path runs: from the exit node of its loop copy, with the registers
                    // the prologue (now also lastCopy) leaves.
                    State atExit = st;
                    {
                        std::optional<std::string> taken;
                        bool fork = false;
                        for (auto it = block("label_start")->begin();
                             it != block("label_start")->end(); ++it)
                            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()))
                                step(*inst, atExit, taken, fork);
                    }
                    std::map<const SwPrefetchNode*, std::set<int64_t>> need;
                    std::set<const SwPrefetchNode*> runs;
                    walk(block(exitNode.at(lastCopy)), atExit, "", [&](BasicBlock* bb) {
                        const SwPrefetchNode* node = nodeOf(bb);
                        if (node == nullptr) return;
                        runs.insert(node);
                        const int64_t stop = std::min(end(bb), headEnd(*node));
                        for (int64_t b = start(bb); b < stop; b += kLine)
                            need[node].insert(b / kLine);
                        if (start(bb) < stop) need[node].insert((stop - 1) / kLine);
                    });
                    int instructions = 0;
                    const std::set<int64_t> got = fetched(st, &instructions);
                    most = std::max(most, instructions);
                    for (const auto& [node, lines] : need) {
                        if (pathHead->headBytes.count(node->entry) == 0)
                            continue;  // node entry burst
                        for (int64_t l : lines)
                            EXPECT_TRUE(got.count(l))
                                << what << ": " << node->entry->getLabel() << " line " << l;
                        // One prefetch per head part: lines in between the path skips are
                        // fetched too, but past its last line at most one more.
                        int extra = 0;
                        for (int64_t l = *lines.rbegin() + 1; l * kLine < headEnd(*node); ++l)
                            extra += got.count(l) != 0;
                        EXPECT_LE(extra, 1) << what << ": " << node->entry->getLabel();
                    }
                    // A node the path does not run: at most the one line a variable left
                    // unsplit adds.
                    for (const SwPrefetchNode& node : nodes.nodes) {
                        if (runs.count(&node) != 0) continue;
                        int off = 0;
                        for (int64_t l = node.start / kLine; l * kLine < node.end; ++l) {
                            bool shared = false;  // also a line of a node the path runs
                            for (const SwPrefetchNode* r : runs)
                                shared =
                                    shared || (l * kLine < r->end && l * kLine + kLine > r->start);
                            off += got.count(l) != 0 && !shared;
                        }
                        EXPECT_LE(off, 1)
                            << what << ": " << node.entry->getLabel() << " off the path";
                    }
                }
    // The opaque jump's target: node entry burst only.
    EXPECT_EQ(pathHead->headBytes.count(block("label_Opaque")), 0u) << dbg.str();
    EXPECT_EQ(prefetchOf("label_Opaque"), nullptr);
    // A WMMA node has a 4 KiB head; Edge (no WMMA) 8 KiB, so the entry burst starts past them.
    EXPECT_EQ(pathHead->headBytes.at(block("label_Entry1")), 4096);
    EXPECT_EQ(pathHead->headBytes.at(block("label_Edge")), 8192);
    // Both run on past their head: their entry bursts stay.
    EXPECT_EQ(pathHead->wholeNode.count(block("label_Entry1")), 0u);
    EXPECT_EQ(pathHead->wholeNode.count(block("label_Edge")), 0u);
    EXPECT_LE(most, 13) << dbg.str();  // compares, branches and prefetches on the longest path
}

// lastCopy, computed past the window, moves in front of it with the tree; the window starts the
// block the tree joins, which keeps the anchor block's successors.
TEST_F(SwPrefetchPathHeadTest, TreeAndLastCopyGoInFrontOfTheWindow) {
    build(kernel());
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    BasicBlock* join = block("label_PrefetchPathHead_End");
    ASSERT_NE(join, nullptr);
    StinkyInstruction* first = nullptr;
    for (auto it = join->begin(); it != join->end() && first == nullptr; ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()); inst && !isPseudoInst(inst))
            first = inst;
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->getUnifiedOpcode(), GFX::s_wait_tensorcnt);
    EXPECT_EQ(find(join, GFX::s_mul_i32), nullptr);
    EXPECT_NE(find(block("label_start"), GFX::s_mul_i32), nullptr);
    ASSERT_EQ(join->getSuccessors().size(), 1u);
    EXPECT_EQ(join->getSuccessors()[0]->getLabel(), "label_LoopBeginL");
    // Every tree block ends at the join or at another tree block.
    for (BasicBlock& bb : *func) {
        if (bb.getLabel().rfind("label_PrefetchPathHead_", 0) != 0 || &bb == join) continue;
        for (BasicBlock* succ : bb.getSuccessors())
            EXPECT_EQ(succ->getLabel().rfind("label_PrefetchPathHead_", 0), 0u) << bb.getLabel();
    }
}

// The edge test repeats its SALUs into a scratch SGPR: the compared s_mov of 0 folds into the
// compare, and nothing in front of the window writes s40 or s42.
TEST_F(SwPrefetchPathHeadTest, RepeatedCompareWritesScratchAndFoldsTheConstant) {
    build(kernel());
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    bool sawAnd = false;
    for (BasicBlock& bb : *func) {
        if (bb.getLabel().rfind("label_PrefetchPathHead_", 0) != 0) continue;
        for (auto it = bb.begin(); it != bb.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            for (const StinkyRegister& d : inst->getDestRegs())
                EXPECT_FALSE(d.isRegister() && d.reg.type == RegType::S &&
                             (d.reg.idx == 40 || d.reg.idx == 42));
            EXPECT_NE(inst->getUnifiedOpcode(), GFX::s_mov_b32);
            if (inst->getUnifiedOpcode() != GFX::s_and_b32) continue;
            sawAnd = true;
            StinkyInstruction* cmp = dyn_cast<StinkyInstruction>(inst->getNext());
            ASSERT_NE(cmp, nullptr);
            EXPECT_EQ(cmp->getUnifiedOpcode(), GFX::s_cmp_eq_u32);  // > 0 as == 0, negated
            EXPECT_EQ(cmp->getSrcRegs()[0].reg.idx, inst->getDestRegs()[0].reg.idx);
            EXPECT_EQ(cmp->getSrcRegs()[1].getLiteralInt(), 0);
        }
    }
    EXPECT_TRUE(sawAnd) << dbg.str();
}

// Early: the tree goes to the start of the earliest block dominating the window where it tests
// the same; lastCopy moves there too.
TEST_F(SwPrefetchPathHeadTest, EarlyAnchorTakesTheEarliestBlock) {
    const std::string prologue = salu("SCC9 = \"st.s_cmp_eq_u32\"(s16, 0)") +
                                 branch("s_cbranch_scc1", "label_W", "SCC9") + "label_Mid:\n" +
                                 pad(1) + "label_W:\n" + pad(1);
    build(kernel(prologue), SwPrefetchPathHeadAnchor::Early);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    BasicBlock* w = block("label_W");
    ASSERT_NE(w, nullptr);
    // label_W holds no VALU any more: its pad and the window moved to the join.
    EXPECT_EQ(find(w, GFX::v_add_f32), nullptr);
    EXPECT_NE(find(w, GFX::s_mul_i32), nullptr);
    EXPECT_NE(find(block("label_PrefetchPathHead_End"), GFX::v_add_f32), nullptr);
}

// Early, the block start one of the moved SALUs (s15 feeds lastCopy): the tree goes behind it.
TEST_F(SwPrefetchPathHeadTest, EarlyAnchorOnAMovedSalu) {
    const std::string prologue = salu("SCC9 = \"st.s_cmp_eq_u32\"(s16, 0)") +
                                 branch("s_cbranch_scc1", "label_W", "SCC9") + "label_Mid:\n" +
                                 pad(1) + "label_W:\n" + salu("s15 = \"st.s_mov_b32\"(3)") + pad(1);
    build(kernel(prologue), SwPrefetchPathHeadAnchor::Early);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    BasicBlock* w = block("label_W");
    ASSERT_NE(w, nullptr);
    StinkyInstruction* mov = find(w, GFX::s_mov_b32);
    StinkyInstruction* mul = find(w, GFX::s_mul_i32);
    ASSERT_NE(mov, nullptr) << dbg.str();
    ASSERT_NE(mul, nullptr) << dbg.str();
    const IRBase* n = mov;
    while (n != nullptr && n != mul) n = n->getNext();
    EXPECT_EQ(n, mul) << "s_mov runs behind the s_mul it feeds";
    EXPECT_EQ(find(w, GFX::v_add_f32), nullptr);
    EXPECT_NE(find(block("label_PrefetchPathHead_End"), GFX::v_add_f32), nullptr);
}

// Early: the instruction behind a kernel argument wait is a candidate too. A value lastCopy reads,
// loaded in the window's block, is in from there, so the tree does not need the window.
TEST_F(SwPrefetchPathHeadTest, EarlyAnchorBehindAKernelArgumentWait) {
    const std::string prologue =
        salu("SCC9 = \"st.s_cmp_eq_u32\"(s16, 0)") + branch("s_cbranch_scc1", "label_W", "SCC9") +
        "label_Mid:\n" + pad(1) + "label_W:\n" + pad(1) + salu("s15 = \"st.s_load_b32\"(s[0:1])") +
        salu("\"st.s_wait_kmcnt\"(0)") + pad(1);
    build(kernel(prologue), SwPrefetchPathHeadAnchor::Early);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("anchor early: label_W, in front of v_add_f32"), std::string::npos)
        << dbg.str();
    BasicBlock* w = block("label_W");
    EXPECT_NE(find(w, GFX::s_wait_kmcnt), nullptr);
    EXPECT_NE(find(w, GFX::s_mul_i32), nullptr);
    BasicBlock* join = block("label_PrefetchPathHead_End");
    ASSERT_NE(join, nullptr);
    EXPECT_NE(find(join, GFX::v_add_f32), nullptr);
    EXPECT_NE(find(join, GFX::s_wait_tensorcnt), nullptr);
}

// Early: no candidate in front of the kernel's first data load; here it is behind the last
// kernel argument wait, so the tree stays at the window.
TEST_F(SwPrefetchPathHeadTest, EarlyAnchorNotInFrontOfTheFirstLoad) {
    const std::string prologue =
        salu("SCC9 = \"st.s_cmp_eq_u32\"(s16, 0)") + branch("s_cbranch_scc1", "label_W", "SCC9") +
        "label_Mid:\n" + pad(1) + "label_W:\n" + pad(1) + salu("s15 = \"st.s_load_b32\"(s[0:1])") +
        salu("\"st.s_wait_kmcnt\"(0)") + kFirstLoad + pad(1);
    build(replaceOnce(kernel(prologue), kFirstLoad, ""), SwPrefetchPathHeadAnchor::Early);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_EQ(dbg.str().find("anchor early"), std::string::npos) << dbg.str();
    EXPECT_NE(dbg.str().find("tree at the window"), std::string::npos) << dbg.str();
}

// Early falls back to the window when a value lastCopy reads is loaded between the block start
// and the window (an SMEM load cannot move).
TEST_F(SwPrefetchPathHeadTest, EarlyFallsBackToTheWindow) {
    const std::string prologue =
        salu("SCC9 = \"st.s_cmp_eq_u32\"(s16, 0)") + branch("s_cbranch_scc1", "label_W", "SCC9") +
        "label_Mid:\n" + pad(1) + "label_W:\n" + pad(1) + salu("s15 = \"st.s_load_b32\"(s[0:1])") +
        salu("\"st.s_wait_kmcnt\"(0)");
    build(kernel(prologue), SwPrefetchPathHeadAnchor::Early);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("tree at the window"), std::string::npos) << dbg.str();
    BasicBlock* join = block("label_PrefetchPathHead_End");
    ASSERT_NE(join, nullptr);
    EXPECT_NE(find(join, GFX::s_wait_tensorcnt), nullptr);
    BasicBlock* w = block("label_W");
    EXPECT_NE(find(w, GFX::s_load_b32), nullptr);
    EXPECT_NE(find(w, GFX::v_add_f32), nullptr);
    EXPECT_NE(find(w, GFX::s_mul_i32), nullptr);
}

// Without the group tags the loop exits cannot be told apart and every node past them is
// unknown: no path head prefetch, and the IR is left as it was.
// RA gives each loop copy its own LoopCounterL (s17, s18, s14; the tag sees the last copy's):
// Entry1's test of copy 0's counter past the loop is still a LoopCounterL test, so Edge, which it
// can jump to, keeps its path head prefetch; a one k step test reads the counter live into the
// loop.
TEST_F(SwPrefetchPathHeadTest, EveryLoopCopysCounterIsLoopCounterL) {
    std::string ir = kernel();
    const std::string dec = "s14 = \"st.s_sub_u32\"(s14, 1)";
    const std::string cmp = "SCC0 = \"st.s_cmp_le_u32\"(s14, s6)";
    ir = replaceOnce(ir, dec, "s17 = \"st.s_sub_u32\"(s14, 1)");
    ir = replaceOnce(ir, cmp, "SCC0 = \"st.s_cmp_le_u32\"(s17, s6)");
    ir = replaceOnce(ir, dec, "s18 = \"st.s_sub_u32\"(s17, 1)");
    ir = replaceOnce(ir, cmp, "SCC0 = \"st.s_cmp_le_u32\"(s18, s6)");
    ir = replaceOnce(ir, dec, "s14 = \"st.s_sub_u32\"(s18, 1)");
    ir = replaceOnce(ir, "label_Entry1:\n",
                     "label_Entry1:\n" + salu("SCC8 = \"st.s_cmp_lg_u32\"(s17, 0)") +
                         branch("s_cbranch_scc1", "label_Edge", "SCC8") + "label_Entry1Body:\n");
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_EQ(dbg.str().find("cannot repeat s_cmp_lg_u32"), std::string::npos) << dbg.str();
    EXPECT_NE(pathHead->headBytes.count(block("label_Edge")), 0u) << dbg.str();
    for (BasicBlock& bb : *func) {
        if (bb.getLabel().rfind("label_PrefetchPathHead_", 0) != 0) continue;
        for (auto it = bb.begin(); it != bb.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            for (const StinkyRegister& r : inst->getSrcRegs()) {
                EXPECT_FALSE(r.isRegister() && r.reg.type == RegType::S &&
                             (r.reg.idx == 17 || r.reg.idx == 18))
                    << bb.getLabel();
            }
        }
    }
}

// plsinExit's gate started in front of the window: s6 = 1 and the GSU compare there, the select
// past it. The select moves in front of the tree with the rest; it reads s6 and SCC as the window
// leaves them, so neither is in the way.
TEST_F(SwPrefetchPathHeadTest, GateStartedInFrontOfTheWindowMoves) {
    const std::string select = salu("s6 = \"st.s_cselect_b32\"(s6, 0, SCC1)");
    build(replaceOnce(kernel("", select), select, ""));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_EQ(dbg.str().find("is live at the anchor"), std::string::npos) << dbg.str();
    EXPECT_NE(dbg.str().find("plsinExit yes"), std::string::npos) << dbg.str();
    EXPECT_NE(find(block("label_start"), GFX::s_cselect_b32), nullptr);
    EXPECT_EQ(find(block("label_PrefetchPathHead_End"), GFX::s_cselect_b32), nullptr);
}

// plsinExit's gate computed past the window from a VGPR holding one value for the kernel (a
// persistent kernel's tile count): its v_readfirstlane moves in front of the tree with the SALUs,
// behind the bank word its VGPR needs. A second write of the VGPR keeps the gate where it is.
TEST_F(SwPrefetchPathHeadTest, GateReadingAUniformVgprMoves) {
    const std::string fill =
        "  v300 = \"st.v_mov_b32\"(s21) { issueCycles = 1, latencyCycles = 5 }\n";
    const std::string gate =
        "  s32 = \"st.v_readfirstlane_b32\"(v300) { issueCycles = 1, latencyCycles = 5 }\n" +
        salu("SCC1 = \"st.s_cmp_eq_u32\"(s32, 1)") + salu("s6 = \"st.s_cselect_b32\"(s6, 0, SCC1)");
    const std::string ir =
        replaceOnce(replaceOnce(kernel(fill, gate), salu("SCC1 = \"st.s_cmp_eq_u32\"(s41, 1)"), ""),
                    salu("s6 = \"st.s_cselect_b32\"(s6, 0, SCC1)"), "");
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("plsinExit yes"), std::string::npos) << dbg.str();
    BasicBlock* head = block("label_start");
    StinkyInstruction* read = nullptr;  // not the kernel's own s30 one
    for (auto it = head->begin(); it != head->end() && read == nullptr; ++it)
        if (auto* x = dyn_cast<StinkyInstruction>(it.getNodePtr());
            x != nullptr && x->getUnifiedOpcode() == GFX::v_readfirstlane_b32 &&
            x->getDestRegs()[0].reg.idx == 32)
            read = x;
    ASSERT_NE(read, nullptr) << dbg.str();
    auto* set = dyn_cast<StinkyInstruction>(read->getPrev());
    ASSERT_NE(set, nullptr);
    ASSERT_EQ(set->getUnifiedOpcode(), GFX::s_set_vgpr_msb);
    EXPECT_EQ(set->getSrcRegs()[0].getLiteralInt(), 1);  // src0 in bank 1
    StinkyInstruction* select = find(head, GFX::s_cselect_b32);
    ASSERT_NE(select, nullptr);
    const IRBase* n = read;
    while (n != nullptr && n != select) n = n->getNext();
    EXPECT_EQ(n, select) << "the select runs behind the read it uses";
    EXPECT_EQ(find(block("label_PrefetchPathHead_End"), GFX::v_readfirstlane_b32), nullptr);
    // The window holds no bank word: the join sets none.
    EXPECT_EQ(find(block("label_PrefetchPathHead_End"), GFX::s_set_vgpr_msb), nullptr);

    dbg.str("");
    build(replaceOnce(ir, "label_Entry2:\n",
                      "label_Entry2:\n  v300 = \"st.v_mov_b32\"(s22) { issueCycles = 1, "
                      "latencyCycles = 5 }\n"));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("plsinExit unusable: v_readfirstlane_b32 computes it"),
              std::string::npos)
        << dbg.str();
    EXPECT_NE(find(block("label_PrefetchPathHead_End"), GFX::v_readfirstlane_b32), nullptr);
}

// A compare repeated at the anchor follows its operands up through a diamond that writes none of
// them (here between the edge test's s_and and its compare).
TEST_F(SwPrefetchPathHeadTest, RepeatedCompareReachesPastADiamond) {
    std::string ir = replaceOnce(kernel(), salu("s42 = \"st.s_mov_b32\"(0)"),
                                 salu("SCC9 = \"st.s_bitcmp1_b32\"(s5, 1)") +
                                     branch("s_cbranch_scc1", "label_OrigStoreB", "SCC9") +
                                     "label_OrigStoreA:\n" + salu("s43 = \"st.s_mov_b32\"(1)") +
                                     "label_OrigStoreB:\n" + salu("s42 = \"st.s_mov_b32\"(0)"));
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_EQ(dbg.str().find("cannot repeat s_cmp_gt_u32"), std::string::npos) << dbg.str();
    EXPECT_NE(pathHead->headBytes.count(block("label_Edge")), 0u) << dbg.str();
}

// A compare operand loaded in front of the window with no wait for it there, read behind a wait
// for other loads: the tree waits for it too. Another SALU that reads it with no wait in between
// shows the load is done at the anchor, so the tree needs no wait (HPLR0 checks beta twice, the
// second time behind a wait).
TEST_F(SwPrefetchPathHeadTest, OperandReadElsewhereWithoutAWaitIsReady) {
    const std::string load = salu("s20 = \"st.s_load_b32\"(s[0:1])");
    const std::string waitAtEdge = salu("\"st.s_wait_kmcnt\"(0)");
    const std::string edgeAnd = salu("s40 = \"st.s_and_b32\"(s20, 255)");
    const std::string earlyRead = salu("s51 = \"st.s_and_b32\"(s20, 1)");
    const std::string ir = replaceOnce(kernel(load), edgeAnd, waitAtEdge + edgeAnd);
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(pathHead->headBytes.count(block("label_Edge")), 0u) << dbg.str();
    EXPECT_NE(dbg.str().find("s20 may still be loading"), std::string::npos) << dbg.str();
    dbg.str("");
    build(replaceOnce(ir, "label_LoopEndL:\n", "label_LoopEndL:\n" + earlyRead));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(pathHead->headBytes.count(block("label_Edge")), 0u) << dbg.str();
    EXPECT_EQ(dbg.str().find("may still be loading"), std::string::npos) << dbg.str();
}

// A variable splits the tree only for a difference of a few lines: Plsin's odd half 2 lines
// instead of 20 leaves wave parity unsplit on the PLSIN path.
TEST_F(SwPrefetchPathHeadTest, SmallDifferenceDoesNotSplit) {
    const auto splitsParity = [&]() {
        std::istringstream lines(dbg.str());
        for (std::string line; std::getline(lines, line);)
            if (line.find("path plsinExit=1") != std::string::npos &&
                line.find("s_bitcmp1_b32") != std::string::npos)
                return true;
        return false;
    };
    build(kernel());
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_TRUE(splitsParity()) << dbg.str();
    dbg.str("");
    build(replaceOnce(kernel(), "label_PlsinOdd:\n" + pad(20), "label_PlsinOdd:\n" + pad(2)));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_FALSE(splitsParity()) << dbg.str();
}

TEST_F(SwPrefetchPathHeadTest, NoTagsNoPathHead) {
    build(kernel(), SwPrefetchPathHeadAnchor::Window, false);
    EXPECT_FALSE(pathHead.has_value()) << dbg.str();
    EXPECT_EQ(count(GFX::s_prefetch_inst_pc_rel), 0);
    EXPECT_EQ(block("label_PrefetchPathHead_End"), nullptr);
}

// Every main loop exit into one block (no PostLoopStoreInNll, no tags): that block is reached
// whichever exit runs, so the tree fetches its head on every path.
TEST_F(SwPrefetchPathHeadTest, LoopExitsIntoOneBlockNeedNoTags) {
    std::string ir = replaceOnce(kernel(), "(label_Entry1, SCC0)", "(label_LoopEndL, SCC0)");
    ir = replaceOnce(ir, "(label_Entry2, SCC0)", "(label_LoopEndL, SCC0)");
    build(ir, SwPrefetchPathHeadAnchor::Window, false);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    ASSERT_EQ(pathHead->headBytes.count(block("label_LoopEndL")), 1u) << dbg.str();
    const int64_t line = start(block("label_LoopEndL")) / kLine;
    for (uint32_t gsu : {1u, 2u})
        for (uint32_t wave : {0u, 1u})
            for (uint32_t sizeI : {0x100u, 0x101u})
                EXPECT_TRUE(fetched(inputs(gsu, 0, wave, sizeI)).count(line))
                    << "gsu " << gsu << " wave " << wave << " sizeI " << sizeI;
}

// A node inside one line (Edge as a lone s_endpgm) gets its one line: no other node's prefetch
// covers it on the edge path (GSU 2, so no PostLoopStoreInNll).
TEST_F(SwPrefetchPathHeadTest, OneLineNodeGetsItsLine) {
    build(replaceOnce(kernel(), "label_Edge:\n" + pad(70), "label_Edge:\n"));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    ASSERT_EQ(pathHead->headBytes.count(block("label_Edge")), 1u) << dbg.str();
    ASSERT_EQ(end(block("label_Edge")), start(block("label_Edge")) + 4);
    // Its head is the whole node: no entry burst.
    EXPECT_EQ(pathHead->wholeNode.count(block("label_Edge")), 1u);
    const int64_t line = start(block("label_Edge")) / kLine;
    for (uint32_t wave : {0u, 1u})
        EXPECT_TRUE(fetched(inputs(2, 0, wave, 0x101u)).count(line)) << "wave " << wave;
}

// A compare on a v_readfirstlane of a VGPR the prologue fills from an SGPR, one value for the whole
// kernel: the tree reads the VGPR again, behind the bank word it needs (and an s_nop, right behind
// a label). An EXEC copied back from a save keeps lane 0; a second writer of the VGPR, or an EXEC
// write that may drop lane 0 in front of the fill, leaves the compare opaque.
TEST_F(SwPrefetchPathHeadTest, UniformVgprIsReadAgain) {
    const std::string fill =
        "  v300 = \"st.v_mov_b32\"(s21) { issueCycles = 1, latencyCycles = 5 }\n";
    const std::string read =
        "  s31 = \"st.v_readfirstlane_b32\"(v300) { issueCycles = 1, latencyCycles = 5 }\n";
    const std::string opaqueCmp = salu("SCC7 = \"st.s_cmp_eq_u32\"(s30, 2)");
    // Opaque long enough (10 lines) for the tree to split on the compare.
    const std::string ir = replaceOnce(
        replaceOnce(kernel(fill), opaqueCmp, read + salu("SCC7 = \"st.s_cmp_eq_u32\"(s31, 2)")),
        "label_Opaque:\n" + pad(2), "label_Opaque:\n" + pad(10));
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(pathHead->headBytes.count(block("label_Opaque")), 0u) << dbg.str();
    int reads = 0;
    for (BasicBlock& bb : *func) {
        if (bb.getLabel().rfind("label_PrefetchPathHead_", 0) != 0) continue;
        for (auto it = bb.begin(); it != bb.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr || inst->getUnifiedOpcode() != GFX::v_readfirstlane_b32) continue;
            ++reads;
            EXPECT_NE(inst->getDestRegs()[0].reg.idx, 31u);  // a scratch SGPR
            auto* set = dyn_cast<StinkyInstruction>(inst->getPrev());
            ASSERT_NE(set, nullptr);
            ASSERT_EQ(set->getUnifiedOpcode(), GFX::s_set_vgpr_msb);
            EXPECT_EQ(set->getSrcRegs()[0].getLiteralInt(), 1);  // src0 in bank 1
            auto* nop = dyn_cast<StinkyInstruction>(set->getPrev());
            ASSERT_NE(nop, nullptr);
            EXPECT_EQ(nop->getUnifiedOpcode(), GFX::s_nop);
        }
    }
    EXPECT_EQ(reads, 1) << dbg.str();
    // No bank word in force at the window: the join sets none.
    EXPECT_EQ(find(block("label_PrefetchPathHead_End"), GFX::s_set_vgpr_msb), nullptr);

    // EXEC narrowed and copied back from a save in front of the fill: lane 0 is as before.
    dbg.str("");
    build(replaceOnce(ir, fill,
                      salu("s50 = \"st.s_mov_b32\"(exec_lo)") +
                          salu("exec_lo = \"st.s_mov_b32\"(s51)") +
                          salu("exec_lo = \"st.s_mov_b32\"(s50)") + fill));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(pathHead->headBytes.count(block("label_Opaque")), 0u) << dbg.str();

    const std::string second =
        "  v300 = \"st.v_mov_b32\"(s22) { issueCycles = 1, latencyCycles = 5 }\n";
    for (const std::string& bad :
         {replaceOnce(ir, "label_Entry2:\n", "label_Entry2:\n" + second),
          replaceOnce(ir, fill, salu("exec_lo = \"st.s_mov_b32\"(s50)") + fill)}) {
        dbg.str("");
        build(bad);
        ASSERT_TRUE(pathHead.has_value()) << dbg.str();
        EXPECT_EQ(pathHead->headBytes.count(block("label_Opaque")), 0u) << dbg.str();
        EXPECT_NE(dbg.str().find("v_readfirstlane_b32 computes an operand"), std::string::npos)
            << dbg.str();
    }
}

// A bank word set in front of the window that a VALU behind it reads: a tree path changes the word,
// so the join sets it again.
TEST_F(SwPrefetchPathHeadTest, JoinSetsTheBankWordBack) {
    const std::string fill =
        "  v300 = \"st.v_mov_b32\"(s21) { issueCycles = 1, latencyCycles = 5 }\n";
    const std::string read =
        "  s31 = \"st.v_readfirstlane_b32\"(v300) { issueCycles = 1, latencyCycles = 5 }\n";
    const std::string use =
        "  v2 = \"st.v_add_f32\"(2.0, v300) { issueCycles = 1, latencyCycles = 5 }\n";
    build(replaceOnce(replaceOnce(kernel(fill + salu("\"st.s_set_vgpr_msb\"(4)"), use),
                                  salu("SCC7 = \"st.s_cmp_eq_u32\"(s30, 2)"),
                                  read + salu("SCC7 = \"st.s_cmp_eq_u32\"(s31, 2)")),
                      "label_Opaque:\n" + pad(2), "label_Opaque:\n" + pad(10)));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    BasicBlock* join = block("label_PrefetchPathHead_End");
    ASSERT_NE(join, nullptr);
    std::vector<StinkyInstruction*> head;
    for (auto it = join->begin(); it != join->end() && head.size() < 3; ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()); inst && !isPseudoInst(inst))
            head.push_back(inst);
    ASSERT_EQ(head.size(), 3u);
    EXPECT_EQ(head[0]->getUnifiedOpcode(), GFX::s_nop);
    EXPECT_EQ(head[1]->getUnifiedOpcode(), GFX::s_set_vgpr_msb);
    EXPECT_EQ(head[1]->getSrcRegs()[0].getLiteralInt(), 4);
    EXPECT_EQ(head[2]->getUnifiedOpcode(), GFX::s_wait_tensorcnt);
}

// A loop holding the anchor (a persistent kernel's tile loop): a path from the anchor ends at its
// back edge, where the next tile runs the tree again, so what the tile's setup in front of the
// anchor writes (s20) holds for the tile.
TEST_F(SwPrefetchPathHeadTest, TileLoopBackEdgeEndsThePath) {
    // The PLSIN path's odd half goes round to the next tile without passing the edge test.
    const std::string ir =
        replaceOnce(kernel("label_Tile:\n" + salu("s20 = \"st.s_add_u32\"(s20, 1)")),
                    "label_PlsinOdd:\n" + pad(20) + salu("\"st.s_endpgm\"()"),
                    "label_PlsinOdd:\n" + pad(20) + salu("\"st.s_branch\"(label_Tile)"));
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_EQ(dbg.str().find("s20 rewritten"), std::string::npos) << dbg.str();
    EXPECT_NE(pathHead->headBytes.count(block("label_Edge")), 0u) << dbg.str();
}

// Off: nothing.
TEST_F(SwPrefetchPathHeadTest, OffInsertsNothing) {
    build(kernel(), SwPrefetchPathHeadAnchor::Off);
    EXPECT_FALSE(pathHead.has_value());
    EXPECT_EQ(count(GFX::s_prefetch_inst_pc_rel), 0);
}

// SCC live across the window: its writer moves past the tree, to the start of the join, so the
// reader still sees its value.
TEST_F(SwPrefetchPathHeadTest, SccWriterMovesPastTheTree) {
    build(kernel(salu("SCC2 = \"st.s_cmp_eq_u32\"(s14, 0)"),
                 salu("s20 = \"st.s_cselect_b32\"(1, 0, SCC2)")));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    BasicBlock* join = block("label_PrefetchPathHead_End");
    ASSERT_NE(join, nullptr);
    StinkyInstruction* first = nullptr;
    for (auto it = join->begin(); it != join->end() && first == nullptr; ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()); inst && !isPseudoInst(inst))
            first = inst;
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->getUnifiedOpcode(), GFX::s_cmp_eq_u32);
    EXPECT_EQ(first->getSrcRegs()[0].reg.idx, 14u);
}

// The SCC writer cannot move when something between it and the window reads what it writes: no
// path head prefetch, and the IR is left as it was.
TEST_F(SwPrefetchPathHeadTest, SccThatCannotMoveLeavesTheIrAlone) {
    build(kernel(salu("s20 = \"st.s_and_b32\"(s14, 1)") + salu("s21 = \"st.s_mov_b32\"(s20)"),
                 salu("s22 = \"st.s_cselect_b32\"(1, 0, SCC2)")));
    EXPECT_FALSE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("SCC is live at the anchor"), std::string::npos) << dbg.str();
    EXPECT_EQ(count(GFX::s_prefetch_inst_pc_rel), 0);
    EXPECT_EQ(block("label_PrefetchPathHead_End"), nullptr);
}

// The entry window and every head some wave of a launch may fetch fit the 64 KiB I$. With a
// 51 KiB prologue and nothing the same for a whole launch (GSU, lastCopy and the wave id are
// live-ins), the largest heads (Edge 8 KiB, Entry1 4 KiB) lose lines until they are even; Entry2
// keeps its 11 lines, and a cut head's prefetches stop at the cut.
TEST_F(SwPrefetchPathHeadTest, IcacheBudgetCutsTheLargestHeadsFirst) {
    windowMax = kSwPrefetchICacheBytes;
    build(kernel(pad(400)));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_GE(pathHead->windowBytes, swPrefetchPostLoopEntryWindow(nodes.mainLoopEnd, windowMax));
    const int64_t fetched = static_cast<int64_t>(allFetched().size()) * kLine;
    EXPECT_LE(pathHead->windowBytes + fetched, kSwPrefetchICacheBytes) << dbg.str();
    const int64_t edge = headOf("label_Edge");
    const int64_t entry1 = headOf("label_Entry1");
    EXPECT_LT(edge, 4096) << dbg.str();
    EXPECT_LT(entry1, 4096) << dbg.str();
    EXPECT_LE(std::abs(edge - entry1), kLine) << dbg.str();
    EXPECT_EQ(dbg.str().find("node label_Entry2 head cut"), std::string::npos) << dbg.str();
    for (const auto& pf : pathHead->prefetches) {
        if (pf.node->getLabel() != "label_Edge") continue;
        const auto& s = pf.inst->getSrcRegs();
        const int64_t from = layout.layoutGlobal.at(pf.inst) +
                             getEffectiveBaseSizeInBytes(*pf.inst) + s[0].getLiteralInt();
        EXPECT_LE(from + (s[2].getLiteralInt() + 1) * kLine,
                  start(block("label_Edge")) / kLine * kLine + edge);
    }
}

// GSU and lastCopy from the kernel arguments are the same for every wave of a launch, so a launch
// fetches the heads of one plsinExit / lastCopy value only: less to cut than when they may differ.
TEST_F(SwPrefetchPathHeadTest, IcacheBudgetCountsEachLaunchOnItsOwn) {
    windowMax = kSwPrefetchICacheBytes;
    build(kernel(pad(400)));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    int64_t mixed = 0;
    for (const auto& [entry, bytes] : pathHead->headBytes) mixed += bytes;
    const std::string loads = salu("s41 = \"st.s_load_b32\"(s[0:1])") +
                              salu("s15 = \"st.s_load_b32\"(s[0:1])") +
                              salu("\"st.s_wait_kmcnt\"(0)");
    dbg.str("");
    build(replaceOnce(kernel(pad(400)), "label_start:\n", "label_start:\n" + loads));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("same for the whole launch: plsinExit lastCopy"), std::string::npos)
        << dbg.str();
    int64_t perLaunch = 0;
    for (const auto& [entry, bytes] : pathHead->headBytes) perLaunch += bytes;
    EXPECT_GT(perLaunch, mixed) << dbg.str();
}

// With the kernel descriptor's user SGPR count (2), a path from the kernel entry on which an SGPR
// the dispatch never fills stays unwritten is never run (here: s41 and s15 loaded only when
// s16 == 0): GSU and lastCopy still count as the launch's. An SGPR it may fill (a system SGPR, s3)
// does not.
TEST_F(SwPrefetchPathHeadTest, IcacheBudgetIgnoresAPathThatReadsAnUnfilledSgpr) {
    windowMax = kSwPrefetchICacheBytes;
    userSgprs = 2;
    const std::string loads = salu("SCC13 = \"st.s_cmp_eq_u32\"(s16, 0)") +
                              branch("s_cbranch_scc0", "label_NoLoad", "SCC13") + "label_Load:\n" +
                              salu("s41 = \"st.s_load_b32\"(s[0:1])") +
                              salu("s15 = \"st.s_load_b32\"(s[0:1])") + "label_NoLoad:\n" +
                              salu("\"st.s_wait_kmcnt\"(0)");
    build(replaceOnce(kernel(pad(400)), "label_start:\n", "label_start:\n" + loads));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("same for the whole launch: plsinExit lastCopy"), std::string::npos)
        << dbg.str();
    // GSU in s3 (a system SGPR slot past the 2 user SGPRs), loaded on one arm only.
    std::string ir = replaceOnce(kernel(pad(400)), "label_start:\n",
                                 "label_start:\n" + replaceOnce(loads, "s41 =", "s3 ="));
    ir = replaceOnce(ir, "\"st.s_cmp_eq_u32\"(s41, 1)", "\"st.s_cmp_eq_u32\"(s3, 1)");
    dbg.str("");
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("plsinExit may differ between waves"), std::string::npos) << dbg.str();
}

// Seven independent far nodes, each run for one bit of s5: 128 leaves. The leaf count has no
// limit: the tree goes in.
TEST_F(SwPrefetchPathHeadTest, ManyLeavesStillGetAPathHead) {
    std::string post;
    for (int i = 0; i < 7; ++i) {
        const std::string n = std::to_string(i);
        post += "label_T" + n + ":\n";
        post += salu("SCC3 = \"st.s_bitcmp1_b32\"(s5, " + n + ")");
        post += branch("s_cbranch_scc1", "label_F" + n, "SCC3");
        post += "label_R" + n + ":\n";
        post += pad(1);
    }
    post += salu("\"st.s_endpgm\"()");
    for (int i = 0; i < 7; ++i)
        post += "label_F" + std::to_string(i) + ":\n" + pad(10) +
                salu("\"st.s_branch\"(label_R" + std::to_string(i) + ")");
    const std::string ir =
        "label_start:\n" + salu("s6 = \"st.s_mov_b32\"(1)") + salu("s14 = \"st.s_mov_b32\"(7)") +
        pad(1) + salu("\"st.s_wait_tensorcnt\"(0)") + salu("s64 = \"st.s_mul_i32\"(s15, 1)") +
        "label_LoopBeginL:\n" + wmma() + pad(8) + salu("s14 = \"st.s_sub_u32\"(s14, 1)") +
        salu("SCC0 = \"st.s_cmp_le_u32\"(s14, s6)") +
        branch("s_cbranch_scc0", "label_LoopBeginL", "SCC0") + post;
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("decision tree has 128 leaves"), std::string::npos) << dbg.str();
    EXPECT_GT(count(GFX::s_prefetch_inst_pc_rel), 0);
}

/// A kernel argument picked by ArgType (s7 & 255 == 2: offset 192, else 120): the prologue loads it
/// into s50 (then rewrites s50 unless \p keep), NonEdge loads it into s28 and jumps to Act when it
/// is 3. \p prologueExt / \p postExt: the offsets the ArgType 2 arms load.
std::string kernargKernel(bool keep = false, int prologueExt = 192, int postExt = 192,
                          int prologueArgType = 2) {
    const auto load = [](const std::string& dest, int offset) {
        return salu(dest + " = \"st.s_load_b32\"(s[0:1], " + std::to_string(offset) + ")");
    };
    const std::string prologue =
        salu("s51 = \"st.s_and_b32\"(s7, 255)") +
        salu("SCC12 = \"st.s_cmp_eq_u32\"(s51, " + std::to_string(prologueArgType) + ")") +
        branch("s_cbranch_scc1", "label_PExt", "SCC12") + "label_PPlain:\n" + load("s50", 120) +
        salu("\"st.s_branch\"(label_PDone)") + "label_PExt:\n" + load("s50", prologueExt) +
        "label_PDone:\n" + salu("\"st.s_wait_kmcnt\"(0)") +
        (keep ? "" : salu("s50 = \"st.s_or_b32\"(s50, s51)"));
    const std::string post =
        "label_NonEdge:\n" + salu("s29 = \"st.s_and_b32\"(s7, 255)") +
        salu("SCC10 = \"st.s_cmp_eq_u32\"(s29, 2)") +
        branch("s_cbranch_scc1", "label_ArgExt", "SCC10") + "label_ArgPlain:\n" + load("s28", 120) +
        salu("\"st.s_branch\"(label_ArgDone)") + "label_ArgExt:\n" + load("s28", postExt) +
        "label_ArgDone:\n" + salu("\"st.s_wait_kmcnt\"(0)") + salu("s29 = \"st.s_mov_b32\"(3)") +
        salu("SCC11 = \"st.s_cmp_eq_u32\"(s28, s29)") +
        branch("s_cbranch_scc1", "label_Act", "SCC11");
    std::string ir = replaceOnce(kernel(prologue), "label_NonEdge:\n", post);
    return ir + "label_Act:\n" + pad(30) + salu("\"st.s_endpgm\"()");
}

/// Beta (s50) loaded in the prologue on two paths; on the plain one no s_wait_kmcnt 0 follows
/// (unless \p waitBoth): the kernel waits for it past the main loop, in front of its compare.
std::string loadingKernel(bool waitBoth) {
    const auto load = [](int offset) {
        return salu("s50 = \"st.s_load_b32\"(s[0:1], " + std::to_string(offset) + ")");
    };
    const std::string wait = salu("\"st.s_wait_kmcnt\"(0)");
    const std::string prologue =
        salu("s51 = \"st.s_and_b32\"(s7, 255)") + salu("SCC12 = \"st.s_cmp_eq_u32\"(s51, 2)") +
        branch("s_cbranch_scc1", "label_PExt", "SCC12") + "label_PPlain:\n" + load(60) +
        (waitBoth ? wait : "") + salu("\"st.s_branch\"(label_PDone)") + "label_PExt:\n" + load(96) +
        wait + "label_PDone:\n";
    const std::string post = "label_NonEdge:\n" + wait +
                             salu("SCC11 = \"st.s_cmp_eq_u32\"(s50, 3)") +
                             branch("s_cbranch_scc1", "label_Act", "SCC11");
    std::string ir = replaceOnce(kernel(prologue), "label_NonEdge:\n", post);
    return ir + "label_Act:\n" + pad(30) + salu("\"st.s_endpgm\"()");
}

/// The tree's compares of the activation value (s_cmp_eq_u32 against 3).
std::vector<StinkyInstruction*> treeCompares(Function& func) {
    std::vector<StinkyInstruction*> out;
    for (BasicBlock& bb : func) {
        if (bb.getLabel().rfind("label_PrefetchPathHead_", 0) != 0) continue;
        for (auto it = bb.begin(); it != bb.end(); ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                inst && inst->getUnifiedOpcode() == GFX::s_cmp_eq_u32 &&
                inst->getSrcRegs().size() == 2 &&
                inst->getSrcRegs()[1].dataType == StinkyRegister::Type::LiteralInt &&
                inst->getSrcRegs()[1].getLiteralInt() == 3)
                out.push_back(inst);
    }
    return out;
}

}  // namespace

// A compare past the anchor on an SGPR an SMEM load may still be filling at the anchor (no
// s_wait_kmcnt 0 behind it on one path; the kernel waits past the main loop): the tree tests it
// behind an s_wait_kmcnt 0 of its own. With a wait on both paths, no wait goes into the tree.
TEST_F(SwPrefetchPathHeadTest, CompareOnALoadStillInFlightWaitsFirst) {
    for (bool waitBoth : {false, true}) {
        dbg.str("");
        build(loadingKernel(waitBoth));
        ASSERT_TRUE(pathHead.has_value()) << dbg.str();
        EXPECT_EQ(dbg.str().find("may still be loading") != std::string::npos, !waitBoth)
            << dbg.str();
        const std::vector<StinkyInstruction*> cmps = treeCompares(*func);
        ASSERT_FALSE(cmps.empty()) << dbg.str();
        for (StinkyInstruction* cmp : cmps) {
            EXPECT_EQ(cmp->getSrcRegs()[0].reg.idx, 50u);
            bool waited = false;
            for (IRBase* n = cmp->getPrev(); n != nullptr; n = n->getPrev())
                if (auto* x = dyn_cast<StinkyInstruction>(n))
                    waited = waited || x->getUnifiedOpcode() == GFX::s_wait_kmcnt;
            EXPECT_EQ(waited, !waitBoth) << cmp->getParent()->getLabel();
        }
    }
}

// A flag set behind the anchor from SGPRs the prologue loads (plsinNoEpilogue: bias / ScaleAlphaVec
// addresses or'ed, compared with 0) and tested past the main loop: the repeated compare follows the
// flag up across the main loop, which does not write it, and the tree waits for the loads. A load
// reused as scratch once the flag is set does not matter. A main loop that writes the flag leaves
// it opaque.
TEST_F(SwPrefetchPathHeadTest, FlagSetInFrontOfTheMainLoopIsRepeatedAcrossIt) {
    for (bool loopWrites : {false, true}) {
        dbg.str("");
        const std::string loads = salu("s50 = \"st.s_load_b32\"(s[0:1], 88)") +
                                  salu("s52 = \"st.s_load_b32\"(s[0:1], 120)");
        const std::string flag =
            salu("\"st.s_wait_kmcnt\"(0)") + salu("s53 = \"st.s_or_b32\"(s50, s52)") +
            salu("SCC13 = \"st.s_cmp_eq_u32\"(s53, 0)") +
            salu("s54 = \"st.s_cselect_b32\"(1, 0, SCC13)") + salu("s50 = \"st.s_mov_b32\"(0)");
        const std::string post = "label_NonEdge:\n" + salu("SCC11 = \"st.s_cmp_eq_u32\"(s54, 1)") +
                                 branch("s_cbranch_scc1", "label_Act", "SCC11");
        std::string ir = replaceOnce(kernel(loads, flag), "label_NonEdge:\n", post);
        if (loopWrites)
            ir = replaceOnce(ir, "label_L1:\n", "label_L1:\n" + salu("s54 = \"st.s_mov_b32\"(0)"));
        ir += "label_Act:\n" + pad(30) + salu("\"st.s_endpgm\"()");
        build(ir);
        ASSERT_TRUE(pathHead.has_value()) << dbg.str();
        EXPECT_EQ(dbg.str().find("s54 rewritten") == std::string::npos, !loopWrites) << dbg.str();
        EXPECT_EQ(dbg.str().find("s52 may still be loading") != std::string::npos, !loopWrites)
            << dbg.str();
        EXPECT_EQ(prefetchOf("label_Act") != nullptr, !loopWrites) << dbg.str();
    }
}

/// Most and fewest s_wait_kmcnt on a path through the tree's blocks (label_PrefetchPathHead_*) from
/// \p bb, and whether every compare reading one of \p sgprs has a wait in front on its path.
struct TreeWaits {
    int most = 0, fewest = 0;
    bool comparesWaited = true;
};
TreeWaits treeWaits(BasicBlock* bb, const std::set<uint32_t>& sgprs, int before = 0) {
    TreeWaits out;
    if (bb == nullptr || bb->getLabel().rfind("label_PrefetchPathHead_", 0) != 0) {
        out.most = out.fewest = before;
        return out;
    }
    int n = before;
    for (auto it = bb->begin(); it != bb->end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr) continue;
        if (inst->getUnifiedOpcode() == GFX::s_wait_kmcnt) ++n;
        if (inst->getUnifiedOpcode() == GFX::s_cmp_eq_u32 ||
            inst->getUnifiedOpcode() == GFX::s_or_b32)
            for (const StinkyRegister& r : inst->getSrcRegs())
                if (r.isRegister() && r.reg.type == RegType::S && sgprs.count(r.reg.idx) && n == 0)
                    out.comparesWaited = false;
    }
    bool first = true;
    for (BasicBlock* succ : bb->getSuccessors()) {
        const TreeWaits w = treeWaits(succ, sgprs, n);
        out.most = first ? w.most : std::max(out.most, w.most);
        out.fewest = first ? w.fewest : std::min(out.fewest, w.fewest);
        out.comparesWaited = out.comparesWaited && w.comparesWaited;
        first = false;
    }
    if (first) out.most = out.fewest = n;
    return out;
}

// Two compares past the loop on loads still in flight at the anchor, one under the other: the
// tree waits once on each path (its own loads are all in front of it, the first wait covers them).
TEST_F(SwPrefetchPathHeadTest, TreeWaitsForKernelArgumentLoadsOncePerPath) {
    const std::string loads =
        salu("s50 = \"st.s_load_b32\"(s[0:1], 88)") + salu("s56 = \"st.s_load_b32\"(s[0:1], 96)");
    const std::string wait = salu("\"st.s_wait_kmcnt\"(0)");
    const std::string post = "label_NonEdge:\n" + wait +
                             salu("SCC11 = \"st.s_cmp_eq_u32\"(s50, 1)") +
                             branch("s_cbranch_scc1", "label_Act", "SCC11");
    std::string ir = replaceOnce(kernel(loads), "label_NonEdge:\n", post);
    ir += "label_Act:\n" + pad(30) + salu("SCC14 = \"st.s_cmp_eq_u32\"(s56, 2)") +
          branch("s_cbranch_scc1", "label_Act2", "SCC14") + "label_Act1:\n" + pad(30) +
          salu("\"st.s_endpgm\"()") + "label_Act2:\n" + pad(30) + salu("\"st.s_endpgm\"()");
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    ASSERT_NE(prefetchOf("label_Act2"), nullptr) << dbg.str();
    const TreeWaits w = treeWaits(block("label_PrefetchPathHead_0"), {50, 56});
    EXPECT_TRUE(w.comparesWaited) << dbg.str();
    EXPECT_EQ(w.most, 1) << dbg.str();
}

// A compare on a kernel argument the post-loop code loads again (one of two offsets picked by
// ArgType) that the prologue loaded the same way: an s_mov behind the prologue's s_wait_kmcnt 0
// keeps the value the prologue then rewrites, the tree compares the copy (the s_mov of the constant
// folded), and the node the compare jumps to gets its head.
TEST_F(SwPrefetchPathHeadTest, KernelArgumentThePrologueLoadedIsKeptForTheTree) {
    build(kernargKernel());
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("kernel argument 120 / 192"), std::string::npos) << dbg.str();
    BasicBlock* done = block("label_PDone");
    ASSERT_NE(done, nullptr);
    StinkyInstruction* wait = find(done, GFX::s_wait_kmcnt);
    ASSERT_NE(wait, nullptr);
    auto* copy = dyn_cast<StinkyInstruction>(wait->getNext());
    ASSERT_NE(copy, nullptr);
    ASSERT_EQ(copy->getUnifiedOpcode(), GFX::s_mov_b32);
    EXPECT_EQ(copy->getSrcRegs()[0].reg.idx, 50u);
    const uint32_t kept = copy->getDestRegs()[0].reg.idx;
    EXPECT_NE(kept, 50u);
    EXPECT_NE(kept, 51u);
    // Nothing else writes the copy up to the tree, and the tree's scratch is another SGPR.
    for (BasicBlock& bb : *func) {
        if (bb.getLabel().rfind("label_PrefetchPathHead_", 0) != 0) continue;
        for (auto it = bb.begin(); it != bb.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr) continue;
            for (const StinkyRegister& d : inst->getDestRegs()) {
                EXPECT_FALSE(d.isRegister() && d.reg.type == RegType::S && d.reg.idx <= kept &&
                             kept < d.reg.idx + d.reg.num)
                    << bb.getLabel();
            }
        }
    }
    const std::vector<StinkyInstruction*> cmps = treeCompares(*func);
    ASSERT_FALSE(cmps.empty()) << dbg.str();
    for (StinkyInstruction* cmp : cmps) {
        EXPECT_EQ(cmp->getSrcRegs()[0].reg.idx, kept);
    }
    EXPECT_NE(prefetchOf("label_Act"), nullptr) << dbg.str();
}

// A jump from in front of the anchor straight to the compare's loads (a zero-iteration launch) that
// writes the compared SGPR on its own: a tile coming that way never runs the tree, so its write
// does not count; the tree still compares the kernel argument and prefetches the node's head.
TEST_F(SwPrefetchPathHeadTest, KernelArgumentWrittenOnAPathPastTheAnchorDoesNotCount) {
    std::string ir = replaceOnce(kernargKernel(), salu("s51 = \"st.s_and_b32\"(s7, 255)"),
                                 salu("SCC13 = \"st.s_cmp_eq_u32\"(s52, 0)") +
                                     branch("s_cbranch_scc1", "label_ZeroIter", "SCC13") +
                                     "label_Iter:\n" + salu("s51 = \"st.s_and_b32\"(s7, 255)"));
    ir += "label_ZeroIter:\n" + salu("s28 = \"st.s_mov_b32\"(0)") +
          salu("\"st.s_branch\"(label_ArgDone)");
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_EQ(dbg.str().find("written in front of the anchor"), std::string::npos) << dbg.str();
    EXPECT_NE(dbg.str().find("kernel argument 120 / 192"), std::string::npos) << dbg.str();
    EXPECT_FALSE(treeCompares(*func).empty()) << dbg.str();
    EXPECT_NE(prefetchOf("label_Act"), nullptr) << dbg.str();
}

// The prologue leaves the value where it is: the tree compares the prologue's SGPR, no copy.
TEST_F(SwPrefetchPathHeadTest, KernelArgumentStillInPlaceNeedsNoCopy) {
    build(kernargKernel(/*keep=*/true));
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("the prologue's s50, read at the anchor"), std::string::npos)
        << dbg.str();
    StinkyInstruction* wait = find(block("label_PDone"), GFX::s_wait_kmcnt);
    ASSERT_NE(wait, nullptr);
    auto* next = dyn_cast<StinkyInstruction>(wait->getNext());
    EXPECT_TRUE(next == nullptr || next->getUnifiedOpcode() != GFX::s_mov_b32);
    const std::vector<StinkyInstruction*> cmps = treeCompares(*func);
    ASSERT_FALSE(cmps.empty()) << dbg.str();
    for (StinkyInstruction* cmp : cmps) {
        EXPECT_EQ(cmp->getSrcRegs()[0].reg.idx, 50u);
    }
    EXPECT_NE(prefetchOf("label_Act"), nullptr) << dbg.str();
}

// Not the same kernel argument the prologue loads: another offset, or the prologue's branch testing
// another ArgType. The tree loads it itself, from s[0:1] in front of its first split: the ArgType
// compare again, the offset its SCC takes (ArgType 2: 192), the load, and the test waits for it.
TEST_F(SwPrefetchPathHeadTest, KernelArgumentThePrologueDoesNotLoadTheTreeLoads) {
    for (const auto& [ir, what] : {std::pair{kernargKernel(false, 196, 192), "offset"},
                                   std::pair{kernargKernel(false, 192, 192, 3), "branch"}}) {
        dbg.str("");
        build(ir);
        ASSERT_TRUE(pathHead.has_value()) << what << "\n" << dbg.str();
        EXPECT_NE(dbg.str().find("the prologue does not load 120 / 192 the same way"),
                  std::string::npos)
            << what << "\n"
            << dbg.str();
        EXPECT_NE(dbg.str().find("kernel argument 120 / 192 (s28 of s_cmp_eq_u32): the prologue "
                                 "does not load it, the tree does"),
                  std::string::npos)
            << what << "\n"
            << dbg.str();
        // The kernel's two loads in each of the prologue and the post-loop code, and the tree's.
        ASSERT_EQ(count(GFX::s_load_b32), 5) << what;
        StinkyInstruction* load = nullptr;
        for (BasicBlock& bb : *func)
            for (auto it = bb.begin(); it != bb.end(); ++it)
                if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                    inst && inst->getUnifiedOpcode() == GFX::s_load_b32 &&
                    inst->getDestRegs()[0].reg.idx != 28 && inst->getDestRegs()[0].reg.idx != 50)
                    load = inst;
        ASSERT_NE(load, nullptr) << what;
        const uint32_t value = load->getDestRegs()[0].reg.idx;
        EXPECT_EQ(load->getSrcRegs()[0].reg.idx, 0u) << what;
        EXPECT_EQ(load->getSrcRegs()[0].reg.num, 2u) << what;
        const StinkyRegister& offset = load->getSrcRegs()[1];
        ASSERT_TRUE(offset.isRegister()) << what;
        EXPECT_NE(offset.reg.idx, value) << what;
        auto* sel = dyn_cast<StinkyInstruction>(load->getPrev());
        ASSERT_NE(sel, nullptr) << what;
        ASSERT_EQ(sel->getUnifiedOpcode(), GFX::s_cselect_b32) << what;
        EXPECT_EQ(sel->getDestRegs()[0].reg.idx, offset.reg.idx) << what;
        EXPECT_EQ(sel->getSrcRegs()[0].getLiteralInt(), 192) << what;  // SCC 1: ArgType 2
        EXPECT_EQ(sel->getSrcRegs()[1].reg.idx, value) << what;
        // One literal per instruction: the other offset goes through the value's SGPR.
        auto* other = dyn_cast<StinkyInstruction>(sel->getPrev());
        ASSERT_NE(other, nullptr) << what;
        ASSERT_EQ(other->getUnifiedOpcode(), GFX::s_mov_b32) << what;
        EXPECT_EQ(other->getDestRegs()[0].reg.idx, value) << what;
        EXPECT_EQ(other->getSrcRegs()[0].getLiteralInt(), 120) << what;
        auto* argType = dyn_cast<StinkyInstruction>(other->getPrev());
        ASSERT_NE(argType, nullptr) << what;
        ASSERT_EQ(argType->getUnifiedOpcode(), GFX::s_cmp_eq_u32) << what;
        EXPECT_EQ(argType->getSrcRegs()[0].reg.idx, offset.reg.idx) << what;
        EXPECT_EQ(argType->getSrcRegs()[1].getLiteralInt(), 2) << what;
        auto* mask = dyn_cast<StinkyInstruction>(argType->getPrev());
        ASSERT_NE(mask, nullptr) << what;
        ASSERT_EQ(mask->getUnifiedOpcode(), GFX::s_and_b32) << what;
        EXPECT_EQ(mask->getDestRegs()[0].reg.idx, offset.reg.idx) << what;
        EXPECT_EQ(mask->getSrcRegs()[0].reg.idx, 7u) << what;
        // Every test reads the loaded value behind an s_wait_kmcnt 0 in its block.
        const std::vector<StinkyInstruction*> cmps = treeCompares(*func);
        ASSERT_FALSE(cmps.empty()) << what << "\n" << dbg.str();
        for (StinkyInstruction* cmp : cmps) {
            EXPECT_EQ(cmp->getSrcRegs()[0].reg.idx, value) << what;
            bool waited = false;
            for (IRBase* n = cmp->getPrev(); n != nullptr && !waited; n = n->getPrev())
                if (auto* w = dyn_cast<StinkyInstruction>(n))
                    waited = w->getUnifiedOpcode() == GFX::s_wait_kmcnt;
            EXPECT_TRUE(waited) << what;
        }
        EXPECT_NE(prefetchOf("label_Act"), nullptr) << what;
        EXPECT_EQ(count(GFX::s_mov_b32), 5) << what;  // the kernel's own and the offset's
    }
}

// The base pair is rewritten past the anchor before the post-loop loads: the tree cannot load the
// argument, the compare stays opaque and the node keeps its entry burst only.
TEST_F(SwPrefetchPathHeadTest, KernelArgumentFromAnotherBaseStaysOpaque) {
    const std::string ir = replaceOnce(kernargKernel(false, 196, 192), "label_NonEdge:\n",
                                       "label_NonEdge:\n" + salu("s0 = \"st.s_or_b32\"(s0, 0)"));
    build(ir);
    ASSERT_TRUE(pathHead.has_value()) << dbg.str();
    EXPECT_NE(dbg.str().find("the tree cannot load it: its base is not final at the anchor"),
              std::string::npos)
        << dbg.str();
    EXPECT_TRUE(treeCompares(*func).empty());
    EXPECT_EQ(prefetchOf("label_Act"), nullptr);
    EXPECT_EQ(count(GFX::s_load_b32), 4);
}
