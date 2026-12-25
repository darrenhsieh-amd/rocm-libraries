// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <array>
#include <sstream>
#include <string>
#include <vector>

#include "stinkytofu/analysis/AnalysisRegistration.hpp"
#include "stinkytofu/core/PassManager.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/serialization/asm/IRConverter.hpp"
#include "stinkytofu/serialization/asm/StinkyAsmPrinter.hpp"
#include "stinkytofu/transforms/asm/PostLoopPrefixClonePass.hpp"

using namespace stinkytofu;

namespace {

// stinkytofu-opt has no flag for this pass (it takes labels and a WMMA count from ModuleOptions),
// so it is driven directly here, like the other report_fatal_error passes.
class PostLoopPrefixClonePassTest : public ::testing::Test {
   protected:
    std::array<int, 3> arch{12, 5, 0};

    static void runPass(Function& func, const std::string& start, const std::string& insert,
                        int numWmmas) {
        PassContext passCtx;
        AnalysisManager am;
        registerAllAnalyses(am);
        auto pass = createPostLoopPrefixClonePass(start, insert, numWmmas);
        pass->run(func, passCtx, am);
    }

    static BasicBlock* block(Function& func, const std::string& label) {
        for (BasicBlock& bb : func)
            if (bb.getLabel() == label) return &bb;
        return nullptr;
    }

    static std::vector<StinkyInstruction*> insts(BasicBlock& bb) {
        std::vector<StinkyInstruction*> out;
        for (IRBase& node : bb) {
            auto* inst = dyn_cast<StinkyInstruction>(&node);
            if (inst != nullptr && !isPseudoInst(inst)) out.push_back(inst);
        }
        return out;
    }

    static std::string text(const StinkyInstruction& inst) {
        std::ostringstream oss;
        AsmPrinter printer(oss);
        printer.print(inst);
        return oss.str();
    }

    static std::vector<int> tokens(const StinkyInstruction& inst) {
        const auto* mt = inst.getModifier<MemTokenData>();
        return mt ? mt->tokens : std::vector<int>{};
    }

    static std::string comment(const StinkyInstruction& inst) {
        const auto* c = inst.getModifier<CommentData>();
        return c ? c->comment : std::string{};
    }
};

std::string dsLoad(const std::string& dst, const std::string& addr) {
    return "  v[" + dst + "] = \"st.ds_load_b128\"(" + addr +
           ") { issueCycles = 1, latencyCycles = 56, mod.ds = { na = 1, offset = 0, gds = false }, "
           "mod.memtoken = { tokens = [0] } }\n";
}

std::string wmma(const std::string& a, const std::string& acc) {
    return "  v[" + acc + "] = \"st.v_wmma_f32_16x16x32_bf16\"(v[" + a + "], v[8:15], v[" + acc +
           "]) { issueCycles = 8, latencyCycles = 16 }\n";
}

const char* kBranch =
    "  \"st.s_cbranch_scc1\"(\"loop1\", SCC0) { issueCycles = 1, latencyCycles = 1 }\n";
const char* kPlsinBody =
    "^plsin:\n"
    "  v90 = \"st.v_add_f32\"(v91, v92) { issueCycles = 1, latencyCycles = 5 }\n"
    "}\n";

// Copy 1 cut after WMMA 2. ds_load v[16:19] is scheduled before WMMA 1 (copy keeps that order);
// v[24:27] is a late load of WMMA 3, v[32:35] a next-trip load nothing after the cut reads.
std::string prefixKernel() {
    return "st.func @plsin() {\n^loop1:\n" + dsLoad("0:3", "v200") +
           "  s10 = \"st.s_add_u32\"(s10, 1) { issueCycles = 1, latencyCycles = 1 }\n" +
           dsLoad("16:19", "v201") + wmma("0:7", "60:67") +
           "  \"st.tensor_load_to_lds\"(s[24:27], s[28:35]) { issueCycles = 1, latencyCycles = 1, "
           "mod.memtoken = { tokens = [1] } }\n"
           "  \"st.s_nop\"(0) { issueCycles = 1, latencyCycles = 1 }\n" +
           wmma("16:23", "68:75") + dsLoad("24:27", "v202") + dsLoad("32:35", "v203") +
           wmma("24:31", "76:83") + kBranch + kPlsinBody;
}

// Copy 1 cut after WMMA 1, then `late` ds_loads each feeding a WMMA after the cut.
std::string lateLoadKernel(int late) {
    std::string ir = "st.func @plsin() {\n^loop1:\n" + dsLoad("0:3", "v200") + wmma("0:7", "60:67");
    for (int i = 0; i < late; ++i)
        ir += dsLoad(std::to_string(100 + 4 * i) + ":" + std::to_string(103 + 4 * i), "v201");
    for (int i = 0; i < late; ++i)
        ir += wmma(std::to_string(100 + 4 * i) + ":" + std::to_string(107 + 4 * i),
                   std::to_string(300 + 8 * i) + ":" + std::to_string(307 + 8 * i));
    return ir + kBranch + kPlsinBody;
}

// Sub-iterations 0..L-2 land at the head of the PLSIN block in the loop's order: WMMAs,
// ds_loads and s_nop only, then the late load; the loop copy itself is untouched.
TEST_F(PostLoopPrefixClonePassTest, CopiesPrefixInLoopOrder) {
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(prefixKernel());
    ASSERT_NE(func, nullptr);
    BasicBlock* loop = block(*func, "loop1");
    BasicBlock* plsin = block(*func, "plsin");
    ASSERT_NE(loop, nullptr);
    ASSERT_NE(plsin, nullptr);
    const size_t loopSize = insts(*loop).size();

    runPass(*func, "loop1", "plsin", 2);

    EXPECT_EQ(insts(*loop).size(), loopSize);
    const auto out = insts(*plsin);
    const std::vector<std::string> expected = {
        "v[0:3] = \"st.ds_load_b128\"(v200)",
        "v[16:19] = \"st.ds_load_b128\"(v201)",
        "v[60:67] = \"st.v_wmma_f32_16x16x32_bf16\"(v[0:7], v[8:15], v[60:67])",
        "\"st.s_nop\"(0)",
        "v[68:75] = \"st.v_wmma_f32_16x16x32_bf16\"(v[16:23], v[8:15], v[68:75])",
        "v[24:27] = \"st.ds_load_b128\"(v202)",
        "v90 = \"st.v_add_f32\"(v91, v92)",
    };
    ASSERT_EQ(out.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_NE(text(*out[i]).find(expected[i]), std::string::npos)
            << "plsin[" << i << "] = " << text(*out[i]);

    // Copied ds_loads read on a token no writer has; the loop's own loads keep theirs.
    for (size_t i : {0, 1, 5}) EXPECT_EQ(tokens(*out[i]), std::vector<int>{1 << 20}) << i;
    EXPECT_EQ(tokens(*insts(*loop)[0]), std::vector<int>{0});

    EXPECT_NE(comment(*out[0]).find("PostLoopStoreInNll: loop1 WMMAs 1..2 as scheduled"),
              std::string::npos);
    EXPECT_NE(comment(*out[5]).find("1 ds_loads of the last sub-iteration the schedule put after "
                                    "WMMA 2"),
              std::string::npos);
}

// One PLSIN block per loop copy: with skipExits = 1 the pass copies loop copy 1, which starts after
// copy 0's branch to the exit label, and leaves copy 0's WMMAs out.
TEST_F(PostLoopPrefixClonePassTest, SkipExitsCopiesTheLaterLoopCopy) {
    const std::string exitBranch =
        "  \"st.s_cbranch_scc1\"(\"exit\", SCC0) { issueCycles = 1, latencyCycles = 1 }\n";
    const std::string ir =
        "st.func @plsin() {\n^loop1:\n" + wmma("0:7", "60:67") + exitBranch + "^copy1:\n" +
        wmma("16:23", "68:75") + wmma("24:31", "76:83") + exitBranch + "^plsin1:\n" +
        "  v90 = \"st.v_add_f32\"(v91, v92) { issueCycles = 1, latencyCycles = 5 }\n" + "^exit:\n" +
        "  v93 = \"st.v_add_f32\"(v94, v95) { issueCycles = 1, latencyCycles = 5 }\n}\n";
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);

    PassContext passCtx;
    AnalysisManager am;
    registerAllAnalyses(am);
    createPostLoopPrefixClonePass("loop1", "plsin1", 1, "exit", 1)->run(*func, passCtx, am);

    const auto out = insts(*block(*func, "plsin1"));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_NE(text(*out[0]).find("v[68:75] = \"st.v_wmma_f32_16x16x32_bf16\"(v[16:23]"),
              std::string::npos)
        << text(*out[0]);
    EXPECT_NE(text(*out[1]).find("v90 = \"st.v_add_f32\""), std::string::npos);
}

// Direct loop exits: each loop copy leaves to its own label (copy 0 to entry1, copy 1 to entry2),
// so the exit label is a list and loop copy 2 starts after one branch to each.
TEST_F(PostLoopPrefixClonePassTest, ExitLabelListCountsEveryLoopExit) {
    auto exitTo = [](const std::string& label) {
        return "  \"st.s_cbranch_scc1\"(\"" + label +
               "\", SCC0) { issueCycles = 1, latencyCycles = 1 }\n";
    };
    const std::string add =
        "  v90 = \"st.v_add_f32\"(v91, v92) { issueCycles = 1, latencyCycles = 5 }\n";
    const std::string ir = "st.func @plsin() {\n^loop1:\n" + wmma("0:7", "60:67") +
                           exitTo("entry1") + "^copy1:\n" + wmma("16:23", "68:75") +
                           exitTo("entry2") + "^copy2:\n" + wmma("24:31", "76:83") +
                           exitTo("loop1") + "^exit:\n" + add + "^entry1:\n" + add + "^entry2:\n" +
                           add + "^plsin2:\n" + add + "}\n";
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);

    PassContext passCtx;
    AnalysisManager am;
    registerAllAnalyses(am);
    createPostLoopPrefixClonePass("loop1", "plsin2", 1, "exit,entry1,entry2", 2)
        ->run(*func, passCtx, am);

    const auto out = insts(*block(*func, "plsin2"));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_NE(text(*out[0]).find("v[76:83] = \"st.v_wmma_f32_16x16x32_bf16\"(v[24:31]"),
              std::string::npos)
        << text(*out[0]);
}

// All late loads are copied, in scheduled order, even past the warning limit (9).
TEST_F(PostLoopPrefixClonePassTest, TenLateLoadsWarnAndAreAllCopied) {
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(lateLoadKernel(10));
    ASSERT_NE(func, nullptr);

    testing::internal::CaptureStderr();
    runPass(*func, "loop1", "plsin", 1);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_NE(err.find("Warning: PostLoopPrefixClonePass: 10 ds_loads after the cut feed the last "
                       "sub-iteration; copied after WMMA 1 (more than 9)"),
              std::string::npos)
        << err;

    const auto out = insts(*block(*func, "plsin"));
    ASSERT_EQ(out.size(), 2u + 10u + 1u);
    for (int i = 0; i < 10; ++i) {
        const std::string dst =
            "v[" + std::to_string(100 + 4 * i) + ":" + std::to_string(103 + 4 * i) + "] = ";
        EXPECT_NE(text(*out[2 + i]).find(dst + "\"st.ds_load_b128\""), std::string::npos)
            << text(*out[2 + i]);
    }
}

TEST_F(PostLoopPrefixClonePassTest, NineLateLoadsDoNotWarn) {
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(lateLoadKernel(9));
    ASSERT_NE(func, nullptr);

    testing::internal::CaptureStderr();
    runPass(*func, "loop1", "plsin", 1);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(err.find("Warning: PostLoopPrefixClonePass"), std::string::npos) << err;
    EXPECT_EQ(insts(*block(*func, "plsin")).size(), 2u + 9u + 1u);
}

TEST_F(PostLoopPrefixClonePassTest, MissingBlockIsFatal) {
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(prefixKernel());
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, "loop1", "nope", 2), "'nope' is not in the scheduled region");
}

TEST_F(PostLoopPrefixClonePassTest, TooFewWmmasIsFatal) {
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(prefixKernel());
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, "loop1", "plsin", 5),
                 "has 3 WMMAs before its first branch, 5 wanted");
}

// A VALU in the prefix is dropped, so a copied WMMA must not read its result.
TEST_F(PostLoopPrefixClonePassTest, PrefixWmmaReadingDroppedValuIsFatal) {
    const std::string ir =
        "st.func @plsin() {\n^loop1:\n" + dsLoad("0:3", "v200") +
        "  v8 = \"st.v_perm_b32\"(v1, v1, 0) { issueCycles = 1, latencyCycles = 5 }\n" +
        wmma("0:7", "60:67") + wmma("16:23", "68:75") + kBranch + kPlsinBody;
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, "loop1", "plsin", 1), "the copy would drop the writer");
}

// Only ds_loads may feed the last sub-iteration from after the cut.
TEST_F(PostLoopPrefixClonePassTest, LastWmmaOperandFromValuAfterCutIsFatal) {
    const std::string ir =
        "st.func @plsin() {\n^loop1:\n" + dsLoad("0:3", "v200") + wmma("0:7", "60:67") +
        "  v24 = \"st.v_add_f32\"(v91, v92) { issueCycles = 1, latencyCycles = 5 }\n" +
        wmma("24:31", "68:75") + kBranch + kPlsinBody;
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, "loop1", "plsin", 1), "operand is written after the cut");
}

// A late load moves up to the cut, so its address must already hold there.
TEST_F(PostLoopPrefixClonePassTest, LateLoadInputWrittenAfterCutIsFatal) {
    const std::string ir =
        "st.func @plsin() {\n^loop1:\n" + dsLoad("0:3", "v200") + wmma("0:7", "60:67") +
        "  v202 = \"st.v_add_nc_u32\"(v202, 64) { issueCycles = 1, latencyCycles = 5 }\n" +
        dsLoad("24:27", "v202") + wmma("24:31", "68:75") + kBranch + kPlsinBody;
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, "loop1", "plsin", 1), "input written after the cut");
}

}  // namespace
