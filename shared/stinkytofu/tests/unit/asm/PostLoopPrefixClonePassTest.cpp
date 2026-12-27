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

// stinkytofu-opt has no flag for this pass (it takes a WMMA count from ModuleOptions), so it is
// driven directly here, like the other report_fatal_error passes.
class PostLoopPrefixClonePassTest : public ::testing::Test {
   protected:
    std::array<int, 3> arch{12, 5, 0};

    static void runPass(Function& func, int numWmmas) {
        PassContext passCtx;
        AnalysisManager am;
        registerAllAnalyses(am);
        createPostLoopPrefixClonePass(numWmmas)->run(func, passCtx, am);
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

std::string head(const std::string& label) {
    return "^" + label + ":\n";
}

std::string branchTo(const std::string& label) {
    return "  \"st.s_cbranch_scc1\"(\"" + label +
           "\", SCC0) { issueCycles = 1, latencyCycles = 1 }\n";
}

const std::string kAdd =
    "  v90 = \"st.v_add_f32\"(v91, v92) { issueCycles = 1, latencyCycles = 5 }\n";
const std::string kLoopStart = "st.func @plsin() {\n" + head(kPlsinLoopLabel);
const std::string kBranch = branchTo(kPlsinLoopLabel);
const std::string kPlsinBody = head(plsinBlockLabel(0)) + kAdd + "}\n";

// Copy 1 cut after WMMA 2. ds_load v[16:19] is scheduled before WMMA 1 (copy keeps that order);
// v[24:27] is a late load of WMMA 3, v[32:35] a next-trip load nothing after the cut reads.
std::string prefixKernel() {
    return kLoopStart + dsLoad("0:3", "v200") +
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
    std::string ir = kLoopStart + dsLoad("0:3", "v200") + wmma("0:7", "60:67");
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
    BasicBlock* loop = block(*func, kPlsinLoopLabel);
    BasicBlock* plsin = block(*func, plsinBlockLabel(0));
    ASSERT_NE(loop, nullptr);
    ASSERT_NE(plsin, nullptr);
    const size_t loopSize = insts(*loop).size();

    runPass(*func, 2);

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

    EXPECT_NE(comment(*out[0]).find("PostLoopStoreInNll: label_LoopBeginL WMMAs 1..2 as scheduled"),
              std::string::npos);
    EXPECT_NE(comment(*out[5]).find("1 ds_loads of the last sub-iteration the schedule put after "
                                    "WMMA 2"),
              std::string::npos);
}

// One PLSIN block per loop copy: loop copy 1 starts after copy 0's branch to kPlsinLoopEndLabel,
// so block 1 gets copy 1's WMMAs and block 0 copy 0's.
TEST_F(PostLoopPrefixClonePassTest, EachBlockGetsItsLoopCopy) {
    const std::string exitBranch = branchTo(kPlsinLoopEndLabel);
    const std::string ir = kLoopStart + wmma("0:7", "60:67") + exitBranch + head("copy1") +
                           wmma("16:23", "68:75") + wmma("24:31", "76:83") + kBranch +
                           head(kPlsinLoopEndLabel) + kAdd + head(plsinBlockLabel(0)) + kAdd +
                           head(plsinBlockLabel(1)) + kAdd + "}\n";
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);

    runPass(*func, 1);

    const auto out0 = insts(*block(*func, plsinBlockLabel(0)));
    ASSERT_EQ(out0.size(), 2u);
    EXPECT_NE(text(*out0[0]).find("v[60:67] = \"st.v_wmma_f32_16x16x32_bf16\"(v[0:7]"),
              std::string::npos)
        << text(*out0[0]);
    const auto out1 = insts(*block(*func, plsinBlockLabel(1)));
    ASSERT_EQ(out1.size(), 2u);
    EXPECT_NE(text(*out1[0]).find("v[68:75] = \"st.v_wmma_f32_16x16x32_bf16\"(v[16:23]"),
              std::string::npos)
        << text(*out1[0]);
    EXPECT_NE(text(*out1[1]).find("v90 = \"st.v_add_f32\""), std::string::npos);
}

// Direct loop exits: copy 0 leaves to plsinEntryLabel(1), copy 1 to plsinEntryLabel(2), so loop
// copy 2 starts after one branch to each.
TEST_F(PostLoopPrefixClonePassTest, DirectExitsCountAsLoopExits) {
    const std::string ir = kLoopStart + wmma("0:7", "60:67") + branchTo(plsinEntryLabel(1)) +
                           head("copy1") + wmma("16:23", "68:75") + branchTo(plsinEntryLabel(2)) +
                           head("copy2") + wmma("24:31", "76:83") + kBranch +
                           head(kPlsinLoopEndLabel) + kAdd + head(plsinBlockLabel(0)) + kAdd +
                           head(plsinEntryLabel(1)) + kAdd + head(plsinBlockLabel(1)) + kAdd +
                           head(plsinEntryLabel(2)) + kAdd + head(plsinBlockLabel(2)) + kAdd +
                           "}\n";
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);

    runPass(*func, 1);

    const auto out = insts(*block(*func, plsinBlockLabel(2)));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_NE(text(*out[0]).find("v[76:83] = \"st.v_wmma_f32_16x16x32_bf16\"(v[24:31]"),
              std::string::npos)
        << text(*out[0]);
}

// Loop copy c starts after the c-th loop exit, so the main loop may branch only where its loop
// copies leave it: an exit more shifts every later loop copy, an exit less leaves a block without
// its loop copy, and any other branch is not a loop exit at all.
TEST_F(PostLoopPrefixClonePassTest, ExtraLoopExitIsFatal) {
    const std::string ir = kLoopStart + wmma("0:7", "60:67") + branchTo(kPlsinLoopEndLabel) +
                           head("extra") + wmma("8:15", "64:71") + branchTo(kPlsinLoopEndLabel) +
                           head("copy1") + wmma("16:23", "68:75") + kBranch +
                           head(kPlsinLoopEndLabel) + kAdd + head(plsinBlockLabel(0)) + kAdd +
                           head(plsinBlockLabel(1)) + kAdd + "}\n";
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(
        runPass(*func, 1),
        "branch 2 of the main loop goes to 'label_LoopEndL', not a loop exit of loop copy 1");
}

TEST_F(PostLoopPrefixClonePassTest, MissingLoopExitIsFatal) {
    const std::string ir = kLoopStart + wmma("0:7", "60:67") + wmma("16:23", "68:75") + kBranch +
                           head(kPlsinLoopEndLabel) + kAdd + head(plsinBlockLabel(0)) + kAdd +
                           head(plsinBlockLabel(1)) + kAdd + "}\n";
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, 1), "the main loop has 0 loop exits, 1 wanted");
}

TEST_F(PostLoopPrefixClonePassTest, OtherBranchInTheLoopIsFatal) {
    const std::string ir = kLoopStart + wmma("0:7", "60:67") + branchTo("skip") + head("skip") +
                           wmma("16:23", "68:75") + kBranch + head(kPlsinLoopEndLabel) + kAdd +
                           kPlsinBody;
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, 1),
                 "branch 1 of the main loop goes to 'skip', not a loop exit of loop copy 0");
}

// A ds_load before the cut that nothing in the loop copy reads loads for the next k step: the
// block has no next k step, so it is left out (its VGPRs may already hold the store's data there).
TEST_F(PostLoopPrefixClonePassTest, NextStepLoadIsNotCopied) {
    const std::string ir = kLoopStart + dsLoad("0:3", "v200") + dsLoad("90:93", "v203") +
                           wmma("0:7", "60:67") + wmma("16:23", "68:75") + kBranch + kPlsinBody;
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);

    runPass(*func, 1);

    const auto out = insts(*block(*func, plsinBlockLabel(0)));
    ASSERT_EQ(out.size(), 3u);
    EXPECT_NE(text(*out[0]).find("v[0:3] = \"st.ds_load_b128\"(v200)"), std::string::npos)
        << text(*out[0]);
    EXPECT_NE(text(*out[1]).find("v[60:67] = \"st.v_wmma_f32_16x16x32_bf16\""), std::string::npos)
        << text(*out[1]);
}

// All late loads are copied, in scheduled order, even past the warning limit (9).
TEST_F(PostLoopPrefixClonePassTest, TenLateLoadsWarnAndAreAllCopied) {
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(lateLoadKernel(10));
    ASSERT_NE(func, nullptr);

    testing::internal::CaptureStderr();
    runPass(*func, 1);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_NE(err.find("Warning: PostLoopPrefixClonePass: 10 ds_loads after the cut feed the last "
                       "sub-iteration; copied after WMMA 1 (more than 9)"),
              std::string::npos)
        << err;

    const auto out = insts(*block(*func, plsinBlockLabel(0)));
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
    runPass(*func, 1);
    const std::string err = testing::internal::GetCapturedStderr();
    EXPECT_EQ(err.find("Warning: PostLoopPrefixClonePass"), std::string::npos) << err;
    EXPECT_EQ(insts(*block(*func, plsinBlockLabel(0))).size(), 2u + 9u + 1u);
}

TEST_F(PostLoopPrefixClonePassTest, MissingBlockIsFatal) {
    StinkyIRConverter converter(arch);
    Function* func =
        converter.convertToFunction(kLoopStart + wmma("0:7", "60:67") + kBranch + "}\n");
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, 1), "'label_PostLoopStore_Shared' is not in the scheduled region");
}

TEST_F(PostLoopPrefixClonePassTest, TooFewWmmasIsFatal) {
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(prefixKernel());
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, 5),
                 "loop copy 0 of 'label_LoopBeginL' has 3 WMMAs before its first branch, 5 wanted");
}

// A VALU in the prefix is dropped, so a copied WMMA must not read its result.
TEST_F(PostLoopPrefixClonePassTest, PrefixWmmaReadingDroppedValuIsFatal) {
    const std::string ir =
        kLoopStart + dsLoad("0:3", "v200") +
        "  v8 = \"st.v_perm_b32\"(v1, v1, 0) { issueCycles = 1, latencyCycles = 5 }\n" +
        wmma("0:7", "60:67") + wmma("16:23", "68:75") + kBranch + kPlsinBody;
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, 1), "the copy would drop the writer");
}

// Only ds_loads may feed the last sub-iteration from after the cut.
TEST_F(PostLoopPrefixClonePassTest, LastWmmaOperandFromValuAfterCutIsFatal) {
    const std::string ir =
        kLoopStart + dsLoad("0:3", "v200") + wmma("0:7", "60:67") +
        "  v24 = \"st.v_add_f32\"(v91, v92) { issueCycles = 1, latencyCycles = 5 }\n" +
        wmma("24:31", "68:75") + kBranch + kPlsinBody;
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, 1), "operand is written after the cut");
}

// A late load moves up to the cut, so its address must already hold there.
TEST_F(PostLoopPrefixClonePassTest, LateLoadInputWrittenAfterCutIsFatal) {
    const std::string ir =
        kLoopStart + dsLoad("0:3", "v200") + wmma("0:7", "60:67") +
        "  v202 = \"st.v_add_nc_u32\"(v202, 64) { issueCycles = 1, latencyCycles = 5 }\n" +
        dsLoad("24:27", "v202") + wmma("24:31", "68:75") + kBranch + kPlsinBody;
    StinkyIRConverter converter(arch);
    Function* func = converter.convertToFunction(ir);
    ASSERT_NE(func, nullptr);
    EXPECT_DEATH(runPass(*func, 1), "input written after the cut");
}

}  // namespace
