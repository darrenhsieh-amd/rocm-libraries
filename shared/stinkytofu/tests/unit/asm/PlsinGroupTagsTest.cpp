// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <initializer_list>
#include <string>

#include "TestHelpers.hpp"
#include "stinkytofu/bindings/python/Module.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/transforms/asm/PlsinGroupTags.hpp"

using namespace stinkytofu;

namespace {

constexpr GfxArchID kArch = GfxArchID::Gfx1250;

StinkyInstruction* salu(BasicBlock* bb, GFX op, std::initializer_list<int> dst,
                        std::initializer_list<int> srcs) {
    AsmIRBuilder builder(*bb, kArch);
    StinkyInstruction* inst = builder.create(getMCIDByUOp(op, kArch));
    for (int d : dst) inst->addDestReg(StinkyRegister("s", d, 1));
    for (int s : srcs) inst->addSrcReg(StinkyRegister("s", s, 1));
    return inst;
}

class PlsinGroupTagsTest : public ::testing::Test {
   protected:
    StinkyAsmModule::ModuleOptions opts{};
    StinkyAsmModule module{"test", {12, 5, 0}, opts};
    BasicBlock* entry = module.getFunction().getEntryBlock();

    void tag(std::string_view group, StinkyInstruction* first, StinkyInstruction* last) {
        module.addGroup(std::string(group));
        module.setGroupRange(std::string(group), IntrusiveListIterator<IRBase>(first),
                             IntrusiveListIterator<IRBase>(last));
    }
};

// The loop exit compare gives LoopCounterL (s14) and plsinExit (s6); the lastCopy group's last
// SALU gives lastCopy (s64).
TEST_F(PlsinGroupTagsTest, ReadsTheTaggedRegisters) {
    StinkyInstruction* sub = salu(entry, GFX::s_sub_u32, {66}, {14, 68});
    StinkyInstruction* rem = salu(entry, GFX::s_sub_u32, {64}, {66, 68});
    StinkyInstruction* cmp = salu(entry, GFX::s_cmp_le_u32, {}, {14, 6});
    tag(kPlsinLastCopyGroup, sub, rem);
    tag(kPlsinLoopExitGroup, cmp, cmp);

    auto exit = findPlsinLoopExitSgprs(module);
    ASSERT_TRUE(exit.has_value());
    EXPECT_EQ(exit->counter, 14);
    EXPECT_EQ(exit->exit, 6);
    EXPECT_EQ(findPlsinLastCopySgpr(module), std::optional<int>(64));
}

// No tag (a kernel without PLSIN HalfPLR), or a tag on something else: nothing is read.
TEST_F(PlsinGroupTagsTest, NothingWithoutAMatchingTag) {
    EXPECT_FALSE(findPlsinLoopExitSgprs(module).has_value());
    EXPECT_FALSE(findPlsinLastCopySgpr(module).has_value());

    StinkyInstruction* eq = salu(entry, GFX::s_cmp_eq_u32, {}, {14, 6});
    tag(kPlsinLoopExitGroup, eq, eq);
    EXPECT_FALSE(findPlsinLoopExitSgprs(module).has_value());

    StinkyInstruction* cmp = salu(entry, GFX::s_cmp_le_u32, {}, {14, 6});
    tag(kPlsinLastCopyGroup, cmp, cmp);  // writes SCC only
    EXPECT_FALSE(findPlsinLastCopySgpr(module).has_value());
}

}  // namespace
