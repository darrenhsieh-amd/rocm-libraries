// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Two-stage instruction prefetch, stage one (see SwPrefetchTwoStage.hpp).
//
// Conditions are kept in disjunctive normal form over a few variables, each evaluated at the
// window with one scalar compare: plsinExit != 0 (W), lastCopy == v (LC, one value per loop
// copy), LoopCounterL == 1 (N1), and the branches' own compares when their operands hold the
// same values at the window. A condition the window cannot evaluate is "unknown"; a node whose
// reach depends on one gets no stage one.

#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <ostream>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "stinkytofu/analysis/controlflow/Dominance.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/InstructionSizeCosting.hpp"
#include "stinkytofu/transforms/asm/RegUnitLiveness.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchRelCommon.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchTwoStage.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterBudget.hpp"

namespace stinkytofu {
namespace {

constexpr int64_t kLineBytes = 128;
constexpr int kLinesPerPrefetch = static_cast<int>(kSwPrefetchSpacingBytes / kLineBytes);
constexpr size_t kMaxCubes = 64;
/// Compares + selects per node prefetch; past it the node gets no stage one.
constexpr int kMaxLiteralsPerPrefetch = 24;

// ------------------------------------------------------------------------------------------
// Conditions

struct Lit {
    int var;
    int val;
    bool operator==(const Lit&) const = default;
};
using Cube = std::vector<Lit>;  // sorted by var, one literal per variable; empty = true

struct Cond {
    std::vector<Cube> cubes;  // empty = false
    bool unknown = false;     // plus a disjunct the window cannot evaluate

    static Cond True() {
        Cond c;
        c.cubes.push_back({});
        return c;
    }
    static Cond Unknown() {
        Cond c;
        c.unknown = true;
        return c;
    }
    static Cond Literal(int var, int val) {
        Cond c;
        c.cubes.push_back({Lit{var, val}});
        return c;
    }
    bool isFalse() const {
        return cubes.empty() && !unknown;
    }
    bool isTrue() const {
        return !unknown && cubes.size() == 1 && cubes[0].empty();
    }
};

/// a's literals are a subset of b's: a implies nothing b does not, so b implies a.
bool cubeImplies(const Cube& b, const Cube& a) {
    return std::all_of(a.begin(), a.end(),
                       [&](const Lit& l) { return std::find(b.begin(), b.end(), l) != b.end(); });
}

std::optional<Cube> andCube(const Cube& a, const Cube& b) {
    Cube out = a;
    for (const Lit& l : b) {
        auto it =
            std::find_if(out.begin(), out.end(), [&](const Lit& o) { return o.var == l.var; });
        if (it == out.end())
            out.push_back(l);
        else if (it->val != l.val)
            return std::nullopt;
    }
    std::sort(out.begin(), out.end(), [](const Lit& x, const Lit& y) { return x.var < y.var; });
    return out;
}

class CondAlgebra {
   public:
    explicit CondAlgebra(const std::vector<int>& domains) : domains_(domains) {}

    Cond orCond(const Cond& a, const Cond& b) const {
        Cond out = a;
        out.unknown = a.unknown || b.unknown;
        out.cubes.insert(out.cubes.end(), b.cubes.begin(), b.cubes.end());
        return simplify(out);
    }

    Cond andCond(const Cond& a, const Cond& b) const {
        Cond out;
        for (const Cube& x : a.cubes)
            for (const Cube& y : b.cubes)
                if (auto c = andCube(x, y)) out.cubes.push_back(*c);
        out.unknown = (a.unknown && !b.isFalse()) || (b.unknown && !a.isFalse());
        return simplify(out);
    }

    Cond notCond(const Cond& a) const {
        if (a.unknown) return Cond::Unknown();
        Cond out = Cond::True();
        for (const Cube& cube : a.cubes) {
            Cond notCube;  // OR of the negated literals
            for (const Lit& l : cube)
                for (int v = 0; v < domains_.at(l.var); ++v)
                    if (v != l.val) notCube.cubes.push_back({Lit{l.var, v}});
            out = andCond(out, notCube);
        }
        return out;
    }

    /// Every cube of \p a implies some cube of \p b.
    static bool implies(const Cond& a, const Cond& b) {
        if (a.unknown) return false;
        return std::all_of(a.cubes.begin(), a.cubes.end(), [&](const Cube& x) {
            return std::any_of(b.cubes.begin(), b.cubes.end(),
                               [&](const Cube& y) { return cubeImplies(x, y); });
        });
    }

   private:
    Cond simplify(Cond c) const {
        for (bool changed = true; changed;) {
            changed = false;
            // Absorption and duplicates.
            for (size_t i = 0; i < c.cubes.size() && !changed; ++i)
                for (size_t j = 0; j < c.cubes.size() && !changed; ++j)
                    if (i != j && cubeImplies(c.cubes[j], c.cubes[i])) {
                        c.cubes.erase(c.cubes.begin() + static_cast<std::ptrdiff_t>(j));
                        changed = true;
                    }
            if (changed) continue;
            // Cubes equal but for one variable taking every value: drop the variable.
            for (size_t i = 0; i < c.cubes.size() && !changed; ++i) {
                for (const Lit& l : c.cubes[i]) {
                    Cube rest;
                    for (const Lit& o : c.cubes[i])
                        if (o.var != l.var) rest.push_back(o);
                    std::vector<size_t> holders;
                    for (int v = 0; v < domains_.at(l.var); ++v) {
                        Cube want = rest;
                        want.push_back(Lit{l.var, v});
                        std::sort(want.begin(), want.end(),
                                  [](const Lit& x, const Lit& y) { return x.var < y.var; });
                        auto it = std::find(c.cubes.begin(), c.cubes.end(), want);
                        if (it == c.cubes.end()) break;
                        holders.push_back(static_cast<size_t>(it - c.cubes.begin()));
                    }
                    if (holders.size() != static_cast<size_t>(domains_.at(l.var))) continue;
                    std::sort(holders.rbegin(), holders.rend());
                    for (size_t h : holders)
                        c.cubes.erase(c.cubes.begin() + static_cast<std::ptrdiff_t>(h));
                    c.cubes.push_back(rest);
                    changed = true;
                    break;
                }
            }
        }
        if (c.cubes.size() > kMaxCubes) {
            c.cubes.clear();
            c.unknown = true;
        }
        return c;
    }

    const std::vector<int>& domains_;
};

// ------------------------------------------------------------------------------------------
// Registers

std::optional<RegUnit> sgprUnit(int idx) {
    if (idx < 0) return std::nullopt;
    return RegUnit{RegType::S, static_cast<uint32_t>(idx)};
}

bool isScalarCompare(const StinkyInstruction& inst) {
    const HwInstDesc* desc = inst.getHwInstDesc();
    if (desc == nullptr || desc->mnemonic == nullptr) return false;
    return std::strncmp(desc->mnemonic, "s_cmp_", 6) == 0 ||
           std::strncmp(desc->mnemonic, "s_bitcmp", 8) == 0;
}

/// Instruction position helpers over one function.
struct Positions {
    explicit Positions(Function& func) {
        for (BasicBlock& bb : func)
            for (auto it = bb.begin(); it != bb.end(); ++it)
                if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr())) index[inst] = next++;
    }
    std::unordered_map<const StinkyInstruction*, int64_t> index;
    int64_t next = 0;
};

/// Blocks on some path from \p from to \p to (both included).
std::unordered_set<BasicBlock*> blocksBetween(BasicBlock* from, BasicBlock* to) {
    std::unordered_set<BasicBlock*> fwd{from};
    std::vector<BasicBlock*> work{from};
    while (!work.empty()) {
        BasicBlock* bb = work.back();
        work.pop_back();
        for (BasicBlock* s : bb->getSuccessors())
            if (fwd.insert(s).second) work.push_back(s);
    }
    std::unordered_set<BasicBlock*> both;
    if (fwd.count(to) == 0) return both;
    both.insert(to);
    work = {to};
    while (!work.empty()) {
        BasicBlock* bb = work.back();
        work.pop_back();
        for (BasicBlock* p : bb->getPredecessors())
            if (fwd.count(p) != 0 && both.insert(p).second) work.push_back(p);
    }
    return both;
}

bool reachesItself(BasicBlock* bb, const std::unordered_set<BasicBlock*>& within) {
    std::unordered_set<BasicBlock*> seen;
    std::vector<BasicBlock*> work(bb->getSuccessors().begin(), bb->getSuccessors().end());
    while (!work.empty()) {
        BasicBlock* b = work.back();
        work.pop_back();
        if (b == bb) return true;
        if (within.count(b) == 0 || !seen.insert(b).second) continue;
        for (BasicBlock* s : b->getSuccessors()) work.push_back(s);
    }
    return false;
}

/// No instruction on a path from just after \p from to just before \p to writes \p unit.
bool unwrittenBetween(StinkyInstruction* from, StinkyInstruction* to, const RegUnit& unit,
                      const std::unordered_set<const StinkyInstruction*>* skip = nullptr) {
    BasicBlock* fromBB = from->getParent();
    BasicBlock* toBB = to->getParent();
    const std::unordered_set<BasicBlock*> path = blocksBetween(fromBB, toBB);
    if (path.empty()) return false;
    const auto writesIn = [&](IRList::iterator b, IRList::iterator e) {
        for (auto it = b; it != e; ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (skip != nullptr && skip->count(inst) != 0) continue;
            if (writesUnit(*inst, unit) || isCall(*inst)) return true;
        }
        return false;
    };
    const IRList::iterator afterFrom = std::next(IRList::iterator(from));
    const IRList::iterator atTo = IRList::iterator(to);
    if (fromBB == toBB && !reachesItself(fromBB, path)) {
        // Straight line inside one block: from must come first.
        bool seenFrom = false;
        for (auto it = fromBB->begin(); it != fromBB->end(); ++it) {
            if (it.getNodePtr() == from) seenFrom = true;
            if (it.getNodePtr() == to) {
                if (!seenFrom) return false;
                return !writesIn(afterFrom, atTo);
            }
        }
        return false;
    }
    for (BasicBlock* bb : path) {
        IRList::iterator b = bb->begin();
        IRList::iterator e = bb->end();
        const bool cycles = reachesItself(bb, path);
        if (bb == fromBB && !cycles) b = afterFrom;
        if (bb == toBB && !cycles) e = atTo;
        if (writesIn(b, e)) return false;
    }
    return true;
}

/// The value \p unit holds at \p window is complete: on every path back from the window, the
/// latest writer is a SALU, an SMEM load behind an s_wait_kmcnt 0, or a SALU / SMEM reads the
/// unit first (the waits in front of that read already cover it). A path that reaches the kernel
/// entry or comes back around a loop adds nothing.
bool readyAt(StinkyInstruction* window, const RegUnit& unit) {
    std::set<std::pair<BasicBlock*, bool>> seen;
    const std::function<bool(BasicBlock*, IRBase*, bool)> walk = [&](BasicBlock* bb, IRBase* node,
                                                                     bool sawKmWait) {
        for (; node != nullptr; node = node->getPrev()) {
            auto* inst = dyn_cast<StinkyInstruction>(node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (inst->getUnifiedOpcode() == GFX::s_wait_kmcnt && !inst->getSrcRegs().empty() &&
                inst->getSrcRegs()[0].dataType == StinkyRegister::Type::LiteralInt &&
                inst->getSrcRegs()[0].getLiteralInt() == 0)
                sawKmWait = true;
            if (writesUnit(*inst, unit)) {
                if (isScalarALU(*inst)) return true;
                if (isSMemLoad(*inst)) return sawKmWait;
                return false;
            }
            if (readsUnit(*inst, unit) && (isScalarALU(*inst) || isSMemLoad(*inst))) return true;
        }
        for (BasicBlock* p : bb->getPredecessors()) {
            if (!seen.insert({p, sawKmWait}).second) continue;
            if (!walk(p, p->empty() ? nullptr : p->rbegin().getNodePtr(), sawKmWait)) return false;
        }
        return true;
    };
    return walk(window->getParent(), window->getPrev(), false);
}

// ------------------------------------------------------------------------------------------
// Planning

/// Opaque: a branch the window cannot evaluate. It only lets both arms of the branch join back to
/// what reached the branch; a condition still holding one gives no stage one.
enum class VarKind { Exit, LastCopy, OneStep, Compare, Opaque };

struct Var {
    VarKind kind;
    int domain = 2;
    const StinkyInstruction* compare = nullptr;  // Compare: evaluated as is; Opaque: the key
};

struct Window {
    BasicBlock* bb = nullptr;
    StinkyInstruction* wait = nullptr;
};

bool dominates(const DominanceInfo& dom, const BasicBlock* a, const BasicBlock* b) {
    auto ia = dom.rpoIndex.find(a);
    auto ib = dom.rpoIndex.find(b);
    if (ia == dom.rpoIndex.end() || ib == dom.rpoIndex.end()) return false;
    for (unsigned i = ib->second;;) {
        if (i == ia->second) return true;
        if (i == 0 || dom.idom[i] == DominanceInfo::kUndef || dom.idom[i] == i) return false;
        i = dom.idom[i];
    }
}

/// The first data wait (s_wait_tensorcnt, else s_wait_loadcnt) in layout before the main loop
/// that dominates its header and sits in every outer loop holding it.
std::optional<Window> findWindow(Function& func, const SwPrefetchNodePlan& plan,
                                 const std::vector<Loop>& loops, const DominanceInfo& dom) {
    BasicBlock* header = plan.mainLoopHeader;
    std::vector<const Loop*> outer;
    for (const Loop& loop : loops)
        if (loop.headerBB != header && loop.contains(header)) outer.push_back(&loop);
    for (uint16_t op : {GFX::s_wait_tensorcnt, GFX::s_wait_loadcnt}) {
        for (BasicBlock& bb : func) {
            if (&bb == header) break;
            if (!dominates(dom, &bb, header)) continue;
            if (!std::all_of(outer.begin(), outer.end(),
                             [&](const Loop* l) { return l->contains(&bb); }))
                continue;
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst != nullptr && inst->getUnifiedOpcode() == op) return Window{&bb, inst};
            }
        }
    }
    return std::nullopt;
}

std::string condString(const Cond& c, const std::vector<Var>& vars);

class StageOnePlanner {
   public:
    StageOnePlanner(Function& func, const SwPrefetchNodePlan& plan,
                    const SwPrefetchRelPhase1Accum& layout, const SwPrefetchStageOneTags& tags,
                    GfxArchID archId, bool emitXnackWait, std::ostream* dbg)
        : func_(func),
          archId_(archId),
          plan_(plan),
          layout_(layout),
          tags_(tags),
          emitXnackWait_(emitXnackWait),
          dbg_(dbg),
          algebra_(domains_) {}

    std::optional<SwPrefetchStageOne> run();

   private:
    void log(const std::string& msg) const {
        if (dbg_ != nullptr) *dbg_ << "[SwPrefetchStageOne] " << msg << "\n";
    }
    int64_t layoutStart(const BasicBlock* bb) const {
        return layout_.layoutStart.at(const_cast<BasicBlock*>(bb));
    }
    int64_t layoutEnd(const BasicBlock* bb) const {
        return layoutStart(bb) + layout_.blockLocalBytes.at(const_cast<BasicBlock*>(bb));
    }
    int addVar(Var v) {
        vars_.push_back(v);
        domains_.push_back(v.domain);
        return static_cast<int>(vars_.size()) - 1;
    }

    bool planHoist(const RegUnit& unit, const char* what);
    /// readyAt, or a SALU moving in front of the window reads it (nothing it passes waits).
    bool ready(const RegUnit& unit) const {
        return std::any_of(hoistSet_.begin(), hoistSet_.end(),
                           [&](const StinkyInstruction* g) { return readsUnit(*g, unit); }) ||
               readyAt(window_.wait, unit);
    }
    std::vector<std::pair<StinkyInstruction*, IRBase*>> applyHoist();
    void undoHoist(const std::vector<std::pair<StinkyInstruction*, IRBase*>>& moved);
    void setUpVars();
    Cond compareCond(StinkyInstruction* def);
    Cond opaque(const StinkyInstruction* key);
    bool hasOpaque(const Cond& c) const;
    Cond dropOpaque(const Cond& c) const;
    Cond edgeCond(BasicBlock* from, BasicBlock* to);
    void computeReach();
    bool emit(SwPrefetchStageOne& out);

    Function& func_;
    const GfxArchID archId_;
    const SwPrefetchNodePlan& plan_;
    const SwPrefetchRelPhase1Accum& layout_;
    const SwPrefetchStageOneTags& tags_;
    const bool emitXnackWait_;
    std::ostream* dbg_;

    std::vector<Var> vars_;
    std::vector<int> domains_;
    CondAlgebra algebra_;
    Window window_;
    std::unordered_set<const BasicBlock*> mainLoop_;
    std::vector<Loop> loops_;
    int varExit_ = -1;
    int varLastCopy_ = -1;
    int varOneStep_ = -1;
    std::optional<int> lastCopySgpr_;
    std::unordered_set<const StinkyInstruction*> hoistSet_;  // SALUs to move before the window
    StinkyInstruction* loopExitCompare_ = nullptr;
    bool singleStepJump_ = false;
    std::unordered_map<const BasicBlock*, Cond> reach_;
    std::map<std::pair<const BasicBlock*, const BasicBlock*>, Cond> loopExits_;
};

/// The scheduler may put the SALUs that compute a window value (plsinExit, lastCopy) after the
/// window. Plans moving \p def and the SALUs it reads from (after the window, in the window
/// block) in front of the window, when nothing that stays between reads or writes what they
/// touch; a SALU in the way moves too. Nothing moves until applyHoist. True when the value of
/// \p unit is then ready at the window.
bool StageOnePlanner::planHoist(const RegUnit& unit, const char* what) {
    const auto fail = [&](const std::string& why) {
        log(std::string(what) + " unusable: " + why);
        return false;
    };
    const auto name = [](const StinkyInstruction* inst) {
        const HwInstDesc* d = inst->getHwInstDesc();
        return std::string(d && d->mnemonic ? d->mnemonic : "?");
    };
    BasicBlock* bb = window_.bb;
    std::vector<StinkyInstruction*> after;  // the window block past the window
    bool pastWindow = false;
    for (auto it = bb->begin(); it != bb->end(); ++it) {
        auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (pastWindow) after.push_back(inst);
        if (inst == window_.wait) pastWindow = true;
    }
    // The last writer of the unit past the window, and its backward slice.
    std::unordered_set<const StinkyInstruction*> slice = hoistSet_;
    int defIdx = -1;
    for (int i = static_cast<int>(after.size()) - 1; i >= 0 && defIdx < 0; --i)
        if (hoistSet_.count(after[i]) == 0 && writesUnit(*after[i], unit)) defIdx = i;
    if (defIdx < 0) return ready(unit) || fail("not ready at the window");
    std::vector<RegUnit> live;
    const auto addReads = [&](const StinkyInstruction& inst) {
        forEachUnit(inst.getSrcRegs(), [&](const RegUnit& u) { live.push_back(u); });
        if (inst.is(InstFlag::IF_ImplicitReadSCC)) live.push_back(kSccUnit);
    };
    const auto movable = [&](const StinkyInstruction& inst) {
        if (!isScalarALU(inst)) return false;
        bool ok = true;
        forEachUnit(inst.getDestRegs(),
                    [&](const RegUnit& u) { ok = ok && (u.first == RegType::S || u == kSccUnit); });
        return ok;
    };
    for (int i = defIdx; i >= 0; --i) {
        StinkyInstruction* inst = after[static_cast<size_t>(i)];
        const bool feeds =
            i == defIdx || std::any_of(live.begin(), live.end(),
                                       [&](const RegUnit& u) { return writesUnit(*inst, u); });
        if (!feeds) continue;
        if (!movable(*inst)) return fail("computed by " + name(inst));
        live.erase(std::remove_if(live.begin(), live.end(),
                                  [&](const RegUnit& u) { return writesUnit(*inst, u); }),
                   live.end());
        slice.insert(inst);
        addReads(*inst);
    }
    const auto clashes = [](const StinkyInstruction& g, const StinkyInstruction& x) {
        bool clash = false;
        forEachUnit(g.getSrcRegs(), [&](const RegUnit& u) { clash = clash || writesUnit(x, u); });
        forEachUnit(g.getDestRegs(), [&](const RegUnit& u) {
            clash = clash || readsUnit(x, u) || writesUnit(x, u);
        });
        if (g.is(InstFlag::IF_ImplicitWriteSCC))
            clash = clash || readsUnit(x, kSccUnit) || writesUnit(x, kSccUnit);
        if (g.is(InstFlag::IF_ImplicitReadSCC)) clash = clash || writesUnit(x, kSccUnit);
        return clash;
    };
    for (bool grew = true; grew;) {
        grew = false;
        for (size_t i = 0; i < after.size() && !grew; ++i) {
            StinkyInstruction* g = after[i];
            if (slice.count(g) == 0) continue;
            for (size_t j = 0; j < i && !grew; ++j) {
                StinkyInstruction* x = after[j];
                if (slice.count(x) != 0) continue;
                if (name(x).rfind("s_wait", 0) == 0)
                    return fail(name(x) + " sits between the window and " + name(g));
                if (!clashes(*g, *x)) continue;
                if (!movable(*x)) return fail(name(g) + " cannot pass " + name(x));
                slice.insert(x);
                grew = true;
            }
        }
    }
    hoistSet_ = std::move(slice);
    return true;
}

std::vector<std::pair<StinkyInstruction*, IRBase*>> StageOnePlanner::applyHoist() {
    // (moved instruction, the first instruction after it that stays), block order
    std::vector<std::pair<StinkyInstruction*, IRBase*>> moved;
    for (auto it = window_.bb->begin(); it != window_.bb->end(); ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()); hoistSet_.count(inst)) {
            IRBase* next = inst->getNext();
            while (next != nullptr && hoistSet_.count(dyn_cast<StinkyInstruction>(next)) != 0)
                next = next->getNext();
            moved.push_back({inst, next});
        }
    const IRList::iterator at(window_.wait);
    for (auto& [g, next] : moved) {
        window_.bb->removeIR(g);
        window_.bb->insertIR(at, g);
    }
    return moved;
}

void StageOnePlanner::undoHoist(const std::vector<std::pair<StinkyInstruction*, IRBase*>>& moved) {
    for (const auto& [g, next] : moved) {
        window_.bb->removeIR(g);
        if (next != nullptr)
            window_.bb->insertIR(IRList::iterator(next), g);
        else
            window_.bb->appendIR(g);
    }
}

void StageOnePlanner::setUpVars() {
    // The loop exit compare: plsinExit and LoopCounterL.
    if (tags_.counter && tags_.exit) {
        for (BasicBlock& bb : func_)
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr || inst->getUnifiedOpcode() != GFX::s_cmp_le_u32) continue;
                if (mainLoop_.count(&bb) == 0) continue;
                const auto& srcs = inst->getSrcRegs();
                if (srcs.size() == 2 && srcs[0].isRegister() && srcs[1].isRegister() &&
                    static_cast<int>(srcs[0].reg.idx) == *tags_.counter &&
                    static_cast<int>(srcs[1].reg.idx) == *tags_.exit)
                    loopExitCompare_ = inst;
            }
    }
    // plsinExit: the loop exit compare must still see the window's value.
    if (tags_.exit && loopExitCompare_ != nullptr) {
        const RegUnit exitUnit = *sgprUnit(*tags_.exit);
        if (planHoist(exitUnit, "plsinExit")) {
            if (unwrittenBetween(window_.wait, loopExitCompare_, exitUnit, &hoistSet_))
                varExit_ = addVar(Var{VarKind::Exit});
            else
                log("plsinExit unusable: rewritten before the loop");
        }
    }
    // lastCopy: the plsinLastCopy group's last instruction writes it.
    if (!tags_.lastCopyRange.empty()) {
        const StinkyInstruction* def = tags_.lastCopyRange.back();
        int sgprDests = 0;
        for (const StinkyRegister& d : def->getDestRegs()) {
            if (!d.isRegister() || d.reg.type == RegType::SCC) continue;
            ++sgprDests;
            if (d.reg.type == RegType::S && d.reg.num <= 1)
                lastCopySgpr_ = static_cast<int>(d.reg.idx);
        }
        if (sgprDests != 1) lastCopySgpr_.reset();
    }
    if (!lastCopySgpr_) {
        log("lastCopy unusable: no plsinLastCopy group writing one SGPR");
    } else if (planHoist(*sgprUnit(*lastCopySgpr_), "lastCopy")) {
        varLastCopy_ = addVar(Var{VarKind::LastCopy, 3});
        // lastCopy = (N - 1) % 3 read LoopCounterL right in front of the window: N1 is the
        // same counter.
        if (tags_.counter && ready(*sgprUnit(*tags_.counter)))
            varOneStep_ = addVar(Var{VarKind::OneStep});
    }
    // The single k step jump (RegionClonePass): s_cmp_lt/le LoopCounterL, plsinExit before the
    // main loop.
    if (tags_.counter && tags_.exit)
        for (BasicBlock& bb : func_) {
            if (layoutStart(&bb) >= layoutStart(plan_.mainLoopHeader)) break;
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr) continue;
                const uint16_t op = inst->getUnifiedOpcode();
                if (op != GFX::s_cmp_lt_u32 && op != GFX::s_cmp_le_u32) continue;
                const auto& srcs = inst->getSrcRegs();
                if (srcs.size() == 2 && srcs[0].isRegister() && srcs[1].isRegister() &&
                    static_cast<int>(srcs[0].reg.idx) == *tags_.counter &&
                    static_cast<int>(srcs[1].reg.idx) == *tags_.exit)
                    singleStepJump_ = true;
            }
        }
    log(std::string("variables: plsinExit ") + (varExit_ >= 0 ? "yes" : "no") + ", lastCopy " +
        (varLastCopy_ >= 0 ? "yes" : "no") + ", one k step " + (varOneStep_ >= 0 ? "yes" : "no") +
        ", single-step jump " + (singleStepJump_ ? "yes" : "no"));
}

/// SCC == 1 after \p def, as a condition at the window.
Cond StageOnePlanner::compareCond(StinkyInstruction* def) {
    if (!isScalarCompare(*def)) return opaque(def);
    const auto& srcs = def->getSrcRegs();
    const uint16_t op = def->getUnifiedOpcode();
    const auto isSgpr = [](const StinkyRegister& r, std::optional<int> idx) {
        return idx && r.isRegister() && r.reg.type == RegType::S && r.reg.num <= 1 &&
               static_cast<int>(r.reg.idx) == *idx;
    };
    const bool readsCounter = std::any_of(srcs.begin(), srcs.end(),
                                          [&](const auto& r) { return isSgpr(r, tags_.counter); });
    if (readsCounter) {
        const BasicBlock* bb = def->getParent();
        const bool zeroOther = srcs.size() == 2 &&
                               srcs[1].dataType == StinkyRegister::Type::LiteralInt &&
                               srcs[1].getLiteralInt() == 0;
        if (layoutStart(bb) >= plan_.mainLoopEnd && zeroOther &&
            (op == GFX::s_cmp_eq_u32 || op == GFX::s_cmp_lg_u32)) {
            // After the loop LoopCounterL == 0 means the loop ran every k step: the ordinary path
            // (and, without the single-step jump, a one-step PLSIN tile too).
            if (varExit_ < 0) return opaque(def);
            Cond ordinary = Cond::Literal(varExit_, 0);
            if (!singleStepJump_) {
                if (varOneStep_ < 0) return opaque(def);
                ordinary = algebra_.orCond(ordinary, Cond::Literal(varOneStep_, 1));
            }
            return op == GFX::s_cmp_eq_u32 ? ordinary : algebra_.notCond(ordinary);
        }
        if (layoutStart(bb) < layoutStart(plan_.mainLoopHeader) && srcs.size() == 2 &&
            isSgpr(srcs[1], tags_.exit) && (op == GFX::s_cmp_lt_u32 || op == GFX::s_cmp_le_u32) &&
            mainLoop_.count(bb) == 0) {
            // The single-step jump: taken by a PLSIN tile with one k step.
            if (varExit_ < 0 || varOneStep_ < 0) return opaque(def);
            return algebra_.andCond(Cond::Literal(varExit_, 1), Cond::Literal(varOneStep_, 1));
        }
    }
    // A compare the window can repeat: every register operand an SGPR it already holds.
    for (const StinkyRegister& r : srcs) {
        if (!r.isRegister()) continue;
        if (r.reg.type != RegType::S || isPseudoReg(r)) return opaque(def);
        bool ok = true;
        forEachUnit({r}, [&](const RegUnit& u) {
            ok = ok && ready(u) && unwrittenBetween(window_.wait, def, u, &hoistSet_);
        });
        if (!ok) return opaque(def);
    }
    for (size_t i = 0; i < vars_.size(); ++i) {
        const Var& v = vars_[i];
        if (v.kind != VarKind::Compare || v.compare->getUnifiedOpcode() != op) continue;
        const auto& other = v.compare->getSrcRegs();
        if (other.size() == srcs.size() && std::equal(other.begin(), other.end(), srcs.begin()))
            return Cond::Literal(static_cast<int>(i), 1);
    }
    return Cond::Literal(addVar(Var{VarKind::Compare, 2, def}), 1);
}

Cond StageOnePlanner::opaque(const StinkyInstruction* key) {
    for (size_t i = 0; i < vars_.size(); ++i)
        if (vars_[i].kind == VarKind::Opaque && vars_[i].compare == key)
            return Cond::Literal(static_cast<int>(i), 1);
    return Cond::Literal(addVar(Var{VarKind::Opaque, 2, key}), 1);
}

Cond StageOnePlanner::dropOpaque(const Cond& c) const {
    Cond out;
    out.unknown = c.unknown;
    for (const Cube& cube : c.cubes) {
        Cube kept;
        for (const Lit& l : cube)
            if (vars_.at(l.var).kind != VarKind::Opaque) kept.push_back(l);
        out = algebra_.orCond(out, Cond{{kept}, false});
    }
    return out;
}

bool StageOnePlanner::hasOpaque(const Cond& c) const {
    for (const Cube& cube : c.cubes)
        for (const Lit& l : cube)
            if (vars_.at(l.var).kind == VarKind::Opaque) return true;
    return false;
}

Cond StageOnePlanner::edgeCond(BasicBlock* from, BasicBlock* to) {
    if (from->getSuccessors().size() == 1) return Cond::True();
    // The block's conditional branch: the last one in it (an s_branch, and SALUs that restore
    // SCC for the fall-through, may follow it).
    StinkyInstruction* term = nullptr;
    for (auto it = from->rbegin(); it != from->rend() && term == nullptr; ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            inst && !isPseudoInst(inst) && isConditionalBranch(*inst))
            term = inst;
    if (term == nullptr || !isConditionalBranch(*term)) return Cond::Unknown();
    if (from->getSuccessors().size() != 2) return Cond::Unknown();
    const std::string target = getBranchTarget(*term);
    BasicBlock* taken = nullptr;
    for (BasicBlock* s : from->getSuccessors())
        if (s->getLabel() == target) taken = s;
    if (taken == nullptr || from->getSuccessors()[0] == from->getSuccessors()[1])
        return Cond::Unknown();
    const uint16_t op = term->getUnifiedOpcode();
    if (op != GFX::s_cbranch_scc0 && op != GFX::s_cbranch_scc1) {
        const Cond c = opaque(term);
        return to == taken ? c : algebra_.notCond(c);
    }
    // The SCC writer feeding the branch, in this block.
    StinkyInstruction* def = nullptr;
    for (IRBase* node = term->getPrev(); node != nullptr; node = node->getPrev()) {
        auto* inst = dyn_cast<StinkyInstruction>(node);
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (writesUnit(*inst, kSccUnit)) {
            def = inst;
            break;
        }
    }
    const Cond scc = def != nullptr ? compareCond(def) : opaque(term);
    const bool whenScc1 = (to == taken) == (op == GFX::s_cbranch_scc1);
    return whenScc1 ? scc : algebra_.notCond(scc);
}

void StageOnePlanner::computeReach() {
    const DominanceInfo dom = computeDominanceInfo(func_);
    // Main loop exits: the i-th (layout order) reaches the block of loop copy i + 1 (mod the
    // exit count), i.e. lastCopy == (i + 1) % m. One exit needs no condition.
    std::vector<std::pair<BasicBlock*, BasicBlock*>> exits;
    for (const BasicBlock* cb : plan_.mainLoopBlocks) {
        BasicBlock* b = const_cast<BasicBlock*>(cb);
        for (BasicBlock* s : b->getSuccessors())
            if (mainLoop_.count(s) == 0) exits.push_back({b, s});
    }
    std::sort(exits.begin(), exits.end(), [&](const auto& x, const auto& y) {
        return layoutEnd(x.first) < layoutEnd(y.first);
    });
    const int m = static_cast<int>(exits.size());
    for (int i = 0; i < m; ++i) {
        Cond c = Cond::True();
        if (m > 1)
            c = varLastCopy_ >= 0 && m == domains_.at(varLastCopy_)
                    ? Cond::Literal(varLastCopy_, (i + 1) % m)
                    : Cond::Unknown();
        loopExits_[{exits[i].first, exits[i].second}] = c;
    }
    // Other loops after the window with a single exit: it is always taken in the end.
    std::map<std::pair<const BasicBlock*, const BasicBlock*>, bool> singleExit;
    for (const Loop& loop : loops_) {
        if (loop.headerBB == plan_.mainLoopHeader || loop.contains(window_.bb)) continue;
        std::vector<std::pair<const BasicBlock*, const BasicBlock*>> out;
        for (BasicBlock* b : loop.bodyBBs)
            for (BasicBlock* s : b->getSuccessors())
                if (!loop.contains(s)) out.push_back({b, s});
        if (out.size() == 1) singleExit[out[0]] = true;
    }

    const unsigned wIdx = dom.rpoIndex.at(window_.bb);
    reach_[window_.bb] = Cond::True();
    for (unsigned i = wIdx + 1; i < dom.rpo.size(); ++i) {
        BasicBlock* b = dom.rpo[i];
        if (mainLoop_.count(b) != 0 && b != plan_.mainLoopHeader) {
            auto h = reach_.find(plan_.mainLoopHeader);
            if (h != reach_.end()) reach_[b] = h->second;
            continue;
        }
        Cond acc;  // false
        bool any = false;
        for (BasicBlock* p : b->getPredecessors()) {
            auto pi = dom.rpoIndex.find(p);
            if (pi == dom.rpoIndex.end() || pi->second >= i) continue;  // back edge
            auto r = reach_.find(p);
            if (r == reach_.end()) continue;
            Cond e;
            if (mainLoop_.count(p) != 0 && mainLoop_.count(b) == 0) {
                auto ex = loopExits_.find({p, b});
                e = ex != loopExits_.end() ? ex->second : Cond::Unknown();
            } else if (singleExit.count({p, b}) != 0) {
                e = Cond::True();
            } else {
                e = edgeCond(p, b);
            }
            if (e.unknown && !r->second.isFalse())
                log("edge " + p->getLabel() + " -> " + b->getLabel() + ": unknown");
            acc = algebra_.orCond(acc, algebra_.andCond(r->second, e));
            any = true;
        }
        if (any) {
            reach_[b] = acc;
            log("reach " + b->getLabel() + ": " + condString(acc, vars_));
        }
    }
}

std::string varName(const Var& v, int idx) {
    switch (v.kind) {
        case VarKind::Exit:
            return "plsinExit";
        case VarKind::LastCopy:
            return "lastCopy";
        case VarKind::OneStep:
            return "oneKStep";
        case VarKind::Opaque:
            return "opaque#" + std::to_string(idx);
        case VarKind::Compare: {
            const HwInstDesc* d = v.compare->getHwInstDesc();
            return std::string(d && d->mnemonic ? d->mnemonic : "cmp") + "#" + std::to_string(idx);
        }
    }
    return "?";
}

std::string condString(const Cond& c, const std::vector<Var>& vars) {
    if (c.isFalse()) return "false";
    std::string out;
    for (const Cube& cube : c.cubes) {
        if (!out.empty()) out += " | ";
        if (cube.empty()) out += "true";
        for (size_t i = 0; i < cube.size(); ++i) {
            if (i) out += "&";
            out += varName(vars[cube[i].var], cube[i].var) + "=" + std::to_string(cube[i].val);
        }
    }
    if (c.unknown) out += (out.empty() ? "" : " | ") + std::string("?");
    return out;
}

bool StageOnePlanner::emit(SwPrefetchStageOne& out) {
    BasicBlock* bb = window_.bb;
    const GfxArchID archId = archId_;
    const IRList::iterator at(window_.wait);

    // Plan every prefetch first: the IR changes only when something goes in.
    struct Entry {
        int lines;
        Cond cond;
        const BasicBlock* until;
    };
    struct Planned {
        BasicBlock* node;
        int part;
        std::vector<Entry> entries;  // shortest first: a later select overrides
    };
    std::vector<Planned> planned;
    for (const SwPrefetchNode& node : plan_.nodes) {
        auto r = reach_.find(node.entry);
        if (r == reach_.end() || r->second.isFalse()) continue;
        const int64_t lineStart = layoutStart(node.entry) / kLineBytes * kLineBytes;
        const int maxLines = static_cast<int>(
            (node.hasWmma ? kSwPrefetchStageOneHeadBytes : kSwPrefetchStageOneHeadBytesNoWmma) /
            kLineBytes);
        // (lines, condition, last block) for each block of the node the window reaches.
        std::vector<Entry> entries;
        bool unknown = false;
        for (BasicBlock& b : func_) {
            if (layoutStart(&b) < node.start || layoutStart(&b) >= node.end) continue;
            auto rb = reach_.find(&b);
            if (rb == reach_.end() || rb->second.isFalse()) continue;
            if (rb->second.unknown || (&b == node.entry && hasOpaque(rb->second))) unknown = true;
            const int lines = static_cast<int>(std::min<int64_t>(
                maxLines, (layoutEnd(&b) - lineStart + kLineBytes - 1) / kLineBytes));
            // An inner branch the window cannot evaluate counts both ways; past the head, the
            // whole head whatever the final layout (until = nullptr).
            entries.push_back(
                Entry{lines, dropOpaque(rb->second), lines == maxLines ? nullptr : &b});
        }
        if (unknown || entries.empty()) {
            log("node " + node.entry->getLabel() + ": condition unknown, stage two only");
            continue;
        }
        // Longest first; drop what a longer one already implies.
        std::stable_sort(entries.begin(), entries.end(),
                         [](const Entry& a, const Entry& b) { return a.lines > b.lines; });
        std::vector<Entry> kept;
        Cond covered;
        for (const Entry& e : entries) {
            if (CondAlgebra::implies(e.cond, covered)) continue;
            kept.push_back(e);
            covered = algebra_.orCond(covered, e.cond);
        }
        const int parts = maxLines > kLinesPerPrefetch ? 2 : 1;
        int partsIn = 0;
        for (int part = 0; part < parts; ++part) {
            Planned pl{node.entry, part, {}};
            // One line is the default; part 1 starts 32 lines in.
            const int skip = part == 0 ? 1 : kLinesPerPrefetch;
            for (auto it = kept.rbegin(); it != kept.rend(); ++it)
                if (it->lines > skip) pl.entries.push_back(*it);
            if (pl.entries.empty()) break;
            int literals = 0;
            for (const Entry& e : pl.entries)
                for (const Cube& c : e.cond.cubes) literals += static_cast<int>(c.size());
            if (literals > kMaxLiteralsPerPrefetch) {
                log("node " + node.entry->getLabel() + ": condition too large");
                break;
            }
            planned.push_back(std::move(pl));
            ++partsIn;
        }
        if (partsIn == 0) continue;
        out.headBytes[node.entry] =
            std::min<int64_t>(maxLines, int64_t(partsIn) * kLinesPerPrefetch) * kLineBytes;
        if (dbg_ != nullptr) {
            *dbg_ << "[SwPrefetchStageOne] node " << node.entry->getLabel() << " (" << maxLines
                  << " lines max):";
            for (const Entry& e : kept)
                *dbg_ << " [" << e.lines << " if " << condString(e.cond, vars_) << "]";
            *dbg_ << "\n";
        }
    }
    if (planned.empty() || getMCIDByUOp(GFX::s_prefetch_inst_pc_rel, archId) == nullptr) {
        out.headBytes.clear();
        return false;
    }

    // Two select registers: below the SGPR count, dead at the window, not read by a compare,
    // not written by the moved lastCopy SALUs, and not touched by any non-SALU (a memory
    // instruction in an open replay group may still read it; a VALU or SMEM write would need a
    // wait).
    std::unordered_set<uint32_t> reserved;
    const auto reserve = [&](const RegUnit& u) {
        if (u.first == RegType::S) reserved.insert(u.second);
    };
    for (const Var& v : vars_)
        if (v.compare != nullptr) forEachUnit(v.compare->getSrcRegs(), reserve);
    for (const StinkyInstruction* g : hoistSet_) forEachUnit(g->getDestRegs(), reserve);
    for (std::optional<int> r : {tags_.exit, tags_.counter, lastCopySgpr_})
        if (r) reserved.insert(static_cast<uint32_t>(*r));
    for (BasicBlock& b : func_)
        for (auto it = b.begin(); it != b.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr || isPseudoInst(inst) || isScalarALU(*inst) || isBranch(*inst))
                continue;
            forEachUnit(inst->getSrcRegs(), reserve);
            forEachUnit(inst->getDestRegs(), reserve);
        }
    std::vector<uint32_t> temps;
    const uint32_t used = highestRegisterCount(func_, RegType::S);
    for (uint32_t idx = 0; idx < used && temps.size() < 2; ++idx)
        if (reserved.count(idx) == 0 && !isUnitLiveFrom(bb, at, RegUnit{RegType::S, idx}))
            temps.push_back(idx);
    const bool needsTemps = std::any_of(planned.begin(), planned.end(), [](const Planned& pl) {
        return pl.entries.size() != 1 || !pl.entries[0].cond.isTrue();
    });
    if (needsTemps && temps.size() < 2) {
        log("no free SGPR for the length select: no stage one");
        out.headBytes.clear();
        return false;
    }

    const auto moved = applyHoist();
    if (isUnitLiveFrom(bb, at, kSccUnit)) {
        undoHoist(moved);
        log("SCC is live at the window: no stage one");
        out.headBytes.clear();
        return false;
    }
    if (!moved.empty())
        log("moved " + std::to_string(moved.size()) + " SALU(s) in front of the window");

    AsmIRBuilder builder(*bb, archId);
    const auto make = [&](const HwInstDesc* mc) {
        StinkyInstruction* inst = builder.create(mc);
        bb->insertIR(at, inst);
        return inst;
    };
    const auto sgpr = [](uint32_t idx) { return StinkyRegister("s", idx, 1); };
    const auto comment = [](StinkyInstruction* inst, const std::string& text) {
        inst->addModifier<CommentData>(CommentData{text});
    };
    // SCC = the literal holds; returns false when SCC = it fails.
    const auto emitTest = [&](const Lit& l) -> bool {
        const Var& v = vars_.at(l.var);
        StinkyInstruction* cmp = nullptr;
        bool positive = l.val == 1;
        switch (v.kind) {
            case VarKind::Exit:
                cmp = make(getMCIDByUOp(GFX::s_cmp_lg_u32, archId));
                cmp->addSrcReg(sgpr(static_cast<uint32_t>(*tags_.exit)));
                cmp->addSrcReg(StinkyRegister(0));
                break;
            case VarKind::LastCopy:
                cmp = make(getMCIDByUOp(GFX::s_cmp_eq_u32, archId));
                cmp->addSrcReg(sgpr(static_cast<uint32_t>(*lastCopySgpr_)));
                cmp->addSrcReg(StinkyRegister(l.val));
                positive = true;
                break;
            case VarKind::OneStep:
                cmp = make(getMCIDByUOp(GFX::s_cmp_eq_u32, archId));
                cmp->addSrcReg(sgpr(static_cast<uint32_t>(*tags_.counter)));
                cmp->addSrcReg(StinkyRegister(1));
                break;
            case VarKind::Compare:
                cmp = make(v.compare->getHwInstDesc());
                for (const StinkyRegister& r : v.compare->getSrcRegs()) cmp->addSrcReg(r);
                break;
            case VarKind::Opaque:  // dropped while planning
                return true;
        }
        cmp->addDestReg(StinkyRegister::getSCCRegister());
        comment(cmp, "stage-one prefetch: " + varName(v, l.var));
        return positive;
    };
    const auto select = [&](uint32_t dst, const StinkyRegister& a, const StinkyRegister& b) {
        StinkyInstruction* sel = make(getMCIDByUOp(GFX::s_cselect_b32, archId));
        sel->addDestReg(sgpr(dst));
        sel->addSrcReg(a);
        sel->addSrcReg(b);
        sel->addSrcReg(StinkyRegister::getSCCRegister());
        return sel;
    };
    const auto move = [&](uint32_t dst, const StinkyRegister& src) {
        StinkyInstruction* mov = make(getMCIDByUOp(GFX::s_mov_b32, archId));
        mov->addDestReg(sgpr(dst));
        mov->addSrcReg(src);
        return mov;
    };

    for (const Planned& pl : planned) {
        SwPrefetchStageOne::Prefetch pf;
        pf.node = pl.node;
        pf.part = pl.part;
        if (pl.entries.size() == 1 && pl.entries[0].cond.isTrue()) {
            pf.fixed = true;
            pf.fixedUntil = pl.entries[0].until;
            pf.inst = insertSwPrefetchInstPcRelWithLength(*bb, at, archId, emitXnackWait_,
                                                          StinkyRegister("null"));
        } else {
            // T = the length register; U builds one cube (T when the cube fails).
            const uint32_t t = temps[0];
            const uint32_t u = temps[1];
            comment(move(t, StinkyRegister(1)),
                    "stage-one prefetch of " + pl.node->getLabel() + ", 1 line by default");
            for (const Entry& e : pl.entries)
                for (const Cube& cube : e.cond.cubes) {
                    if (cube.empty()) {
                        pf.constants.push_back({move(t, StinkyRegister(0)), 0, e.until});
                        continue;
                    }
                    if (cube.size() == 1) {
                        const bool pos = emitTest(cube[0]);
                        StinkyInstruction* sel = pos ? select(t, StinkyRegister(0), sgpr(t))
                                                     : select(t, sgpr(t), StinkyRegister(0));
                        pf.constants.push_back({sel, pos ? 0u : 1u, e.until});
                        continue;
                    }
                    pf.constants.push_back({move(u, StinkyRegister(0)), 0, e.until});
                    for (const Lit& l : cube) {
                        if (emitTest(l))
                            select(u, sgpr(u), sgpr(t));
                        else
                            select(u, sgpr(t), sgpr(u));
                    }
                    move(t, sgpr(u));
                }
            pf.inst = insertSwPrefetchInstPcRelWithLength(*bb, at, archId, emitXnackWait_, sgpr(t));
        }
        comment(pf.inst,
                "stage-one prefetch of " + pl.node->getLabel() + (pl.part ? " +4 KiB" : ""));
        out.prefetches.push_back(std::move(pf));
    }
    return true;
}

std::optional<SwPrefetchStageOne> StageOnePlanner::run() {
    if (plan_.mainLoopHeader == nullptr || plan_.nodes.empty()) return std::nullopt;
    loops_ = detectLoops(func_);
    for (const BasicBlock* bb : plan_.mainLoopBlocks) mainLoop_.insert(bb);
    const DominanceInfo dom = computeDominanceInfo(func_);
    auto window = findWindow(func_, plan_, loops_, dom);
    if (!window) {
        log("no data wait in front of the main loop: no stage one");
        return std::nullopt;
    }
    window_ = *window;
    setUpVars();
    computeReach();
    SwPrefetchStageOne out;
    if (!emit(out)) return std::nullopt;
    return out;
}

}  // namespace

std::optional<SwPrefetchStageOne> insertSwPrefetchStageOne(Function& func,
                                                           const SwPrefetchNodePlan& plan,
                                                           const SwPrefetchRelPhase1Accum& layout,
                                                           const SwPrefetchStageOneTags& tags,
                                                           GfxArchID archId, bool emitXnackWait,
                                                           std::ostream* dbgOut) {
    StageOnePlanner planner(func, plan, layout, tags, archId, emitXnackWait, dbgOut);
    return planner.run();
}

void patchSwPrefetchStageOne(const SwPrefetchStageOne& stageOne,
                             const SwPrefetchRelPhase1Accum& finalLayout) {
    const auto start = [&](const BasicBlock* bb) {
        return finalLayout.layoutStart.at(const_cast<BasicBlock*>(bb));
    };
    const auto end = [&](const BasicBlock* bb) {
        return start(bb) + finalLayout.blockLocalBytes.at(const_cast<BasicBlock*>(bb));
    };
    for (const SwPrefetchStageOne::Prefetch& pf : stageOne.prefetches) {
        const int64_t lineStart = start(pf.node) / kLineBytes * kLineBytes;
        const int64_t from = lineStart + pf.part * kSwPrefetchSpacingBytes;
        const int64_t nextPc =
            finalLayout.layoutGlobal.at(pf.inst) + getEffectiveBaseSizeInBytes(*pf.inst);
        setSwPrefetchInstPcRelOffset(*pf.inst, from - nextPc);
        const auto lines = [&](const BasicBlock* until) -> int64_t {
            if (until == nullptr) return kLinesPerPrefetch;
            return std::clamp<int64_t>((end(until) - from + kLineBytes - 1) / kLineBytes, 1,
                                       kLinesPerPrefetch);
        };
        if (pf.fixed) setSwPrefetchInstPcRelLines(*pf.inst, lines(pf.fixedUntil));
        for (const SwPrefetchStageOne::Constant& c : pf.constants)
            c.inst->setSrcReg(
                c.srcIdx, StinkyRegister(static_cast<int32_t>(lines(c.until) % kLinesPerPrefetch)));
    }
}

}  // namespace stinkytofu
