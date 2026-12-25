// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Two-stage instruction prefetch, stage one (see SwPrefetchTwoStage.hpp).
//
// Conditions are kept in disjunctive normal form over a few variables, each evaluated at the
// window with one scalar compare: plsinExit != 0 (W), lastCopy == v (LC, one value per loop
// copy), LoopCounterL == 1 (N1), and the branches' own compares (GSU, beta, edge tile, ...),
// repeated at the window with the SALUs computing their operands when every SGPR those read
// holds the same value there. A condition the window cannot evaluate is "unknown"; a node whose
// reach depends on one gets no stage one.

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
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
/// SALUs a compare may need repeated in front of it at the window.
constexpr size_t kMaxRecomputeSalus = 12;
/// Addressable SGPRs on gfx1250 (rocisa MaxSgpr); new select registers stay below it.
constexpr uint32_t kMaxSgprs = 106;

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

std::string mnemonic(const StinkyInstruction& inst) {
    const HwInstDesc* d = inst.getHwInstDesc();
    return d && d->mnemonic ? d->mnemonic : "?";
}

bool isSgprOrPair(const StinkyRegister& r) {
    return r.isRegister() && r.reg.type == RegType::S &&
           (r.reg.num == 1 || (r.reg.num == 2 && r.reg.idx % 2 == 0));
}

/// Scratch for the SGPRs \p chain writes: one per SGPR, one aligned pair per pair group (an even
/// SGPR and the next one, written and read as a pair somewhere in the chain). Slot = single
/// index, or pair index | kPairSlot (+ 1 for the odd half). Empty when a pair read mixes a
/// written half with an unwritten one.
constexpr int kPairSlot = 1 << 16;
struct ScratchMap {
    std::unordered_map<uint32_t, int> slot;  // written SGPR -> slot
    int singles = 0;
    int pairs = 0;
};
std::optional<ScratchMap> mapScratch(const std::vector<const StinkyInstruction*>& chain) {
    std::set<uint32_t> written;
    for (size_t i = 0; i + 1 < chain.size(); ++i)
        for (const StinkyRegister& r : chain[i]->getDestRegs())
            if (r.isRegister() && r.reg.type == RegType::S)
                for (uint32_t k = 0; k < r.reg.num; ++k) written.insert(r.reg.idx + k);
    std::set<uint32_t> pairGroups;  // even SGPR
    std::set<uint32_t> seen;
    for (const StinkyInstruction* inst : chain) {
        for (const StinkyRegister& r : inst->getSrcRegs()) {
            if (!r.isRegister() || r.reg.type != RegType::S || r.reg.num != 2) continue;
            if (seen.count(r.reg.idx) != seen.count(r.reg.idx + 1)) return std::nullopt;
            if (written.count(r.reg.idx) || written.count(r.reg.idx + 1))
                pairGroups.insert(r.reg.idx);
        }
        for (const StinkyRegister& r : inst->getDestRegs())
            if (r.isRegister() && r.reg.type == RegType::S) {
                for (uint32_t k = 0; k < r.reg.num; ++k) seen.insert(r.reg.idx + k);
                if (r.reg.num == 2) pairGroups.insert(r.reg.idx);
            }
    }
    ScratchMap m;
    for (uint32_t even : pairGroups) {
        m.slot[even] = kPairSlot | m.pairs << 1;
        m.slot[even + 1] = kPairSlot | (m.pairs << 1 | 1);
        ++m.pairs;
    }
    for (uint32_t idx : written)
        if (pairGroups.count(idx & ~1u) == 0) m.slot[idx] = m.singles++;
    return m;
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
/// Readiness of \p unit at \p window: Ready, AfterKmWait (an SMEM load on some path has no
/// s_wait_kmcnt 0 behind it yet), or No.
enum class Readiness { Ready, AfterKmWait, No };
Readiness readinessAt(StinkyInstruction* window, const RegUnit& unit) {
    std::set<std::pair<BasicBlock*, bool>> seen;
    bool needsWait = false;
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
                if (isSMemLoad(*inst)) {
                    needsWait = needsWait || !sawKmWait;
                    return true;
                }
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
    if (!walk(window->getParent(), window->getPrev(), false)) return Readiness::No;
    return needsWait ? Readiness::AfterKmWait : Readiness::Ready;
}

bool readyAt(StinkyInstruction* window, const RegUnit& unit) {
    return readinessAt(window, unit) == Readiness::Ready;
}

// ------------------------------------------------------------------------------------------
// Planning

/// Opaque: a branch the window cannot evaluate. It only lets both arms of the branch join back to
/// what reached the branch; a condition still holding one gives no stage one.
/// PerWave: a branch on the wave id (from vgprSerial): the waves of a workgroup take both arms and
/// share the instruction cache, so it counts as both ways even at a node entry.
enum class VarKind { Exit, LastCopy, OneStep, Compare, Opaque, PerWave };

struct Var {
    VarKind kind;
    int domain = 2;
    const StinkyInstruction* compare = nullptr;  // Compare: the compare; Opaque: the key
    /// Compare: the SALUs computing its operands, repeated at the window into scratch SGPRs.
    std::vector<const StinkyInstruction*> slice;
    std::string key;  // Compare: same key, same value at the window
    int scratch = 0;  // Compare: scratch SGPRs the slice needs, past the pairs
    int pairs = 0;    // Compare: scratch SGPR pairs the slice needs
    bool kmWait = false;  // Compare: an operand may still be in flight from an SMEM load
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
    StinkyInstruction* movableSccDef(StinkyInstruction* def) const;
    void undoHoist(const std::vector<std::pair<StinkyInstruction*, IRBase*>>& moved);
    void setUpVars();
    Cond compareCond(StinkyInstruction* def);
    std::optional<Var> recompute(StinkyInstruction* def, bool* perWave);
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
    bool perWave = false;
    std::optional<Var> v = recompute(def, &perWave);
    if (perWave) {
        for (size_t i = 0; i < vars_.size(); ++i)
            if (vars_[i].kind == VarKind::PerWave && vars_[i].compare == def)
                return Cond::Literal(static_cast<int>(i), 1);
        return Cond::Literal(addVar(Var{VarKind::PerWave, 2, def}), 1);
    }
    if (!v) return opaque(def);
    for (size_t i = 0; i < vars_.size(); ++i)
        if (vars_[i].kind == VarKind::Compare && vars_[i].key == v->key)
            return Cond::Literal(static_cast<int>(i), 1);
    return Cond::Literal(addVar(std::move(*v)), 1);
}

/// A compare the window can repeat: \p def and the SALUs computing its operands (in its block, then
/// up through single predecessors), when everything else they read is an SGPR holding the same
/// value at the window. The SALUs write scratch SGPRs there, so nothing they wrote here changes.
/// \p perWave: the operands come from the wave id instead (v_readfirstlane of vgprSerial).
std::optional<Var> StageOnePlanner::recompute(StinkyInstruction* def, bool* perWave) {
    std::vector<const StinkyInstruction*> chain{def};  // backwards for now
    std::vector<RegUnit> live;
    bool ok = true;
    const auto reject = [&](const std::string& why) -> std::optional<Var> {
        const auto* c = def->getModifier<CommentData>();
        log("cannot repeat " + mnemonic(*def) + (c ? "(" + c->comment + ")" : "") +
            " at the window: " + why);
        return std::nullopt;
    };
    const auto addReads = [&](const StinkyInstruction& inst) {
        for (const StinkyRegister& r : inst.getSrcRegs()) {
            if (!r.isRegister()) continue;
            if (r.reg.type == RegType::SCC) {
                live.push_back(kSccUnit);
                continue;
            }
            if (r.reg.type != RegType::S || isPseudoReg(r)) ok = false;
            forEachUnit({r}, [&](const RegUnit& u) { live.push_back(u); });
        }
        if (inst.is(InstFlag::IF_ImplicitReadSCC)) live.push_back(kSccUnit);
    };
    addReads(*def);
    BasicBlock* bb = def->getParent();
    std::unordered_set<BasicBlock*> seen{bb};
    for (IRBase* node = def->getPrev(); ok;) {
        if (node == nullptr) {
            // Up into the only predecessor, if any (not past the window's block).
            std::unordered_set<BasicBlock*> preds(bb->getPredecessors().begin(),
                                                  bb->getPredecessors().end());
            if (live.empty() || preds.size() != 1 || bb == window_.bb) break;
            bb = *preds.begin();
            if (bb == window_.bb || mainLoop_.count(bb) != 0 || !seen.insert(bb).second) break;
            node = bb->empty() ? nullptr : bb->rbegin().getNodePtr();
            if (node == nullptr) continue;
        }
        auto* inst = dyn_cast<StinkyInstruction>(node);
        node = node->getPrev();
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (std::none_of(live.begin(), live.end(),
                         [&](const RegUnit& u) { return writesUnit(*inst, u); }))
            continue;
        if (inst->getUnifiedOpcode() == GFX::v_readfirstlane_b32 && !inst->getSrcRegs().empty() &&
            inst->getSrcRegs()[0].getSymbolicName() == "vgprSerial") {
            *perWave = true;
            return std::nullopt;
        }
        if (!isScalarALU(*inst)) return reject(mnemonic(*inst) + " computes an operand");
        if (chain.size() > kMaxRecomputeSalus) return reject("more than 12 SALUs");
        for (const StinkyRegister& d : inst->getDestRegs())
            if (d.isRegister() && d.reg.type != RegType::SCC && !isSgprOrPair(d))
                return reject(mnemonic(*inst) + " writes more than an SGPR pair");
        live.erase(std::remove_if(live.begin(), live.end(),
                                  [&](const RegUnit& u) { return writesUnit(*inst, u); }),
                   live.end());
        chain.push_back(inst);
        addReads(*inst);
    }
    if (!ok) return reject("reads a VGPR or a pseudo register");
    std::reverse(chain.begin(), chain.end());
    const std::optional<ScratchMap> scratch = mapScratch(chain);
    if (!scratch) return reject("reads half of an SGPR pair it writes");
    bool kmWait = false;
    const auto leafWhy = [&](const RegUnit& u) -> const char* {
        if (u == kSccUnit) return "SCC from before";
        const Readiness r = ready(u) ? Readiness::Ready : readinessAt(window_.wait, u);
        if (r == Readiness::No) return "not ready";
        std::unordered_set<const StinkyInstruction*> skip(hoistSet_.begin(), hoistSet_.end());
        skip.insert(chain.begin(), chain.end());
        if (!unwrittenBetween(window_.wait, def, u, &skip)) return "rewritten";
        kmWait = kmWait || r == Readiness::AfterKmWait;
        return nullptr;
    };
    const auto hoisted = hoistSet_;
    for (const RegUnit& u : live) {
        const char* why = leafWhy(u);
        // Written by SALUs the scheduler put after the window: move them in front of it, as for
        // plsinExit and lastCopy.
        if (why != nullptr && std::strcmp(why, "rewritten") == 0 &&
            planHoist(u, "compare operand"))
            why = leafWhy(u);
        if (why != nullptr) {
            hoistSet_ = hoisted;
            return reject("s" + std::to_string(u.second) + " " + why);
        }
    }

    Var v{VarKind::Compare, 2, def};
    v.kmWait = kmWait;
    v.slice.assign(chain.begin(), chain.end() - 1);
    // Key: the chain with the values it writes numbered.
    std::unordered_map<uint32_t, int> defs;
    int n = 0;
    const auto operand = [&](const StinkyRegister& r) -> std::string {
        switch (r.dataType) {
            case StinkyRegister::Type::Register:
                if (auto it = defs.find(r.reg.idx); it != defs.end() && isSgprOrPair(r))
                    return "%" + std::to_string(it->second) +
                           (r.reg.num == 2 ? "," + std::to_string(defs.at(r.reg.idx + 1)) : "");
                return regTypeToString(r.reg.type) + std::to_string(r.reg.idx) + ":" +
                       std::to_string(r.reg.num);
            case StinkyRegister::Type::LiteralInt:
                return "#" + std::to_string(r.getLiteralInt());
            case StinkyRegister::Type::LiteralString:
                return "'" + r.getLiteralString();
            default:
                return "?";
        }
    };
    for (const StinkyInstruction* inst : chain) {
        v.key += mnemonic(*inst);
        for (const StinkyRegister& r : inst->getSrcRegs()) v.key += " " + operand(r);
        for (const StinkyRegister& r : inst->getDestRegs())
            if (isSgprOrPair(r))
                for (uint32_t k = 0; k < r.reg.num; ++k) defs[r.reg.idx + k] = n++;
        v.key += ";";
    }
    v.scratch = scratch->singles;
    v.pairs = scratch->pairs;
    return v;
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
            if (vars_.at(l.var).kind != VarKind::Opaque && vars_.at(l.var).kind != VarKind::PerWave)
                kept.push_back(l);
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
    if (from->getSuccessors()[0] == from->getSuccessors()[1]) return Cond::True();  // either way
    if (taken == nullptr) return Cond::Unknown();
    const uint16_t op = term->getUnifiedOpcode();
    if (op != GFX::s_cbranch_scc0 && op != GFX::s_cbranch_scc1) {
        const Cond c = opaque(term);
        return to == taken ? c : algebra_.notCond(c);
    }
    // The SCC writer feeding the branch: in this block, else up through single predecessors.
    StinkyInstruction* def = nullptr;
    BasicBlock* in = from;
    std::unordered_set<BasicBlock*> seen{from};
    for (IRBase* node = term->getPrev(); def == nullptr;) {
        if (node == nullptr) {
            std::unordered_set<BasicBlock*> preds(in->getPredecessors().begin(),
                                                  in->getPredecessors().end());
            if (preds.size() != 1 || in == window_.bb) break;
            in = *preds.begin();
            if (in == window_.bb || mainLoop_.count(in) != 0 || !seen.insert(in).second) break;
            node = in->empty() ? nullptr : in->rbegin().getNodePtr();
            continue;
        }
        auto* inst = dyn_cast<StinkyInstruction>(node);
        node = node->getPrev();
        if (inst != nullptr && !isPseudoInst(inst) && writesUnit(*inst, kSccUnit)) def = inst;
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
        case VarKind::PerWave:
            return "waveId#" + std::to_string(idx);
        case VarKind::Opaque:
        case VarKind::Compare: {
            std::string s = (v.kind == VarKind::Opaque ? "opaque " : "") + mnemonic(*v.compare) +
                            "#" + std::to_string(idx);
            if (const auto* c = v.compare->getModifier<CommentData>(); c && !c->comment.empty())
                s += "(" + c->comment + ")";
            return s;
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
        if (entries.empty()) continue;  // no bytes, or nothing the window reaches
        if (unknown) {
            log("node " + node.entry->getLabel() + ": condition unknown, stage two only");
            continue;
        }
        // Longest first, by block end (two blocks ending in one line now may not once the
        // prologue grows); drop what a longer one already implies.
        const auto reachEnd = [&](const Entry& e) {
            return e.until == nullptr ? std::numeric_limits<int64_t>::max() : layoutEnd(e.until);
        };
        std::stable_sort(entries.begin(), entries.end(), [&](const Entry& a, const Entry& b) {
            return reachEnd(a) > reachEnd(b);
        });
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

    // Every literal a cube tests is one bit of the mask register M, set once in front of the
    // prefetches: a cube is then one and + compare whatever its size. Binary variables use value
    // 1 (the bit clear when the literal wants 0); lastCopy one bit per value tested.
    bool needsTemps = false;
    int scratch = 0;
    int scratchPairs = 0;
    std::map<std::pair<int, int>, int> bitOf;  // (var, value) -> mask bit
    const auto bitKey = [&](const Lit& l) {
        return std::make_pair(l.var, vars_.at(l.var).kind == VarKind::LastCopy ? l.val : 1);
    };
    for (const Planned& pl : planned) {
        if (pl.entries.size() == 1 && pl.entries[0].cond.isTrue()) continue;  // fixed length
        needsTemps = true;
        for (const Entry& e : pl.entries)
            for (const Cube& cube : e.cond.cubes)
                for (const Lit& l : cube) {
                    bitOf[bitKey(l)] = 0;
                    scratch = std::max(scratch, vars_.at(l.var).scratch);
                    scratchPairs = std::max(scratchPairs, vars_.at(l.var).pairs);
                }
    }
    if (bitOf.size() > 32) {
        log("more than 32 literals: no stage one");
        out.headBytes.clear();
        return false;
    }
    int nextBit = 0;
    for (auto& [key, bit] : bitOf) bit = nextBit++;

    // Select registers T, U and M, plus the scratch the repeated compares need (pairs aligned,
    // picked first): dead at the
    // window, not read by a compare, not written by the moved SALUs, and not touched by any
    // non-SALU (a memory instruction in an open replay group may still read it; a VALU or SMEM
    // write would need a wait). Past the kernel's SGPRs when it has too few free, up to kMaxSgprs.
    const size_t wanted = needsTemps ? 3 + static_cast<size_t>(scratch) : 0;
    std::unordered_set<uint32_t> reserved;
    const auto reserve = [&](const RegUnit& u) {
        if (u.first == RegType::S) reserved.insert(u.second);
    };
    for (const Var& v : vars_) {
        if (v.compare != nullptr) forEachUnit(v.compare->getSrcRegs(), reserve);
        for (const StinkyInstruction* s : v.slice) forEachUnit(s->getSrcRegs(), reserve);
    }
    for (const StinkyInstruction* g : hoistSet_) forEachUnit(g->getDestRegs(), reserve);
    // The last SCC writer in front of the window may move past the stage-one code (below).
    StinkyInstruction* sccDef = nullptr;
    for (IRBase* n = window_.wait->getPrev(); n != nullptr && sccDef == nullptr; n = n->getPrev())
        if (auto* inst = dyn_cast<StinkyInstruction>(n);
            inst && !isPseudoInst(inst) && writesUnit(*inst, kSccUnit))
            sccDef = inst;
    if (sccDef != nullptr) {
        forEachUnit(sccDef->getSrcRegs(), reserve);
        forEachUnit(sccDef->getDestRegs(), reserve);
    }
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
    const uint32_t used = highestRegisterCount(func_, RegType::S);
    std::vector<bool> free(kMaxSgprs, false);
    for (uint32_t idx = 0; idx < kMaxSgprs; ++idx)
        free[idx] = idx >= used || (reserved.count(idx) == 0 &&
                                    !isUnitLiveFrom(bb, at, RegUnit{RegType::S, idx}));
    std::vector<uint32_t> pairTemps;  // even SGPRs
    for (uint32_t idx = 0; idx + 1 < kMaxSgprs && needsTemps &&
                           pairTemps.size() < static_cast<size_t>(scratchPairs);
         idx += 2)
        if (free[idx] && free[idx + 1]) {
            pairTemps.push_back(idx);
            free[idx] = free[idx + 1] = false;
        }
    std::vector<uint32_t> temps;
    for (uint32_t idx = 0; idx < kMaxSgprs && temps.size() < wanted; ++idx)
        if (free[idx]) temps.push_back(idx);
    if (temps.size() < wanted || pairTemps.size() < static_cast<size_t>(scratchPairs)) {
        log("no free SGPR for the length select: no stage one");
        out.headBytes.clear();
        return false;
    }
    uint32_t top = 0;
    for (uint32_t idx : temps) top = std::max(top, idx + 1);
    for (uint32_t idx : pairTemps) top = std::max(top, idx + 2);
    if (top > used)
        log("select registers: " + std::to_string(top - used) + " SGPR(s) past the kernel's " +
            std::to_string(used));

    const auto moved = applyHoist();
    // SCC live across the window: its last writer in front of it moves right in front of the
    // window, past the stage-one code, when nothing it passes uses SCC or its registers.
    StinkyInstruction* sccLate = nullptr;
    if (isUnitLiveFrom(bb, at, kSccUnit)) {
        sccLate = movableSccDef(sccDef);
        if (sccLate == nullptr) {
            undoHoist(moved);
            log("SCC is live at the window: no stage one");
            out.headBytes.clear();
            return false;
        }
        bb->removeIR(sccLate);
        log("moved the SCC writer " + mnemonic(*sccLate) + " past the stage-one code");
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
    // A Compare variable's compare (SCC = it holds), its operand SALUs first, each SGPR they write
    // renamed to a scratch one (temps[3..]).
    const auto emitCompare = [&](const Var& v, int idx) {
        std::vector<const StinkyInstruction*> chain = v.slice;
        chain.push_back(v.compare);
        const ScratchMap map = *mapScratch(chain);
        const auto scratchOf = [&](uint32_t idx) {
            const int slot = map.slot.at(idx);
            if ((slot & kPairSlot) == 0) return temps.at(3 + static_cast<size_t>(slot));
            return pairTemps.at(static_cast<size_t>((slot & ~kPairSlot) >> 1)) +
                   static_cast<uint32_t>(slot & 1);
        };
        std::unordered_map<uint32_t, uint32_t> renamed;  // SGPR the chain wrote -> scratch
        const auto src = [&](const StinkyRegister& r) {
            if (isSgprOrPair(r))
                if (auto it = renamed.find(r.reg.idx); it != renamed.end())
                    return StinkyRegister("s", it->second, r.reg.num);
            return r;
        };
        for (size_t i = 0; i + 1 < chain.size(); ++i) {
            StinkyInstruction* c = make(chain[i]->getHwInstDesc());
            for (const StinkyRegister& r : chain[i]->getSrcRegs()) c->addSrcReg(src(r));
            for (const StinkyRegister& r : chain[i]->getDestRegs()) {
                if (!isSgprOrPair(r)) {
                    c->addDestReg(r);
                    continue;
                }
                const uint32_t s = scratchOf(r.reg.idx);
                c->addDestReg(StinkyRegister("s", s, r.reg.num));
                for (uint32_t k = 0; k < r.reg.num; ++k) renamed[r.reg.idx + k] = s + k;
            }
            comment(c, "stage-one prefetch: for " + varName(v, idx));
        }
        StinkyInstruction* cmp = make(v.compare->getHwInstDesc());
        for (const StinkyRegister& r : v.compare->getSrcRegs()) cmp->addSrcReg(src(r));
        return cmp;
    };
    const auto compareWith = [&](GFX op, uint32_t reg, int value) {
        StinkyInstruction* cmp = make(getMCIDByUOp(op, archId));
        cmp->addSrcReg(sgpr(reg));
        cmp->addSrcReg(StinkyRegister(value));
        return cmp;
    };
    const uint32_t t = needsTemps ? temps[0] : 0;
    const uint32_t u = needsTemps ? temps[1] : 0;
    const uint32_t m = needsTemps ? temps[2] : 0;
    // An operand an SMEM load may still be writing: wait for it once, in front of the mask.
    if (std::any_of(bitOf.begin(), bitOf.end(),
                    [&](const auto& kb) { return vars_.at(kb.first.first).kmWait; })) {
        StinkyInstruction* w = make(getMCIDByUOp(GFX::s_wait_kmcnt, archId));
        w->addSrcReg(StinkyRegister(0));
        SWaitCntData d;
        d.kmcnt = 0;
        w->addModifier<SWaitCntData>(d);
        comment(w, "stage-one prefetch: kernel arguments the compares read");
    }
    // M bit b = (var, value) b holds. U is free until the first prefetch.
    for (const auto& [key, bit] : bitOf) {
        const Var& v = vars_.at(key.first);
        StinkyInstruction* cmp = nullptr;
        switch (v.kind) {
            case VarKind::Exit:
                cmp = compareWith(GFX::s_cmp_lg_u32, static_cast<uint32_t>(*tags_.exit), 0);
                break;
            case VarKind::LastCopy:
                cmp = compareWith(GFX::s_cmp_eq_u32, static_cast<uint32_t>(*lastCopySgpr_),
                                  key.second);
                break;
            case VarKind::OneStep:
                cmp = compareWith(GFX::s_cmp_eq_u32, static_cast<uint32_t>(*tags_.counter), 1);
                break;
            case VarKind::Compare:
                cmp = emitCompare(v, key.first);
                break;
            case VarKind::Opaque:  // dropped while planning
            case VarKind::PerWave:
                continue;
        }
        cmp->addDestReg(StinkyRegister::getSCCRegister());
        comment(cmp, "stage-one prefetch: bit " + std::to_string(bit) + " = " +
                         varName(v, key.first) + "=" + std::to_string(key.second));
        const uint32_t dst = bit == 0 ? m : u;
        StinkyInstruction* sel = make(getMCIDByUOp(GFX::s_cselect_b32, archId));
        sel->addDestReg(sgpr(dst));
        sel->addSrcReg(StinkyRegister(static_cast<int>(1u << bit)));
        sel->addSrcReg(StinkyRegister(0));
        sel->addSrcReg(StinkyRegister::getSCCRegister());
        if (bit != 0) {
            StinkyInstruction* orr = make(getMCIDByUOp(GFX::s_or_b32, archId));
            orr->addDestReg(sgpr(m));
            orr->addSrcReg(sgpr(m));
            orr->addSrcReg(sgpr(u));
            orr->addDestReg(StinkyRegister::getSCCRegister());
        }
    }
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
    // Literal l holds when its bit is set (a binary variable's value 0: clear).
    const auto holdsWhenSet = [&](const Lit& l) {
        return vars_.at(l.var).kind == VarKind::LastCopy || l.val == 1;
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
            // T = the length register, one select per cube (a later one overrides).
            comment(move(t, StinkyRegister(1)),
                    "stage-one prefetch of " + pl.node->getLabel() + ", 1 line by default");
            for (const Entry& e : pl.entries)
                for (const Cube& cube : e.cond.cubes) {
                    if (cube.empty()) {
                        pf.constants.push_back({move(t, StinkyRegister(0)), 0, e.until});
                        continue;
                    }
                    if (cube.size() == 1) {
                        StinkyInstruction* cmp = make(getMCIDByUOp(GFX::s_bitcmp1_b32, archId));
                        cmp->addSrcReg(sgpr(m));
                        cmp->addSrcReg(StinkyRegister(bitOf.at(bitKey(cube[0]))));
                        cmp->addDestReg(StinkyRegister::getSCCRegister());
                        const bool pos = holdsWhenSet(cube[0]);
                        StinkyInstruction* sel = pos ? select(t, StinkyRegister(0), sgpr(t))
                                                     : select(t, sgpr(t), StinkyRegister(0));
                        pf.constants.push_back({sel, pos ? 0u : 1u, e.until});
                        continue;
                    }
                    uint32_t mask = 0;
                    uint32_t want = 0;
                    for (const Lit& l : cube) {
                        const uint32_t b = 1u << bitOf.at(bitKey(l));
                        mask |= b;
                        if (holdsWhenSet(l)) want |= b;
                    }
                    StinkyInstruction* andI = make(getMCIDByUOp(GFX::s_and_b32, archId));
                    andI->addDestReg(sgpr(u));
                    andI->addSrcReg(sgpr(m));
                    andI->addSrcReg(StinkyRegister(static_cast<int>(mask)));
                    andI->addDestReg(StinkyRegister::getSCCRegister());
                    StinkyInstruction* cmp = compareWith(GFX::s_cmp_eq_u32, u, static_cast<int>(want));
                    cmp->addDestReg(StinkyRegister::getSCCRegister());
                    pf.constants.push_back({select(t, StinkyRegister(0), sgpr(t)), 0, e.until});
                }
            pf.inst = insertSwPrefetchInstPcRelWithLength(*bb, at, archId, emitXnackWait_, sgpr(t));
        }
        comment(pf.inst,
                "stage-one prefetch of " + pl.node->getLabel() + (pl.part ? " +4 KiB" : ""));
        out.prefetches.push_back(std::move(pf));
    }
    if (sccLate != nullptr) bb->insertIR(at, sccLate);
    return true;
}

/// \p def (the last SCC writer in front of the window) when it is a SALU in the window block that
/// can move down to the window: nothing between reads SCC or touches what it writes, or writes
/// what it reads.
StinkyInstruction* StageOnePlanner::movableSccDef(StinkyInstruction* def) const {
    if (def == nullptr || def->getParent() != window_.bb || !isScalarALU(*def) ||
        hoistSet_.count(def) != 0)
        return nullptr;
    for (IRBase* n = def->getNext(); n != nullptr && n != window_.wait; n = n->getNext()) {
        auto* x = dyn_cast<StinkyInstruction>(n);
        if (x == nullptr || isPseudoInst(x)) continue;
        bool clash = readsUnit(*x, kSccUnit) || writesUnit(*x, kSccUnit);
        forEachUnit(def->getDestRegs(), [&](const RegUnit& u) {
            clash = clash || (u != kSccUnit && (readsUnit(*x, u) || writesUnit(*x, u)));
        });
        forEachUnit(def->getSrcRegs(), [&](const RegUnit& u) { clash = clash || writesUnit(*x, u); });
        if (clash) return nullptr;
    }
    return def;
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
