// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Path head prefetch (post-loop instruction prefetch): a static decision tree (see
// SwPrefetchPostLoop.hpp).
//
// 1. Conditions. Every block past the anchor gets the condition, in disjunctive normal form, under
//    which a tile that ran the anchor reaches it. Variables are evaluated at the anchor with one
//    scalar compare each: plsinExit != 0, lastCopy == v (one value per loop copy), LoopCounterL
//    == 1, and the branches' own compares, repeated at the anchor with the SALUs computing their
//    operands when every SGPR those read holds the same value there. A branch the anchor cannot
//    evaluate is an opaque variable: its two arms cancel when they join.
// 2. Tree. Split on the variables in program order (plsinExit first) while a split changes some
//    node's head by two lines or more; a leaf fetches, for each node, the head up to the last
//    block it can still run there (variables left unsplit count both ways).
// 3. Code. Prefetches every leaf under a tree node shares move up to it, and subtrees that end up
//    the same are emitted once. The tree goes in new blocks in front of the anchor; the SALUs
//    computing plsinExit and lastCopy move in front of it when the scheduler put them after.

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "stinkytofu/analysis/controlflow/Dominance.hpp"
#include "stinkytofu/core/BasicBlock.hpp"
#include "stinkytofu/core/Function.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"
#include "stinkytofu/ir/asm/StinkyModifiers.hpp"
#include "stinkytofu/ir/asm/StinkySignature.hpp"
#include "stinkytofu/ir/asm/VgprMsbEncoding.hpp"
#include "stinkytofu/support/Casting.hpp"
#include "stinkytofu/support/LoopDetection.hpp"
#include "stinkytofu/transforms/asm/Gfx1250ReplayGroup.hpp"
#include "stinkytofu/transforms/asm/InstructionSizeCosting.hpp"
#include "stinkytofu/transforms/asm/RegUnitLiveness.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchPostLoop.hpp"
#include "stinkytofu/transforms/asm/SwPrefetchRelCommon.hpp"
#include "stinkytofu/transforms/asm/ra/RegisterBudget.hpp"

namespace stinkytofu {
namespace {

constexpr int64_t kLineBytes = 128;
constexpr int64_t kLinesPerPrefetch = kSwPrefetchSpacingBytes / kLineBytes;
constexpr size_t kMaxCubes = 64;
/// SALUs a compare may need repeated in front of it at the anchor.
constexpr size_t kMaxRecomputeSalus = 12;
/// Addressable SGPRs on gfx1250 (rocisa MaxSgpr); scratch SGPRs stay below it.
constexpr uint32_t kMaxSgprs = 106;
/// System SGPRs the dispatch may fill past the user SGPRs (workgroup id x / y / z, workgroup
/// info, private segment wave offset).
constexpr uint32_t kMaxSystemSgprs = 5;
/// A variable splits the tree only when some node's head (0 lines where the node does not run)
/// differs by this many lines between its values; below it the union (a few spare lines, often in
/// the same prefetch) costs less than a compare and a branch per value on every path below.
constexpr int64_t kSplitMinLines = 4;
/// Leaves past this: no path head prefetch for the kernel.
constexpr size_t kMaxLeaves = 64;
/// Two heads one prefetch fetches together leave this many lines spare for the final layout.
constexpr int64_t kMergeSlackLines = 1;
/// I$ budget: launches past this many (values of the branches a launch takes one way) count as
/// one, every head any wave may fetch.
constexpr size_t kMaxLaunchGroups = 4096;
/// I$ budget: the main loop end may move past the tree's bytes by up to an alignment.
constexpr int64_t kTreeAlignSlackBytes = 256;

std::string mnemonic(const StinkyInstruction& inst) {
    const HwInstDesc* d = inst.getHwInstDesc();
    return d && d->mnemonic ? d->mnemonic : "?";
}

std::string comment(const StinkyInstruction& inst) {
    const auto* c = inst.getModifier<CommentData>();
    return c ? c->comment : "";
}

void setComment(StinkyInstruction* inst, const std::string& text) {
    inst->addModifier<CommentData>(CommentData{text});
}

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
    bool unknown = false;     // plus a disjunct nothing evaluates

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
};

/// b's literals include a's: b implies a.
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

/// Partial assignment: value per variable, -1 when not decided.
using Assignment = std::vector<int>;

/// Some cube of \p c agrees with \p a (undecided variables can take any value).
bool satisfiable(const Cond& c, const Assignment& a) {
    return std::any_of(c.cubes.begin(), c.cubes.end(), [&](const Cube& cube) {
        return std::all_of(cube.begin(), cube.end(),
                           [&](const Lit& l) { return a.at(l.var) < 0 || a.at(l.var) == l.val; });
    });
}

// ------------------------------------------------------------------------------------------
// Registers and paths

StinkyInstruction* asInst(IRBase* node) {
    return node == nullptr ? nullptr : dyn_cast<StinkyInstruction>(node);
}

bool isSgprOrPair(const StinkyRegister& r) {
    return r.isRegister() && r.reg.type == RegType::S &&
           (r.reg.num == 1 || (r.reg.num == 2 && r.reg.idx % 2 == 0));
}

using BlockSet = std::unordered_set<const BasicBlock*>;
/// CFG edges (from, to) a path may not take.
using EdgeSet = std::set<std::pair<const BasicBlock*, const BasicBlock*>>;

bool isCut(const EdgeSet* cut, const BasicBlock* from, const BasicBlock* to) {
    return cut != nullptr && cut->count({from, to}) != 0;
}

/// Blocks on some path from \p from to \p to (both included) that enters no block of \p avoid
/// but \p to and takes no edge of \p cut; empty when none.
std::unordered_set<BasicBlock*> blocksBetween(BasicBlock* from, BasicBlock* to,
                                              const BlockSet* avoid = nullptr,
                                              const EdgeSet* cut = nullptr) {
    std::unordered_set<BasicBlock*> fwd{from};
    std::vector<BasicBlock*> work{from};
    while (!work.empty()) {
        BasicBlock* bb = work.back();
        work.pop_back();
        if (bb == to && bb != from) continue;
        for (BasicBlock* s : bb->getSuccessors())
            if ((s == to || avoid == nullptr || avoid->count(s) == 0) && !isCut(cut, bb, s) &&
                fwd.insert(s).second)
                work.push_back(s);
    }
    std::unordered_set<BasicBlock*> both;
    if (fwd.count(to) == 0) return both;
    both.insert(to);
    work = {to};
    while (!work.empty()) {
        BasicBlock* bb = work.back();
        work.pop_back();
        for (BasicBlock* p : bb->getPredecessors())
            if (fwd.count(p) != 0 && !isCut(cut, p, bb) && both.insert(p).second) work.push_back(p);
    }
    return both;
}

bool reachesItself(BasicBlock* bb, const std::unordered_set<BasicBlock*>& within,
                   const EdgeSet* cut = nullptr) {
    std::unordered_set<BasicBlock*> seen;
    std::vector<BasicBlock*> work;
    const auto push = [&](BasicBlock* from) {
        for (BasicBlock* s : from->getSuccessors())
            if (!isCut(cut, from, s)) work.push_back(s);
    };
    push(bb);
    while (!work.empty()) {
        BasicBlock* b = work.back();
        work.pop_back();
        if (b == bb) return true;
        if (within.count(b) == 0 || !seen.insert(b).second) continue;
        push(b);
    }
    return false;
}

/// \p a comes before \p b in their (common) block.
bool comesBefore(const StinkyInstruction* a, const StinkyInstruction* b) {
    for (const IRBase* n = a->getNext(); n != nullptr; n = n->getNext())
        if (n == b) return true;
    return false;
}

/// Calls \p fn on every real instruction on some path from \p from (included) to \p to
/// (excluded). False when no path joins them. A block a path can run twice counts whole.
bool forEachBetween(StinkyInstruction* from, StinkyInstruction* to,
                    const std::function<void(StinkyInstruction*)>& fn,
                    const BlockSet* avoid = nullptr, const EdgeSet* cut = nullptr) {
    BasicBlock* fromBB = from->getParent();
    BasicBlock* toBB = to->getParent();
    const auto visit = [&](IRList::iterator b, IRList::iterator e) {
        for (auto it = b; it != e; ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                inst != nullptr && !isPseudoInst(inst))
                fn(inst);
    };
    const std::unordered_set<BasicBlock*> path = blocksBetween(fromBB, toBB, avoid, cut);
    if (path.empty()) return false;
    if (fromBB == toBB && !reachesItself(fromBB, path, cut)) {
        if (from != to && !comesBefore(from, to)) return false;
        visit(IRList::iterator(from), IRList::iterator(to));
        return true;
    }
    for (BasicBlock& block : *fromBB->getParent()) {  // layout order
        BasicBlock* bb = &block;
        if (path.count(bb) == 0) continue;
        IRList::iterator b = bb->begin();
        IRList::iterator e = bb->end();
        const bool cycles = reachesItself(bb, path, cut);
        if (bb == fromBB && !cycles) b = IRList::iterator(from);
        if (bb == toBB && !cycles) e = IRList::iterator(to);
        visit(b, e);
    }
    return true;
}

/// Nothing on a path from \p from (included) to \p to (excluded) writes \p unit, but \p skip.
bool unwrittenBetween(StinkyInstruction* from, StinkyInstruction* to, const RegUnit& unit,
                      const std::unordered_set<const StinkyInstruction*>& skip = {},
                      const BlockSet* avoid = nullptr, const EdgeSet* cut = nullptr) {
    bool written = false;
    const bool joined = forEachBetween(
        from, to,
        [&](StinkyInstruction* inst) {
            if (skip.count(inst) == 0 && (writesUnit(*inst, unit) || isCall(*inst))) written = true;
        },
        avoid, cut);
    return joined && !written;
}

/// How complete the value \p unit holds in front of \p at is. Ready: on every path back, the
/// latest writer is a SALU, an SMEM load behind an s_wait_kmcnt 0, or a SALU / SMEM reads the unit
/// first (the waits in front of that read already cover it); a path that reaches the kernel entry
/// or comes back around a loop adds nothing. AfterKmWait: some path has an SMEM load and no wait
/// after it. No: some path has another writer (a VALU result needs its own wait).
enum class Readiness { Ready, AfterKmWait, No };
Readiness readiness(StinkyInstruction* at, const RegUnit& unit) {
    std::set<std::pair<BasicBlock*, bool>> seen;
    Readiness worst = Readiness::Ready;
    const std::function<void(BasicBlock*, IRBase*, bool)> walk = [&](BasicBlock* bb, IRBase* node,
                                                                     bool sawKmWait) {
        for (; node != nullptr && worst != Readiness::No; node = node->getPrev()) {
            auto* inst = dyn_cast<StinkyInstruction>(node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (inst->getUnifiedOpcode() == GFX::s_wait_kmcnt && !inst->getSrcRegs().empty() &&
                inst->getSrcRegs()[0].dataType == StinkyRegister::Type::LiteralInt &&
                inst->getSrcRegs()[0].getLiteralInt() == 0)
                sawKmWait = true;
            if (writesUnit(*inst, unit)) {
                if (isSMemLoad(*inst) && !sawKmWait)
                    worst = Readiness::AfterKmWait;
                else if (!isScalarALU(*inst) && !isSMemLoad(*inst))
                    worst = Readiness::No;
                return;
            }
            if (readsUnit(*inst, unit) && (isScalarALU(*inst) || isSMemLoad(*inst))) return;
        }
        for (BasicBlock* p : bb->getPredecessors())
            if (worst != Readiness::No && seen.insert({p, sawKmWait}).second)
                walk(p, p->empty() ? nullptr : p->rbegin().getNodePtr(), sawKmWait);
    };
    walk(at->getParent(), at->getPrev(), false);
    return worst;
}

bool readyAt(StinkyInstruction* at, const RegUnit& unit) {
    return readiness(at, unit) == Readiness::Ready;
}

/// A literal operand spelled as text ("0x0", "-1"): its value, when it is a 32-bit integer.
std::optional<int> parseIntLiteral(const std::string& text) {
    if (text.empty()) return std::nullopt;
    char* end = nullptr;
    errno = 0;
    const long long value = std::strtoll(text.c_str(), &end, 0);
    if (errno != 0 || end != text.c_str() + text.size() ||
        value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max())
        return std::nullopt;
    return static_cast<int>(value);
}

/// A literal operand spelled as text that is an integer constant of any width ("0xffff0000").
bool isIntegerText(const std::string& text) {
    if (text.empty()) return false;
    char* end = nullptr;
    errno = 0;
    if (text[0] == '-')
        (void)std::strtoll(text.c_str(), &end, 0);
    else
        (void)std::strtoull(text.c_str(), &end, 0);
    return errno == 0 && end == text.c_str() + text.size();
}

/// Lane 0 is on in EXEC in front of \p at: on every path back the last EXEC write sets a constant
/// with bit 0, or copies back an EXEC its block saved (s_mov or s_*_saveexec; the walk goes on in
/// front of the save), or there is none (a launched wave has lane 0). A block with no predecessor
/// that no instruction \p named never runs. \p why: what failed.
bool lane0On(StinkyInstruction* at, const std::function<bool(const std::string&)>& named,
             std::string* why = nullptr) {
    // EXEC or its low half (a raw .s keeps the name as text).
    const auto execLo = [](const StinkyRegister& r) {
        const RegType t = r.isRegister() ? r.reg.type
                          : r.dataType == StinkyRegister::Type::LiteralString
                              ? stringToRegType(r.getLiteralString())
                              : RegType::UNKNOWN;
        return t == RegType::EXEC || t == RegType::EXEC_LO;
    };
    const auto writesExec = [&](const StinkyInstruction& x) {
        const std::string m = mnemonic(x);
        const auto exec = [](const StinkyRegister& r) {
            return r.isRegister() ? isExecRegType(r.reg.type)
                                  : r.dataType == StinkyRegister::Type::LiteralString &&
                                        isExecRegType(stringToRegType(r.getLiteralString()));
        };
        return x.is(InstFlag::IF_ImplicitWriteEXEC) ||
               std::any_of(x.getDestRegs().begin(), x.getDestRegs().end(), exec) ||
               m.find("exec") != std::string::npos || m.rfind("v_cmpx", 0) == 0;
    };
    // An EXEC write: lane 0 on after it (the write itself), the save it copies back, or neither.
    struct Verdict {
        bool lane0 = false;
        StinkyInstruction* save = nullptr;
    };
    const auto judge = [&](StinkyInstruction* w) -> Verdict {
        const uint16_t op = w->getUnifiedOpcode();
        if ((op != GFX::s_mov_b32 && op != GFX::s_mov_b64) || w->getSrcRegs().size() != 1 ||
            !execLo(w->getDestRegs().at(0)))
            return {};
        const StinkyRegister& src = w->getSrcRegs()[0];
        std::optional<int> value;
        if (src.dataType == StinkyRegister::Type::LiteralInt) value = src.getLiteralInt();
        if (src.dataType == StinkyRegister::Type::LiteralString) {
            const std::string& t = src.getLiteralString();
            value = t == "0xffffffff" ? std::optional<int>(-1) : parseIntLiteral(t);
        }
        if (value) return {(static_cast<uint32_t>(*value) & 1U) != 0, nullptr};
        if (!src.isRegister() || src.reg.type != RegType::S) return {};
        const RegUnit saved{RegType::S, src.reg.idx};
        for (IRBase* n = w->getPrev(); n != nullptr; n = n->getPrev()) {
            auto* x = dyn_cast<StinkyInstruction>(n);
            if (x == nullptr || isPseudoInst(x) || !writesUnit(*x, saved)) continue;
            const bool save = mnemonic(*x).find("_saveexec_") != std::string::npos ||
                              ((x->getUnifiedOpcode() == GFX::s_mov_b32 ||
                                x->getUnifiedOpcode() == GFX::s_mov_b64) &&
                               x->getSrcRegs().size() == 1 && execLo(x->getSrcRegs()[0]));
            return save ? Verdict{false, x} : Verdict{};
        }
        return {};
    };
    std::unordered_set<BasicBlock*> seen;
    bool ok = true;
    const std::function<void(BasicBlock*, IRBase*)> walk = [&](BasicBlock* bb, IRBase* node) {
        for (; node != nullptr && ok; node = node->getPrev()) {
            auto* inst = dyn_cast<StinkyInstruction>(node);
            if (inst == nullptr || isPseudoInst(inst)) continue;
            Verdict v;
            if (isCall(*inst))
                ok = false;
            else if (writesExec(*inst))
                ok = (v = judge(inst)).lane0 || v.save != nullptr;
            if (!ok && why != nullptr) *why = mnemonic(*inst) + " in " + bb->getLabel();
            if (!ok || v.lane0) return;
            if (v.save != nullptr) node = v.save;  // EXEC as the save found it
        }
        if (bb->getPredecessors().empty() && bb != &*bb->getParent()->begin() &&
            named(bb->getLabel())) {
            ok = false;
            if (why != nullptr) *why = bb->getLabel() + " has no predecessor";
        }
        for (BasicBlock* p : bb->getPredecessors())
            if (ok && seen.insert(p).second)
                walk(p, p->empty() ? nullptr : p->rbegin().getNodePtr());
    };
    walk(at->getParent(), at->getPrev());
    return ok;
}

/// Scratch for the SGPRs \p chain writes (all but its last instruction): one per SGPR, one
/// aligned pair per pair group (an even SGPR and the next one, written or read as a pair). Slot =
/// single index, or pair index | kPairSlot (+ 1 for the odd half). Nothing when a pair read mixes
/// a written half with an unwritten one.
constexpr unsigned kPairSlot = 0x10000U;  // bit 16
struct ScratchMap {
    std::unordered_map<uint32_t, unsigned> slot;  // written SGPR -> slot
    unsigned singles = 0;
    unsigned pairs = 0;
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
        m.slot[even] = kPairSlot | m.pairs << 1U;
        m.slot[even + 1] = kPairSlot | (m.pairs << 1U | 1U);
        ++m.pairs;
    }
    for (uint32_t idx : written)
        if (pairGroups.count(idx & ~1u) == 0) m.slot[idx] = m.singles++;
    return m;
}

/// One opcode per compare and its negation, so a branch on `x != 0` and one on `x == 0` test the
/// same variable: SCC of \p op = (SCC of the returned opcode) xor negate.
struct CanonicalCompare {
    GFX op;
    bool negate;
};
CanonicalCompare canonicalCompare(GFX op, const std::vector<StinkyRegister>& srcs) {
    const bool zero = srcs.size() == 2 && srcs[1].dataType == StinkyRegister::Type::LiteralInt &&
                      srcs[1].getLiteralInt() == 0;
    switch (op) {
        case GFX::s_cmp_lg_u32:
            return {GFX::s_cmp_eq_u32, true};
        case GFX::s_cmp_le_u32:  // unsigned x <= 0 is x == 0
            return {zero ? GFX::s_cmp_eq_u32 : GFX::s_cmp_le_u32, false};
        case GFX::s_cmp_gt_u32:
            return {zero ? GFX::s_cmp_eq_u32 : GFX::s_cmp_le_u32, true};
        case GFX::s_cmp_lt_u32:
            return {GFX::s_cmp_ge_u32, true};
        case GFX::s_cmp_lg_i32:
            return {GFX::s_cmp_eq_i32, true};
        case GFX::s_cmp_gt_i32:
            return {GFX::s_cmp_le_i32, true};
        case GFX::s_cmp_lt_i32:
            return {GFX::s_cmp_ge_i32, true};
        case GFX::s_cmp_lg_u64:
            return {GFX::s_cmp_eq_u64, true};
        default:
            return {op, false};
    }
}

bool isScalarCompare(const StinkyInstruction& inst) {
    const std::string m = mnemonic(inst);
    return m.rfind("s_cmp_", 0) == 0 || m.rfind("s_bitcmp", 0) == 0;
}

// ------------------------------------------------------------------------------------------
// Planning

/// Opaque: a branch the anchor cannot evaluate; it only lets both arms of the branch join back to
/// what reached it. PerWave: a branch on the wave id from vgprSerial; the waves of a workgroup take
/// both arms and share the instruction cache, so it counts both ways even at a node entry.
enum class VarKind { Exit, LastCopy, OneStep, Compare, Opaque, PerWave };

struct Var {
    VarKind kind;
    int domain = 2;
    const StinkyInstruction* compare = nullptr;  // Compare: the compare; Opaque: the key
    GFX op = GFX::s_nop;                         // Compare: canonical opcode, SCC = value 1
    /// Compare: the SALUs computing its operands, repeated at the anchor into scratch SGPRs.
    std::vector<const StinkyInstruction*> slice;
    std::vector<StinkyRegister> cmpSrcs;  // Compare: its operands, constants folded in
    std::string key;                      // Compare: same key, same value at the anchor
    unsigned scratch = 0;                 // Compare: scratch SGPRs the slice needs, past the pairs
    unsigned pairs = 0;                   // Compare: scratch SGPR pairs the slice needs
    /// Compare: operand SGPRs holding a kernel argument the prologue loads (index into kargs_);
    /// the tree reads the prologue's SGPR (or its copy) instead.
    std::vector<std::pair<uint32_t, int>> karg;
    /// Compare: operand SGPRs holding a kernel argument the prologue does not load (index into
    /// tloads_); the tree loads it and reads that.
    std::vector<std::pair<uint32_t, int>> tload;
    /// Compare: an operand comes from an SMEM load that some path reaches the anchor without an
    /// s_wait_kmcnt 0 behind (the kernel waits past the anchor), or that the tree issues: the test
    /// waits first.
    bool kmWait = false;
};

/// A kernel argument a compare past the anchor loads (s_load_b32, or one of two a branch picks)
/// and the prologue loads the same way into `sgpr`: there behind `wait` (an s_wait_kmcnt 0 that
/// dominates the anchor). When the prologue rewrites `sgpr` before the anchor, an s_mov behind
/// `wait` keeps it in `copy` for the tree.
struct KernargCopy {
    uint32_t sgpr;
    StinkyInstruction* wait;
    bool needCopy;
    std::string what;  // offsets, for logs and comments
    std::optional<uint32_t> copy;
    bool used = false;
};

/// A kernel argument a compare past the anchor loads (s_load_b32, or one of two a branch picks)
/// that the prologue does not load: the tree loads it itself into `reg`, once in front of its
/// first split, from the same base SGPRs (final at the anchor). Two loads: `pick` repeats the
/// branch's compare (its SGPRs in `offReg`), whose SCC value `value0` takes `loads[0]`, and an
/// s_cselect_b32 picks the offset into `offReg`.
struct TreeLoad {
    std::vector<StinkyInstruction*> loads;  // by offset
    StinkyRegister base;
    std::optional<Var> pick;
    int value0 = 0;
    std::string what;  // offsets, for logs and comments
    bool used = false;
    uint32_t reg = 0;
    uint32_t offReg = 0;
};

/// The conditional branch one arm of which alone leads to a block: the branch's block, the SCC
/// writer it tests, and the SCC value that takes the arm.
struct Arm {
    BasicBlock* branchBB;
    StinkyInstruction* scc;
    int value;
};

struct Anchor {
    BasicBlock* bb = nullptr;
    StinkyInstruction* at = nullptr;  // path head prefetch goes in front of it
};

/// A node's head on one path: from its first line to `end`, the end of block `until` (or the
/// head's end, when `until` runs past it).
struct Head {
    int64_t end = 0;
    const BasicBlock* until = nullptr;
};

/// One prefetch of a leaf, before merging: node index (into heads_), part, last block (nullptr:
/// part 0 of a head past 4 KiB, all 32 lines).
struct PfDesc {
    int node;
    int part;
    const BasicBlock* until;
    bool operator==(const PfDesc&) const = default;
    bool operator<(const PfDesc& o) const {
        return std::tie(node, part, until) < std::tie(o.node, o.part, o.until);
    }
};

struct TreeNode {
    Assignment assign;
    int var = -1;                                 // split variable, -1 = leaf
    std::vector<std::unique_ptr<TreeNode>> kids;  // by value
    std::vector<PfDesc> leaf;                     // leaf: its prefetches
    std::vector<PfDesc> common;                   // every leaf below fetches these
    int seq = -1;                                 // the emitted sequence for this subtree
};

/// Emitted shape: a sequence of prefetches, then a split (or the end of the tree).
struct DagSeq {
    std::vector<PfDesc> pfs;
    int split = -1;
};
struct DagSplit {
    int var;
    std::vector<int> seqByValue;
};

bool dominates(const DominanceInfo& dom, const BasicBlock* a, const BasicBlock* b);

class Planner {
   public:
    Planner(Function& func, const SwPrefetchNodePlan& plan, const SwPrefetchRelPhase1Accum& layout,
            const SwPrefetchPathHeadTags& tags, Anchor anchor, int64_t windowMax, std::ostream* dbg)
        : func_(func),
          plan_(plan),
          layout_(layout),
          tags_(tags),
          anchor_(anchor),
          windowMax_(windowMax),
          dbg_(dbg),
          algebra_(domains_) {}

    /// Plans everything; the IR is not touched. False: no path head prefetch at this anchor.
    bool run();
    /// The path-head node set (entries), for comparing anchors.
    std::set<const BasicBlock*> pathHeadNodes() const;
    bool hasTagVars() const {
        return varExit_ >= 0 && varLastCopy_ >= 0;
    }
    bool hasOneStep() const {
        return varOneStep_ >= 0;
    }
    std::optional<SwPrefetchPathHead> emit(GfxArchID archId, bool emitXnackWait);

   private:
    friend class Emitter;

    void log(const std::string& msg) const {
        if (dbg_ != nullptr) *dbg_ << "[SwPrefetchPathHead] " << msg << "\n";
    }
    int64_t layoutStart(const BasicBlock* bb) const {
        return layout_.layoutStart.at(const_cast<BasicBlock*>(bb));
    }
    int64_t layoutEnd(const BasicBlock* bb) const {
        return layoutStart(bb) + layout_.blockLocalBytes.at(const_cast<BasicBlock*>(bb));
    }
    int addVar(Var v) {
        vars_.push_back(std::move(v));
        domains_.push_back(vars_.back().domain);
        return static_cast<int>(vars_.size()) - 1;
    }
    /// After the anchor (on a path from it, the anchor instruction included).
    bool afterAnchor(const StinkyInstruction* inst) const {
        auto* bb = const_cast<BasicBlock*>(inst->getParent());
        if (bb == anchor_.bb) return inst == anchor_.at || comesBefore(anchor_.at, inst);
        return !blocksBetween(anchor_.bb, bb, nullptr, &cut_).empty();
    }

    BasicBlock* idom(const BasicBlock* bb) const {
        auto i = dom_.rpoIndex.find(bb);
        if (i == dom_.rpoIndex.end()) return nullptr;
        const unsigned up = dom_.idom[i->second];
        if (up == DominanceInfo::kUndef || up == i->second) return nullptr;
        return dom_.rpo[up];
    }

    bool readyFor(StinkyInstruction* use, const RegUnit& unit) const;
    bool readWithoutKmWait(StinkyInstruction* use, const RegUnit& unit) const;
    bool readyByAnotherRead(const RegUnit& unit) const;
    bool provide(const RegUnit& unit, StinkyInstruction* def, const char* what);
    bool checkMoves();
    void setUpVars();
    Cond compareCond(StinkyInstruction* def);
    std::optional<Var> recompute(StinkyInstruction* def, bool* perWave);
    const StinkyInstruction* uniformVgprMov(const StinkyInstruction& inst) const;
    Cond opaque(const StinkyInstruction* key, VarKind kind = VarKind::Opaque);
    bool hasOpaque(const Cond& c) const;
    Cond dropOpaque(const Cond& c) const;
    void noteUse(const Cond& c, const BasicBlock* from);
    Cond edgeCond(BasicBlock* from, BasicBlock* to);
    void computeReach();
    void collectHeads();
    std::map<int, Head> content(const Assignment& a) const;
    int64_t lines(int node, int64_t end) const;
    std::vector<PfDesc> descs(const std::map<int, Head>& c) const;
    std::vector<int> splitOrder(const Assignment& a) const;
    std::unique_ptr<TreeNode> build(const Assignment& a, size_t& leaves);
    void hoist(TreeNode& t);
    int intern(TreeNode& t, const std::vector<PfDesc>& above);
    bool buildTree();
    bool named(const std::string& label) const;
    std::vector<StinkyInstruction*> reachingDefs(StinkyInstruction* at, const RegUnit& unit,
                                                 bool& fromEntry, const BasicBlock** orphan) const;
    bool launchUniform(std::vector<std::pair<StinkyInstruction*, RegUnit>> uses,
                       std::vector<StinkyInstruction*> defs, std::string& why) const;
    bool launchUniformVar(int var, std::string& why) const;
    bool reachingDefsPastAnchor(StinkyInstruction* use, const RegUnit& unit,
                                std::vector<StinkyInstruction*>& out) const;
    bool sameValue(StinkyInstruction* a, const StinkyRegister& ra, StinkyInstruction* b,
                   const StinkyRegister& rb, int depth) const;
    bool sameCompute(StinkyInstruction* a, StinkyInstruction* b, int depth) const;
    std::optional<int> kernarg(StinkyInstruction* use, uint32_t sgpr);
    std::optional<int> treeLoad(StinkyInstruction* use, uint32_t sgpr);
    /// The tree loads that some split's compare reads.
    std::set<int> treeLoadsUsed() const;
    int64_t treeBytes() const;
    bool fitBudget();
    bool allocateScratch();
    std::string varName(int idx) const;
    std::string condString(const Cond& c) const;

    Function& func_;
    const SwPrefetchNodePlan& plan_;
    const SwPrefetchRelPhase1Accum& layout_;
    const SwPrefetchPathHeadTags& tags_;
    Anchor anchor_;
    const int64_t windowMax_;
    std::ostream* dbg_;
    /// SGPRs the dispatch fills with kernel arguments (s[0:1] when the descriptor does not say).
    const uint32_t userSgprs_ = static_cast<uint32_t>(
        std::max<uint64_t>(2, func_.getMetaData(kSigUserSgprsMetaKey).value_or(2)));
    /// The kernel descriptor gives the user SGPR count (else the SGPRs past s[0:1] may hold
    /// anything the dispatch fills).
    const bool userSgprsKnown_ = func_.hasMetaData(kSigUserSgprsMetaKey);

    std::vector<Var> vars_;
    std::vector<int> domains_;
    CondAlgebra algebra_;
    std::unordered_set<const BasicBlock*> mainLoop_;
    std::vector<Loop> loops_;
    /// Back edges of the loops holding the anchor: a path from the anchor ends there (the next
    /// trip runs the path head prefetch again).
    EdgeSet cut_;
    DominanceInfo dom_;
    int varExit_ = -1;
    int varLastCopy_ = -1;
    int varOneStep_ = -1;
    StinkyInstruction* loopExitCompare_ = nullptr;
    /// LoopCounterL: every SGPR a loop exit compare reads (RA can give each loop copy its own),
    /// and the one live into the main loop.
    std::set<uint32_t> counters_;
    std::optional<uint32_t> entryCounter_;
    StinkyInstruction* lastCopyDef_ = nullptr;
    bool singleStepJump_ = false;

    /// SALUs that move in front of the anchor (all in one block), and that block.
    std::unordered_set<const StinkyInstruction*> moves_;
    BasicBlock* moveBlock_ = nullptr;
    /// Units the moved SALUs read in front of the tree: final there.
    std::set<RegUnit> readyAtAnchor_;
    mutable std::map<RegUnit, bool> readyByRead_;
    mutable std::map<uint32_t, const StinkyInstruction*> uniformVgpr_;  // VGPR -> its v_mov
    mutable std::vector<std::string> texts_;  // every text operand (labels, expressions)
    /// SCC is live at the anchor: its last writer in front of it moves past the tree.
    StinkyInstruction* sccLate_ = nullptr;

    std::vector<BasicBlock*> region_;  // reachable from the anchor, reverse post order
    std::unordered_map<const BasicBlock*, Cond> reach_;
    std::map<std::pair<const BasicBlock*, const BasicBlock*>, Cond> loopExits_;
    /// Conditions of the edges computeReach has taken so far.
    std::map<std::pair<const BasicBlock*, const BasicBlock*>, Cond> edgeConds_;
    std::vector<KernargCopy> kargs_;
    /// kernarg() by the loads past the anchor.
    std::map<std::vector<StinkyInstruction*>, std::optional<int>> kargCache_;
    std::vector<TreeLoad> tloads_;
    /// treeLoad() by the loads past the anchor.
    std::map<std::vector<StinkyInstruction*>, std::optional<int>> tloadCache_;

    /// Per path-head node: its blocks in the head, with conditions; head bytes.
    struct NodeHeads {
        int idx;  // into plan_.nodes
        int64_t lineStart;
        int64_t headEnd;
        std::vector<std::pair<Cond, Head>> blocks;
    };
    std::vector<NodeHeads> heads_;
    std::vector<int> splittable_;  // variables the tree may split on
    /// Branches using each variable: (variable, the branching block).
    std::vector<std::pair<int, const BasicBlock*>> uses_;

    std::unique_ptr<TreeNode> tree_;
    std::vector<DagSeq> seqs_;
    std::vector<DagSplit> splits_;
    std::map<std::string, int> seqKeys_, splitKeys_;
    int64_t window_ = 0;  // the entry window the I$ budget assumes

    std::vector<uint32_t> scratch_;      // single scratch SGPRs
    std::vector<uint32_t> scratchPair_;  // even SGPRs of scratch pairs
};

/// \p unit holds its final value at the anchor, for \p use past it that reads it there: ready on
/// every path, or only an SMEM load can still be in flight and no s_wait_kmcnt runs from the
/// anchor to \p use - whatever wait makes the read legal where it is (on the paths that load the
/// value) then runs before the anchor.
bool Planner::readyFor(StinkyInstruction* use, const RegUnit& unit) const {
    if (readyAtAnchor_.count(unit) != 0) return true;
    const Readiness r = readiness(anchor_.at, unit);
    if (r != Readiness::AfterKmWait) return r == Readiness::Ready;
    return readWithoutKmWait(use, unit) || readyByAnotherRead(unit);
}

/// No s_wait_kmcnt on any path from the anchor to \p use: if \p use reads the anchor's value,
/// the load is done at the anchor already.
bool Planner::readWithoutKmWait(StinkyInstruction* use, const RegUnit& unit) const {
    bool kmWait = false;
    const bool joined = forEachBetween(
        anchor_.at, use,
        [&](StinkyInstruction* inst) {
            kmWait = kmWait || inst->getUnifiedOpcode() == GFX::s_wait_kmcnt;
        },
        nullptr, &cut_);
    return joined && !kmWait;
}

/// Some other SALU behind the anchor reads \p unit that way (a compare the code repeats behind a
/// wait for other loads reads the same value).
bool Planner::readyByAnotherRead(const RegUnit& unit) const {
    if (auto it = readyByRead_.find(unit); it != readyByRead_.end()) return it->second;
    bool ready = false;
    for (BasicBlock& bb : func_)
        for (auto it = bb.begin(); !ready && it != bb.end(); ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                inst != nullptr && !isPseudoInst(inst) && isScalarALU(*inst) &&
                readsUnit(*inst, unit) && afterAnchor(inst))
                ready = readWithoutKmWait(inst, unit) &&
                        unwrittenBetween(anchor_.at, inst, unit, {}, nullptr, &cut_);
    readyByRead_[unit] = ready;
    return ready;
}

/// Brings the value \p def leaves in \p unit to the anchor: \p def sits in front of it and nothing
/// rewrites the unit in between, or \p def and the SALUs it reads from move there (checkMoves
/// decides whether they may). \p def nullptr: the unit's value as it reaches the anchor.
bool Planner::provide(const RegUnit& unit, StinkyInstruction* def, const char* what) {
    const auto fail = [&](const std::string& why) {
        log(std::string(what) + " unusable: " + why);
        return false;
    };
    if (def == nullptr || !afterAnchor(def)) {
        if (def != nullptr) {
            // The anchor still sees what def wrote.
            IRBase* next = def->getNext();
            while (next != nullptr && !isa<StinkyInstruction>(next)) next = next->getNext();
            auto* nextInst = asInst(next);
            if (nextInst != nullptr && nextInst != anchor_.at &&
                !unwrittenBetween(nextInst, anchor_.at, unit))
                return fail("rewritten before the anchor");
        }
        return readyAt(anchor_.at, unit) || fail("not ready at the anchor");
    }
    BasicBlock* bb = def->getParent();
    if (moveBlock_ != nullptr && moveBlock_ != bb) return fail("computed in a second block");
    if (mainLoop_.count(bb) != 0) return fail("computed in the main loop");
    // Backward slice of def in its block, past the anchor.
    std::vector<RegUnit> live;
    const auto addReads = [&](const StinkyInstruction& inst) {
        forEachUnit(inst.getSrcRegs(), [&](const RegUnit& u) { live.push_back(u); });
        if (inst.is(InstFlag::IF_ImplicitReadSCC)) live.push_back(kSccUnit);
    };
    std::vector<const StinkyInstruction*> slice;
    for (IRBase* node = def; node != nullptr; node = node->getPrev()) {
        auto* inst = dyn_cast<StinkyInstruction>(node);
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (bb == anchor_.bb && !afterAnchor(inst)) break;
        const bool feeds = inst == def || std::any_of(live.begin(), live.end(), [&](auto& u) {
                               return writesUnit(*inst, u);
                           });
        if (!feeds) continue;
        bool sgprDests = isScalarALU(*inst);
        forEachUnit(inst->getDestRegs(), [&](const RegUnit& u) {
            sgprDests = sgprDests && (u.first == RegType::S || u == kSccUnit);
        });
        // A v_readfirstlane of a VGPR holding one value for the kernel moves like a SALU.
        if (!sgprDests && uniformVgprMov(*inst) == nullptr)
            return fail(mnemonic(*inst) + " computes it");
        live.erase(std::remove_if(live.begin(), live.end(),
                                  [&](const RegUnit& u) { return writesUnit(*inst, u); }),
                   live.end());
        slice.push_back(inst);
        addReads(*inst);
    }
    moveBlock_ = bb;
    moves_.insert(slice.begin(), slice.end());
    return true;
}

/// The moved SALUs M go, in their order, in front of the anchor; R = what runs between the anchor
/// and them. Legal when (1) every value M reads comes from M or from in front of the anchor, ready
/// there and not rewritten by R; (2) nothing M writes is live at the anchor; (3) a value M writes
/// and something outside M reads (an output) is not written by R either, and SCC is no output.
bool Planner::checkMoves() {
    if (moves_.empty()) return true;
    const auto fail = [&](const std::string& why) {
        log("moving the plsinExit / lastCopy SALUs in front of the anchor: " + why);
        return false;
    };
    std::vector<StinkyInstruction*> m;  // block order
    for (auto it = moveBlock_->begin(); it != moveBlock_->end(); ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()); moves_.count(inst))
            m.push_back(inst);
    std::vector<StinkyInstruction*> r;
    if (!forEachBetween(
            anchor_.at, m.back(),
            [&](StinkyInstruction* inst) {
                if (moves_.count(inst) == 0) r.push_back(inst);
            },
            nullptr, &cut_))
        return fail("no path from the anchor");
    for (StinkyInstruction* x : r)
        if (isCall(*x)) return fail("a call runs in between");
    const auto writtenByR = [&](const RegUnit& u) {
        return std::any_of(r.begin(), r.end(),
                           [&](const StinkyInstruction* x) { return writesUnit(*x, u); });
    };
    // (1) Each read's reaching writer: M, or (outside the move block / past nothing) the anchor's.
    for (StinkyInstruction* inst : m) {
        std::vector<RegUnit> reads;
        forEachUnit(inst->getSrcRegs(), [&](const RegUnit& u) { reads.push_back(u); });
        if (inst->is(InstFlag::IF_ImplicitReadSCC)) reads.push_back(kSccUnit);
        for (const RegUnit& u : reads) {
            if (u.first == RegType::V && uniformVgprMov(*inst) != nullptr) continue;
            StinkyInstruction* writer = nullptr;
            for (IRBase* n = inst->getPrev(); n != nullptr && writer == nullptr; n = n->getPrev())
                if (auto* w = dyn_cast<StinkyInstruction>(n);
                    w != nullptr && !isPseudoInst(w) && writesUnit(*w, u))
                    writer = w;
            if (writer != nullptr && moves_.count(writer)) continue;
            if (writer != nullptr && afterAnchor(writer))
                return fail(mnemonic(*inst) + " reads what " + mnemonic(*writer) + " leaves");
            const std::string name = regTypeToString(u.first) + std::to_string(u.second);
            if (writtenByR(u))
                return fail(mnemonic(*inst) + " reads " + name + ", written after the anchor");
            if (!readyFor(inst, u))
                return fail(mnemonic(*inst) + " reads " + name + ", not ready at the anchor");
            readyAtAnchor_.insert(u);
        }
    }
    // (2), (3)
    std::set<RegUnit> dests;
    for (StinkyInstruction* inst : m)
        forEachUnit(inst->getDestRegs(), [&](const RegUnit& u) { dests.insert(u); });
    for (StinkyInstruction* inst : m)
        if (inst->is(InstFlag::IF_ImplicitWriteSCC)) dests.insert(kSccUnit);
    for (const RegUnit& u : dests) {
        const std::string name = regTypeToString(u.first) + std::to_string(u.second);
        // The anchor's value: M itself may read it (M runs first), nothing else before M rewrites.
        const auto mReads = [&](const StinkyInstruction& x) {
            return moves_.count(&x) != 0 && !writesUnit(x, u);
        };
        const auto mRewrites = [&](BasicBlock*, BasicBlock::iterator it) {
            return moves_.count(asInst(it.getNodePtr())) != 0;
        };
        if (isUnitLiveFrom(anchor_.bb, IRList::iterator(anchor_.at), u, mRewrites, nullptr,
                           std::nullopt, mReads))
            return fail(name + " is live at the anchor");
        // Output: read outside M after M last writes it, or between M's instructions.
        StinkyInstruction* lastM = m.back();
        bool output = isUnitLiveFrom(moveBlock_, std::next(IRList::iterator(lastM)), u);
        bool written = false;
        for (IRBase* n = m.front(); n != lastM && !output; n = n->getNext()) {
            auto* x = dyn_cast<StinkyInstruction>(n);
            if (x == nullptr || isPseudoInst(x)) continue;
            if (moves_.count(x)) {
                written = written || writesUnit(*x, u);
                continue;
            }
            if (written && readsUnit(*x, u)) output = true;
            if (writesUnit(*x, u)) written = false;
        }
        if (output && (u == kSccUnit || writtenByR(u)))
            return fail(name + " is read past the moved SALUs and rewritten before them");
    }
    return true;
}

void Planner::setUpVars() {
    // The loop exit compares `s_cmp_le_u32 LoopCounterL, plsinExit`, one per loop copy: the tagged
    // one gives plsinExit, all of them LoopCounterL.
    const auto singleSgpr = [](const StinkyRegister& r) {
        return r.isRegister() && r.reg.type == RegType::S && r.reg.num <= 1;
    };
    if (tags_.counter && tags_.exit) {
        counters_.insert(static_cast<uint32_t>(*tags_.counter));
        for (const BasicBlock* cb : plan_.mainLoopBlocks) {
            auto* bb = const_cast<BasicBlock*>(cb);
            for (auto it = bb->begin(); it != bb->end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr || inst->getUnifiedOpcode() != GFX::s_cmp_le_u32) continue;
                const auto& srcs = inst->getSrcRegs();
                if (srcs.size() != 2 || !singleSgpr(srcs[0]) || !singleSgpr(srcs[1]) ||
                    static_cast<int>(srcs[1].reg.idx) != *tags_.exit)
                    continue;
                counters_.insert(srcs[0].reg.idx);
                if (static_cast<int>(srcs[0].reg.idx) == *tags_.counter) loopExitCompare_ = inst;
            }
        }
        for (uint32_t c : counters_)
            if (isUnitLiveFrom(plan_.mainLoopHeader, plan_.mainLoopHeader->begin(),
                               RegUnit{RegType::S, c})) {
                if (entryCounter_) {
                    entryCounter_.reset();
                    break;
                }
                entryCounter_ = c;
            }
    }
    // plsinExit: its last writer in front of the main loop, if past the anchor, moves; the loop
    // exit compare must still see it.
    if (loopExitCompare_ != nullptr) {
        const RegUnit unit{RegType::S, static_cast<uint32_t>(*tags_.exit)};
        StinkyInstruction* def = nullptr;
        forEachBetween(
            anchor_.at, loopExitCompare_,
            [&](StinkyInstruction* inst) {
                if (mainLoop_.count(inst->getParent()) == 0 && writesUnit(*inst, unit)) {
                    if (def == nullptr || def->getParent() != inst->getParent() ||
                        comesBefore(def, inst))
                        def = inst;
                }
            },
            nullptr, &cut_);
        if (provide(unit, def, "plsinExit")) {
            std::unordered_set<const StinkyInstruction*> skip(moves_.begin(), moves_.end());
            StinkyInstruction* header = nullptr;
            for (auto it = plan_.mainLoopHeader->begin(); it != plan_.mainLoopHeader->end(); ++it)
                if (auto* i = dyn_cast<StinkyInstruction>(it.getNodePtr()); i && !isPseudoInst(i)) {
                    header = i;
                    break;
                }
            if (header != nullptr &&
                unwrittenBetween(anchor_.at, header, unit, skip, &mainLoop_, &cut_))
                varExit_ = addVar(Var{VarKind::Exit});
            else
                log("plsinExit unusable: written twice before the loop");
        }
    }
    // lastCopy: the plsinLastCopy group's last instruction writes it.
    std::optional<uint32_t> lastCopySgpr;
    if (!tags_.lastCopyRange.empty()) {
        lastCopyDef_ = tags_.lastCopyRange.back();
        int sgprDests = 0;
        for (const StinkyRegister& d : lastCopyDef_->getDestRegs()) {
            if (!d.isRegister() || d.reg.type == RegType::SCC) continue;
            ++sgprDests;
            if (d.reg.type == RegType::S && d.reg.num <= 1) lastCopySgpr = d.reg.idx;
        }
        if (sgprDests != 1) lastCopySgpr.reset();
    }
    if (!lastCopySgpr)
        log("lastCopy unusable: no plsinLastCopy group writing one SGPR");
    else if (provide(RegUnit{RegType::S, *lastCopySgpr}, lastCopyDef_, "lastCopy"))
        varLastCopy_ = addVar(Var{VarKind::LastCopy, 3});
    // One k step: LoopCounterL as the anchor sees it is the loop's k step count.
    if (!counters_.empty() && plan_.mainLoopHeader != nullptr) {
        StinkyInstruction* header = nullptr;
        for (auto it = plan_.mainLoopHeader->begin(); it != plan_.mainLoopHeader->end(); ++it)
            if (auto* i = dyn_cast<StinkyInstruction>(it.getNodePtr()); i && !isPseudoInst(i)) {
                header = i;
                break;
            }
        const RegUnit unit{RegType::S, entryCounter_.value_or(0)};
        if (header != nullptr && entryCounter_ && readyAt(anchor_.at, unit) &&
            unwrittenBetween(anchor_.at, header, unit, {}, &mainLoop_, &cut_))
            varOneStep_ = addVar(Var{VarKind::OneStep});
        else
            log("one k step unusable: LoopCounterL not final at the anchor");
        // The single k step jump (RegionClonePass): s_cmp_lt/le LoopCounterL, plsinExit in front
        // of the main loop.
        for (BasicBlock& bb : func_) {
            if (mainLoop_.count(&bb) != 0 || layoutStart(&bb) >= plan_.mainLoopEnd) continue;
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst == nullptr) continue;
                const uint16_t op = inst->getUnifiedOpcode();
                if (op != GFX::s_cmp_lt_u32 && op != GFX::s_cmp_le_u32) continue;
                const auto& srcs = inst->getSrcRegs();
                if (srcs.size() == 2 && singleSgpr(srcs[0]) && singleSgpr(srcs[1]) &&
                    counters_.count(srcs[0].reg.idx) != 0 &&
                    static_cast<int>(srcs[1].reg.idx) == *tags_.exit)
                    singleStepJump_ = true;
            }
        }
    }
    log(std::string("variables: plsinExit ") + (varExit_ >= 0 ? "yes" : "no") + ", lastCopy " +
        (varLastCopy_ >= 0 ? "yes" : "no") + ", one k step " + (varOneStep_ >= 0 ? "yes" : "no") +
        ", single-step jump " + (singleStepJump_ ? "yes" : "no") + ", " +
        std::to_string(moves_.size()) + " SALU(s) to move");
}

/// SCC == 1 after \p def, as a condition at the anchor.
Cond Planner::compareCond(StinkyInstruction* def) {
    if (!isScalarCompare(*def)) return opaque(def);
    const auto& srcs = def->getSrcRegs();
    const uint16_t op = def->getUnifiedOpcode();
    const auto isSgpr = [](const StinkyRegister& r, std::optional<int> idx) {
        return idx && r.isRegister() && r.reg.type == RegType::S && r.reg.num <= 1 &&
               static_cast<int>(r.reg.idx) == *idx;
    };
    const bool readsCounter = std::any_of(srcs.begin(), srcs.end(), [&](const auto& r) {
        return r.isRegister() && r.reg.type == RegType::S && r.reg.num <= 1 &&
               counters_.count(r.reg.idx) != 0;
    });
    const BasicBlock* bb = def->getParent();
    if (readsCounter && mainLoop_.count(bb) == 0) {
        const bool zeroOther = srcs.size() == 2 &&
                               srcs[1].dataType == StinkyRegister::Type::LiteralInt &&
                               srcs[1].getLiteralInt() == 0;
        if (layoutStart(bb) >= plan_.mainLoopEnd && zeroOther &&
            (op == GFX::s_cmp_eq_u32 || op == GFX::s_cmp_lg_u32)) {
            // Past the loop LoopCounterL == 0 means the loop ran every k step: the ordinary path
            // (and, without the single-step jump, a one-step PLSIN tile too).
            if (varExit_ < 0) return opaque(def);
            Cond ordinary = Cond::Literal(varExit_, 0);
            if (!singleStepJump_) {
                if (varOneStep_ < 0) return opaque(def);
                ordinary = algebra_.orCond(ordinary, Cond::Literal(varOneStep_, 1));
            }
            return op == GFX::s_cmp_eq_u32 ? ordinary : algebra_.notCond(ordinary);
        }
        if (layoutStart(bb) < plan_.mainLoopEnd && srcs.size() == 2 &&
            isSgpr(srcs[1], tags_.exit) && (op == GFX::s_cmp_lt_u32 || op == GFX::s_cmp_le_u32) &&
            afterAnchor(def) && varExit_ >= 0 && varOneStep_ >= 0) {
            // The single-step jump: taken by a PLSIN tile with one k step. Without the one-step
            // variable (LoopCounterL still changes past the anchor) the compare is repeated.
            return algebra_.andCond(Cond::Literal(varExit_, 1), Cond::Literal(varOneStep_, 1));
        }
    }
    // plsinExit tested against 0 where it still holds its value at the anchor: the Exit variable.
    if (varExit_ >= 0 && srcs.size() == 2 && isSgpr(srcs[0], tags_.exit) &&
        srcs[1].dataType == StinkyRegister::Type::LiteralInt && srcs[1].getLiteralInt() == 0 &&
        (op == GFX::s_cmp_eq_u32 || op == GFX::s_cmp_lg_u32) &&
        (!afterAnchor(def) ||
         unwrittenBetween(anchor_.at, def, {RegType::S, static_cast<uint32_t>(*tags_.exit)},
                          {moves_.begin(), moves_.end()}, nullptr, &cut_))) {
        return Cond::Literal(varExit_, op == GFX::s_cmp_lg_u32 ? 1 : 0);
    }
    bool perWave = false;
    std::optional<Var> v = recompute(def, &perWave);
    if (perWave) return opaque(def, VarKind::PerWave);
    if (!v) return opaque(def);
    const int value = canonicalCompare(static_cast<GFX>(op), v->cmpSrcs).negate ? 0 : 1;
    int idx = -1;
    for (size_t i = 0; i < vars_.size() && idx < 0; ++i)
        if (vars_[i].kind == VarKind::Compare && vars_[i].key == v->key) idx = static_cast<int>(i);
    if (idx < 0) idx = addVar(std::move(*v));
    // x < plsinExit (unsigned) never holds off the PLSIN path (the single-step jump).
    if (op == GFX::s_cmp_lt_u32 && srcs.size() == 2 && isSgpr(srcs[1], tags_.exit) && varExit_ >= 0)
        return algebra_.andCond(Cond::Literal(varExit_, 1), Cond::Literal(idx, value));
    return Cond::Literal(idx, value);
}

/// A compare the anchor can repeat: \p def and the SALUs computing its operands past the anchor
/// (in its block, then up through single predecessors), when everything else they read is an
/// SGPR holding the same value at the anchor or a VGPR uniformVgprMov accepts. The SALUs write
/// scratch SGPRs there, so nothing they wrote here changes. \p perWave: the operands come from
/// the wave id instead (v_readfirstlane of vgprSerial).
std::optional<Var> Planner::recompute(StinkyInstruction* def, bool* perWave) {
    const auto reject = [&](const std::string& why) -> std::optional<Var> {
        const std::string c = comment(*def);
        log("cannot repeat " + mnemonic(*def) + (c.empty() ? "" : "(" + c + ")") +
            " at the anchor: " + why);
        return std::nullopt;
    };
    std::vector<const StinkyInstruction*> chain{def};  // backwards for now
    std::vector<RegUnit> live;
    bool ok = true;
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
    const bool defAfter = afterAnchor(def);
    BasicBlock* bb = def->getParent();
    std::unordered_set<BasicBlock*> seen{bb};
    for (IRBase* node = def->getPrev(); ok && defAfter && !live.empty();) {
        if (node == nullptr) {
            // Up into the immediate dominator (past the main loop: the first one outside it), when
            // the blocks between (a diamond, the main loop) write nothing the chain still reads;
            // not past the anchor's block.
            if (bb == anchor_.bb) break;
            BasicBlock* up = idom(bb);
            while (up != nullptr && mainLoop_.count(up) != 0) up = idom(up);
            if (up == nullptr || !seen.insert(up).second ||
                blocksBetween(anchor_.bb, up, nullptr, &cut_).empty())
                break;
            bool clean = true;
            for (BasicBlock* mid : blocksBetween(up, bb, nullptr, &cut_)) {
                if (mid == up || mid == bb) continue;
                clean = clean && mid != anchor_.bb;
                for (auto it = mid->begin(); clean && it != mid->end(); ++it)
                    if (auto* x = dyn_cast<StinkyInstruction>(it.getNodePtr());
                        x != nullptr && !isPseudoInst(x))
                        clean = !isCall(*x) &&
                                std::none_of(live.begin(), live.end(),
                                             [&](const RegUnit& u) { return writesUnit(*x, u); });
            }
            if (!clean) break;
            bb = up;
            node = bb->empty() ? nullptr : bb->rbegin().getNodePtr();
            continue;
        }
        auto* inst = dyn_cast<StinkyInstruction>(node);
        node = node->getPrev();
        if (inst == nullptr || isPseudoInst(inst)) continue;
        if (bb == anchor_.bb && !afterAnchor(inst)) break;
        if (std::none_of(live.begin(), live.end(),
                         [&](const RegUnit& u) { return writesUnit(*inst, u); }))
            continue;
        if (inst->getUnifiedOpcode() == GFX::v_readfirstlane_b32 && !inst->getSrcRegs().empty() &&
            inst->getSrcRegs()[0].getSymbolicName() == "vgprSerial") {
            *perWave = true;
            return std::nullopt;
        }
        if (uniformVgprMov(*inst) != nullptr) {
            // A VGPR one value for the whole kernel: read again at the anchor.
            if (chain.size() > kMaxRecomputeSalus) return reject("more than 12 SALUs");
            live.erase(std::remove_if(live.begin(), live.end(),
                                      [&](const RegUnit& u) { return writesUnit(*inst, u); }),
                       live.end());
            chain.push_back(inst);
            continue;
        }
        if (moves_.count(inst) != 0) {
            // Moves in front of the anchor: the value it leaves is there.
            live.erase(std::remove_if(live.begin(), live.end(),
                                      [&](const RegUnit& u) { return writesUnit(*inst, u); }),
                       live.end());
            continue;
        }
        // An SMEM load: the operand may be a kernel argument the prologue loads too (below).
        if (isSMemLoad(*inst)) break;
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
    // A compare operand an s_mov of a constant sets (and nothing else reads): the constant.
    std::vector<StinkyRegister> cmpSrcs = def->getSrcRegs();
    for (StinkyRegister& r : cmpSrcs) {
        if (r.dataType == StinkyRegister::Type::LiteralString)  // "0x0": an integer
            if (std::optional<int> value = parseIntLiteral(r.getLiteralString())) r = *value;
        if (!r.isRegister() || r.reg.type != RegType::S || r.reg.num != 1) continue;
        for (size_t i = chain.size() - 1; i-- > 0;) {
            const StinkyInstruction* mov = chain[i];
            if (!writesUnit(*mov, RegUnit{RegType::S, r.reg.idx})) continue;
            const bool constant = mov->getUnifiedOpcode() == GFX::s_mov_b32 &&
                                  mov->getSrcRegs().size() == 1 &&
                                  mov->getSrcRegs()[0].dataType == StinkyRegister::Type::LiteralInt;
            const bool readElsewhere = std::any_of(
                chain.begin() + static_cast<std::ptrdiff_t>(i) + 1, chain.end() - 1,
                [&](const StinkyInstruction* x) { return readsUnit(*x, {RegType::S, r.reg.idx}); });
            if (constant && !readElsewhere) {
                r = mov->getSrcRegs()[0];
                chain.erase(chain.begin() + static_cast<std::ptrdiff_t>(i));
            }
            break;
        }
    }
    const std::optional<ScratchMap> scratch = mapScratch(chain);
    if (!scratch) return reject("reads half of an SGPR pair it writes");
    std::unordered_set<const StinkyInstruction*> skip(moves_.begin(), moves_.end());
    skip.insert(chain.begin(), chain.end());
    std::vector<std::pair<uint32_t, int>> karg;
    std::vector<std::pair<uint32_t, int>> tload;
    bool kmWait = false;
    for (const RegUnit& u : live) {
        const std::string name = regTypeToString(u.first) + std::to_string(u.second);
        if (u == kSccUnit) return reject("reads SCC from before");
        const auto sameSgpr = [&](const auto& k) { return k.first == u.second; };
        if (std::any_of(karg.begin(), karg.end(), sameSgpr) ||
            std::any_of(tload.begin(), tload.end(), sameSgpr))
            continue;
        const bool movedHere =
            std::any_of(moves_.begin(), moves_.end(), [&](auto* g) { return writesUnit(*g, u); });
        // Rewritten past the anchor by a kernel argument load the prologue has done the same way:
        // the compare reads the prologue's SGPR. Only the compare itself may read it.
        const bool onlyCompareReads = std::none_of(
            chain.begin(), chain.end() - 1,
            [&](const StinkyInstruction* x) { return readsUnit(*x, u) || writesUnit(*x, u); });
        if (defAfter && u.first == RegType::S && !movedHere && onlyCompareReads &&
            !unwrittenBetween(anchor_.at, def, u, skip, nullptr, &cut_)) {
            if (std::optional<int> k = kernarg(def, u.second)) {
                karg.push_back({u.second, *k});
                continue;
            }
            // Not one the prologue loads: the tree loads it, and the test waits for it.
            if (std::optional<int> t = treeLoad(def, u.second)) {
                tload.push_back({u.second, *t});
                kmWait = true;
                continue;
            }
        }
        if (!movedHere && !(defAfter ? readyFor(def, u) : readyAt(anchor_.at, u))) {
            // Loaded by SMEM, with no wait behind on some path to the anchor: the compare past the
            // anchor reads the loaded value (unwritten in between, checked below), so the tree
            // waits for it.
            if (!defAfter || readiness(anchor_.at, u) != Readiness::AfterKmWait)
                return reject(name + " not ready");
            const std::string c = comment(*def);
            log(mnemonic(*def) + (c.empty() ? "" : "(" + c + ")") + ": " + name +
                " may still be loading at the anchor: the test waits (s_wait_kmcnt 0)");
            kmWait = true;
        }
        if (defAfter) {
            // Holds from the anchor to the chain's first read of it; later writes (scratch
            // reuse once the chain has read it) do not matter.
            StinkyInstruction* reader = def;
            for (const StinkyInstruction* x : chain)
                if (readsUnit(*x, u)) {
                    reader = const_cast<StinkyInstruction*>(x);
                    break;
                }
            if (!unwrittenBetween(anchor_.at, reader, u, skip, nullptr, &cut_))
                return reject(name + " rewritten");
        } else {
            // The compare ran in front of the anchor: its operands must still hold.
            auto* next = asInst(def->getNext());
            if (next != nullptr && next != anchor_.at && !unwrittenBetween(next, anchor_.at, u))
                return reject(name + " rewritten before the anchor");
        }
    }

    Var v{VarKind::Compare, 2, def};
    v.op = canonicalCompare(static_cast<GFX>(def->getUnifiedOpcode()), cmpSrcs).op;
    v.slice.assign(chain.begin(), chain.end() - 1);
    v.cmpSrcs = cmpSrcs;
    v.karg = karg;
    v.tload = tload;
    v.kmWait = kmWait;
    // Key: the chain with the values it writes numbered, the compare canonical; a kernel argument
    // by the prologue's load.
    std::unordered_map<uint32_t, int> defs;
    int n = 0;
    const auto operand = [&](const StinkyRegister& r) -> std::string {
        switch (r.dataType) {
            case StinkyRegister::Type::Register:
                if (auto it = defs.find(r.reg.idx); it != defs.end() && isSgprOrPair(r))
                    return "%" + std::to_string(it->second) +
                           (r.reg.num == 2 ? "," + std::to_string(defs.at(r.reg.idx + 1)) : "");
                if (r.reg.type == RegType::S && r.reg.num == 1) {
                    for (const auto& [sgpr, k] : karg)
                        if (sgpr == r.reg.idx) return "karg" + std::to_string(k);
                    for (const auto& [sgpr, t] : tload)
                        if (sgpr == r.reg.idx) return "tload" + std::to_string(t);
                }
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
        v.key += inst == def ? std::to_string(static_cast<int>(v.op)) : mnemonic(*inst);
        for (const StinkyRegister& r : inst == def ? cmpSrcs : inst->getSrcRegs())
            v.key += " " + operand(r);
        for (const StinkyRegister& r : inst->getDestRegs())
            if (isSgprOrPair(r))
                for (uint32_t k = 0; k < r.reg.num; ++k) defs[r.reg.idx + k] = n++;
        v.key += ';';
    }
    v.scratch = scratch->singles;
    v.pairs = scratch->pairs;
    return v;
}

/// `v_readfirstlane_b32 sX, vY` where vY holds one value for the whole kernel: its only writer,
/// `v_mov_b32 vY, <SGPR or constant>`, runs once (in no loop) in front of the anchor, and lane 0
/// is on there and at the anchor. The v_mov, else nullptr.
const StinkyInstruction* Planner::uniformVgprMov(const StinkyInstruction& inst) const {
    if (inst.getUnifiedOpcode() != GFX::v_readfirstlane_b32 || inst.getSrcRegs().empty())
        return nullptr;
    for (size_t i = 1; i < inst.getSrcRegs().size(); ++i)
        if (!isImplicitSrc(inst.getSrcRegs()[i], inst)) return nullptr;
    const StinkyRegister& v = inst.getSrcRegs()[0];
    if (!v.isRegister() || v.reg.type != RegType::V || v.reg.num != 1 || isPseudoReg(v))
        return nullptr;
    if (auto it = uniformVgpr_.find(v.reg.idx); it != uniformVgpr_.end()) return it->second;
    const StinkyInstruction*& out = uniformVgpr_[v.reg.idx];
    const auto no = [&](const std::string& why) -> const StinkyInstruction* {
        log("v" + std::to_string(v.reg.idx) + " is not one value for the kernel: " + why);
        return nullptr;
    };
    const RegUnit unit{RegType::V, v.reg.idx};
    StinkyInstruction* mov = nullptr;
    for (BasicBlock& bb : func_)
        for (auto it = bb.begin(); it != bb.end(); ++it) {
            auto* x = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (x == nullptr || isPseudoInst(x)) continue;
            if (isCall(*x)) return no("a call");
            if (writesUnit(*x, unit) && mov != nullptr) return no("written twice");
            if (writesUnit(*x, unit)) mov = x;
        }
    if (mov == nullptr) return no("never written");
    bool plain = mov->getUnifiedOpcode() == GFX::v_mov_b32 && !mov->getSrcRegs().empty() &&
                 mov->getDestRegs().size() == 1;
    for (size_t i = 1; plain && i < mov->getSrcRegs().size(); ++i)
        plain = isImplicitSrc(mov->getSrcRegs()[i], *mov);
    if (!plain) return no(mnemonic(*mov) + " writes it");
    const StinkyRegister& src = mov->getSrcRegs()[0];
    const bool scalar = src.isRegister() ? src.reg.type == RegType::S && !isPseudoReg(src)
                                         : src.dataType == StinkyRegister::Type::LiteralInt ||
                                               src.dataType == StinkyRegister::Type::LiteralDouble;
    BasicBlock* bb = mov->getParent();
    const bool before =
        bb == anchor_.bb ? comesBefore(mov, anchor_.at) : dominates(dom_, bb, anchor_.bb);
    const bool once =
        std::none_of(loops_.begin(), loops_.end(), [&](const Loop& l) { return l.contains(bb); });
    if (!scalar) return no("v_mov_b32 of a VGPR or a hardware register");
    if (!before) return no("written past the anchor");
    if (!once) return no("written in a loop");
    std::string why;
    const auto isNamed = [&](const std::string& label) { return named(label); };
    if (!lane0On(mov, isNamed, &why)) return no("lane 0 may be off at its v_mov_b32 (" + why + ")");
    if (!lane0On(anchor_.at, isNamed, &why))
        return no("lane 0 may be off at the anchor (" + why + ")");
    out = mov;
    return out;
}

Cond Planner::opaque(const StinkyInstruction* key, VarKind kind) {
    for (size_t i = 0; i < vars_.size(); ++i)
        if (vars_[i].kind == kind && vars_[i].compare == key)
            return Cond::Literal(static_cast<int>(i), 1);
    return Cond::Literal(addVar(Var{kind, 2, key}), 1);
}

bool Planner::hasOpaque(const Cond& c) const {
    for (const Cube& cube : c.cubes)
        for (const Lit& l : cube)
            if (vars_.at(l.var).kind == VarKind::Opaque) return true;
    return false;
}

/// Opaque and per-wave literals dropped: the branch counts both ways.
Cond Planner::dropOpaque(const Cond& c) const {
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

void Planner::noteUse(const Cond& c, const BasicBlock* from) {
    for (const Cube& cube : c.cubes)
        for (const Lit& l : cube) uses_.push_back({l.var, from});
}

Cond Planner::edgeCond(BasicBlock* from, BasicBlock* to) {
    if (from->getSuccessors().size() == 1) return Cond::True();
    // The block's conditional branch: the last one in it (an s_branch, and SALUs that restore
    // SCC for the fall-through, may follow it).
    StinkyInstruction* term = nullptr;
    for (auto it = from->rbegin(); it != from->rend() && term == nullptr; ++it)
        if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            inst && !isPseudoInst(inst) && isConditionalBranch(*inst))
            term = inst;
    if (term == nullptr || from->getSuccessors().size() != 2) return Cond::Unknown();
    if (from->getSuccessors()[0] == from->getSuccessors()[1]) return Cond::True();
    const std::string target = getBranchTarget(*term);
    BasicBlock* taken = nullptr;
    for (BasicBlock* s : from->getSuccessors())
        if (s->getLabel() == target) taken = s;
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
            if (preds.size() != 1 || in == anchor_.bb) break;
            in = *preds.begin();
            if (mainLoop_.count(in) != 0 || !seen.insert(in).second) break;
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

void Planner::computeReach() {
    // Blocks reachable from the anchor, reverse post order (a tile that did not run the anchor
    // runs no path head prefetch: what reaches a block around it does not count; a loop holding the
    // anchor ends at its back edge, where the next trip's path head prefetch takes over).
    {
        std::unordered_set<const BasicBlock*> seen{anchor_.bb};
        std::vector<std::pair<BasicBlock*, size_t>> stack{{anchor_.bb, 0}};
        std::vector<BasicBlock*> post;
        while (!stack.empty()) {
            auto& [bb, i] = stack.back();
            if (i < bb->getSuccessors().size()) {
                BasicBlock* s = bb->getSuccessors()[i++];
                if (!isCut(&cut_, bb, s) && seen.insert(s).second) stack.push_back({s, 0});
                continue;
            }
            post.push_back(bb);
            stack.pop_back();
        }
        region_.assign(post.rbegin(), post.rend());
    }
    std::unordered_map<const BasicBlock*, size_t> rpo;
    for (size_t i = 0; i < region_.size(); ++i) rpo[region_[i]] = i;

    // Main loop exits: the i-th (layout order) reaches the block of loop copy i + 1 (mod the exit
    // count), i.e. lastCopy == (i + 1) % m. One exit, or all exits into one block, needs no
    // condition: the loop ends, and every way out lands there.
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
    const bool oneTarget = std::all_of(exits.begin(), exits.end(), [&](const auto& e) {
        return e.second == exits.front().second;
    });
    for (int i = 0; i < m; ++i) {
        Cond c = Cond::True();
        if (m > 1 && !oneTarget)
            c = varLastCopy_ >= 0 && m == domains_.at(varLastCopy_)
                    ? Cond::Literal(varLastCopy_, (i + 1) % m)
                    : Cond::Unknown();
        noteUse(c, exits[i].first);
        loopExits_[{exits[i].first, exits[i].second}] = c;
    }
    // Other loops past the anchor with a single exit: it is always taken in the end.
    std::set<std::pair<const BasicBlock*, const BasicBlock*>> singleExit;
    for (const Loop& loop : loops_) {
        if (loop.headerBB == plan_.mainLoopHeader || loop.contains(anchor_.bb)) continue;
        std::vector<std::pair<const BasicBlock*, const BasicBlock*>> out;
        for (BasicBlock* b : loop.bodyBBs)
            for (BasicBlock* s : b->getSuccessors())
                if (!loop.contains(s)) out.push_back({b, s});
        if (out.size() == 1) singleExit.insert(out[0]);
    }

    reach_[anchor_.bb] = Cond::True();
    for (BasicBlock* b : region_) {
        if (b == anchor_.bb) continue;
        if (mainLoop_.count(b) != 0 && b != plan_.mainLoopHeader) {
            auto h = reach_.find(plan_.mainLoopHeader);
            if (h != reach_.end()) reach_[b] = h->second;
            continue;
        }
        Cond acc;  // false
        bool any = false;
        for (BasicBlock* p : b->getPredecessors()) {
            auto pi = rpo.find(p);
            if (pi == rpo.end() || pi->second >= rpo.at(b)) continue;  // outside, or back edge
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
                noteUse(e, p);
                edgeConds_[{p, b}] = e;
            }
            acc = algebra_.orCond(acc, algebra_.andCond(r->second, e));
            any = true;
        }
        if (any) reach_[b] = acc;
    }
    if (dbg_ != nullptr)
        for (BasicBlock* b : region_)
            if (auto r = reach_.find(b); r != reach_.end() && mainLoop_.count(b) == 0)
                *dbg_ << "[SwPrefetchPathHead] reach " << b->getLabel() << ": "
                      << condString(r->second) << "\n";
}

int64_t Planner::lines(int node, int64_t end) const {
    const NodeHeads& h = heads_.at(static_cast<size_t>(node));
    return (end - h.lineStart + kLineBytes - 1) / kLineBytes;
}

/// For each path-head node: its blocks in the head (H bytes from its first line) with their
/// conditions. A block whose condition holds an unknown, or an entry depending on an opaque
/// branch, leaves the node to its entry burst.
void Planner::collectHeads() {
    std::unordered_map<const BasicBlock*, int64_t> start;
    for (BasicBlock& b : func_) start[&b] = layoutStart(&b);
    for (size_t i = 0; i < plan_.nodes.size(); ++i) {
        const SwPrefetchNode& node = plan_.nodes[i];
        NodeHeads h;
        h.idx = static_cast<int>(i);
        h.lineStart = node.start / kLineBytes * kLineBytes;
        h.headEnd =
            std::min(node.end, h.lineStart + (node.hasWmma ? kSwPrefetchPathHeadBytes
                                                           : kSwPrefetchPathHeadBytesNoWmma));
        if (node.end <= node.start) continue;  // empty
        bool unknown = false;
        for (BasicBlock& b : func_) {
            const int64_t s = start.at(&b);
            if (s < node.start || s >= h.headEnd) continue;
            auto rb = reach_.find(&b);
            if (rb == reach_.end() || rb->second.isFalse()) continue;
            if (rb->second.unknown || (&b == node.entry && hasOpaque(rb->second))) {
                unknown = true;
                break;
            }
            h.blocks.push_back(
                {dropOpaque(rb->second), Head{std::min(layoutEnd(&b), h.headEnd), &b}});
        }
        if (unknown) {
            log("node " + node.entry->getLabel() + ": reached under a branch the anchor cannot " +
                "evaluate, node entry burst only");
            continue;
        }
        if (h.blocks.empty()) continue;  // not reached from the anchor
        heads_.push_back(std::move(h));
    }
}

/// Per node index into heads_: the head the tile may run, for the variables \p a leaves open
/// either way.
std::map<int, Head> Planner::content(const Assignment& a) const {
    std::map<int, Head> out;
    for (size_t n = 0; n < heads_.size(); ++n)
        for (const auto& [cond, head] : heads_[n].blocks) {
            if (!satisfiable(cond, a)) continue;
            auto it = out.find(static_cast<int>(n));
            if (it == out.end() || head.end > it->second.end) out[static_cast<int>(n)] = head;
        }
    return out;
}

std::vector<PfDesc> Planner::descs(const std::map<int, Head>& c) const {
    std::vector<PfDesc> out;
    for (const auto& [n, head] : c) {
        const int64_t l = lines(n, head.end);
        if (l <= kLinesPerPrefetch) {
            out.push_back({n, 0, head.until});
            continue;
        }
        out.push_back({n, 0, nullptr});
        out.push_back({n, 1, head.until});
    }
    return out;
}

/// Split order: plsinExit, then the program order of the first branch using each variable among
/// the blocks the tiles of \p a can still run.
std::vector<int> Planner::splitOrder(const Assignment& a) const {
    std::map<int, int64_t> first;
    for (int v : splittable_)
        if (a.at(v) < 0)
            first[v] = vars_.at(v).kind == VarKind::Exit ? -1 : std::numeric_limits<int64_t>::max();
    for (const auto& [v, from] : uses_) {
        auto it = first.find(v);
        auto r = reach_.find(from);
        if (it != first.end() && r != reach_.end() && satisfiable(r->second, a))
            it->second = std::min(it->second, layoutStart(from));
    }
    std::vector<int> order;
    order.reserve(first.size());
    for (const auto& [v, byte] : first) order.push_back(v);
    std::stable_sort(order.begin(), order.end(),
                     [&](int x, int y) { return first.at(x) < first.at(y); });
    return order;
}

std::unique_ptr<TreeNode> Planner::build(const Assignment& a, size_t& leaves) {
    auto t = std::make_unique<TreeNode>();
    t->assign = a;
    for (int v : splitOrder(a)) {
        std::vector<std::map<int, Head>> per;
        for (int c = 0; c < vars_.at(v).domain; ++c) {
            Assignment b = a;
            b[v] = c;
            per.push_back(content(b));
        }
        // Material: some node's head (0 lines where it does not run) differs by kSplitMinLines.
        bool material = false;
        for (size_t n = 0; n < heads_.size() && !material; ++n) {
            int64_t lo = std::numeric_limits<int64_t>::max();
            int64_t hi = 0;
            for (const auto& c : per) {
                auto it = c.find(static_cast<int>(n));
                const int64_t l = it == c.end() ? 0 : lines(static_cast<int>(n), it->second.end);
                lo = std::min(lo, l);
                hi = std::max(hi, l);
            }
            material = hi - lo >= kSplitMinLines;
        }
        if (!material) continue;
        t->var = v;
        for (int c = 0; c < vars_.at(v).domain; ++c) {
            Assignment b = a;
            b[v] = c;
            t->kids.push_back(build(b, leaves));
        }
        return t;
    }
    t->leaf = descs(content(a));
    ++leaves;
    return t;
}

/// common = what every leaf below fetches.
void Planner::hoist(TreeNode& t) {
    if (t.var < 0) {
        t.common = t.leaf;
        std::sort(t.common.begin(), t.common.end());
        return;
    }
    for (auto& k : t.kids) hoist(*k);
    t.common = t.kids.front()->common;
    for (auto& k : t.kids) {
        std::vector<PfDesc> both;
        std::set_intersection(t.common.begin(), t.common.end(), k->common.begin(), k->common.end(),
                              std::back_inserter(both));
        t.common = std::move(both);
    }
}

/// Emitted shape of \p t: its own prefetches (common minus what \p above fetched), then its split.
/// Equal shapes are emitted once.
int Planner::intern(TreeNode& t, const std::vector<PfDesc>& above) {
    DagSeq seq;
    std::set_difference(t.common.begin(), t.common.end(), above.begin(), above.end(),
                        std::back_inserter(seq.pfs));
    std::ostringstream key;
    for (const PfDesc& d : seq.pfs) key << d.node << "." << d.part << "." << d.until << ";";
    if (t.var >= 0) {
        DagSplit split{t.var, {}};
        std::ostringstream sk;
        sk << t.var << ":";
        for (auto& k : t.kids) {
            split.seqByValue.push_back(intern(*k, t.common));
            sk << split.seqByValue.back() << ",";
        }
        auto [it, inserted] = splitKeys_.insert({sk.str(), static_cast<int>(splits_.size())});
        if (inserted) splits_.push_back(std::move(split));
        seq.split = it->second;
        key << "|" << seq.split;
    }
    auto [it, inserted] = seqKeys_.insert({key.str(), static_cast<int>(seqs_.size())});
    if (inserted) seqs_.push_back(std::move(seq));
    t.seq = it->second;
    return t.seq;
}

/// Scratch SGPRs for the repeated SALUs: dead at the anchor, not read by any compare or moved SALU,
/// not written by the moved SALUs, and not touched by any non-SALU (a memory instruction in an open
/// replay group may still read it; a VALU or SMEM write would need a wait). Past the kernel's SGPRs
/// when it has too few free, up to kMaxSgprs.
bool Planner::allocateScratch() {
    unsigned singles = 0;
    unsigned pairs = 0;
    for (const DagSplit& s : splits_) {
        singles = std::max(singles, vars_.at(s.var).scratch);
        pairs = std::max(pairs, vars_.at(s.var).pairs);
        for (const auto& [sgpr, k] : vars_.at(s.var).karg)
            kargs_.at(static_cast<size_t>(k)).used = true;
    }
    const bool copies = std::any_of(kargs_.begin(), kargs_.end(),
                                    [](const KernargCopy& k) { return k.used && k.needCopy; });
    const std::set<int> loads = treeLoadsUsed();
    for (int t : loads) tloads_.at(static_cast<size_t>(t)).used = true;
    if (singles == 0 && pairs == 0 && !copies && loads.empty()) return true;
    std::unordered_set<uint32_t> reserved;
    const auto reserve = [&](const RegUnit& u) {
        if (u.first == RegType::S) reserved.insert(u.second);
    };
    for (const Var& v : vars_) {
        if (v.compare != nullptr) forEachUnit(v.compare->getSrcRegs(), reserve);
        for (const StinkyInstruction* s : v.slice) forEachUnit(s->getSrcRegs(), reserve);
    }
    for (const StinkyInstruction* g : moves_) {
        forEachUnit(g->getDestRegs(), reserve);
        forEachUnit(g->getSrcRegs(), reserve);
    }
    if (sccLate_ != nullptr) {
        forEachUnit(sccLate_->getSrcRegs(), reserve);
        forEachUnit(sccLate_->getDestRegs(), reserve);
    }
    if (tags_.exit) reserved.insert(static_cast<uint32_t>(*tags_.exit));
    reserved.insert(counters_.begin(), counters_.end());
    for (const KernargCopy& k : kargs_)
        if (k.used) reserved.insert(k.sgpr);
    for (const TreeLoad& l : tloads_) {
        if (!l.used) continue;
        forEachUnit({l.base}, reserve);
        if (!l.pick) continue;
        forEachUnit(l.pick->compare->getSrcRegs(), reserve);
        for (const StinkyInstruction* s : l.pick->slice) forEachUnit(s->getSrcRegs(), reserve);
    }
    for (BasicBlock& b : func_)
        for (auto it = b.begin(); it != b.end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr || isPseudoInst(inst) || isScalarALU(*inst) || isBranch(*inst))
                continue;
            forEachUnit(inst->getSrcRegs(), reserve);
            forEachUnit(inst->getDestRegs(), reserve);
        }
    const uint32_t used = highestRegisterCount(func_, RegType::S);
    // A kernel argument copy: an SGPR dead behind its wait and unwritten from there to the anchor
    // (so dead past the tree too). From the kernel's top SGPR down (scratch takes the low ones),
    // then past it.
    std::vector<uint32_t> order;
    for (uint32_t idx = std::min(used, kMaxSgprs); idx-- > 0;) order.push_back(idx);
    for (uint32_t idx = used; idx < kMaxSgprs; ++idx) order.push_back(idx);
    std::unordered_set<uint32_t> copyRegs;
    for (KernargCopy& k : kargs_) {
        if (!k.used || !k.needCopy) continue;
        for (uint32_t idx : order) {
            if (k.copy) break;
            if (reserved.count(idx) != 0 || copyRegs.count(idx) != 0) continue;
            const RegUnit u{RegType::S, idx};
            if (idx < used &&
                (isUnitLiveFrom(k.wait->getParent(), std::next(IRList::iterator(k.wait)), u) ||
                 !unwrittenBetween(k.wait, anchor_.at, u)))
                continue;
            k.copy = idx;
            copyRegs.insert(idx);
        }
        if (!k.copy) {
            log("no free SGPR to keep kernel argument " + k.what);
            return false;
        }
        log("kernel argument " + k.what + ": s" + std::to_string(k.sgpr) + " kept in s" +
            std::to_string(*k.copy));
    }
    std::vector<bool> free(kMaxSgprs, false);
    for (uint32_t idx = 0; idx < kMaxSgprs; ++idx)
        free[idx] = copyRegs.count(idx) == 0 &&
                    (idx >= used || (reserved.count(idx) == 0 &&
                                     !isUnitLiveFrom(anchor_.bb, IRList::iterator(anchor_.at),
                                                     RegUnit{RegType::S, idx})));
    // A tree load's SGPRs (the value, the picked offset): free at the anchor, and apart from the
    // compares' scratch, as the loads run once in front of the first split.
    std::vector<uint32_t> loadRegs;
    const auto take = [&]() -> std::optional<uint32_t> {
        for (uint32_t idx = 0; idx < kMaxSgprs; ++idx)
            if (free[idx]) {
                free[idx] = false;
                loadRegs.push_back(idx);
                return idx;
            }
        return std::nullopt;
    };
    for (TreeLoad& l : tloads_) {
        if (!l.used) continue;
        const std::optional<uint32_t> reg = take();
        const std::optional<uint32_t> off = l.pick ? take() : reg;
        if (!reg || !off) {
            log("no free SGPR to load kernel argument " + l.what);
            return false;
        }
        l.reg = *reg;
        l.offReg = *off;
        log("kernel argument " + l.what + ": the tree loads it into s" + std::to_string(l.reg));
    }
    for (uint32_t idx = 0; idx + 1 < kMaxSgprs && scratchPair_.size() < pairs; idx += 2)
        if (free[idx] && free[idx + 1]) {
            scratchPair_.push_back(idx);
            free[idx] = free[idx + 1] = false;
        }
    for (uint32_t idx = 0; idx < kMaxSgprs && scratch_.size() < singles; ++idx)
        if (free[idx]) scratch_.push_back(idx);
    if (scratch_.size() < singles || scratchPair_.size() < pairs) {
        log("no free SGPR for the repeated compares");
        return false;
    }
    uint32_t top = 0;
    for (uint32_t idx : scratch_) top = std::max(top, idx + 1);
    for (uint32_t idx : scratchPair_) top = std::max(top, idx + 2);
    for (uint32_t idx : copyRegs) top = std::max(top, idx + 1);
    for (uint32_t idx : loadRegs) top = std::max(top, idx + 1);
    if (top > used)
        log("scratch: " + std::to_string(top - used) + " SGPR(s) past the kernel's " +
            std::to_string(used));
    return true;
}

std::string Planner::varName(int idx) const {
    const Var& v = vars_.at(static_cast<size_t>(idx));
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
            const std::string c = comment(*v.compare);
            if (!c.empty()) s += "(" + c + ")";
            return s;
        }
    }
    return "?";
}

std::string Planner::condString(const Cond& c) const {
    if (c.isFalse()) return "false";
    std::string out;
    for (const Cube& cube : c.cubes) {
        if (!out.empty()) out += " | ";
        if (cube.empty()) out += "true";
        for (size_t i = 0; i < cube.size(); ++i) {
            if (i) out += '&';
            out += varName(cube[i].var) + "=" + std::to_string(cube[i].val);
        }
    }
    if (c.unknown) out += (out.empty() ? "" : " | ") + std::string("?");
    return out;
}

bool Planner::buildTree() {
    seqs_.clear();
    splits_.clear();
    seqKeys_.clear();
    splitKeys_.clear();
    size_t leaves = 0;
    tree_ = build(Assignment(vars_.size(), -1), leaves);
    if (leaves > kMaxLeaves) {
        log("decision tree has " + std::to_string(leaves) + " leaves (more than " +
            std::to_string(kMaxLeaves) + "): no path head prefetch");
        return false;
    }
    hoist(*tree_);
    intern(*tree_, {});
    return true;
}

/// Some instruction's text operand names \p label (a branch target, a jump offset expression).
bool Planner::named(const std::string& label) const {
    if (texts_.empty())
        for (BasicBlock& b : func_)
            for (auto it = b.begin(); it != b.end(); ++it)
                if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()))
                    for (const StinkyRegister& r : inst->getSrcRegs())
                        if (r.dataType == StinkyRegister::Type::LiteralString)
                            texts_.push_back(r.getLiteralString());
    const auto word = [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
    };
    for (const std::string& t : texts_)
        for (size_t at = t.find(label); at != std::string::npos; at = t.find(label, at + 1))
            if ((at == 0 || !word(t[at - 1])) &&
                (at + label.size() == t.size() || !word(t[at + label.size()])))
                return true;
    return false;
}

/// The instructions writing \p unit whose value reaches \p at; \p fromEntry: the kernel entry
/// reaches it with \p unit unwritten; \p orphan: so does a block with no predecessor that is not
/// the entry and that some instruction names (a computed jump may reach it). A block no
/// instruction names and nothing falls into never runs.
std::vector<StinkyInstruction*> Planner::reachingDefs(StinkyInstruction* at, const RegUnit& unit,
                                                      bool& fromEntry,
                                                      const BasicBlock** orphan) const {
    fromEntry = false;
    *orphan = nullptr;
    const auto lastWriter = [&](IRBase* node) -> StinkyInstruction* {
        for (; node != nullptr; node = node->getPrev())
            if (auto* inst = dyn_cast<StinkyInstruction>(node);
                inst && !isPseudoInst(inst) && writesUnit(*inst, unit))
                return inst;
        return nullptr;
    };
    if (StinkyInstruction* d = lastWriter(at->getPrev())) return {d};
    std::vector<StinkyInstruction*> out;
    std::vector<BasicBlock*> work;
    const auto up = [&](BasicBlock* bb) {
        if (bb->getPredecessors().empty()) {
            if (bb == &*func_.begin())
                fromEntry = true;
            else if (named(bb->getLabel()))
                *orphan = bb;
        }
        for (BasicBlock* p : bb->getPredecessors()) work.push_back(p);
    };
    up(at->getParent());
    std::unordered_set<BasicBlock*> seen;
    while (!work.empty()) {
        BasicBlock* bb = work.back();
        work.pop_back();
        if (!seen.insert(bb).second) continue;
        if (StinkyInstruction* d = lastWriter(bb->empty() ? nullptr : bb->rbegin().getNodePtr()))
            out.push_back(d);
        else
            up(bb);
    }
    return out;
}

/// Every wave of a launch reads the same value at each of \p uses (instruction, unit) and gets
/// the same from each of \p defs: all of it comes from SALUs and SMEM loads on constants and the
/// kernel argument pointer, never from a VGPR, a hardware register or a workgroup id (ttmp).
/// Data only: a value a branch on the workgroup picks (the GEMM a grouped GEMM workgroup finds,
/// so its kernel arguments, beta and activationType) counts as the launch's; a grouped GEMM whose
/// GEMMs differ there is rare, and its waves fetch more than the budget assumed.
bool Planner::launchUniform(std::vector<std::pair<StinkyInstruction*, RegUnit>> uses,
                            std::vector<StinkyInstruction*> defs, std::string& why) const {
    std::set<std::pair<const StinkyInstruction*, RegUnit>> seenUse;
    std::unordered_set<const StinkyInstruction*> seenDef;
    const auto no = [&](const StinkyInstruction* inst, const std::string& what) {
        const std::string c = inst ? comment(*inst) : "";
        why = (inst ? mnemonic(*inst) + (c.empty() ? "" : "(" + c + ")") + " " : "") + what;
        return false;
    };
    for (;;) {
        while (!defs.empty()) {
            StinkyInstruction* d = defs.back();
            defs.pop_back();
            if (!seenDef.insert(d).second) continue;
            if (const StinkyInstruction* mov = uniformVgprMov(*d)) {
                // The v_mov's source, as it reads it.
                const StinkyRegister& src = mov->getSrcRegs()[0];
                if (src.isRegister())
                    forEachUnit({src}, [&](const RegUnit& u) {
                        uses.push_back({const_cast<StinkyInstruction*>(mov), u});
                    });
                continue;
            }
            if (!isScalarALU(*d) && !isSMemLoad(*d)) return no(d, "is not a SALU or an SMEM load");
            if (d->is(InstFlag::IF_ImplicitReadSCC)) uses.push_back({d, kSccUnit});
            for (const StinkyRegister& r : d->getSrcRegs()) {
                switch (r.dataType) {
                    case StinkyRegister::Type::Register:
                        if (r.reg.type == RegType::SCC) {
                            uses.push_back({d, kSccUnit});
                            break;
                        }
                        if (r.reg.type != RegType::S || isPseudoReg(r))
                            return no(d, "reads " + regTypeToString(r.reg.type));
                        forEachUnit({r}, [&](const RegUnit& u) { uses.push_back({d, u}); });
                        break;
                    case StinkyRegister::Type::LiteralInt:
                    case StinkyRegister::Type::LiteralDouble:
                        break;
                    case StinkyRegister::Type::LiteralString: {
                        const std::string& text = r.getLiteralString();
                        if (!isIntegerText(text) && text != "null" && text != "off")
                            return no(d, "reads " + text);
                        break;
                    }
                    default:
                        return no(d, "reads a hardware register");
                }
            }
        }
        if (uses.empty()) return true;
        const auto [at, u] = uses.back();
        uses.pop_back();
        if (!seenUse.insert({at, u}).second) continue;
        if (u.first != RegType::S && u != kSccUnit) return no(nullptr, "reads a non-SGPR");
        bool fromEntry = false;
        const BasicBlock* orphan = nullptr;
        for (StinkyInstruction* d : reachingDefs(at, u, fromEntry, &orphan)) defs.push_back(d);
        const std::string reg = regTypeToString(u.first) + std::to_string(u.second);
        if (orphan != nullptr)
            return no(at, "reads " + reg + " that reaches " + orphan->getLabel() +
                              ", which has no predecessor");
        // Live into the kernel: the user SGPRs (kernarg pointer s[0:1], preloaded kernargs) hold
        // the launch's values, the system SGPRs past them (workgroup ids) do not. With the
        // descriptor known, an SGPR the dispatch never fills is never read on a path the kernel
        // runs: that path (e.g. one ArgType's preload into another ArgType's code) adds nothing.
        if (fromEntry && userSgprsKnown_ && u.first == RegType::S &&
            u.second >= userSgprs_ + kMaxSystemSgprs)
            fromEntry = false;
        if (fromEntry && !(u.first == RegType::S && u.second < userSgprs_))
            return no(at, "reads " + reg + " live into the kernel (" + std::to_string(userSgprs_) +
                              " user SGPRs)");
    }
}

bool Planner::launchUniformVar(int var, std::string& why) const {
    const Var& v = vars_.at(static_cast<size_t>(var));
    switch (v.kind) {
        case VarKind::Exit:
            return launchUniform(
                {{loopExitCompare_, RegUnit{RegType::S, static_cast<uint32_t>(*tags_.exit)}}}, {},
                why);
        case VarKind::LastCopy:
            return launchUniform({}, {lastCopyDef_}, why);
        case VarKind::OneStep:
            for (auto it = plan_.mainLoopHeader->begin(); it != plan_.mainLoopHeader->end(); ++it)
                if (auto* i = dyn_cast<StinkyInstruction>(it.getNodePtr()); i && !isPseudoInst(i))
                    return launchUniform({{i, RegUnit{RegType::S, *entryCounter_}}}, {}, why);
            return false;
        case VarKind::Compare:
            return launchUniform({}, {const_cast<StinkyInstruction*>(v.compare)}, why);
        case VarKind::Opaque:
        case VarKind::PerWave:
            return false;
    }
    return false;
}

/// The instructions writing \p unit whose value reaches \p use from the anchor, along edges whose
/// conditions (so far computed) agree with the one \p use's block is reached under; paths from a
/// block the anchor does not reach do not count. False when a path gets back to the anchor's block
/// or into the main loop.
bool Planner::reachingDefsPastAnchor(StinkyInstruction* use, const RegUnit& unit,
                                     std::vector<StinkyInstruction*>& out) const {
    out.clear();
    const auto lastWriter = [&](IRBase* node) -> StinkyInstruction* {
        for (; node != nullptr; node = node->getPrev())
            if (auto* inst = dyn_cast<StinkyInstruction>(node);
                inst && !isPseudoInst(inst) && writesUnit(*inst, unit))
                return inst;
        return nullptr;
    };
    if (StinkyInstruction* d = lastWriter(use->getPrev())) {
        out.push_back(d);
        return true;
    }
    const auto r = reach_.find(use->getParent());
    const Cond target = r != reach_.end() ? r->second : Cond::True();
    std::vector<BasicBlock*> work;
    const auto up = [&](BasicBlock* bb) {
        for (BasicBlock* p : bb->getPredecessors()) {
            if (isCut(&cut_, p, bb)) continue;
            // A block the anchor does not reach (a jump from in front of the anchor): a tile coming
            // that way runs no path head prefetch, what it holds does not count.
            const auto rp = reach_.find(p);
            if (rp == reach_.end()) continue;
            const auto e = edgeConds_.find({p, bb});
            if (e != edgeConds_.end() &&
                algebra_.andCond(algebra_.andCond(rp->second, e->second), target).isFalse())
                continue;  // no tile reaching use takes this edge
            work.push_back(p);
        }
    };
    up(use->getParent());
    std::unordered_set<BasicBlock*> seen;
    while (!work.empty()) {
        BasicBlock* bb = work.back();
        work.pop_back();
        if (!seen.insert(bb).second) continue;
        if (bb == anchor_.bb || mainLoop_.count(bb) != 0) return false;
        if (StinkyInstruction* d = lastWriter(bb->empty() ? nullptr : bb->rbegin().getNodePtr()))
            out.push_back(d);
        else
            up(bb);
    }
    return !out.empty();
}

/// \p ra as \p a reads it and \p rb as \p b reads it hold the same value (\p a runs first): equal
/// constants, an SGPR nothing writes from \p a to \p b, or (single SGPRs, \p depth more levels)
/// one writer each, computing the same from the same.
bool Planner::sameValue(StinkyInstruction* a, const StinkyRegister& ra, StinkyInstruction* b,
                        const StinkyRegister& rb, int depth) const {
    const auto literal = [](const StinkyRegister& r) -> std::optional<int64_t> {
        if (r.dataType == StinkyRegister::Type::LiteralInt) return r.getLiteralInt();
        if (r.dataType == StinkyRegister::Type::LiteralString)
            if (std::optional<int> v = parseIntLiteral(r.getLiteralString())) return *v;
        return std::nullopt;
    };
    if (std::optional<int64_t> x = literal(ra)) {
        const std::optional<int64_t> y = literal(rb);
        return y && *x == *y;
    }
    if (literal(rb)) return false;
    if (!ra.isRegister() || !rb.isRegister() || ra.reg.type != RegType::S ||
        rb.reg.type != RegType::S || ra.reg.num != rb.reg.num || isPseudoReg(ra) || isPseudoReg(rb))
        return false;
    if (ra.reg.idx == rb.reg.idx) {
        bool clean = true;
        forEachUnit({ra}, [&](const RegUnit& u) { clean = clean && unwrittenBetween(a, b, u); });
        if (clean) return true;
    }
    if (depth <= 0 || ra.reg.num != 1) return false;
    bool fromEntry = false;
    const BasicBlock* orphan = nullptr;
    const std::vector<StinkyInstruction*> da =
        reachingDefs(a, RegUnit{RegType::S, ra.reg.idx}, fromEntry, &orphan);
    if (fromEntry || orphan != nullptr || da.size() != 1) return false;
    const std::vector<StinkyInstruction*> db =
        reachingDefs(b, RegUnit{RegType::S, rb.reg.idx}, fromEntry, &orphan);
    if (fromEntry || orphan != nullptr || db.size() != 1) return false;
    return sameCompute(da[0], db[0], depth - 1);
}

/// SALUs \p a and \p b compute the same: same opcode, same values read (sameValue).
bool Planner::sameCompute(StinkyInstruction* a, StinkyInstruction* b, int depth) const {
    if (!isScalarALU(*a) || a->getUnifiedOpcode() != b->getUnifiedOpcode() ||
        a->is(InstFlag::IF_ImplicitReadSCC))
        return false;
    const auto& sa = a->getSrcRegs();
    const auto& sb = b->getSrcRegs();
    if (sa.size() != sb.size()) return false;
    for (size_t i = 0; i < sa.size(); ++i)
        if (!sameValue(a, sa[i], b, sb[i], depth)) return false;
    return true;
}

/// `s_load_b32 sN, s[base], offset...` writing one SGPR.
bool isLoadB32(const StinkyInstruction& inst) {
    if (inst.getUnifiedOpcode() != GFX::s_load_b32 || inst.getSrcRegs().empty()) return false;
    int dests = 0;
    for (const StinkyRegister& d : inst.getDestRegs())
        if (d.isRegister() && d.reg.type == RegType::S && d.reg.num == 1) ++dests;
    return dests == 1 && inst.getDestRegs().size() == 1;
}

std::string loadOffset(const StinkyInstruction& inst) {
    const auto& s = inst.getSrcRegs();
    if (s.size() < 2) return "0";
    if (s[1].dataType == StinkyRegister::Type::LiteralInt)
        return std::to_string(s[1].getLiteralInt());
    if (s[1].dataType == StinkyRegister::Type::LiteralString) return s[1].getLiteralString();
    return "?";
}

/// The constant offset of an SMEM load (0 when it has none), -1 when not a constant.
int64_t loadOffsetValue(const StinkyInstruction& inst) {
    const auto& s = inst.getSrcRegs();
    if (s.size() < 2) return 0;
    if (s[1].dataType == StinkyRegister::Type::LiteralInt) return s[1].getLiteralInt();
    if (s[1].dataType == StinkyRegister::Type::LiteralString)
        return parseIntLiteral(s[1].getLiteralString()).value_or(-1);
    return -1;
}

/// The conditional branch (s_cbranch_scc0/1, SCC written in its block) one arm of which alone
/// leads to \p bb, through blocks with one predecessor and one successor.
std::optional<Arm> armOf(BasicBlock* bb) {
    std::unordered_set<BasicBlock*> seen;
    for (BasicBlock* b = bb; seen.insert(b).second;) {
        const std::unordered_set<BasicBlock*> preds(b->getPredecessors().begin(),
                                                    b->getPredecessors().end());
        if (preds.size() != 1) return std::nullopt;
        BasicBlock* p = *preds.begin();
        if (p->getSuccessors().size() == 1) {
            b = p;
            continue;
        }
        if (p->getSuccessors().size() != 2 || p->getSuccessors()[0] == p->getSuccessors()[1])
            return std::nullopt;
        StinkyInstruction* term = nullptr;
        IRBase* node = nullptr;
        for (auto it = p->rbegin(); it != p->rend() && term == nullptr; ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                inst && !isPseudoInst(inst) && isConditionalBranch(*inst)) {
                term = inst;
                node = inst->getPrev();
            }
        if (term == nullptr) return std::nullopt;
        const uint16_t op = term->getUnifiedOpcode();
        if (op != GFX::s_cbranch_scc0 && op != GFX::s_cbranch_scc1) return std::nullopt;
        StinkyInstruction* scc = nullptr;
        for (; node != nullptr && scc == nullptr; node = node->getPrev())
            if (auto* inst = dyn_cast<StinkyInstruction>(node);
                inst && !isPseudoInst(inst) && writesUnit(*inst, kSccUnit))
                scc = inst;
        if (scc == nullptr) return std::nullopt;
        const bool toTaken = b->getLabel() == getBranchTarget(*term);
        return Arm{p, scc, toTaken == (op == GFX::s_cbranch_scc1) ? 1 : 0};
    }
    return std::nullopt;
}

/// \p sgpr as \p use (a compare past the anchor) reads it: a kernel argument loaded past the
/// anchor (one s_load_b32, or two in the arms of a branch) that the prologue loads the same way
/// (same base SGPRs unwritten in between, same offsets, a branch computing the same) into one
/// SGPR, complete behind an s_wait_kmcnt 0 dominating the anchor. Index into kargs_.
std::optional<int> Planner::kernarg(StinkyInstruction* use, uint32_t sgpr) {
    const RegUnit unit{RegType::S, sgpr};
    const auto no = [&](const std::string& why) -> std::optional<int> {
        const std::string c = comment(*use);
        log("s" + std::to_string(sgpr) + " of " + mnemonic(*use) +
            (c.empty() ? "" : "(" + c + ")") + ": no kernel argument the prologue holds: " + why);
        return std::nullopt;
    };
    std::vector<StinkyInstruction*> loads;
    if (!reachingDefsPastAnchor(use, unit, loads)) return no("written in front of the anchor");
    if (auto it = kargCache_.find(loads); it != kargCache_.end()) return it->second;
    std::optional<int>& result = kargCache_[loads];
    if (loads.size() > 2 ||
        !std::all_of(loads.begin(), loads.end(), [](auto* d) { return isLoadB32(*d); }))
        return no("not one or two s_load_b32");
    std::sort(loads.begin(), loads.end(),
              [&](auto* x, auto* y) { return loadOffsetValue(*x) < loadOffsetValue(*y); });
    std::optional<Arm> arm[2];
    if (loads.size() == 2) {
        arm[0] = armOf(loads[0]->getParent());
        arm[1] = armOf(loads[1]->getParent());
        if (!arm[0] || !arm[1] || arm[0]->branchBB != arm[1]->branchBB ||
            arm[0]->value == arm[1]->value)
            return no("two loads, not the two arms of one branch");
    }
    const auto sameLoad = [&](StinkyInstruction* p, StinkyInstruction* d) {
        if (!isLoadB32(*p) || p->getSrcRegs().size() != d->getSrcRegs().size()) return false;
        for (size_t i = 0; i < p->getSrcRegs().size(); ++i)
            if (!sameValue(p, p->getSrcRegs()[i], d, d->getSrcRegs()[i], 0)) return false;
        return true;
    };
    const auto destOf = [](const StinkyInstruction* x) { return x->getDestRegs()[0].reg.idx; };
    // The prologue's loads, by destination SGPR: for each load past the anchor, the matching one.
    std::map<uint32_t, std::vector<StinkyInstruction*>> found;
    for (BasicBlock& bb : func_) {
        if (mainLoop_.count(&bb) != 0) continue;
        for (auto it = bb.begin(); it != bb.end(); ++it) {
            auto* p = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (p == nullptr || isPseudoInst(p) || !isLoadB32(*p) || afterAnchor(p)) continue;
            auto& v = found[destOf(p)];
            v.resize(loads.size(), nullptr);
            for (size_t i = 0; i < loads.size(); ++i)
                if (v[i] == nullptr && sameLoad(p, loads[i])) v[i] = p;
        }
    }
    std::string what;
    for (size_t i = 0; i < loads.size(); ++i) what += (i ? " / " : "") + loadOffset(*loads[i]);
    for (auto& [x, p] : found) {
        if (std::any_of(p.begin(), p.end(), [](auto* q) { return q == nullptr; })) continue;
        if (loads.size() == 2) {
            const std::optional<Arm> a0 = armOf(p[0]->getParent());
            const std::optional<Arm> a1 = armOf(p[1]->getParent());
            // The prologue's branch tests what the one past the anchor does, and takes the same
            // arm to the same offset.
            if (!a0 || !a1 || a0->branchBB != a1->branchBB || a0->value != arm[0]->value ||
                a1->value != arm[1]->value || !sameCompute(a0->scc, arm[0]->scc, 4))
                continue;
        }
        // The latest s_wait_kmcnt 0 dominating the anchor that the prologue's loads (only) reach.
        const std::set<StinkyInstruction*> want(p.begin(), p.end());
        StinkyInstruction* wait = nullptr;
        for (BasicBlock* bb = anchor_.bb; bb != nullptr && wait == nullptr; bb = idom(bb)) {
            if (mainLoop_.count(bb) != 0) break;
            IRBase* node = bb == anchor_.bb ? anchor_.at->getPrev()
                           : bb->empty()    ? nullptr
                                            : bb->rbegin().getNodePtr();
            for (; node != nullptr && wait == nullptr; node = node->getPrev()) {
                auto* w = dyn_cast<StinkyInstruction>(node);
                if (w == nullptr || w->getUnifiedOpcode() != GFX::s_wait_kmcnt ||
                    w->getSrcRegs().empty() ||
                    w->getSrcRegs()[0].dataType != StinkyRegister::Type::LiteralInt ||
                    w->getSrcRegs()[0].getLiteralInt() != 0)
                    continue;
                bool fromEntry = false;
                const BasicBlock* orphan = nullptr;
                const std::vector<StinkyInstruction*> reaching =
                    reachingDefs(w, RegUnit{RegType::S, x}, fromEntry, &orphan);
                if (!fromEntry && orphan == nullptr &&
                    std::set<StinkyInstruction*>(reaching.begin(), reaching.end()) == want)
                    wait = w;
            }
        }
        if (wait == nullptr) continue;
        const RegUnit xu{RegType::S, x};
        const bool needCopy =
            !unwrittenBetween(wait, anchor_.at, xu) ||
            std::any_of(moves_.begin(), moves_.end(),
                        [&](const StinkyInstruction* g) { return writesUnit(*g, xu); }) ||
            (sccLate_ != nullptr && writesUnit(*sccLate_, xu));
        for (size_t i = 0; i < kargs_.size(); ++i)
            if (kargs_[i].sgpr == x && kargs_[i].wait == wait) return result = static_cast<int>(i);
        kargs_.push_back(KernargCopy{x, wait, needCopy, what});
        log("kernel argument " + what + " (s" + std::to_string(sgpr) + " of " + mnemonic(*use) +
            "): the prologue's s" + std::to_string(x) +
            (needCopy ? ", kept by a copy behind its s_wait_kmcnt 0" : ", read at the anchor"));
        return result = static_cast<int>(kargs_.size()) - 1;
    }
    return no("the prologue does not load " + what + " the same way");
}

/// \p sgpr as \p use (a compare past the anchor) reads it: a kernel argument loaded past the
/// anchor (one s_load_b32, or two in the arms of a branch whose compare the anchor can repeat)
/// from base SGPRs final at the anchor and unwritten up to the loads. The tree loads it itself
/// (kernel arguments do not change during the launch). Index into tloads_.
std::optional<int> Planner::treeLoad(StinkyInstruction* use, uint32_t sgpr) {
    const RegUnit unit{RegType::S, sgpr};
    const auto no = [&](const std::string& why) -> std::optional<int> {
        const std::string c = comment(*use);
        log("s" + std::to_string(sgpr) + " of " + mnemonic(*use) +
            (c.empty() ? "" : "(" + c + ")") + ": the tree cannot load it: " + why);
        return std::nullopt;
    };
    std::vector<StinkyInstruction*> loads;
    if (!reachingDefsPastAnchor(use, unit, loads)) return no("written in front of the anchor");
    if (auto it = tloadCache_.find(loads); it != tloadCache_.end()) return it->second;
    std::optional<int>& result = tloadCache_[loads];
    if (loads.size() > 2 ||
        !std::all_of(loads.begin(), loads.end(), [](auto* d) { return isLoadB32(*d); }))
        return no("not one or two s_load_b32");
    std::sort(loads.begin(), loads.end(),
              [&](auto* x, auto* y) { return loadOffsetValue(*x) < loadOffsetValue(*y); });
    const StinkyRegister base = loads[0]->getSrcRegs()[0];
    if (!base.isRegister() || base.reg.type != RegType::S || base.reg.num != 2 || isPseudoReg(base))
        return no("the base is not an SGPR pair");
    for (StinkyInstruction* d : loads) {
        const StinkyRegister& b = d->getSrcRegs()[0];
        if (d->getSrcRegs().size() != 2 || loadOffsetValue(*d) < 0 || !b.isRegister() ||
            b.reg.type != base.reg.type || b.reg.idx != base.reg.idx || b.reg.num != base.reg.num)
            return no("not one base SGPR pair and a constant offset");
    }
    bool ready = true;
    forEachUnit({base}, [&](const RegUnit& u) {
        ready = ready && readyAt(anchor_.at, u) &&
                std::all_of(loads.begin(), loads.end(), [&](StinkyInstruction* d) {
                    return unwrittenBetween(anchor_.at, d, u, {}, nullptr, &cut_);
                });
    });
    if (!ready) return no("its base is not final at the anchor");
    TreeLoad t;
    t.loads = loads;
    t.base = base;
    if (loads.size() == 2) {
        const std::optional<Arm> a0 = armOf(loads[0]->getParent());
        const std::optional<Arm> a1 = armOf(loads[1]->getParent());
        if (!a0 || !a1 || a0->branchBB != a1->branchBB || a0->value == a1->value)
            return no("two loads, not the two arms of one branch");
        bool perWave = false;
        std::optional<Var> pick = recompute(a0->scc, &perWave);
        if (!pick || perWave || !pick->karg.empty() || !pick->tload.empty() || pick->kmWait ||
            pick->pairs != 0 || pick->scratch > 1)
            return no("cannot repeat the branch picking the offset");
        t.pick = std::move(pick);
        t.value0 = a0->value;
    }
    for (size_t i = 0; i < loads.size(); ++i) t.what += (i ? " / " : "") + loadOffset(*loads[i]);
    const std::string c = comment(*use);
    log("kernel argument " + t.what + " (s" + std::to_string(sgpr) + " of " + mnemonic(*use) +
        (c.empty() ? "" : "(" + c + ")") + "): the prologue does not load it, the tree does");
    tloads_.push_back(std::move(t));
    return result = static_cast<int>(tloads_.size()) - 1;
}

std::set<int> Planner::treeLoadsUsed() const {
    std::set<int> out;
    for (const DagSplit& split : splits_)
        for (const auto& [sgpr, t] : vars_.at(static_cast<size_t>(split.var)).tload) out.insert(t);
    return out;
}

/// Upper bound of the tree's bytes: every prefetch unmerged, every compare with its slice per
/// value, a branch per sequence and per value.
int64_t Planner::treeBytes() const {
    constexpr int64_t kInst = 8;
    constexpr int64_t kBranch = 4;
    int64_t bytes = 2 * kBranch;  // s_wait_xcnt, the join's branch
    for (const DagSeq& seq : seqs_) bytes += static_cast<int64_t>(seq.pfs.size()) * kInst + kBranch;
    bool banks = false;
    for (const DagSplit& split : splits_) {
        const Var& v = vars_.at(static_cast<size_t>(split.var));
        // A VGPR read: an s_set_vgpr_msb in front (and an s_nop behind the label).
        const auto valus = static_cast<int64_t>(
            std::count_if(v.slice.begin(), v.slice.end(),
                          [](const StinkyInstruction* s) { return !isScalarALU(*s); }));
        banks = banks || valus > 0;
        bytes +=
            static_cast<int64_t>(split.seqByValue.size()) *
            ((static_cast<int64_t>(v.slice.size()) + 1 + valus + (valus > 0)) * kInst + kBranch);
        if (v.kmWait) bytes += kInst;
    }
    for (const StinkyInstruction* m : moves_)
        if (!isScalarALU(*m)) {
            bytes += 2 * kInst;
            banks = true;
        }
    // The kernel argument copies (in front of the main loop too).
    std::set<int> copies;
    for (const DagSplit& split : splits_)
        for (const auto& [sgpr, k] : vars_.at(static_cast<size_t>(split.var)).karg)
            if (kargs_.at(static_cast<size_t>(k)).needCopy) copies.insert(k);
    bytes += static_cast<int64_t>(copies.size()) * kInst;
    // The tree's kernel argument loads (the offset pick: its slice, compare, s_mov_b32 and
    // s_cselect_b32), and an s_wait_xcnt behind them.
    const std::set<int> loads = treeLoadsUsed();
    for (int t : loads) {
        const TreeLoad& l = tloads_.at(static_cast<size_t>(t));
        bytes += kInst + (l.pick ? static_cast<int64_t>(l.pick->slice.size() + 3) * kInst : 0);
    }
    if (!loads.empty()) bytes += kInst;
    return bytes + (banks ? 2 * kInst : 0);  // the join's word back
}

/// I$ budget: the entry window and the heads the path head prefetch fetches fit
/// kSwPrefetchICacheBytes in every launch. A launch takes each launch-uniform variable one way; the
/// others stay open, as its waves (tiles, waves in a workgroup) may take them both ways. Over it,
/// the largest head loses a line, and the tree is built again for the shorter heads.
bool Planner::fitBudget() {
    std::vector<Assignment> launches{Assignment(vars_.size(), -1)};
    std::string uniform;
    for (int v : splittable_) {
        std::string why;
        if (!launchUniformVar(v, why)) {
            log("I$ budget: " + varName(v) + " may differ between waves: " + why);
            continue;
        }
        const auto domain = static_cast<size_t>(vars_.at(v).domain);
        if (launches.size() * domain > kMaxLaunchGroups) {
            log("I$ budget: more than " + std::to_string(kMaxLaunchGroups) +
                " launch kinds, every head counts");
            launches = {Assignment(vars_.size(), -1)};
            uniform.clear();
            break;
        }
        std::vector<Assignment> more;
        for (const Assignment& a : launches)
            for (int c = 0; c < vars_.at(v).domain; ++c) {
                more.push_back(a);
                more.back()[v] = c;
            }
        launches = std::move(more);
        uniform += " " + varName(v);
    }
    log("I$ budget: same for the whole launch:" + (uniform.empty() ? " none" : uniform));
    constexpr int kMaxRounds = 8;
    for (int round = 0;; ++round) {
        window_ = swPrefetchPostLoopEntryWindow(
            plan_.mainLoopEnd + treeBytes() + kTreeAlignSlackBytes, windowMax_);
        const int64_t room = kSwPrefetchICacheBytes - window_;
        std::vector<int64_t> cap;
        cap.reserve(heads_.size());
        for (const NodeHeads& h : heads_) cap.push_back(h.headEnd - h.lineStart);
        int64_t most = 0;
        bool cut = false;
        for (const Assignment& a : launches) {
            std::vector<int64_t> bytes(heads_.size(), 0);
            for (const auto& [n, head] : content(a))
                bytes[static_cast<size_t>(n)] = lines(n, head.end) * kLineBytes;
            const auto fetched = [&](size_t n) { return std::min(bytes[n], cap[n]); };
            int64_t total = 0;
            for (size_t n = 0; n < heads_.size(); ++n) total += fetched(n);
            while (total > room) {
                size_t big = 0;
                for (size_t n = 1; n < heads_.size(); ++n)
                    if (fetched(n) > fetched(big)) big = n;
                if (fetched(big) <= kLineBytes) break;  // one line per node left
                cap[big] = std::min(bytes[big], cap[big]) - kLineBytes;
                total -= kLineBytes;
                cut = true;
            }
            most = std::max(most, total);
        }
        if (!cut || round == kMaxRounds) {
            log("I$ budget: window " + std::to_string(window_) + " B + heads up to " +
                std::to_string(most) + " B of " + std::to_string(kSwPrefetchICacheBytes) + " B" +
                (most > room ? " (over: every head at one line)" : "") +
                (cut ? " (not settled in " + std::to_string(kMaxRounds) + " rounds)" : ""));
            return true;
        }
        for (size_t n = 0; n < heads_.size(); ++n) {
            NodeHeads& h = heads_[n];
            if (cap[n] >= h.headEnd - h.lineStart) continue;
            h.headEnd = h.lineStart + cap[n];
            log("I$ budget: node " + plan_.nodes[h.idx].entry->getLabel() + " head cut to " +
                std::to_string(cap[n] / kLineBytes) + " lines");
            auto& blocks = h.blocks;
            blocks.erase(std::remove_if(blocks.begin(), blocks.end(),
                                        [&](const auto& b) {
                                            return layoutStart(b.second.until) >= h.headEnd;
                                        }),
                         blocks.end());
            for (auto& b : blocks) b.second.end = std::min(b.second.end, h.headEnd);
        }
        if (!buildTree()) return false;
    }
}

bool Planner::run() {
    if (plan_.mainLoopHeader == nullptr || plan_.nodes.empty()) return false;
    loops_ = detectLoops(func_);
    for (const Loop& loop : loops_)
        if (loop.contains(anchor_.bb)) cut_.insert({loop.latchBB, loop.headerBB});
    dom_ = computeDominanceInfo(func_);
    for (const BasicBlock* bb : plan_.mainLoopBlocks) mainLoop_.insert(bb);
    if (mainLoop_.count(anchor_.bb) != 0) return false;
    setUpVars();
    if (!checkMoves()) {
        // Without the moves neither plsinExit nor lastCopy is known if it had to move.
        moves_.clear();
        moveBlock_ = nullptr;
        readyAtAnchor_.clear();
        readyByRead_.clear();
        vars_.clear();
        domains_.clear();
        varExit_ = varLastCopy_ = varOneStep_ = -1;
        log("plsinExit / lastCopy stay where they are: not used");
    }
    // An anchor the moves take along: the tree goes behind them, at the first instruction staying.
    while (moves_.count(anchor_.at) != 0) {
        IRBase* n = anchor_.at->getNext();
        while (n != nullptr && (!isa<StinkyInstruction>(n) || isPseudoInst(asInst(n))))
            n = n->getNext();
        if (n == nullptr) {
            log("every instruction from the anchor on moves: no path head prefetch");
            return false;
        }
        anchor_.at = asInst(n);
    }
    // SCC: the tree writes it, behind the moved SALUs (which may read it; none leaves it to the
    // code past them). Live at the anchor past them: its last writer in front moves past the tree.
    const auto moved = [&](const StinkyInstruction& x) { return moves_.count(&x) != 0; };
    if (isUnitLiveFrom(anchor_.bb, IRList::iterator(anchor_.at), kSccUnit, nullptr, nullptr,
                       std::nullopt, moved)) {
        StinkyInstruction* def = nullptr;
        for (IRBase* n = anchor_.at->getPrev(); n != nullptr && def == nullptr; n = n->getPrev())
            if (auto* inst = dyn_cast<StinkyInstruction>(n);
                inst && !isPseudoInst(inst) && writesUnit(*inst, kSccUnit))
                def = inst;
        bool movable = def != nullptr && isScalarALU(*def);
        for (IRBase* n = def ? def->getNext() : nullptr; movable && n != anchor_.at;
             n = n->getNext()) {
            auto* x = dyn_cast<StinkyInstruction>(n);
            if (x == nullptr || isPseudoInst(x)) continue;
            bool clash = readsUnit(*x, kSccUnit) || writesUnit(*x, kSccUnit);
            forEachUnit(def->getDestRegs(), [&](const RegUnit& u) {
                clash = clash || (u != kSccUnit && (readsUnit(*x, u) || writesUnit(*x, u)));
            });
            forEachUnit(def->getSrcRegs(),
                        [&](const RegUnit& u) { clash = clash || writesUnit(*x, u); });
            movable = !clash;
        }
        // The moved SALUs and the repeated compares go between: none may read what it writes.
        for (const StinkyInstruction* g : moves_)
            forEachUnit(def ? def->getDestRegs() : std::vector<StinkyRegister>{},
                        [&](const RegUnit& u) { movable = movable && !readsUnit(*g, u); });
        if (!movable) {
            log("SCC is live at the anchor: no path head prefetch");
            return false;
        }
        sccLate_ = def;
    }
    computeReach();
    collectHeads();
    if (heads_.empty()) {
        log("no node the anchor can tell: no path head prefetch");
        return false;
    }
    for (size_t i = 0; i < vars_.size(); ++i) {
        const VarKind k = vars_[i].kind;
        if (k == VarKind::Exit || k == VarKind::LastCopy || k == VarKind::OneStep ||
            k == VarKind::Compare)
            splittable_.push_back(static_cast<int>(i));
    }
    if (!buildTree() || !fitBudget() || !allocateScratch()) return false;
    if (dbg_ != nullptr)
        for (const NodeHeads& h : heads_) {
            *dbg_ << "[SwPrefetchPathHead] node " << plan_.nodes[h.idx].entry->getLabel()
                  << " head " << (h.headEnd - h.lineStart) / kLineBytes << " lines:";
            for (const auto& [cond, head] : h.blocks)
                *dbg_ << " [" << lines(static_cast<int>(&h - heads_.data()), head.end) << " if "
                      << condString(cond) << "]";
            *dbg_ << "\n";
        }
    return true;
}

std::set<const BasicBlock*> Planner::pathHeadNodes() const {
    std::set<const BasicBlock*> out;
    for (const NodeHeads& h : heads_) out.insert(plan_.nodes[h.idx].entry);
    return out;
}

// ------------------------------------------------------------------------------------------
// Code

class Emitter {
   public:
    Emitter(Planner& p, GfxArchID archId, bool emitXnackWait)
        : p_(p), func_(p.func_), archId_(archId), emitXnackWait_(emitXnackWait) {}

    SwPrefetchPathHead run();

   private:
    /// One emitted block: a sequence's prefetches, or a split's compares.
    struct Item {
        bool isSplit;
        int id;
        BasicBlock* bb = nullptr;
        std::string label;
    };

    StinkyInstruction* add(BasicBlock* bb, GFX op) {
        AsmIRBuilder builder(*bb, archId_);
        return builder.create(getMCIDByUOp(op, archId_));
    }
    void branch(BasicBlock* bb, GFX op, const std::string& label, BasicBlock* target) {
        StinkyInstruction* br = add(bb, op);
        br->addSrcReg(StinkyRegister(label));
        br->addModifier<LabelData>(LabelData{label});
        func_.addEdge(bb, target);
    }
    StinkyInstruction* compareWith(BasicBlock* bb, GFX op, const StinkyRegister& reg, int value) {
        StinkyInstruction* cmp = add(bb, op);
        cmp->addSrcReg(reg);
        cmp->addSrcReg(StinkyRegister(value));
        cmp->addDestReg(StinkyRegister::getSCCRegister());
        return cmp;
    }
    /// SCC = the variable holds value 1 (binary) after what this emits; the instructions emitted.
    int64_t emitTest(BasicBlock* bb, int var, int value);
    /// \p inst, just added to \p bb, gets the VGPR bank word it reads in front of it; the
    /// instructions that took.
    int64_t setBank(BasicBlock* bb, StinkyInstruction* inst);
    void emitSeq(const Item& item, const Item* next);
    void emitSplit(const Item& item, const Item* next);
    /// The tree's kernel argument loads, at the end of \p bb; the instructions emitted.
    int64_t emitLoads(BasicBlock* bb);
    const Item& itemOf(bool isSplit, int id) const {
        return items_.at(index_.at({isSplit, id}));
    }

    Planner& p_;
    Function& func_;
    const GfxArchID archId_;
    const bool emitXnackWait_;
    std::vector<Item> items_;
    std::map<std::pair<bool, int>, size_t> index_;
    BasicBlock* join_ = nullptr;
    std::string joinLabel_;
    SwPrefetchPathHead out_;
    /// Instructions a path runs in each item, by the value it leaves a split with (seqs: [0]).
    std::map<std::pair<bool, int>, std::vector<int64_t>> cost_;
    /// Splits every path into which already ran an s_wait_kmcnt 0 of the tree (its loads are all
    /// in front of the tree, so that wait covers them): their test needs no wait of its own.
    std::set<int> waited_;
    std::unordered_map<const BasicBlock*, int64_t> headBytes_;
    std::unordered_set<const BasicBlock*> wholeNode_;
    VgprMsbTracker bank_{VgprMsbPolicy::ExactWord};  // in the block being emitted
    bool banked_ = false;                            // some path sets a bank word
};

int64_t Emitter::setBank(BasicBlock* bb, StinkyInstruction* inst) {
    const VgprMsbStep step = bank_.step(requiredVgprMsb(*inst));
    if (!step.emit) return 0;
    AsmIRBuilder builder(*bb, archId_);
    if (step.firstAfterLabel)
        builder.create(getMCIDByUOp(GFX::s_nop, archId_), inst)->addSrcReg(StinkyRegister(0));
    StinkyInstruction* set = builder.create(getMCIDByUOp(GFX::s_set_vgpr_msb, archId_), inst);
    set->addSrcReg(StinkyRegister(step.word));  // low byte only: the word before is not known
    setComment(set, "path-head prefetch: VGPR banks");
    banked_ = true;
    return step.firstAfterLabel ? 2 : 1;
}

int64_t Emitter::emitTest(BasicBlock* bb, int var, int value) {
    const Var& v = p_.vars_.at(static_cast<size_t>(var));
    StinkyInstruction* cmp = nullptr;
    int64_t count = 1;
    const auto sgpr = [](uint32_t idx) { return StinkyRegister("s", idx, 1); };
    switch (v.kind) {
        case VarKind::Exit:
            cmp = compareWith(bb, GFX::s_cmp_lg_u32, p_.loopExitCompare_->getSrcRegs()[1], 0);
            break;
        case VarKind::LastCopy: {
            StinkyRegister reg = sgpr(0);
            for (const StinkyRegister& d : p_.lastCopyDef_->getDestRegs())
                if (d.isRegister() && d.reg.type == RegType::S) reg = d;
            cmp = compareWith(bb, GFX::s_cmp_eq_u32, reg, value);
            break;
        }
        case VarKind::OneStep:
            cmp = compareWith(bb, GFX::s_cmp_eq_u32, sgpr(*p_.entryCounter_), 1);
            break;
        case VarKind::Compare: {
            std::vector<const StinkyInstruction*> chain = v.slice;
            chain.push_back(v.compare);
            const ScratchMap map = *mapScratch(chain);
            const auto scratchOf = [&](uint32_t idx) {
                const unsigned slot = map.slot.at(idx);
                if ((slot & kPairSlot) == 0) return p_.scratch_.at(static_cast<size_t>(slot));
                return p_.scratchPair_.at(static_cast<size_t>((slot & ~kPairSlot) >> 1U)) +
                       static_cast<uint32_t>(slot & 1U);
            };
            std::unordered_map<uint32_t, uint32_t> renamed;  // SGPR the chain wrote -> scratch
            for (const auto& [sgpr, k] : v.karg) {  // kernel argument -> the prologue's (copy)
                const KernargCopy& c = p_.kargs_.at(static_cast<size_t>(k));
                renamed[sgpr] = c.copy.value_or(c.sgpr);
            }
            for (const auto& [sgpr, t] : v.tload)  // kernel argument -> the tree's load
                renamed[sgpr] = p_.tloads_.at(static_cast<size_t>(t)).reg;
            const auto src = [&](const StinkyRegister& r) {
                if (isSgprOrPair(r))
                    if (auto it = renamed.find(r.reg.idx); it != renamed.end())
                        return StinkyRegister("s", it->second, r.reg.num);
                return r;
            };
            for (const StinkyInstruction* s : v.slice) {
                StinkyInstruction* c = add(bb, static_cast<GFX>(s->getUnifiedOpcode()));
                for (const StinkyRegister& r : s->getSrcRegs()) c->addSrcReg(src(r));
                for (const StinkyRegister& r : s->getDestRegs()) {
                    if (!isSgprOrPair(r)) {
                        c->addDestReg(r);
                        continue;
                    }
                    const uint32_t sIdx = scratchOf(r.reg.idx);
                    c->addDestReg(StinkyRegister("s", sIdx, r.reg.num));
                    for (uint32_t k = 0; k < r.reg.num; ++k) renamed[r.reg.idx + k] = sIdx + k;
                }
                setComment(c, "path-head prefetch: for " + p_.varName(var));
                count += 1 + setBank(bb, c);
            }
            cmp = add(bb, v.op);
            for (const StinkyRegister& r : v.cmpSrcs) cmp->addSrcReg(src(r));
            cmp->addDestReg(StinkyRegister::getSCCRegister());
            break;
        }
        case VarKind::Opaque:
        case VarKind::PerWave:
            return 0;  // never split on
    }
    setComment(cmp, "path-head prefetch: " + p_.varName(var) +
                        (v.kind == VarKind::LastCopy ? " == " + std::to_string(value) : ""));
    return count + setBank(bb, cmp);
}

int64_t Emitter::emitLoads(BasicBlock* bb) {
    int64_t count = 0;
    for (const TreeLoad& l : p_.tloads_) {
        if (!l.used) continue;
        StinkyRegister offset = l.loads[0]->getSrcRegs()[1];
        if (l.pick) {
            // The branch's compare again (the SGPRs its slice writes in offReg), then the offset
            // of the arm its SCC takes.
            const Var& v = *l.pick;
            std::unordered_map<uint32_t, uint32_t> renamed;
            const auto src = [&](const StinkyRegister& r) {
                if (isSgprOrPair(r) && r.reg.num == 1)
                    if (auto it = renamed.find(r.reg.idx); it != renamed.end())
                        return StinkyRegister("s", it->second, 1);
                return r;
            };
            const std::string why = "path-head prefetch: for the load of kernel argument " + l.what;
            for (const StinkyInstruction* s : v.slice) {
                StinkyInstruction* c = add(bb, static_cast<GFX>(s->getUnifiedOpcode()));
                for (const StinkyRegister& r : s->getSrcRegs()) c->addSrcReg(src(r));
                for (const StinkyRegister& r : s->getDestRegs()) {
                    if (!isSgprOrPair(r)) {
                        c->addDestReg(r);
                        continue;
                    }
                    c->addDestReg(StinkyRegister("s", l.offReg, 1));
                    renamed[r.reg.idx] = l.offReg;
                }
                setComment(c, why);
                count += 1 + setBank(bb, c);
            }
            StinkyInstruction* cmp = add(bb, static_cast<GFX>(v.compare->getUnifiedOpcode()));
            for (const StinkyRegister& r : v.cmpSrcs) cmp->addSrcReg(src(r));
            cmp->addDestReg(StinkyRegister::getSCCRegister());
            setComment(cmp, why);
            // One literal per instruction: the SCC 0 offset goes through reg first.
            StinkyInstruction* mov = add(bb, GFX::s_mov_b32);
            mov->addDestReg(StinkyRegister("s", l.reg, 1));
            mov->addSrcReg(l.loads[l.value0 == 1 ? 1 : 0]->getSrcRegs()[1]);  // SCC = 0
            setComment(mov, why);
            StinkyInstruction* sel = add(bb, GFX::s_cselect_b32);
            sel->addDestReg(StinkyRegister("s", l.offReg, 1));
            sel->addSrcReg(l.loads[l.value0 == 1 ? 0 : 1]->getSrcRegs()[1]);  // SCC = 1
            sel->addSrcReg(StinkyRegister("s", l.reg, 1));
            sel->addSrcReg(StinkyRegister::getSCCRegister());
            setComment(sel, why);
            offset = StinkyRegister("s", l.offReg, 1);
            count += 3;
        }
        StinkyInstruction* load = add(bb, GFX::s_load_b32);
        load->addDestReg(StinkyRegister("s", l.reg, 1));
        load->addSrcReg(l.base);
        load->addSrcReg(offset);
        setComment(load, "path-head prefetch: load kernel argument " + l.what);
        ++count;
    }
    // The loads' replay group closes before the tree's prefetches; the tests wait for the data.
    if (count > 0 && emitXnackWait_) {
        StinkyInstruction* w = add(bb, GFX::s_wait_xcnt);
        w->addSrcReg(StinkyRegister(0));
        ++count;
    }
    return count;
}

void Emitter::emitSeq(const Item& item, const Item* next) {
    const DagSeq& seq = p_.seqs_.at(static_cast<size_t>(item.id));
    // Sorted by address; heads that run into each other in one prefetch when they fit.
    struct Pf {
        PfDesc from;
        const BasicBlock* until;
        const BasicBlock* endNode;
        int64_t start;
        int64_t end;
        std::string what;
    };
    std::vector<Pf> pfs;
    for (const PfDesc& d : seq.pfs) {
        const auto& h = p_.heads_.at(static_cast<size_t>(d.node));
        const int64_t start = h.lineStart + d.part * kSwPrefetchSpacingBytes;
        const int64_t end = d.until == nullptr ? start + kSwPrefetchSpacingBytes
                                               : std::min(p_.layoutEnd(d.until), h.headEnd);
        const SwPrefetchNode& node = p_.plan_.nodes[h.idx];
        const BasicBlock* entry = node.entry;
        // The head stops inside the node: later inserts must not push the prefetch past it.
        const BasicBlock* cap = h.headEnd < node.end ? entry : nullptr;
        pfs.push_back({d, d.until, cap, start, end, entry->getLabel() + (d.part ? " +4 KiB" : "")});
    }
    std::sort(pfs.begin(), pfs.end(), [](const Pf& a, const Pf& b) { return a.start < b.start; });
    std::vector<Pf> merged;
    for (const Pf& pf : pfs) {
        if (!merged.empty()) {
            Pf& last = merged.back();
            const int64_t lastLines = (last.end - last.start + kLineBytes - 1) / kLineBytes;
            const int64_t both = (pf.end - last.start + kLineBytes - 1) / kLineBytes;
            if (last.until != nullptr && pf.until != nullptr &&
                pf.start <= last.start + lastLines * kLineBytes &&
                both <= kLinesPerPrefetch - kMergeSlackLines) {
                last.until = pf.until;
                last.endNode = pf.endNode;
                last.end = pf.end;
                last.what += " + " + pf.what;
                continue;
            }
        }
        merged.push_back(pf);
    }
    for (const Pf& pf : merged) {
        StinkyInstruction* inst = add(item.bb, GFX::s_prefetch_inst_pc_rel);
        inst->addSrcReg(StinkyRegister(0));
        inst->addSrcReg(StinkyRegister("null"));
        inst->addSrcReg(StinkyRegister(static_cast<int>(kLinesPerPrefetch - 1)));
        setComment(inst, "path-head prefetch of " + pf.what);
        out_.prefetches.push_back({inst, p_.plan_.nodes[p_.heads_.at(pf.from.node).idx].entry,
                                   pf.from.part, pf.until, pf.endNode});
    }
    for (const PfDesc& d : seq.pfs) {
        const auto& h = p_.heads_.at(static_cast<size_t>(d.node));
        const SwPrefetchNode& node = p_.plan_.nodes[h.idx];
        headBytes_[node.entry] = h.headEnd - h.lineStart;
        // The head stops at the node end, short of its limit by a line or more: inserts that
        // lengthen the node later stay inside the head (its last prefetch runs to the end).
        if (h.headEnd >= node.end &&
            node.end + kLineBytes <= h.lineStart + (node.hasWmma ? kSwPrefetchPathHeadBytes
                                                                 : kSwPrefetchPathHeadBytesNoWmma))
            wholeNode_.insert(node.entry);
    }
    int64_t cost = static_cast<int64_t>(merged.size());
    const Item* succ = seq.split >= 0 ? &itemOf(true, seq.split) : nullptr;
    if (succ == nullptr) {
        if (next != nullptr) {
            branch(item.bb, GFX::s_branch, joinLabel_, join_);
            ++cost;
        } else {
            func_.addEdge(item.bb, join_);
        }
    } else if (succ != next) {
        branch(item.bb, GFX::s_branch, succ->label, succ->bb);
        ++cost;
    } else {
        func_.addEdge(item.bb, succ->bb);
    }
    cost_[{false, item.id}] = {cost};
}

void Emitter::emitSplit(const Item& item, const Item* next) {
    const DagSplit& split = p_.splits_.at(static_cast<size_t>(item.id));
    const Var& v = p_.vars_.at(static_cast<size_t>(split.var));
    // Children by sequence; value 0's falls through.
    const int ft = split.seqByValue.at(0);
    std::vector<int64_t> cost(split.seqByValue.size(), 0);
    int64_t run = 0;
    bank_.label();
    if (v.kmWait && waited_.count(item.id) == 0) {
        StinkyInstruction* w = add(item.bb, GFX::s_wait_kmcnt);
        w->addSrcReg(StinkyRegister(0));
        setComment(w, "path-head prefetch: the test reads a kernel argument load");
        ++run;
    }
    if (v.kind == VarKind::LastCopy) {
        for (size_t c = 0; c < split.seqByValue.size(); ++c) {
            if (split.seqByValue[c] == ft) continue;
            run += emitTest(item.bb, split.var, static_cast<int>(c)) + 1;
            const Item& to = itemOf(false, split.seqByValue[c]);
            branch(item.bb, GFX::s_cbranch_scc1, to.label, to.bb);
            cost[c] = run;
        }
    } else {
        run = emitTest(item.bb, split.var, 1);
        if (split.seqByValue.at(1) != ft) {
            const Item& to = itemOf(false, split.seqByValue[1]);
            branch(item.bb, GFX::s_cbranch_scc1, to.label, to.bb);
            ++run;
            cost[1] = run;
        }
    }
    const Item& fall = itemOf(false, ft);
    if (&fall != next) {
        branch(item.bb, GFX::s_branch, fall.label, fall.bb);
        ++run;
    } else {
        func_.addEdge(item.bb, fall.bb);
    }
    for (size_t c = 0; c < cost.size(); ++c)
        if (split.seqByValue[c] == ft) cost[c] = run;
    cost_[{true, item.id}] = cost;
}

SwPrefetchPathHead Emitter::run() {
    const Anchor a = p_.anchor_;
    // Layout order: depth first, a sequence's split and a split's value-0 child right behind. A
    // sequence with no prefetch is its split.
    std::vector<std::pair<bool, int>> order;
    std::vector<int> aliases;
    std::set<std::pair<bool, int>> placed;
    std::function<void(bool, int)> place = [&](bool isSplit, int id) {
        if (!placed.insert({isSplit, id}).second) return;
        if (!isSplit) {
            const DagSeq& seq = p_.seqs_[id];
            if (seq.pfs.empty() && seq.split >= 0)
                aliases.push_back(id);
            else
                order.push_back({false, id});
            if (seq.split >= 0) place(true, seq.split);
            return;
        }
        order.push_back({true, id});
        for (int c : p_.splits_[id].seqByValue) place(false, c);
    };
    place(false, p_.tree_->seq);

    // waited_: a split whose every parent sequence is entered only from splits that waited (on
    // every path in, or with a wait of their own). The root sequence has not waited.
    {
        std::map<int, std::vector<int>> seqParents;    // sequence -> splits branching to it
        std::map<int, std::vector<int>> splitParents;  // split -> sequences ending in it
        for (size_t s = 0; s < p_.splits_.size(); ++s)
            for (int c : p_.splits_[s].seqByValue) seqParents[c].push_back(static_cast<int>(s));
        for (size_t q = 0; q < p_.seqs_.size(); ++q)
            if (p_.seqs_[q].split >= 0)
                splitParents[p_.seqs_[q].split].push_back(static_cast<int>(q));
        std::map<std::pair<bool, int>, bool> memo;
        std::function<bool(bool, int)> waitedIn = [&](bool isSplit, int id) -> bool {
            if (auto it = memo.find({isSplit, id}); it != memo.end()) return it->second;
            bool all = true;
            if (isSplit) {
                for (int q : splitParents[id]) all = all && waitedIn(false, q);
            } else if (id == p_.tree_->seq) {
                all = false;
            } else {
                for (int s : seqParents[id])
                    all = all && (p_.vars_.at(static_cast<size_t>(p_.splits_[s].var)).kmWait ||
                                  waitedIn(true, s));
            }
            return memo[{isSplit, id}] = all;
        };
        for (const auto& [isSplit, id] : placed)
            if (isSplit && waitedIn(true, id)) waited_.insert(id);
    }

    // Kernel argument copies, behind their waits.
    for (const KernargCopy& k : p_.kargs_) {
        if (!k.used || !k.copy) continue;
        AsmIRBuilder builder(*k.wait->getParent(), archId_);
        IRBase* behind = k.wait->getNext();
        StinkyInstruction* mov = behind != nullptr
                                     ? builder.create(getMCIDByUOp(GFX::s_mov_b32, archId_), behind)
                                     : builder.create(getMCIDByUOp(GFX::s_mov_b32, archId_));
        mov->addDestReg(StinkyRegister("s", *k.copy, 1));
        mov->addSrcReg(StinkyRegister("s", k.sgpr, 1));
        setComment(mov, "path-head prefetch: keep kernel argument " + k.what);
    }

    // An open SMEM replay group reaching the anchor closes before the tree's prefetches.
    const bool xcnt =
        emitXnackWait_ && gfx1250::smemReplayGroupOpenBefore(*a.bb, IRList::iterator(a.at));

    // The VGPR bank word the code from the anchor on reads: the last setter in front of it in its
    // block (none: the block sets its own before any read).
    std::optional<int> anchorWord;
    bool wordRead = false;
    bool afterLabel = true;  // nothing real in front of the anchor in its block
    for (IRBase* n = a.at->getPrev(); n != nullptr && !anchorWord; n = n->getPrev())
        if (auto* x = dyn_cast<StinkyInstruction>(n); x != nullptr && !isPseudoInst(x)) {
            afterLabel = false;
            if (x->getUnifiedOpcode() == GFX::s_set_vgpr_msb) anchorWord = vgprMsbSetterWord(*x);
        }
    for (IRBase* n = a.at; n != nullptr && anchorWord && !wordRead; n = n->getNext()) {
        auto* x = dyn_cast<StinkyInstruction>(n);
        if (x == nullptr || isPseudoInst(x)) continue;
        if (x->getUnifiedOpcode() == GFX::s_set_vgpr_msb || isCall(*x)) break;
        wordRead = requiredVgprMsb(*x).needed();
    }
    const bool setterFirst = a.at->getUnifiedOpcode() == GFX::s_set_vgpr_msb;

    // The moved SALUs (and uniform v_readfirstlanes), in their order, in front of the anchor; a
    // VALU among them gets its bank word there.
    std::vector<StinkyInstruction*> moved;
    if (p_.moveBlock_ != nullptr)
        for (auto it = p_.moveBlock_->begin(); it != p_.moveBlock_->end(); ++it)
            if (auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr()); p_.moves_.count(inst))
                moved.push_back(inst);
    bank_.reset();
    if (afterLabel)
        bank_.label();
    else if (anchorWord)
        bank_.observeSetter(*anchorWord);
    for (StinkyInstruction* inst : moved) {
        inst->getParent()->removeIR(inst);
        a.bb->insertIR(IRList::iterator(a.at), inst);
        setBank(a.bb, inst);
    }
    if (p_.sccLate_ != nullptr) a.bb->removeIR(p_.sccLate_);

    // Split the anchor block: head | tree | join (from the anchor on, with the head's successors).
    joinLabel_ = "label_PrefetchPathHead_End";
    join_ = func_.createBasicBlockAfter(a.bb, joinLabel_);
    for (IRList::iterator it(a.at); it != a.bb->end();) {
        IRBase* node = it.getNodePtr();
        ++it;
        a.bb->removeIR(node);
        join_->appendIR(node);
    }
    {
        AsmIRBuilder builder(*join_, archId_);
        StinkyInstruction* l = builder.createLabel(joinLabel_, 1);
        join_->removeIR(l);
        join_->insertIR(join_->begin(), l);
        if (p_.sccLate_ != nullptr) join_->insertIR(std::next(IRList::iterator(l)), p_.sccLate_);
    }
    const std::vector<BasicBlock*> succs = a.bb->getSuccessors();
    func_.removeSuccessorEdges(*a.bb);
    for (BasicBlock* s : succs) func_.addEdge(join_, s);
    if (xcnt) {
        StinkyInstruction* w = add(a.bb, GFX::s_wait_xcnt);
        w->addSrcReg(StinkyRegister(0));
    }
    const int64_t loads = emitLoads(a.bb);

    BasicBlock* last = a.bb;
    for (size_t i = 0; i < order.size(); ++i) {
        Item item{order[i].first, order[i].second};
        item.label = "label_PrefetchPathHead_" + std::to_string(i);
        item.bb = func_.createBasicBlockAfter(last, item.label);
        AsmIRBuilder builder(*item.bb, archId_);
        builder.createLabel(item.label, 1);
        last = item.bb;
        index_[order[i]] = items_.size();
        items_.push_back(item);
    }
    for (int id : aliases) {
        index_[{false, id}] = index_.at({true, p_.seqs_[id].split});
        cost_[{false, id}] = {0};
    }
    func_.addEdge(a.bb, items_.front().bb);
    for (size_t i = 0; i < items_.size(); ++i) {
        const Item* next = i + 1 < items_.size() ? &items_[i + 1] : nullptr;
        if (items_[i].isSplit)
            emitSplit(items_[i], next);
        else
            emitSeq(items_[i], next);
    }
    // Behind the join's label: the anchor's bank word back, when a path changed it; an
    // s_set_vgpr_msb right behind a label needs an s_nop in front.
    if ((banked_ && wordRead && anchorWord && *anchorWord >= 0) || setterFirst) {
        AsmIRBuilder builder(*join_, archId_);
        IRBase* at = std::next(join_->begin()).getNodePtr();
        builder.create(getMCIDByUOp(GFX::s_nop, archId_), at)->addSrcReg(StinkyRegister(0));
        if (banked_ && wordRead && anchorWord && *anchorWord >= 0 && !setterFirst) {
            StinkyInstruction* set = builder.create(getMCIDByUOp(GFX::s_set_vgpr_msb, archId_), at);
            set->addSrcReg(StinkyRegister(*anchorWord));
            setComment(set, "path-head prefetch: VGPR banks back");
        }
    }
    out_.headBytes.insert(headBytes_.begin(), headBytes_.end());
    out_.wholeNode.insert(wholeNode_.begin(), wholeNode_.end());
    out_.windowBytes = p_.window_;

    if (p_.dbg_ != nullptr) {
        // Instructions each path runs (compares, branches, prefetches), root to leaf.
        std::vector<std::pair<std::string, int64_t>> paths;
        std::function<void(const TreeNode&, const std::string&, int64_t)> walk =
            [&](const TreeNode& t, const std::string& name, int64_t cost) {
                cost += cost_.at({false, t.seq}).front();
                const int split = p_.seqs_.at(static_cast<size_t>(t.seq)).split;
                if (t.var < 0) {
                    paths.push_back({name.empty() ? "all" : name, cost});
                    return;
                }
                const auto& sc = cost_.at({true, split});
                for (size_t c = 0; c < t.kids.size(); ++c)
                    walk(*t.kids[c],
                         name + (name.empty() ? "" : " ") + p_.varName(t.var) + "=" +
                             std::to_string(c),
                         cost + sc.at(c));
            };
        walk(*p_.tree_, "", loads);
        int64_t lo = std::numeric_limits<int64_t>::max();
        int64_t hi = 0;
        for (const auto& [name, cost] : paths) {
            lo = std::min(lo, cost);
            hi = std::max(hi, cost);
            *p_.dbg_ << "[SwPrefetchPathHead] path " << name << ": " << cost << " instruction(s)\n";
        }
        *p_.dbg_ << "[SwPrefetchPathHead] tree at " << a.bb->getLabel() << " in front of "
                 << mnemonic(*a.at) << ": " << paths.size() << " path(s), " << lo << ".." << hi
                 << " instructions per path, " << out_.prefetches.size() << " prefetch(es), "
                 << items_.size() << " block(s), " << moved.size() << " SALU(s) moved, " << loads
                 << " instruction(s) loading kernel arguments\n";
    }
    return out_;
}

std::optional<SwPrefetchPathHead> Planner::emit(GfxArchID archId, bool emitXnackWait) {
    if (getMCIDByUOp(GFX::s_prefetch_inst_pc_rel, archId) == nullptr) return std::nullopt;
    Emitter e(*this, archId, emitXnackWait);
    SwPrefetchPathHead out = e.run();
    if (out.prefetches.empty()) return std::nullopt;
    return out;
}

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
std::optional<Anchor> findWindow(Function& func, const SwPrefetchNodePlan& plan,
                                 const std::vector<Loop>& loops, const DominanceInfo& dom) {
    BasicBlock* header = plan.mainLoopHeader;
    std::vector<const Loop*> outer;
    for (const Loop& loop : loops)
        if (loop.headerBB != header && loop.contains(header)) outer.push_back(&loop);
    for (GFX op : {GFX::s_wait_tensorcnt, GFX::s_wait_loadcnt}) {
        for (BasicBlock& bb : func) {
            if (&bb == header) break;
            if (!dominates(dom, &bb, header)) continue;
            if (!std::all_of(outer.begin(), outer.end(),
                             [&](const Loop* l) { return l->contains(&bb); }))
                continue;
            for (auto it = bb.begin(); it != bb.end(); ++it) {
                auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
                if (inst != nullptr && inst->getUnifiedOpcode() == op) return Anchor{&bb, inst};
            }
        }
    }
    return std::nullopt;
}

/// Early anchor candidates: the start of each block dominating the window's, inside the same
/// outer loops, and the instruction behind each s_wait_kmcnt 0 in it (kernel arguments are in
/// from there), earliest first; the window's own block last, up to the window. Only points a data
/// load issued in front of reaches.
std::vector<Anchor> earlyCandidates(Function& func, const Anchor& window,
                                    const SwPrefetchNodePlan& plan, const std::vector<Loop>& loops,
                                    const DominanceInfo& dom) {
    std::vector<const Loop*> outer;
    for (const Loop& loop : loops)
        if (loop.headerBB != plan.mainLoopHeader && loop.contains(plan.mainLoopHeader))
            outer.push_back(&loop);
    std::vector<Anchor> out;
    auto idx = dom.rpoIndex.find(window.bb);
    if (idx == dom.rpoIndex.end()) return out;
    for (unsigned i = idx->second;;) {
        BasicBlock* bb = dom.rpo[i];
        if (!std::all_of(outer.begin(), outer.end(),
                         [&](const Loop* l) { return l->contains(bb); }))
            break;
        std::vector<StinkyInstruction*> points;  // block order
        bool afterWait = true;                   // the block start counts
        for (auto it = bb->begin(); it != bb->end(); ++it) {
            auto* inst = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (inst == nullptr || isPseudoInst(inst)) continue;
            if (bb == window.bb && inst == window.at) break;
            if (afterWait) points.push_back(inst);
            afterWait = inst->getUnifiedOpcode() == GFX::s_wait_kmcnt &&
                        !inst->getSrcRegs().empty() &&
                        inst->getSrcRegs()[0].dataType == StinkyRegister::Type::LiteralInt &&
                        inst->getSrcRegs()[0].getLiteralInt() == 0;
        }
        for (auto it = points.rbegin(); it != points.rend(); ++it) out.push_back(Anchor{bb, *it});
        if (i == 0 || dom.idom[i] == DominanceInfo::kUndef || dom.idom[i] == i) break;
        i = dom.idom[i];
    }
    std::reverse(out.begin(), out.end());
    // The tree goes behind the first data load: a load issued in front of it reaches the point
    // along forward (layout order) edges, so the tree does not hold back the loads the kernel
    // starts with.
    std::unordered_map<const BasicBlock*, size_t> pos;
    for (BasicBlock& bb : func) pos.emplace(&bb, pos.size());
    const auto isDataLoad = [](const StinkyInstruction& x) {
        return isTensorLoad(x) || isGLOBALLoad(x) || isMUBUFLoad(x) || isFLATLoad(x);
    };
    std::unordered_set<const BasicBlock*> loadedAtStart;
    for (BasicBlock& bb : func) {
        if (pos[&bb] > pos[window.bb]) break;
        bool atEnd = loadedAtStart.count(&bb) != 0;
        for (auto it = bb.begin(); !atEnd && it != bb.end(); ++it)
            if (auto* x = dyn_cast<StinkyInstruction>(it.getNodePtr()); x && isDataLoad(*x))
                atEnd = true;
        if (!atEnd) continue;
        for (BasicBlock* s : bb.getSuccessors())
            if (pos[s] > pos[&bb]) loadedAtStart.insert(s);
    }
    const auto behindLoad = [&](const Anchor& c) {
        if (loadedAtStart.count(c.bb) != 0) return true;
        for (auto it = c.bb->begin(); it != c.bb->end(); ++it) {
            auto* x = dyn_cast<StinkyInstruction>(it.getNodePtr());
            if (x == c.at) return false;
            if (x != nullptr && isDataLoad(*x)) return true;
        }
        return false;
    };
    out.erase(
        std::remove_if(out.begin(), out.end(), [&](const Anchor& c) { return !behindLoad(c); }),
        out.end());
    return out;
}

}  // namespace

std::optional<SwPrefetchPathHead> insertSwPrefetchPathHead(
    Function& func, const SwPrefetchNodePlan& plan, const SwPrefetchRelPhase1Accum& layout,
    const SwPrefetchPathHeadTags& tags, SwPrefetchPathHeadAnchor anchor, GfxArchID archId,
    bool emitXnackWait, int64_t entryWindowMaxBytes, std::ostream* dbgOut) {
    if (anchor == SwPrefetchPathHeadAnchor::Off || plan.mainLoopHeader == nullptr ||
        plan.nodes.empty())
        return std::nullopt;
    const auto log = [&](const std::string& msg) {
        if (dbgOut != nullptr) *dbgOut << "[SwPrefetchPathHead] " << msg << "\n";
    };
    const std::vector<Loop> loops = detectLoops(func);
    const DominanceInfo dom = computeDominanceInfo(func);
    const std::optional<Anchor> window = findWindow(func, plan, loops, dom);
    if (!window) {
        log("no data wait in front of the main loop: no path head prefetch");
        return std::nullopt;
    }
    log("anchor W: " + window->bb->getLabel() + ", " + mnemonic(*window->at));
    auto chosen =
        std::make_unique<Planner>(func, plan, layout, tags, *window, entryWindowMaxBytes, dbgOut);
    const bool windowOk = chosen->run();
    if (anchor == SwPrefetchPathHeadAnchor::Early) {
        // The earliest block start where the tree tests what it does at the window.
        std::unique_ptr<Planner> early;
        for (const Anchor& c : earlyCandidates(func, *window, plan, loops, dom)) {
            std::ostringstream quiet;
            auto p =
                std::make_unique<Planner>(func, plan, layout, tags, c, entryWindowMaxBytes, &quiet);
            const bool ok = p->run();
            std::string why;
            if (!ok)
                why = "no tree";
            else if (windowOk && p->hasTagVars() != chosen->hasTagVars())
                why = "plsinExit / lastCopy not known";
            else if (windowOk && p->hasOneStep() != chosen->hasOneStep())
                why = "one k step not known";
            else if (windowOk && p->pathHeadNodes() != chosen->pathHeadNodes()) {
                why = "other nodes than the window's:";
                const auto mine = p->pathHeadNodes();
                for (const BasicBlock* n : chosen->pathHeadNodes())
                    if (mine.count(n) == 0) why += " -" + n->getLabel();
                for (const BasicBlock* n : mine)
                    if (chosen->pathHeadNodes().count(n) == 0) why += " +" + n->getLabel();
            }
            if (!why.empty()) {
                log("early candidate " + c.bb->getLabel() + " at " + mnemonic(*c.at) + ": " + why);
                // Its own reasons: what it could not use.
                std::istringstream lines(quiet.str());
                for (std::string line; std::getline(lines, line);)
                    if (line.find("unusable") != std::string::npos ||
                        line.find("moving") != std::string::npos ||
                        line.find("cannot") != std::string::npos ||
                        line.find("no path head prefetch") != std::string::npos)
                        log("  " + line.substr(line.find(']') + 2));
                continue;
            }
            log("anchor early: " + c.bb->getLabel() + ", in front of " + mnemonic(*c.at));
            early =
                std::make_unique<Planner>(func, plan, layout, tags, c, entryWindowMaxBytes, dbgOut);
            early->run();
            break;
        }
        if (early) {
            chosen = std::move(early);
            return chosen->emit(archId, emitXnackWait);
        }
        log("no early anchor tests what the window does: tree at the window");
    }
    if (!windowOk) return std::nullopt;
    return chosen->emit(archId, emitXnackWait);
}

void patchSwPrefetchPathHead(const SwPrefetchPathHead& pathHead,
                             const SwPrefetchRelPhase1Accum& finalLayout) {
    const auto start = [&](const BasicBlock* bb) {
        return finalLayout.layoutStart.at(const_cast<BasicBlock*>(bb));
    };
    const auto lineStart = [&](const BasicBlock* bb) {
        return start(bb) / kLineBytes * kLineBytes;
    };
    for (const SwPrefetchPathHead::Prefetch& pf : pathHead.prefetches) {
        const int64_t from = lineStart(pf.node) + pf.part * kSwPrefetchSpacingBytes;
        const int64_t nextPc =
            finalLayout.layoutGlobal.at(pf.inst) + getEffectiveBaseSizeInBytes(*pf.inst);
        setSwPrefetchInstPcRelOffset(*pf.inst, from - nextPc);
        int64_t lines = kLinesPerPrefetch;
        if (pf.until != nullptr) {
            int64_t end =
                start(pf.until) + finalLayout.blockLocalBytes.at(const_cast<BasicBlock*>(pf.until));
            if (pf.endNode != nullptr)
                end = std::min(end, lineStart(pf.endNode) + pathHead.headBytes.at(pf.endNode));
            lines = std::clamp<int64_t>((end - from + kLineBytes - 1) / kLineBytes, 1,
                                        kLinesPerPrefetch);
        }
        setSwPrefetchInstPcRelLines(*pf.inst, lines);
    }
}

}  // namespace stinkytofu
