// Static recompiler: lifts every function of a flat AArch64 module image through dynarmic's A64
// frontend and emits C++ that implements it against runtime/ops.h. The output does not depend on
// dynarmic or the emulator; dynarmic is used here only as an instruction decoder.
//
// usage: recomp <image> <load-base-hex> <functions.txt> <out-dir> <symbol-prefix>
//               [--overrides file] [--entries file] [--files N] [--text-size hex]
//   functions.txt  image offsets of function starts (hex, one per line)
//   overrides      "<offset-hex> <name>" lines: functions with native implementations; direct
//                  calls to them are emitted as dispatched calls so the native one runs
//   entries        extra block starts (offsets) inside functions, e.g. jump table targets

#include <algorithm>
#include <csetjmp>
#include <thread>
#include <atomic>
#include <pthread.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt_passes.h"
#include "dynarmic/ir/terminal.h"

using namespace Dynarmic;
namespace Term = IR::Term;

extern thread_local std::jmp_buf* g_assert_escape;

namespace {

constexpr u32 BranchToSelf = 0x14000000; // B #0

struct Module {
    std::vector<u8> image;
    u64 base = 0;
    u64 text_size = 0; // executable extent from the NSO header; 0 keeps legacy image bounds
    std::vector<u64> starts;                 // absolute guest addresses, sorted
    std::unordered_set<u64> start_set;
    std::unordered_map<u64, std::string> overrides; // absolute address -> native symbol
    std::unordered_set<u64> extra_entries;
    std::unordered_set<u64> exported; // exported functions: called through patchable slots
    std::unordered_set<u64> setjmp_targets; // calls returning twice (setjmp): host resume point at the call
    std::string prefix;

    std::optional<u32> Read(u64 vaddr) const {
        if (vaddr < base || vaddr - base + 4 > image.size()) return std::nullopt;
        if (text_size && vaddr - base + 4 > text_size) return std::nullopt;
        u32 w;
        std::memcpy(&w, &image[vaddr - base], 4);
        return w;
    }
};

std::string Hex(u64 v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%llx", static_cast<unsigned long long>(v));
    return buf;
}

std::string FnName(const Module& m, u64 addr) { return m.prefix + "_" + Hex(addr); }
std::string SlotName(const Module& m, u64 addr) { return "slot_" + m.prefix + "_" + Hex(addr); }

// Exported function symbols, from the module's dynamic symbol table.
void ReadExports(Module& m) {
    const auto u32at = [&](u64 off) { u32 v; std::memcpy(&v, &m.image[off], 4); return v; };
    const auto u64at = [&](u64 off) { u64 v; std::memcpy(&v, &m.image[off], 8); return v; };
    const u32 mod0 = u32at(4);
    u64 dyn = mod0 + (s32)u32at(mod0 + 4), symtab = 0, strtab = 0;
    for (;; dyn += 16) {
        const s64 tag = (s64)u64at(dyn);
        if (tag == 0) break;
        if (tag == 6 && !symtab) symtab = u64at(dyn + 8);
        if (tag == 5 && !strtab) strtab = u64at(dyn + 8);
    }
    for (u64 i = 1; symtab + (i + 1) * 24 <= strtab; ++i) {
        const u64 e = symtab + i * 24;
        const u8 info = m.image[e + 4];
        u16 shndx;
        std::memcpy(&shndx, &m.image[e + 6], 2);
        const u64 value = u64at(e + 8);
        if (value && shndx && (info & 0xf) == 2) m.exported.insert(m.base + value);
    }
}

A64::UserConfig MakeConfig() {
    A64::UserConfig conf{};
    conf.dczid_el0 = 4;
    return conf;
}

// Translates one block at `pc`. When `cut` is given, the block ends before any address in it
// (other than pc itself) with a fall-through LinkBlock.
void Lift(const Module& m, u64 pc, const std::unordered_set<u64>* cut, IR::Block& block) {
    const auto read = [&](u64 vaddr) -> std::optional<u32> {
        if (cut && vaddr != pc && cut->count(vaddr)) return BranchToSelf;
        return m.Read(vaddr);
    };
    A64::Translate(block, A64::LocationDescriptor{pc, {}}, read,
                   {.define_unpredictable_behaviour = true, .wall_clock_cntpct = true, .hook_hint_instructions = false});
    static const auto conf = MakeConfig();
    Optimization::Optimize(block, conf, {.vector_multiply_widen = true});
}

bool HasOp(const IR::Block& block, IR::Opcode op) {
    for (const auto& inst : block.instructions)
        if (inst.GetOpcode() == op) return true;
    return false;
}

// The target of a block that ends by setting a constant PC (e.g. after MSR FPCR).
std::optional<u64> ConstantSetPC(const IR::Block& block) {
    std::optional<u64> pc;
    for (const auto& inst : block.instructions)
        if (inst.GetOpcode() == IR::Opcode::A64SetPC)
            pc = inst.GetArg(0).IsImmediate() ? std::optional<u64>(inst.GetArg(0).GetU64()) : std::nullopt;
    return pc;
}

std::optional<u64> PushedReturn(const IR::Block& block) {
    for (const auto& inst : block.instructions)
        if (inst.GetOpcode() == IR::Opcode::PushRSB) return inst.GetArg(0).GetU64();
    return std::nullopt;
}

void CollectLeaf(const Term::LeafTerminal& t, std::vector<u64>& out) {
    std::visit([&](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, Term::LinkBlock> || std::is_same_v<T, Term::LinkBlockFast>)
            out.push_back(A64::LocationDescriptor{x.next}.PC());
    }, t);
}

void CollectTargets(const Term::Terminal& t, std::vector<u64>& out) {
    std::visit([&](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, Term::LeafTerminal>) {
            CollectLeaf(x, out);
        } else if constexpr (std::is_same_v<T, Term::If> || std::is_same_v<T, Term::CheckBit>) {
            CollectLeaf(x.then_, out);
            CollectLeaf(x.else_, out);
        } else if constexpr (std::is_same_v<T, Term::CheckHalt>) {
            CollectLeaf(x.else_, out);
        }
    }, t);
}

// SIMD register numbers overlap the GPR encodings. Decode writes rather than
// treating an instruction's low five bits as a general-purpose destination.
bool WritesGpr(const Module& m, u64 pc, u32 reg) {
    IR::Block block{A64::LocationDescriptor{pc, {}}};
    A64::Translate(block, A64::LocationDescriptor{pc, {}},
        [&](u64 at) -> std::optional<u32> { return at==pc?m.Read(at):BranchToSelf; },
        {.define_unpredictable_behaviour=true,.wall_clock_cntpct=true,.hook_hint_instructions=false});
    for(const auto& inst:block.instructions)
        if((inst.GetOpcode()==IR::Opcode::A64SetX||inst.GetOpcode()==IR::Opcode::A64SetW)&&
           static_cast<u32>(inst.GetArg(0).GetA64RegRef())==reg)return true;
    return false;
}

// Recovers the targets of a compiler-generated jump table ending in `br` at br_pc:
//   adrp/add Xt, table ; ldr{b,h,sb,sh,sw,w} We, [Xt, Xi{, lsl #s}] ; adr Xb, base ;
//   add Xb, Xb, Xe, {lsl,sxt?} #2 ; br Xb
// The entry count comes from a preceding `cmp Wi/Xi, #n` (n + 1 entries); without one, entries
// are read while they stay inside the function.
std::vector<u64> FindJumpTable(const Module& m, u64 br_pc, u64 start, u64 end) {
    std::vector<u64> targets;
    const auto word = [&](u64 pc) -> u32 { auto w = m.Read(pc); return w ? *w : 0; };
    const u32 br = word(br_pc);
    if ((br & 0xfffffc1fu) != 0xd61f0000u) return targets;
    const u32 xb = (br >> 5) & 31;
    // add Xb, Xn, Xe (shifted or extended register)
    u64 pc = br_pc;
    u32 xn = 99, xe = 99, shift = 0;
    for (int i = 0; i < 64 && pc > start; ++i) {
        pc -= 4;
        const u32 w = word(pc);
        if (!WritesGpr(m,pc,xb)) continue;
        if ((w & 0xff200000u) == 0x8b000000u) { xn = (w >> 5) & 31; xe = (w >> 16) & 31; shift = (w >> 10) & 63; break; }
        if ((w & 0xffe00000u) == 0x8b200000u) { xn = (w >> 5) & 31; xe = (w >> 16) & 31; shift = (w >> 10) & 7; break; }
        return targets;
    }
    if (xe == 99) return targets;
    // The entry load, the base (adr into xn, or the table register itself) and the table address.
    u32 entry_size = 0, xt = 99, xi = 99;
    u64 load_pc = 0;
    bool entry_signed = false;
    std::optional<u64> base, table;
    const u64 add_pc = pc;
    for (u64 q = add_pc; q > start && q + 0x2000 > add_pc;) {
        q -= 4;
        const u32 w = word(q);
        const u32 rd = w & 31;
        // opc distinguishes LDR (1) from sign-extending loads (2/3). Do not
        // include it in the class mask: LDRSW tables use signed byte offsets.
        const u32 load_size = w >> 30, load_opc = (w >> 22) & 3;
        const bool scalar_load = (w & 0x3f200c00u) == 0x38200800u && load_opc != 0 &&
                                 !(load_size == 3 && load_opc >= 2) && !(load_size >= 2 && load_opc == 3);
        if (!entry_size && rd == xe && scalar_load) {
            // load (register offset): size in bits 30-31, opc in 22-23
            const u32 size = w >> 30, opc = (w >> 22) & 3;
            entry_size = 1u << size;
            entry_signed = opc >= 2;
            xt = (w >> 5) & 31;
            xi = (w >> 16) & 31;
            load_pc = q;
            continue;
        }
        if (!base && rd == xn && xn != xt && (w & 0x9f000000u) == 0x10000000u) { // adr
            const s64 imm = (s64)(((w >> 5) & 0x7ffff) << 2 | ((w >> 29) & 3)) << 43 >> 43;
            base = q + imm;
            continue;
        }
        if (entry_size && !table && rd == xt) {
            if ((w & 0xff800000u) == 0x91000000u && ((w >> 5) & 31) == xt) { // add xt, xt, #lo12
                const u32 imm = (w >> 10) & 0xfff;
                // find the adrp
                for (u64 r = q; r > start && r + 0x400 > q;) {
                    r -= 4;
                    const u32 a = word(r);
                    if ((a & 0x9f00001fu) == (0x90000000u | xt)) {
                        const s64 page = (s64)(((a >> 5) & 0x7ffff) << 2 | ((a >> 29) & 3)) << 43 >> 31;
                        table = (r & ~0xfffULL) + page + imm;
                        break;
                    }
                }
                break;
            }
            if ((w & 0x9f000000u) == 0x10000000u) { // adr xt, table
                const s64 imm = (s64)(((w >> 5) & 0x7ffff) << 2 | ((w >> 29) & 3)) << 43 >> 43;
                table = q + imm;
                break;
            }
        }
    }
    if (!entry_size) return targets;
    if (!base && xn != xt) return targets;
    // Bound: cmp Wi/Xi, #n (subs zr, xi, #n)
    u64 count = 0;
    for (u64 q = load_pc; q > start && q + 0x200 > load_pc;) {
        q -= 4;
        const u32 w = word(q);
        if ((w & 0x7f80001fu) == 0x7100001fu && ((w >> 5) & 31) == xi) {
            count = ((w >> 10) & 0xfff) << (((w >> 22) & 1) ? 12 : 0);
            count += 1;
            break;
        }
        // Compilers often copy the checked index into a temporary for the load.
        // Follow that copy before looking for a bound, otherwise an unrelated
        // older CMP on the temporary can truncate the table to one entry.
        if ((w & 0x7fe0ffe0u) == 0x2a0003e0u && (w & 31) == xi) {
            xi = (w >> 16) & 31;
            continue;
        }
        // Other arithmetic definitions invalidate a preceding bound. Branches
        // and stores do not define their low-five-bit register operand.
        if (WritesGpr(m,q,xi)) break;
    }
    // A loop predecessor may materialize the table after the dispatch. A
    // backward scan can also pick up an unrelated, older value of that register.
    // Prefer a unique candidate whose entire bounded table stays in the function.
    std::set<u64> candidates;
    for (u64 q = start; q + 8 <= end; q += 4) {
        const u32 a = word(q);
        if ((a & 0x9f00001fu) != (0x90000000u | xt)) continue;
        const s64 page = (s64)(((a >> 5) & 0x7ffff) << 2 | ((a >> 29) & 3)) << 43 >> 31;
        for (u64 r = q + 4; r < end && r <= q + 16; r += 4) {
            const u32 add = word(r);
            if ((add & 0xffc003ffu) == (0x91000000u | (xt << 5) | xt)) {
                candidates.insert((q & ~0xfffULL) + page + ((add >> 10) & 0xfff));
                break;
            }
        }
    }
    const auto entryTarget = [&](u64 candidate, u64 k) -> std::optional<u64> {
        const u64 at = candidate + k * entry_size;
        if (at < m.base || at + entry_size > m.base + m.image.size()) return {};
        s64 e = 0;
        std::memcpy(&e, &m.image[at - m.base], entry_size);
        if (entry_signed) e = (e << (64 - 8 * entry_size)) >> (64 - 8 * entry_size);
        const u64 t = (xn == xt ? candidate : *base) + ((u64)e << shift);
        if (t < start || t >= end || (t & 3)) return {};
        return t;
    };
    if (count && count <= 4096) {
        std::vector<u64> valid;
        if (table) candidates.insert(*table);
        for (u64 candidate : candidates) {
            bool complete = true;
            for (u64 k = 0; k < count; ++k) {
                if (!entryTarget(candidate, k)) { complete = false; break; }
            }
            if (complete) valid.push_back(candidate);
        }
        if (valid.size() == 1) table = valid.front();
    }
    if (!table && candidates.size() == 1) table = *candidates.begin();
    if (!table) return targets;
    const u64 limit = count ? count : 4096;

    for (u64 k = 0; k < limit; ++k) {
        const auto t = entryTarget(*table, k);
        if (!t) {
            if (count) continue;
            break;
        }
        targets.push_back(*t);
    }
    return targets;
}

// Address-taken code: relocated data pointers into the code range (vtables, callback tables) and
// code addresses materialized with ADR / ADRP+ADD outside the current function. Functions reached
// only through pointers often have no unwind entry.
void AddAddressTakenFunctions(Module& m, const std::vector<u64>& sorted) {
    const u64 code_end = m.text_size ? m.base + m.text_size : sorted.back() + 0x10000;
    const auto u32at = [&](u64 off) { u32 v; std::memcpy(&v, &m.image[off], 4); return v; };
    const auto u64at = [&](u64 off) { u64 v; std::memcpy(&v, &m.image[off], 8); return v; };
    const auto plausible = [&](u64 target) {
        if (target < m.base || target >= code_end || (target & 3)) return false;
        const auto w = m.Read(target);
        return w && *w != 0;
    };
    size_t added = 0;
    // RELR-relocated words hold module offsets in the file.
    const u32 mod0 = u32at(4);
    u64 dyn = mod0 + (s32)u32at(mod0 + 4), relr = 0, relr_size = 0;
    for (;; dyn += 16) {
        const s64 tag = (s64)u64at(dyn);
        if (tag == 0) break;
        if (tag == 36) relr = u64at(dyn + 8);
        if (tag == 35) relr_size = u64at(dyn + 8);
    }
    const auto consider = [&](u64 where) {
        const u64 target = m.base + u64at(where);
        if (plausible(target) && m.start_set.insert(target).second) ++added;
    };
    u64 where = 0;
    for (u64 off = 0; off < relr_size; off += 8) {
        u64 entry = u64at(relr + off);
        if ((entry & 1) == 0) {
            where = entry;
            consider(where);
            where += 8;
        } else {
            for (int i = 0; (entry >>= 1) != 0; ++i)
                if (entry & 1) consider(where + i * 8);
            where += 63 * 8;
        }
    }
    // ADR / ADRP+ADD in code.
    for (size_t i = 0; i < sorted.size(); ++i) {
        const u64 end = i + 1 < sorted.size() ? sorted[i + 1] : sorted[i] + 4;
        for (u64 pc = sorted[i]; pc < end; pc += 4) {
            const auto w = m.Read(pc);
            if (!w) break;
            u64 target = 0;
            if ((*w & 0x9f000000u) == 0x10000000u) {
                target = pc + ((s64)(((*w >> 5) & 0x7ffff) << 2 | ((*w >> 29) & 3)) << 43 >> 43);
            } else if ((*w & 0x9f000000u) == 0x90000000u) {
                const auto next = m.Read(pc + 4);
                const u32 rd = *w & 31;
                if (next && (*next & 0xff800000u) == 0x91000000u && ((*next >> 5) & 31) == rd && (*next & 31) == rd)
                    target = (pc & ~0xfffULL) + ((s64)(((*w >> 5) & 0x7ffff) << 2 | ((*w >> 29) & 3)) << 43 >> 31) +
                             ((*next >> 10) & 0xfff);
            }
            if (target && (target < sorted[i] || target >= end) && plausible(target) && m.start_set.insert(target).second)
                ++added;
        }
    }
    std::fprintf(stderr, "%zu address-taken functions added\n", added);
}

struct FunctionPlan {
    u64 start, end;
    std::vector<u64> labels; // sorted
};

// Finds the block starts of one function by following branches from its entry.
FunctionPlan Discover(const Module& m, u64 start, u64 end) {
    std::set<u64> labels{start};
    std::vector<u64> work{start};
    for (u64 e : m.extra_entries)
        if (e > start && e < end && labels.insert(e).second) work.push_back(e);
    while (!work.empty()) {
        const u64 pc = work.back();
        work.pop_back();
        IR::Block block{A64::LocationDescriptor{pc, {}}};
        Lift(m, pc, nullptr, block);
        std::vector<u64> next;
        const auto ret = PushedReturn(block);
        if (ret) {
            next.push_back(*ret); // the call returns here
        } else {
            CollectTargets(block.GetTerminal(), next);
            if (const auto pc = ConstantSetPC(block)) next.push_back(*pc);
            else if (HasOp(block, IR::Opcode::A64SetPC)) {
                const u64 br_pc = A64::LocationDescriptor{block.EndLocation()}.PC() - 4;
                for (u64 t : FindJumpTable(m, br_pc, start, end)) next.push_back(t);
            }
        }
        // A call block's LinkBlock is the callee, not a label of this function.
        for (u64 t : next) {
            if (t >= start && t < end && (t != start || !ret) && labels.insert(t).second) work.push_back(t);
        }
    }
    return {start, end, {labels.begin(), labels.end()}};
}


// ---- the flags in a local ---------------------------------------------------------------------------------------------
// A function keeps NZCV in a local of its own, so a compare's flags word that nothing reads is never built or stored. The
// procedure call standard passes no flags into a function and none out of it. Code that does not follow it (a function
// the range split in two, a compiler-outlined piece) is found here: a function that may read the flags before it writes
// them ("in": its callers store theirs first), and a call whose flags are read after it returns (the caller stores and
// reloads; a direct callee keeps its flags in the Cpu, as do the functions it ends in).
struct FlagExit {
    enum Call : u8 { None, Direct, Indirect } call = None;
    enum Next : u8 { Leave, Local, Tail } next = Leave;
    u64 callee = 0, target = 0;
};
struct BlockSum {
    u64 label = 0;
    bool use = false, def = false;
    std::vector<FlagExit> exits;
};
struct FnSum {
    u64 start = 0;
    std::vector<BlockSum> blocks;
};
struct FlagInfo {
    bool enabled = false;
    std::unordered_set<u64> in, out;
};

bool ReadsFlags(IR::Opcode op) {
    using Op = IR::Opcode;
    return op == Op::A64GetCFlag || op == Op::A64GetNZCVRaw || op == Op::ConditionalSelect32 ||
           op == Op::ConditionalSelect64 || op == Op::ConditionalSelectNZCV;
}

BlockSum Summarize(const Module& m, const IR::Block& block, u64 label, const std::unordered_set<u64>& labels, u64 start, u64 end) {
    BlockSum b;
    b.label = label;
    bool has_set_pc = false;
    for (const auto& inst : block.instructions) {
        const auto op = inst.GetOpcode();
        if (ReadsFlags(op) && !b.def) b.use = true;
        if (op == IR::Opcode::A64SetNZCV || op == IR::Opcode::A64SetNZCVRaw) b.def = true;
        if (op == IR::Opcode::A64SetPC) has_set_pc = true;
    }
    const auto pushed = PushedReturn(block);
    const auto constant_pc = ConstantSetPC(block);
    const auto next = [&](FlagExit e, u64 target) {
        e.next = labels.count(target) ? FlagExit::Local : FlagExit::Tail;
        e.target = target;
        b.exits.push_back(e);
    };
    const auto leaf = [&](const Term::LeafTerminal& t) {
        std::visit([&](const auto& x) {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, Term::LinkBlock> || std::is_same_v<T, Term::LinkBlockFast>) {
                const u64 target = A64::LocationDescriptor{x.next}.PC();
                if (pushed) next({FlagExit::Direct, FlagExit::Leave, target, 0}, *pushed);
                else next({}, target);
            } else if constexpr (std::is_same_v<T, Term::PopRSBHint>) {
                if (pushed) next({}, *pushed);
                else b.exits.push_back({});
            } else if constexpr (std::is_same_v<T, Term::FastDispatchHint> || std::is_same_v<T, Term::ReturnToDispatch>) {
                if (!has_set_pc) b.exits.push_back({});
                else if (constant_pc && !pushed) next({}, *constant_pc);
                else if (pushed) next({FlagExit::Indirect, FlagExit::Leave, 0, 0}, *pushed);
                else {
                    const u64 br_pc = A64::LocationDescriptor{block.EndLocation()}.PC() - 4;
                    for (u64 t : FindJumpTable(m, br_pc, start, end))
                        if (labels.count(t)) next({}, t);
                    b.exits.push_back({});
                }
            } else {
                b.exits.push_back({});
            }
        }, t);
    };
    bool reads_at_end = false;
    std::visit([&](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, Term::LeafTerminal>) leaf(x);
        else if constexpr (std::is_same_v<T, Term::If>) { reads_at_end = true; leaf(x.then_); leaf(x.else_); }
        else if constexpr (std::is_same_v<T, Term::CheckBit>) { leaf(x.then_); leaf(x.else_); }
        else if constexpr (std::is_same_v<T, Term::CheckHalt>) leaf(x.else_);
        else b.exits.push_back({});
    }, block.GetTerminal());
    if (reads_at_end && !b.def) b.use = true;
    return b;
}

// Which blocks may read the flags they are entered with (by label).
std::unordered_set<u64> FlagsLiveIn(const FnSum& f, const std::unordered_set<u64>& in) {
    std::unordered_set<u64> live;
    for (bool changed = true; changed;) {
        changed = false;
        for (size_t i = f.blocks.size(); i-- > 0;) {
            const BlockSum& b = f.blocks[i];
            if (live.count(b.label)) continue;
            bool l = b.use;
            if (!l && !b.def) {
                for (const FlagExit& e : b.exits) {
                    if (e.call == FlagExit::Direct) l = l || in.count(e.callee);
                    else if (e.call == FlagExit::Indirect) continue;
                    else if (e.next == FlagExit::Local) l = l || live.count(e.target);
                    else if (e.next == FlagExit::Tail) l = l || in.count(e.target);
                }
            }
            if (l) { live.insert(b.label); changed = true; }
        }
    }
    return live;
}

bool LiveAfterCall(const FlagExit& e, const std::unordered_set<u64>& live, const std::unordered_set<u64>& in) {
    if (e.call == FlagExit::None) return false;
    return e.next == FlagExit::Local ? live.count(e.target) != 0 : e.next == FlagExit::Tail && in.count(e.target) != 0;
}

const char* CType(IR::Type t) {
    switch (t) {
    case IR::Type::U1: return "bool";
    case IR::Type::U8: return "u8";
    case IR::Type::U16: return "u16";
    case IR::Type::U32: return "u32";
    case IR::Type::U64: return "u64";
    case IR::Type::U128: return "V128";
    case IR::Type::NZCVFlags: return "u32";
    case IR::Type::Table: return "VTable";
    default: return nullptr;
    }
}

class Emitter {
public:
    Emitter(const Module& m, std::ostream& os, std::set<std::string>& externs, const FlagInfo& fi)
        : m(m), os(os), externs(externs), fi(fi) {}

    bool self_dispatch = false;                      // set before Function(): see there
    bool uses_dispatch = false, uses_setjmp = false; // what Function() found

    void Function(const FunctionPlan& plan) {
        labels = std::unordered_set<u64>(plan.labels.begin(), plan.labels.end());
        plan_ = &plan;
        // A function's computed jumps go to one switch over all its blocks. In a very large function that makes one
        // loop of the whole function, and the compiler's loop passes take minutes over it (the largest: 250 s of
        // compiling, four fifths of it there). Such a function (self_dispatch) is entered with the block to start at,
        // the switch is only reached from its head, and a computed jump is a tail call of the function itself.
        const std::string name = FnName(m, plan.start);
        if (self_dispatch) {
            os << "static void " << name << "_at(RT_CPU_OWN c, u64 next_pc);\n";
            os << "void " << name << "(RT_CPU_OWN c) { " << name << "_at(c, 0x" << Hex(plan.start) << "ULL); }\n";
            os << "static void " << name << "_at(RT_CPU_OWN c, u64 next_pc) {\n";
            os << "    bool check_bit = false; (void)check_bit;\n";
        } else {
            os << "void " << name << "(RT_CPU_OWN c) {\n";
            os << "    u64 next_pc; bool check_bit = false; (void)next_pc; (void)check_bit;\n";
        }
        uses_dispatch = false; uses_setjmp = false;
        local_flags = fi.enabled && !fi.out.count(plan.start);
        NZ = local_flags ? "nzcv" : "c->nzcv";
        std::vector<std::unique_ptr<IR::Block>> blocks;
        FnSum sum{plan.start, {}};
        for (u64 label : plan.labels) {
            blocks.push_back(std::make_unique<IR::Block>(A64::LocationDescriptor{label, {}}));
            Lift(m, label, &labels, *blocks.back());
            if (local_flags) sum.blocks.push_back(Summarize(m, *blocks.back(), label, labels, plan.start, plan.end));
        }
        live.clear();
        if (local_flags) {
            live = FlagsLiveIn(sum, fi.in);
            os << "    u32 nzcv = c->nzcv;\n";
        }
        if (self_dispatch) os << "    if (next_pc != 0x" << Hex(plan.start) << "ULL) goto local_dispatch;\n";
        for (size_t i = 0; i < blocks.size(); ++i) Block(*blocks[i], plan.labels[i]);
        if (uses_dispatch || self_dispatch) {
            os << "local_dispatch:\n    switch (next_pc) {\n";
            for (u64 l : plan.labels) os << "    case 0x" << Hex(l) << "ULL: goto L_" << Hex(l) << ";\n";
            os << "    default: rt_call(c, next_pc); return;\n    }\n";
        }
        os << "}\n\n";
    }

    // (around: the caller's flags are read after the call returns)
    std::string Call(u64 target, bool around = false) {
        if (local_flags && (around || fi.in.count(target)))
            return "c->nzcv = nzcv; " + CallInner(target) + (around ? " nzcv = c->nzcv;" : "");
        return CallInner(target);
    }
    std::string CallInner(u64 target) {
        if (m.setjmp_targets.count(target)) {
            // setjmp returns again when the guest longjmps: the runtime's native longjmp restores
            // the registers saved here and resumes this frame after the call.
            externs.insert("!setjmp"); uses_setjmp = true;
            return "if (RT_SETJMP(rt_setjmp_frame(c)) == 0) { " + PlainCall(target) + " }";
        }
        return PlainCall(target);
    }
    std::string PlainCall(u64 target) {
        if (m.overrides.count(target)) return "rt_call(c, 0x" + Hex(target) + "ULL);";
        if (m.exported.count(target)) {
            externs.insert("@" + SlotName(m, target));
            return "RT_QUIET(" + SlotName(m, target) + ")(c);";
        }
        if (m.start_set.count(target)) {
            externs.insert(FnName(m, target));
            return FnName(m, target) + "(c);";
        }
        return "rt_call(c, 0x" + Hex(target) + "ULL);";
    }

private:
    const Module& m;
    std::ostream& os;
    std::set<std::string>& externs;
    const FlagInfo& fi;
    bool local_flags = false;
    std::string NZ = "c->nzcv";
    std::unordered_set<u64> live; // labels entered with flags that may be read
    std::unordered_set<u64> labels;
    const FunctionPlan* plan_ = nullptr;
    std::unordered_map<const IR::Inst*, std::string> names;
    std::unordered_map<const IR::Inst*, std::string> flags;
    unsigned counter = 0;
    std::optional<u64> pushed_return;
    bool has_set_pc = false;
    u64 current_label = 0;
    std::optional<u64> constant_pc;

    std::string Arg(const IR::Value& v) {
        if (!v.IsImmediate()) {
            const IR::Inst* inst = v.GetInstRecursive();
            auto it = names.find(inst);
            if (it == names.end()) throw std::runtime_error("use of unnamed value");
            return it->second;
        }
        switch (v.GetType()) {
        case IR::Type::U1: return v.GetU1() ? "true" : "false";
        case IR::Type::U8: return std::to_string(v.GetU8());
        case IR::Type::U16: return std::to_string(v.GetU16());
        case IR::Type::U32: return "0x" + Hex(v.GetU32()) + "u";
        case IR::Type::U64: return "0x" + Hex(v.GetU64()) + "ULL";
        case IR::Type::A64Reg: return std::to_string(static_cast<int>(v.GetA64RegRef()));
        case IR::Type::A64Vec: return std::to_string(static_cast<int>(v.GetA64VecRef()));
        case IR::Type::Cond: return std::to_string(static_cast<int>(v.GetCond()));
        case IR::Type::AccType: return std::to_string(static_cast<int>(v.GetAccType()));
        case IR::Type::Void: return "NoVec{}"; // unused table slot
        default: throw std::runtime_error("unsupported immediate type");
        }
    }

    void Block(IR::Block& block, u64 label) {
        names.clear();
        flags.clear();
        pushed_return = PushedReturn(block);
        constant_pc = ConstantSetPC(block);
        current_label = label;
        has_set_pc = false;
        os << "L_" << Hex(label) << ": {\n";
        for (auto& inst : block.instructions) Inst(inst);
        os << "    ";
        Terminal(block.GetTerminal());
        os << "\n}\n";
    }

    std::string NewName(const IR::Inst& inst) {
        std::string n = "v" + std::to_string(counter++);
        names[&inst] = n;
        return n;
    }

    std::string Args(const IR::Inst& inst, size_t from = 0) {
        std::string s;
        for (size_t i = from; i < inst.NumArgs(); ++i) {
            if (!s.empty()) s += ", ";
            s += Arg(inst.GetArg(i));
        }
        return s;
    }

    void Inst(IR::Inst& inst) {
        using Op = IR::Opcode;
        const Op op = inst.GetOpcode();
        const std::string name_of_op{IR::GetNameOf(op)};
        auto define = [&](const std::string& expr) {
            const char* type = CType(inst.GetType());
            if (!type) throw std::runtime_error("no C type for " + name_of_op);
            os << "    " << type << " " << NewName(inst) << " = " << expr << ";\n";
        };
        switch (op) {
        case Op::Void: case Op::Identity: case Op::PushRSB: return;
        case Op::A64GetX: define("c->x[" + Arg(inst.GetArg(0)) + "]"); return;
        case Op::A64GetW: define("(u32)c->x[" + Arg(inst.GetArg(0)) + "]"); return;
        case Op::A64SetX: os << "    c->x[" << Arg(inst.GetArg(0)) << "] = " << Arg(inst.GetArg(1)) << ";\n"; return;
        case Op::A64SetW: os << "    c->x[" << Arg(inst.GetArg(0)) << "] = (u64)" << Arg(inst.GetArg(1)) << ";\n"; return;
        case Op::A64GetSP: define("c->sp"); return;
        case Op::A64SetSP: os << "    c->sp = " << Arg(inst.GetArg(0)) << ";\n"; return;
        case Op::A64GetS: define("op_GetS(c->v[" + Arg(inst.GetArg(0)) + "])"); return;
        case Op::A64GetD: define("op_GetD(c->v[" + Arg(inst.GetArg(0)) + "])"); return;
        case Op::A64GetQ: define("c->v[" + Arg(inst.GetArg(0)) + "]"); return;
        case Op::A64SetS: os << "    c->v[" << Arg(inst.GetArg(0)) << "] = op_GetS(" << Arg(inst.GetArg(1)) << ");\n"; return;
        case Op::A64SetD: os << "    c->v[" << Arg(inst.GetArg(0)) << "] = op_GetD(" << Arg(inst.GetArg(1)) << ");\n"; return;
        case Op::A64SetQ: os << "    c->v[" << Arg(inst.GetArg(0)) << "] = " << Arg(inst.GetArg(1)) << ";\n"; return;
        case Op::A64GetCFlag: define("((" + NZ + " >> 29) & 1) != 0"); return;
        case Op::A64GetNZCVRaw: define(NZ); return;
        case Op::A64SetNZCVRaw: os << "    " << NZ << " = " << Arg(inst.GetArg(0)) << " & 0xf0000000u;\n"; return;
        case Op::A64SetNZCV: os << "    " << NZ << " = " << Arg(inst.GetArg(0)) << ";\n"; return;
        case Op::A64GetFPCR: define("c->fpcr"); return;
        case Op::A64SetFPCR: os << "    rt_set_fpcr(c, " << Arg(inst.GetArg(0)) << ");\n"; return;
        case Op::A64GetFPSR: define("c->fpsr"); return;
        case Op::A64SetFPSR: os << "    c->fpsr = " << Arg(inst.GetArg(0)) << ";\n"; return;
        case Op::A64GetTPIDR: define("c->tpidr"); return;
        case Op::A64SetTPIDR: os << "    c->tpidr = " << Arg(inst.GetArg(0)) << ";\n"; return;
        case Op::A64GetTPIDRRO: define("c->tpidrro"); return;
        case Op::A64SetPC: os << "    next_pc = " << Arg(inst.GetArg(0)) << ";\n"; has_set_pc = true; return;
        case Op::A64SetCheckBit: os << "    check_bit = " << Arg(inst.GetArg(0)) << ";\n"; return;
        case Op::A64DataMemoryBarrier: case Op::A64DataSynchronizationBarrier:
            os << "    __atomic_thread_fence(__ATOMIC_SEQ_CST);\n"; return;
        case Op::A64InstructionSynchronizationBarrier: case Op::A64ClearExclusive:
            if (op == Op::A64ClearExclusive) os << "    c->excl_valid = false;\n";
            return;
        case Op::A64ExceptionRaised:
            os << "    rt_exception(c, " << Arg(inst.GetArg(0)) << ", " << Arg(inst.GetArg(1)) << "); return;\n"; return;
        case Op::A64CallSupervisor:
            os << "    c->pc = 0x" << Hex(current_label) << "ULL; rt_svc(c, " << Arg(inst.GetArg(0)) << ");\n"; return;
        case Op::A64GetCNTPCT: define("rt_cntpct()"); return;
        case Op::A64GetCNTFRQ: define("19200000u"); return;
        case Op::A64GetCTR: define("0x8444c004u"); return;
        case Op::A64GetDCZID: define("4u"); return;
        case Op::A64DataCacheOperationRaised: case Op::A64InstructionCacheOperationRaised: return;
        case Op::ConditionalSelect32: case Op::ConditionalSelect64: case Op::ConditionalSelectNZCV:
            define("rt_cond(" + NZ + ", " + Arg(inst.GetArg(0)) + ") ? " + Arg(inst.GetArg(1)) + " : " + Arg(inst.GetArg(2)));
            return;
        case Op::GetNZCVFromOp: case Op::GetCarryFromOp: case Op::GetOverflowFromOp: {
            const IR::Inst* parent = inst.GetArg(0).GetInstRecursive();
            const std::string f = flags.at(parent);
            if (op == Op::GetNZCVFromOp) define(f);
            else if (op == Op::GetCarryFromOp) define("((" + f + " >> 29) & 1) != 0");
            else define("((" + f + " >> 28) & 1) != 0");
            return;
        }
        default: break;
        }
        std::string fn = name_of_op;
        if (fn.rfind("A64", 0) == 0) fn = fn.substr(3);
        const bool memory = fn.rfind("ReadMemory", 0) == 0 || fn.rfind("WriteMemory", 0) == 0;
        const bool exclusive = fn.rfind("Exclusive", 0) == 0;
        std::string call;
        if (memory) {
            call = "op_" + fn + "(" + Args(inst, 1) + ")"; // drop the pc argument
        } else if (exclusive) {
            call = "op_" + fn + "(c, " + Args(inst, 1) + ")";
        } else {
            call = "op_" + fn + "(" + Args(inst) + ")";
        }
        const bool wants_flags = inst.GetAssociatedPseudoOperation(Op::GetNZCVFromOp) ||
                                 inst.GetAssociatedPseudoOperation(Op::GetCarryFromOp) ||
                                 inst.GetAssociatedPseudoOperation(Op::GetOverflowFromOp);
        if (inst.GetType() == IR::Type::Void) {
            os << "    " << call << ";\n";
            return;
        }
        define(call);
        if (wants_flags) {
            const std::string f = "f" + std::to_string(counter++);
            flags[&inst] = f;
            os << "    u32 " << f << " = flags_" << fn << "(" << Args(inst) << ");\n";
        }
    }

    bool LiveAfter(u64 ret) const {
        return local_flags && (labels.count(ret) ? live.count(ret) != 0 : fi.in.count(ret) != 0);
    }

    void Goto(u64 target) {
        if (labels.count(target)) {
            os << "goto L_" << Hex(target) << ";";
        } else {
            os << Emitter::Call(target) << " return;";
        }
    }

    void Leaf(const Term::LeafTerminal& t) {
        std::visit([&](const auto& x) {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, Term::LinkBlock> || std::is_same_v<T, Term::LinkBlockFast>) {
                const u64 target = A64::LocationDescriptor{x.next}.PC();
                if (pushed_return) {
                    os << Emitter::Call(target, LiveAfter(*pushed_return)) << " ";
                    Goto(*pushed_return);
                } else {
                    Goto(target);
                }
            } else if constexpr (std::is_same_v<T, Term::PopRSBHint>) {
                // SVC lifts as PushRSB(next) + PopRSBHint: execution continues after it.
                if (pushed_return) Goto(*pushed_return);
                else os << "return;";
            } else if constexpr (std::is_same_v<T, Term::FastDispatchHint> || std::is_same_v<T, Term::ReturnToDispatch>) {
                if (!has_set_pc) {
                    os << "rt_unreachable(c, 0x" << Hex(plan_->start) << "ULL); return;";
                } else if (constant_pc && !pushed_return) {
                    Goto(*constant_pc);
                } else if (pushed_return) {
                    if (LiveAfter(*pushed_return)) os << "c->nzcv = nzcv; rt_call(c, next_pc); nzcv = c->nzcv; ";
                    else os << "rt_call(c, next_pc); ";
                    Goto(*pushed_return);
                } else {
                    // Indirect jump: a local label (jump table) or a tail call, resolved by the
                    // function's shared dispatch switch.
                    if (self_dispatch) os << "{ " << (local_flags ? "c->nzcv = nzcv; " : "") << "[[clang::musttail]] return " << FnName(m, plan_->start) << "_at(c, next_pc); }";
                    else os << "goto local_dispatch;";
                    uses_dispatch = true;
                }
            } else {
                os << "rt_unreachable(c, 0x" << Hex(plan_->start) << "ULL); return;";
            }
        }, t);
    }

    void Terminal(const Term::Terminal& t) {
        std::visit([&](const auto& x) {
            using T = std::decay_t<decltype(x)>;
            if constexpr (std::is_same_v<T, Term::LeafTerminal>) {
                Leaf(x);
            } else if constexpr (std::is_same_v<T, Term::If>) {
                os << "if (rt_cond(" << NZ << ", " << static_cast<int>(x.if_) << ")) { ";
                Leaf(x.then_);
                os << " } else { ";
                Leaf(x.else_);
                os << " }";
            } else if constexpr (std::is_same_v<T, Term::CheckBit>) {
                os << "if (check_bit) { ";
                Leaf(x.then_);
                os << " } else { ";
                Leaf(x.else_);
                os << " }";
            } else if constexpr (std::is_same_v<T, Term::CheckHalt>) {
                Leaf(x.else_);
            } else {
                os << "rt_unreachable(c, 0x" << Hex(plan_->start) << "ULL); return;";
            }
        }, t);
    }
};

// Writes only when the content changed, so unchanged generated files are not rebuilt.
void WriteIfChanged(const std::string& path, const std::string& content) {
    {
        std::ifstream f(path, std::ios::binary);
        if (f) {
            std::string old((std::istreambuf_iterator<char>(f)), {});
            if (old == content) return;
        }
    }
    std::ofstream(path, std::ios::binary) << content;
}

std::vector<u8> ReadFile(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f), {}};
}

} // namespace

// Runs f(i) for every i in [begin, end) on all the processors (RECOMP_THREADS=<n> sets how many; 1: in order on this
// thread). The threads have large stacks, as the main thread has: the longest functions go deep.
template <typename F> void ParallelFor(size_t begin, size_t end, F f) {
    unsigned n = std::max(1u, std::thread::hardware_concurrency());
    if (const char* e = std::getenv("RECOMP_THREADS")) n = (unsigned)std::max(1, std::atoi(e));
    n = (unsigned)std::min<size_t>(n, end - begin);
    if (n <= 1) { for (size_t i = begin; i < end; ++i) f(i); return; }
    std::atomic<size_t> next{begin};
    struct Job { std::atomic<size_t>* next; size_t end; F* f; } job{&next, end, &f};
    const auto run = [](void* p) -> void* {
        Job& j = *static_cast<Job*>(p);
        for (;;) { const size_t i = j.next->fetch_add(1); if (i >= j.end) break; (*j.f)(i); }
        return nullptr;
    };
    pthread_attr_t attr; pthread_attr_init(&attr); pthread_attr_setstacksize(&attr, 256u << 20);
    std::vector<pthread_t> threads(n);
    unsigned started = 0;
    for (; started < n; ++started) if (pthread_create(&threads[started], &attr, run, &job) != 0) break;
    pthread_attr_destroy(&attr);
    if (!started) run(&job);
    for (unsigned i = 0; i < started; ++i) pthread_join(threads[i], nullptr);
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: recomp <image> <base> <functions> <out-dir> <prefix> [--overrides f] [--setjmp f] [--entries f] [--files N] [--text-size hex]\n");
        return 2;
    }
    Module m;
    m.image = ReadFile(argv[1]);
    m.base = std::stoull(argv[2], nullptr, 16);
    const std::string out_dir = argv[4];
    m.prefix = argv[5];
    size_t file_count = 256;
    bool flags_in_cpu = false;
    bool self_dispatch_on = true;
    std::unordered_set<u64> hot; bool have_hot = false; // --flags cpu: NZCV in the Cpu, as before the flags local
    for (int i = 6; i + 1 < argc; i += 2) {
        const std::string opt = argv[i];
        std::ifstream f(argv[i + 1]);
        if (opt == "--overrides") {
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::string off, sym;
                if (ss >> off >> sym) m.overrides[m.base + std::stoull(off, nullptr, 16)] = sym;
            }
        } else if (opt == "--setjmp") {
            u64 v;
            while (f >> std::hex >> v) m.setjmp_targets.insert(m.base + v);
        } else if (opt == "--entries") {
            u64 v;
            while (f >> std::hex >> v) m.extra_entries.insert(m.base + v);
        } else if (opt == "--flags") {
            flags_in_cpu = std::string(argv[i + 1]) == "cpu";
        } else if (opt == "--hot") { // offsets of the functions the game spends its time in: the others go into "_cold_" files, built with less
            std::ifstream f(argv[i + 1]);
            u64 v;
            while (f >> std::hex >> v) hot.insert(m.base + v);
            have_hot = true;
        } else if (opt == "--dispatch") { // "switch": the largest functions keep their one switch for computed jumps, as all others
            self_dispatch_on = std::string(argv[i + 1]) != "switch";
        } else if (opt == "--files") {
            file_count = std::stoul(argv[i + 1]);
        } else if (opt == "--text-size") {
            m.text_size = std::stoull(argv[i + 1], nullptr, 16);
            if (!m.text_size || m.text_size > m.image.size()) throw std::runtime_error("invalid executable extent");
        }
    }
    {
        std::ifstream f(argv[3]);
        u64 v;
        while (f >> std::hex >> v)
            if (!m.text_size || v < m.text_size) m.start_set.insert(m.base + v);
    }
    // Direct call targets (BL) are functions too (e.g. PLT stubs without unwind entries).
    // Repeated until stable: each new start splits a range, which can expose more tail calls.
    for (size_t before = 0; before != m.start_set.size();) {
        before = m.start_set.size();
        std::vector<u64> sorted(m.start_set.begin(), m.start_set.end());
        std::sort(sorted.begin(), sorted.end());
        for (size_t i = 0; i < sorted.size(); ++i) {
            const u64 end = i + 1 < sorted.size() ? sorted[i + 1] : sorted[i] + 4;
            for (u64 pc = sorted[i]; pc < end; pc += 4) {
                const auto w = m.Read(pc);
                // BL targets, and B targets outside the function (tail calls, PLT stubs).
                const bool bl = w && (*w & 0xfc000000u) == 0x94000000u;
                const bool b = w && (*w & 0xfc000000u) == 0x14000000u;
                if (bl || b) {
                    const s64 imm = static_cast<s64>(static_cast<s32>((*w & 0x03ffffffu) << 6)) >> 4;
                    const u64 target = pc + imm;
                    if (target >= m.base && target < m.base + (m.text_size ? m.text_size : m.image.size()) &&
                        (bl || target < sorted[i] || target >= end))
                        m.start_set.insert(target);
                }
            }
        }
    }
    ReadExports(m);
    for (u64 a : m.exported)
        if (!m.text_size || a - m.base < m.text_size) m.start_set.insert(a);
    {
        std::vector<u64> sorted(m.start_set.begin(), m.start_set.end());
        std::sort(sorted.begin(), sorted.end());
        AddAddressTakenFunctions(m, sorted);
    }
    m.starts.assign(m.start_set.begin(), m.start_set.end());
    std::sort(m.starts.begin(), m.starts.end());
    std::fprintf(stderr, "%zu functions\n", m.starts.size());

    (void)file_count;
    FlagInfo fi;
    fi.enabled = !flags_in_cpu;
    if (fi.enabled) {
        std::vector<FnSum> sums(m.starts.size());
        ParallelFor(0, m.starts.size(), [&](size_t i) {
            const u64 start = m.starts[i];
            const u64 end = i + 1 < m.starts.size() ? m.starts[i + 1] : m.base + (m.text_size ? m.text_size : m.image.size());
            FnSum sum{start, {}};
            std::jmp_buf escape;
            if (setjmp(escape) == 0) {
                g_assert_escape = &escape;
                try {
                    const auto plan = Discover(m, start, end);
                    const std::unordered_set<u64> labels(plan.labels.begin(), plan.labels.end());
                    for (u64 label : plan.labels) {
                        IR::Block block{A64::LocationDescriptor{label, {}}};
                        Lift(m, label, &labels, block);
                        sum.blocks.push_back(Summarize(m, block, label, labels, start, end));
                    }
                } catch (const std::exception&) {
                    sum.blocks.clear();
                }
            } else {
                sum.blocks.clear();
            }
            g_assert_escape = nullptr;
            sums[i] = std::move(sum);
        });
        for (bool changed = true; changed;) {
            changed = false;
            for (size_t i = sums.size(); i-- > 0;) {
                const FnSum& f = sums[i];
                if (fi.in.count(f.start) || f.blocks.empty()) continue;
                if (FlagsLiveIn(f, fi.in).count(f.start)) { fi.in.insert(f.start); changed = true; }
            }
        }
        std::unordered_map<u64, const FnSum*> by_start;
        for (const FnSum& f : sums) by_start[f.start] = &f;
        size_t sites = 0, indirect_sites = 0;
        std::vector<u64> work;
        for (const FnSum& f : sums) {
            const auto live = FlagsLiveIn(f, fi.in);
            for (const BlockSum& b : f.blocks)
                for (const FlagExit& e : b.exits)
                    if (LiveAfterCall(e, live, fi.in)) {
                        ++sites;
                        if (e.call == FlagExit::Indirect) ++indirect_sites;
                        else if (fi.out.insert(e.callee).second) work.push_back(e.callee);
                    }
        }
        while (!work.empty()) {
            const u64 fn = work.back();
            work.pop_back();
            const auto it = by_start.find(fn);
            if (it == by_start.end()) continue;
            for (const BlockSum& b : it->second->blocks)
                for (const FlagExit& e : b.exits)
                    if (e.next == FlagExit::Tail && fi.out.insert(e.target).second) work.push_back(e.target);
        }
        std::fprintf(stderr, "flags: %zu functions read the caller's, %zu calls are read after (%zu indirect), %zu functions keep theirs in the Cpu\n",
                     fi.in.size(), sites, indirect_sites, fi.out.size());
    }
    std::ostringstream table;
    table << "#include \"ops.h\"\n";
    for (u64 s : m.starts) table << "void " << FnName(m, s) << "(RT_CPU);\n";
    table << "extern const FunctionEntry " << m.prefix << "_functions[] = {\n";
    for (u64 s : m.starts) table << "    {0x" << Hex(s) << "ULL, " << FnName(m, s) << "},\n";
    table << "};\nextern const size_t " << m.prefix << "_function_count = " << m.starts.size() << ";\n";
    // Patchable entry slots of exported functions (the runtime points them at native code).
    std::vector<u64> slots(m.exported.begin(), m.exported.end());
    std::sort(slots.begin(), slots.end());
    for (u64 a : slots)
        if (m.start_set.count(a)) table << "GuestFn " << SlotName(m, a) << " = " << FnName(m, a) << ";\n";
    table << "extern const SlotEntry " << m.prefix << "_slots[] = {\n";
    size_t slot_count = 0;
    for (u64 a : slots)
        if (m.start_set.count(a)) { table << "    {0x" << Hex(a) << "ULL, &" << SlotName(m, a) << "},\n"; ++slot_count; }
    table << "};\nextern const size_t " << m.prefix << "_slot_count = " << slot_count << ";\n";
    WriteIfChanged(out_dir + "/" + m.prefix + "_table.cpp", table.str());

    // Files are split by generated size (compile time grows faster than linearly with file and
    // function size); very large functions get their own "_big" file, built with less optimization.
    constexpr size_t FileBudget = 4u << 20, BigFunction = 1u << 20;
    size_t failures = 0, file_index = 0, big_index = 0, self_dispatched = 0, cold_index = 0, cold_functions = 0;
    std::ostringstream cold_body;
    std::set<std::string> cold_externs;
    std::set<std::string> written;
    std::ostringstream body;
    std::set<std::string> externs;
    const auto flush = [&](const std::string& name, std::ostringstream& text, std::set<std::string>& ext) {
        std::ostringstream out;
        out << "#include \"ops.h\"\n";
        for (const auto& e : ext) {
            if (e == "!setjmp") out << "void** rt_setjmp_frame(Cpu*);\n";
            else if (e[0] == '@') out << "extern GuestFn " << e.substr(1) << ";\n";
            else out << "void " << e << "(RT_CPU);\n";
        }
        out << text.str();
        const std::string path = out_dir + "/" + name + ".cpp";
        WriteIfChanged(path, out.str());
        written.insert(name + ".cpp");
        text.str({});
        ext.clear();
    };
    // The functions are translated on all the processors, a run of them at a time, and put into the files in order.
    struct Made { std::string text; std::set<std::string> externs; std::string failed; bool self = false; };
    constexpr size_t Run = 4096;
    std::vector<Made> made(Run);
    for (size_t first = 0; first < m.starts.size(); first += Run) {
        const size_t count = std::min(Run, m.starts.size() - first);
        ParallelFor(0, count, [&](size_t k) {
            const size_t i = first + k;
            Made& out = made[k]; out = {};
            const u64 start = m.starts[i];
            const u64 end = i + 1 < m.starts.size() ? m.starts[i + 1] : m.base + (m.text_size ? m.text_size : m.image.size());
            std::ostringstream fn;
            std::jmp_buf escape;
            if (setjmp(escape) == 0) {
                g_assert_escape = &escape;
                try {
                    const auto plan = Discover(m, start, end);
                    Emitter e{m, fn, out.externs, fi};
                    e.Function(plan);
                    if (self_dispatch_on && fn.tellp() > (std::streamoff)BigFunction && e.uses_dispatch && !e.uses_setjmp) {
                        fn.str({}); out.externs.clear();
                        Emitter again{m, fn, out.externs, fi};
                        again.self_dispatch = true;
                        again.Function(plan);
                        out.self = true;
                    }
                } catch (const std::exception& ex) {
                    out.failed = ex.what(); if (out.failed.empty()) out.failed = "?";
                }
            } else {
                out.failed = "dynarmic assertion (not code?)";
            }
            g_assert_escape = nullptr;
            if (!out.failed.empty()) {
                out.externs.clear();
                out.text = "void " + FnName(m, start) + "(RT_CPU c) { rt_unreachable(c, 0x" + Hex(start) + "ULL); }\n";
            } else out.text = fn.str();
        });
        for (size_t k = 0; k < count; ++k) {
            Made& one = made[k];
            if (!one.failed.empty()) { ++failures; std::fprintf(stderr, "function %llx: %s\n", (unsigned long long)m.starts[first + k], one.failed.c_str()); }
            self_dispatched += one.self;
            if (one.text.size() > BigFunction) {
                std::ostringstream fn; fn << one.text;
                flush(m.prefix + "_big_" + std::to_string(big_index++), fn, one.externs);
                continue;
            }
            if (have_hot && !hot.count(m.starts[first + k])) {
                ++cold_functions;
                cold_body << one.text;
                cold_externs.insert(one.externs.begin(), one.externs.end());
                if (cold_body.tellp() > (std::streamoff)FileBudget) flush(m.prefix + "_cold_" + std::to_string(cold_index++), cold_body, cold_externs);
                continue;
            }
            body << one.text;
            externs.insert(one.externs.begin(), one.externs.end());
            if (body.tellp() > (std::streamoff)FileBudget) flush(m.prefix + "_" + std::to_string(file_index++), body, externs);
        }
    }
    if (cold_body.tellp() > 0) flush(m.prefix + "_cold_" + std::to_string(cold_index++), cold_body, cold_externs);
    if (have_hot) std::fprintf(stderr, "hot list: %zu functions named, %zu of %zu functions in %zu cold files\n", hot.size(), cold_functions, m.starts.size(), cold_index);
    if (body.tellp() > 0) flush(m.prefix + "_" + std::to_string(file_index++), body, externs);
    // Remove files of an earlier, different split.
    for (const auto& entry : std::filesystem::directory_iterator(out_dir)) {
        const std::string name = entry.path().filename().string();
        if (name.rfind(m.prefix + "_", 0) == 0 && name != m.prefix + "_table.cpp" && !written.count(name))
            std::filesystem::remove(entry.path());
    }
    std::fprintf(stderr, "%zu files, %zu big functions (%zu of them enter themselves for their computed jumps)\n", file_index, big_index, self_dispatched);
    std::fprintf(stderr, "done, %zu functions failed\n", failures);
    return failures ? 1 : 0;
}
