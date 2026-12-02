// gen_icache.cpp
// Instruction cache and iTLB sweeps. See gen_icache.h.

#include "gen_icache.h"
#include "gen_common.h"
#include <cstdio>
#include <cstring>

namespace arm64bench::gen {

using namespace asmjit;
using namespace asmjit::a64;

// ── Code-size sweep ───────────────────────────────────────────────────────────

static constexpr size_t kCodeSizes[] = {
    16ULL << 10, 32ULL << 10, 64ULL << 10, 96ULL << 10, 128ULL << 10, 192ULL << 10,
    256ULL << 10, 384ULL << 10, 512ULL << 10, 768ULL << 10,
    1ULL << 20, 2ULL << 20, 4ULL << 20, 8ULL << 20, 16ULL << 20,
};
static constexpr uint64_t kInsnsPerCall = 64'000'000;   // ~8 ms at 10/clk, 4 GHz

static void run_code_size_sweep(const BenchmarkParams& base) {
    section("I-cache: straight-line NOP body, clk per instruction vs code size");
    printf("  Each body is executed as one loop iteration; the loop repeats it so the\n"
           "  footprint is exactly the body. Front-end width bounds the flat region.\n");

    char name[80];
    for (const size_t bytes : kCodeSizes) {
        const uint32_t insns = static_cast<uint32_t>(bytes / 4);
        uint64_t loops = kInsnsPerCall / insns;
        if (loops < 2) loops = 2;
        loops = scale_loops(loops);

        auto fn = build_loop(loops, insns, no_setup,
                             [](a64::Assembler& a, uint32_t) { a.nop(); });
        if (bytes >= (1ULL << 20))
            snprintf(name, sizeof(name), "NOP body %4zu MB", bytes >> 20);
        else
            snprintf(name, sizeof(name), "NOP body %4zu KB", bytes >> 10);
        run_one(name, fn, params_for(base, loops, insns));
    }
}

// ── Page-chain sweep ──────────────────────────────────────────────────────────
//
// Layout of the loop body for N pages:
//
//   page 0:  <pad>  L0: b L1   ; <pad to 16 KB>
//   page 1:  <pad>  L1: b L2   ; <pad>
//   ...
//   page N-1: <pad> LN-1: b LN ; <pad>
//   LN:      (loop control follows)
//
// The pad is zero words (UDF #0) embedded in bulk, never executed. 16 KB
// spacing is one page on macOS and four on 4 KB-page Linux/Windows, so each
// branch always lands on a fresh page for the TLB either way. Within its
// page each branch sits at a different line offset (p × 5 lines, wrapping),
// because a 16 KB stride from a fixed offset maps every branch onto the same
// two I-cache sets and the sweep would measure set conflicts instead of TLBs.

static constexpr size_t   kPageStride = 16ULL << 10;
static constexpr uint32_t kPageCounts[] = {
    4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048,
};

// Two strides, same chain lengths. Dense (64 B, one line per branch) has
// N branch sites but only N lines and a handful of pages, so its cost is
// the branch predictor's target-buffer capacity alone. Paged (16 KB) has
// the same N sites plus N instruction pages; paged minus dense is the TLB.
static void run_chain_sweep(const BenchmarkParams& base, size_t stride, const char* label) {
    static uint8_t zeros[kPageStride];   // UDF #0 padding, never executed
    memset(zeros, 0, sizeof(zeros));

    char name[80];
    for (const uint32_t pages : kPageCounts) {
        // ~2 M branches per call: 2M × (2–50 clk) = 1–25 ms.
        uint64_t loops = 2'000'000 / pages;
        if (loops < 2) loops = 2;
        loops = scale_loops(loops);

        auto fn = build_loop(loops, 1, no_setup,
            [pages, stride](a64::Assembler& a, uint32_t) {
                // labels[p] marks branch p; labels[pages] is the exit.
                Label labels[2049];
                for (uint32_t p = 0; p <= pages; ++p) labels[p] = a.new_label();
                for (uint32_t p = 0; p < pages; ++p) {
                    const size_t off = (static_cast<size_t>(p) * 5 * 64) % stride;
                    if (off) a.embed(zeros, off);
                    a.bind(labels[p]);
                    a.b(labels[p + 1]);
                    a.embed(zeros, stride - off - 4);
                }
                a.bind(labels[pages]);
            });
        const size_t span = pages * stride;
        if (span >= (1ULL << 20))
            snprintf(name, sizeof(name), "B chain %s %5u sites (%3zu MB)", label, pages, span >> 20);
        else
            snprintf(name, sizeof(name), "B chain %s %5u sites (%3zu KB)", label, pages, span >> 10);
        run_one(name, fn, params_for(base, loops, pages));
    }
}

static void run_page_chain_sweep(const BenchmarkParams& base) {
    section("BTB: taken-branch chain, 64 B apart (target-buffer capacity)");
    printf("  N distinct taken branches on N adjacent lines; clk per branch rises\n"
           "  where N outgrows the branch target buffers.\n");
    run_chain_sweep(base, 64, "dense");

    section("iTLB: the same chain, one 16 KB page per branch");
    printf("  Same N sites, now on N pages. Cost above the dense chain at the same N\n"
           "  is instruction-TLB reach (L1 iTLB, then L2 TLB, then page walks).\n");
    run_chain_sweep(base, kPageStride, "paged");
}

// ── Taken branches to the next instruction, over a growing footprint ────────
//
// N blocks in a row, each four independent ADDs (over x0-x6) and an ending:
// a NOP, or `B +4` (an always-taken branch to the next instruction, as a
// translator's unlinked exit slot is). Same addresses either way; clk per
// block. Few blocks: the B costs only the taken-branch rate. Past what the
// branch target buffers hold, an unpredicted B +4 is fetched as a fall-
// through, which is the right path, yet a core may still resteer for it.
//
// Oryon (X2): a translator's unlinked `b +4` slots, as a NOP instead, cut a
// workload's mispredicts from 11.05 M to 4.15 M (cycles -4%); generated
// chains of 4-ADD blocks ending in a taken branch to the next block cost
// ~1.0 clk a block to 1024 blocks and 2.7-3.0 from 2048 (NOP-ended 0.86).
//
// M5 (Tier 2): NOP and B +4 both 0.73-0.76 clk a block to 1024 blocks; from
// 1536 the B +4 blocks climb (0.85, 1.4 at 2048, 1.9 at 3072-8192) while
// the NOP blocks stay at 0.76 until the body outgrows L1I (1.53 at 320 KB,
// against 2.9-3.2 with B +4).

static const uint32_t kBlockCounts[] = {
    16, 64, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 32768,
};

static void run_next_branch_sweep(const BenchmarkParams& base) {
    section("Taken B +4 against NOP, 4-ADD blocks, clk per block vs block count");
    printf("  Each block: 4 independent ADDs and a NOP or a B to the next instruction.\n");
    char name[80];
    for (const uint32_t n : kBlockCounts) {
        for (const bool branch : { false, true }) {
            uint64_t loops = 4'000'000 / n;
            if (loops < 2) loops = 2;
            loops = scale_loops(loops);
            auto fn = build_loop(loops, n,
                [](a64::Assembler& a) { for (uint32_t i = 0; i < 7; ++i) a.mov(xr(i), Imm(i)); },
                [branch](a64::Assembler& a, uint32_t u) {
                    for (uint32_t k = 0; k < 4; ++k) {
                        const auto& r = xr((u * 4 + k) % 7);
                        a.add(r, r, Imm(1));
                    }
                    if (branch) { Label l = a.new_label(); a.b(l); a.bind(l); }
                    else        a.nop();
                });
            snprintf(name, sizeof(name), "%-5s ends %5u blocks (%4u KB)",
                     branch ? "B +4" : "NOP", n, n * 20 / 1024);
            run_one(name, fn, params_for(base, loops, n));
        }
    }
}

// ── Entry point ───────────────────────────────────────────────────────────────

void run_icache_tests(const BenchmarkParams& base_params) {
    run_code_size_sweep(base_params);
    run_page_chain_sweep(base_params);
    run_next_branch_sweep(base_params);
}

} // namespace arm64bench::gen
