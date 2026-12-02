// gen_fp_simd.cpp
// Floating-point and NEON SIMD microbenchmark generator.
//
// ── Register conventions ─────────────────────────────────────────────────────
//
// ARM64 ABI for vector/FP registers:
//   v0–v7:   caller-saved  (test chain registers)
//   v8–v15:  callee-saved  (never used — the register tables below skip them)
//   v16–v31: caller-saved  (extra chains and the constant source)
//
// build_loop() saves only the GPRs it promises (x19–x22, x30). Every vector
// register this file touches is caller-saved, so none needs a prologue save.
//
// ── FMADD accumulator-chain test ─────────────────────────────────────────────
//
// For scalar integer MADD we observed a 1-cycle accumulator critical path:
// MADD with constant multiplicands lets the multiply run speculatively, and
// only the final addition is on the critical path.
//
// For FP FMADD, if the hardware uses a true fused multiply-add unit (not
// split add+mul), there is no separate "accumulator path" — the whole
// operation takes the full FMA latency (~4 cycles) regardless of which
// input is on the critical path. We test both to confirm.
//
// ── Slow instruction scaling ──────────────────────────────────────────────────
//
// FDIV / FSQRT: ~6–12 cycle latency. We use slow_fp_loops() × kSlowFpUnroll
// to keep each sample at ~100ms.

#include "gen_fp_simd.h"
#include "gen_crypto.h"
#include "gen_i8mm.h"
#include "gen_bf16.h"
#include "gen_common.h"
#include <asmjit/core.h>
#include <asmjit/a64.h>
#include <cstdio>

namespace arm64bench::gen {

using namespace asmjit;
using namespace asmjit::a64;

// ── Register tables ───────────────────────────────────────────────────────────

// Index → register. v8–v15 are callee-saved (their low 64 bits must be
// preserved by any function) and build_loop saves no vector registers, so the
// tables skip them: indices 0–7 map to v0–v7 and 8–16 map to v16–v24, all of
// which are caller-saved. Chain sweeps index up to nc + 1 = 9, and index 16 is
// the constant-source register.
static const Vec kSRegs[24] = {
    s0,  s1,  s2,  s3,  s4,  s5,  s6,  s7,
    s16, s17, s18, s19, s20, s21, s22, s23,
    s24, s25, s26, s27, s28, s29, s30, s31,
};
static const Vec kDRegs[24] = {
    d0,  d1,  d2,  d3,  d4,  d5,  d6,  d7,
    d16, d17, d18, d19, d20, d21, d22, d23,
    d24, d25, d26, d27, d28, d29, d30, d31,
};
static const Vec kVRegs[24] = {
    v0,  v1,  v2,  v3,  v4,  v5,  v6,  v7,
    v16, v17, v18, v19, v20, v21, v22, v23,
    v24, v25, v26, v27, v28, v29, v30, v31,
};

static inline const Vec& sr(uint32_t i)   { return kSRegs[i]; }
static inline const Vec& dr(uint32_t i)   { return kDRegs[i]; }
static inline Vec        vs4(uint32_t i)  { return kVRegs[i].s4(); }
static inline Vec        vd2(uint32_t i)  { return kVRegs[i].d2(); }

// Index 16 = constant source register (v24; caller-saved, no save needed).
static inline const Vec& s_src()    { return kSRegs[16]; }   // s24
static inline const Vec& d_src()    { return kDRegs[16]; }   // d24
static inline Vec        vs4_src()  { return kVRegs[16].s4(); }
static inline Vec        vd2_src()  { return kVRegs[16].d2(); }

// ── Loop count helpers ────────────────────────────────────────────────────────

static uint64_t slow_fp_loops() { return scale_loops(4'000'000); }
static constexpr uint32_t kSlowFpUnroll = 8;

// ════════════════════════════════════════════════════════════════════════════
// Section 1: Scalar f32 (single-precision)
// ════════════════════════════════════════════════════════════════════════════
//
// Expected M1 Firestorm:
//   FADD / FMUL latency:  3 cycles
//   FMADD latency:        4 cycles (true FMA, no shortcut accumulator path)
//   FDIV latency:         ~9–11 cycles (non-pipelined)
//   FSQRT latency:        ~8–10 cycles
//   FP add units:         4  (same ports handle FADD and FMUL)

static void run_scalar_f32_tests(const BenchmarkParams& base,
                                  uint64_t loops, uint32_t unroll) {
    char name[80];

    // ── FADD f32 latency ──────────────────────────────────────────────────
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(s_src(), 1.0);
                a.fmov(sr(0),   1.0);
            },
            [](a64::Assembler& a, uint32_t) {
                a.fadd(sr(0), sr(0), s_src());
            });
        snprintf(name, sizeof(name), "FADD f32 latency      (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── FADD f32 throughput: sweep 2..8 chains ────────────────────────────
    chain_sweep(base, loops, unroll, "FADD f32 tput", kDefaultChains,
        [](a64::Assembler& a, uint32_t nc) {
            a.fmov(s_src(), 1.0);
            for (uint32_t i = 0; i < nc; ++i) a.fmov(sr(i), 1.0);
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.fadd(sr(u % nc), sr(u % nc), s_src());
        });

    // ── FMUL f32 latency ──────────────────────────────────────────────────
    // Use 1.5 as constant to avoid exact 1.0 folding optimizations.
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(s_src(), 1.5);
                a.fmov(sr(0),   1.0);
            },
            [](a64::Assembler& a, uint32_t) {
                a.fmul(sr(0), sr(0), s_src());
            });
        snprintf(name, sizeof(name), "FMUL f32 latency      (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── FMUL f32 throughput: sweep 2..8 chains ────────────────────────────
    chain_sweep(base, loops, unroll, "FMUL f32 tput", kDefaultChains,
        [](a64::Assembler& a, uint32_t nc) {
            a.fmov(s_src(), 1.5);
            for (uint32_t i = 0; i < nc; ++i) a.fmov(sr(i), 1.0);
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.fmul(sr(u % nc), sr(u % nc), s_src());
        });

    // ── FMADD f32 accumulator-chain latency ───────────────────────────────
    // s0 = s1*s2 + s0, with s1=1.5, s2=2.0 constant.
    // s1*s2 = 3.0 is computed speculatively. Critical path: through s0.
    // If FMADD has a short accumulator path: ~1–2 cycles (like integer MADD).
    // If true FMA unit (no shortcut):        ~4 cycles.
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(sr(0), 1.0);  // accumulator (chains)
                a.fmov(sr(1), 1.5);  // multiplicand (stable)
                a.fmov(sr(2), 2.0);  // multiplier   (stable)
            },
            [](a64::Assembler& a, uint32_t) {
                a.fmadd(sr(0), sr(1), sr(2), sr(0));  // s0 = s1*s2 + s0
            });
        snprintf(name, sizeof(name), "FMADD f32 acc-chain   (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── FMADD f32 multiply-chain latency ──────────────────────────────────
    // s1 = s1*s2 + 0, with s2=1.5 stable, s0=0 constant.
    // Critical path: through s1. Expected: full FMADD latency (~4 cycles).
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.movi(vs4(0), Imm(0));  // constant zero accumulator (FMOV cannot encode 0.0)
                a.fmov(sr(1), 1.5);  // multiplicand (chains)
                a.fmov(sr(2), 2.0);  // multiplier   (stable)
            },
            [](a64::Assembler& a, uint32_t) {
                a.fmadd(sr(1), sr(1), sr(2), sr(0));  // s1 = s1*s2 + 0
            });
        snprintf(name, sizeof(name), "FMADD f32 mul-chain   (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── FDIV f32 latency ──────────────────────────────────────────────────
    // Oscillating chain: s0 = 2.0/s0 alternates between 1.0 and 2.0.
    // 2.0 and 1.0 are both exactly representable and directly encodable via FMOV.
    {
        auto fn = build_loop(slow_fp_loops(), kSlowFpUnroll,
            [](a64::Assembler& a) {
                a.fmov(s_src(), 2.0);
                a.fmov(sr(0),   2.0);
            },
            [](a64::Assembler& a, uint32_t) {
                a.fdiv(sr(0), s_src(), sr(0));  // s0 = 2.0/s0 (oscillates 1↔2)
            });
        snprintf(name, sizeof(name),
                 "FDIV f32 latency      (%ux unroll)", kSlowFpUnroll);
        run_one(name, fn, params_for(base, slow_fp_loops(), kSlowFpUnroll));
    }

    // ── FSQRT f32 latency ─────────────────────────────────────────────────
    // sqrt(2) ≈ 1.414, sqrt(1.414) ≈ 1.189, converges slowly toward 1.0.
    // Genuine dependency chain throughout.
    {
        auto fn = build_loop(slow_fp_loops(), kSlowFpUnroll,
            [](a64::Assembler& a) { a.fmov(sr(0), 2.0); },
            [](a64::Assembler& a, uint32_t) { a.fsqrt(sr(0), sr(0)); });
        snprintf(name, sizeof(name),
                 "FSQRT f32 latency     (%ux unroll)", kSlowFpUnroll);
        run_one(name, fn, params_for(base, slow_fp_loops(), kSlowFpUnroll));
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section 2: Scalar f64 (double-precision)
// ════════════════════════════════════════════════════════════════════════════
//
// On most ARM64 cores, f64 and f32 share the same FP units with identical
// latency/throughput. Measurable differences indicate narrower f64 paths
// (common on in-order/mobile cores like Cortex-A55).

static void run_scalar_f64_tests(const BenchmarkParams& base,
                                  uint64_t loops, uint32_t unroll) {
    char name[80];

    // FADD f64 latency
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(d_src(), 1.0);
                a.fmov(dr(0),   1.0);
            },
            [](a64::Assembler& a, uint32_t) {
                a.fadd(dr(0), dr(0), d_src());
            });
        snprintf(name, sizeof(name), "FADD f64 latency      (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // FADD f64 throughput: 2..8 chains
    chain_sweep(base, loops, unroll, "FADD f64 tput", kDefaultChains,
        [](a64::Assembler& a, uint32_t nc) {
            a.fmov(d_src(), 1.0);
            for (uint32_t i = 0; i < nc; ++i) a.fmov(dr(i), 1.0);
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.fadd(dr(u % nc), dr(u % nc), d_src());
        });

    // FMUL f64 latency
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(d_src(), 1.5);
                a.fmov(dr(0),   1.0);
            },
            [](a64::Assembler& a, uint32_t) {
                a.fmul(dr(0), dr(0), d_src());
            });
        snprintf(name, sizeof(name), "FMUL f64 latency      (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // FDIV f64 latency
    {
        auto fn = build_loop(slow_fp_loops(), kSlowFpUnroll,
            [](a64::Assembler& a) {
                a.fmov(d_src(), 2.0);
                a.fmov(dr(0),   2.0);
            },
            [](a64::Assembler& a, uint32_t) {
                a.fdiv(dr(0), d_src(), dr(0));
            });
        snprintf(name, sizeof(name),
                 "FDIV f64 latency      (%ux unroll)", kSlowFpUnroll);
        run_one(name, fn, params_for(base, slow_fp_loops(), kSlowFpUnroll));
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section 3: NEON vector 4×f32
// ════════════════════════════════════════════════════════════════════════════
//
// Each instruction operates on 4 f32 lanes in a 128-bit register.
// The harness counts each vector instruction as "1 insn", so clk/insn here
// is clk per 4-wide vector op (not per individual f32 element).
//
// KEY QUESTION: does vector FADD saturate at the same chain count as scalar
// FADD? If yes, scalar and vector FP share the same execution units.
//
// FMLA (vector fused multiply-accumulate):
//   vd.4s = vd.4s + vn.4s × vm.4s
//   This is the primary instruction for GEMM / convolution / neural network
//   inference. Its throughput (GFLOPS/s) = (4 ops × freq) / clk_per_insn.

static void run_neon_f32_tests(const BenchmarkParams& base,
                                uint64_t loops, uint32_t unroll) {
    char name[80];

    // ── FADD 4×f32 latency ────────────────────────────────────────────────
    // Initialize v16.s4 as constant {1.0, 1.0, 1.0, 1.0} via scalar FMOV
    // then DUP to broadcast. v0.s4 is the chained accumulator.
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(s_src(), 1.0);
                a.dup(vs4_src(), s16.s(0));   // v16.s4 = {1,1,1,1}
                a.fmov(sr(0), 1.0);
                a.dup(vs4(0), s0.s(0));        // v0.s4  = {1,1,1,1}
            },
            [](a64::Assembler& a, uint32_t) {
                a.fadd(vs4(0), vs4(0), vs4_src());
            });
        snprintf(name, sizeof(name), "FADD v4f32 latency     (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── FADD 4×f32 throughput: sweep 2..8 chains ─────────────────────────
    chain_sweep(base, loops, unroll, "FADD v4f32 tput", kDefaultChains,
        [](a64::Assembler& a, uint32_t nc) {
            a.fmov(s_src(), 1.0);
            a.dup(vs4_src(), s16.s(0));
            for (uint32_t i = 0; i < nc; ++i) {
                a.fmov(sr(i), 1.0);
                a.dup(vs4(i), kSRegs[i].s(0));
            }
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.fadd(vs4(u % nc), vs4(u % nc), vs4_src());
        });

    // ── FMUL 4×f32 latency ────────────────────────────────────────────────
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(s_src(), 1.5);
                a.dup(vs4_src(), s16.s(0));
                a.fmov(sr(0), 1.0);
                a.dup(vs4(0), s0.s(0));
            },
            [](a64::Assembler& a, uint32_t) {
                a.fmul(vs4(0), vs4(0), vs4_src());
            });
        snprintf(name, sizeof(name), "FMUL v4f32 latency     (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── FMLA 4×f32 accumulator-chain latency ─────────────────────────────
    // v0 = v0 + v1×v2, with v1={1.5} and v2={2.0} stable constants.
    // Tests whether FMLA has a short accumulator forwarding path.
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(sr(0), 1.0); a.dup(vs4(0), s0.s(0));  // acc
                a.fmov(sr(1), 1.5); a.dup(vs4(1), s1.s(0));  // mul A
                a.fmov(sr(2), 2.0); a.dup(vs4(2), s2.s(0));  // mul B
            },
            [](a64::Assembler& a, uint32_t) {
                a.fmla(vs4(0), vs4(1), vs4(2));   // v0.4s += v1.4s × v2.4s
            });
        snprintf(name, sizeof(name), "FMLA v4f32 acc-chain   (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── FMLA 4×f32 throughput: sweep 2..6 chains ─────────────────────────
    // Multiple independent accumulator chains. The multiplier pair (vm_a, vm_b)
    // requires two registers outside the accumulator range:
    //   nc=2: accumulators v0–v1, multipliers v2, v3
    //   nc=4: accumulators v0–v3, multipliers v4, v5
    //   nc=6: accumulators v0–v5, multipliers v6, v7
    //
    // MAX nc=6: at nc=8 the multiplier placement (capped to v6, v7) would
    // alias with accumulator chains 6 and 7, creating false write-after-read
    // dependencies that corrupt the measurement. 6 chains is the safe maximum
    // with 8 available vector registers (v0–v7).
    //
    // This is also sufficient to find the throughput floor: with 4-cycle
    // FMLA latency and 4 FP units, saturation occurs at N=16 chains —
    // well beyond our register budget. The 6-chain result gives the best
    // achievable throughput within this constraint.
    {
        chain_sweep(base, loops, unroll, "FMLA v4f32 tput", { 2, 3, 4, 6, 8, 12, 16 },
            [](a64::Assembler& a, uint32_t nc) {
                // Multiplier registers sit just above the accumulator range.
                const uint32_t vm_a = nc, vm_b = nc + 1;
                a.fmov(sr(vm_a), 1.5); a.dup(vs4(vm_a), kSRegs[vm_a].s(0));
                a.fmov(sr(vm_b), 2.0); a.dup(vs4(vm_b), kSRegs[vm_b].s(0));
                for (uint32_t i = 0; i < nc; ++i) {
                    a.fmov(sr(i), 1.0);
                    a.dup(vs4(i), kSRegs[i].s(0));
                }
            },
            [](a64::Assembler& a, uint32_t nc, uint32_t u) {
                a.fmla(vs4(u % nc), vs4(nc), vs4(nc + 1));
            });
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section 4: NEON vector 2×f64
// ════════════════════════════════════════════════════════════════════════════
//
// Compares with 4×f32: if clk/insn is the same, the hardware processes
// 128 bits per cycle uniformly regardless of element precision.

static void run_neon_f64_tests(const BenchmarkParams& base,
                                uint64_t loops, uint32_t unroll) {
    char name[80];

    // FADD 2×f64 latency
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(d_src(), 1.0);
                a.dup(vd2_src(), d16.d(0));
                a.fmov(dr(0), 1.0);
                a.dup(vd2(0), d0.d(0));
            },
            [](a64::Assembler& a, uint32_t) {
                a.fadd(vd2(0), vd2(0), vd2_src());
            });
        snprintf(name, sizeof(name), "FADD v2f64 latency     (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // FADD 2×f64 throughput: 4 chains
    {
        chain_sweep(base, loops, unroll, "FADD v2f64 tput", { 4, 8, 16 },
            [](a64::Assembler& a, uint32_t nc) {
                a.fmov(d_src(), 1.0);
                a.dup(vd2_src(), d16.d(0));
                for (uint32_t i = 0; i < nc; ++i) {
                    a.fmov(dr(i), 1.0);
                    a.dup(vd2(i), kDRegs[i].d(0));
                }
            },
            [](a64::Assembler& a, uint32_t nc, uint32_t u) {
                a.fadd(vd2(u % nc), vd2(u % nc), vd2_src());
            });
    }

    // FMLA 2×f64 latency
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.fmov(dr(0), 1.0); a.dup(vd2(0), d0.d(0));
                a.fmov(dr(1), 1.5); a.dup(vd2(1), d1.d(0));
                a.fmov(dr(2), 2.0); a.dup(vd2(2), d2.d(0));
            },
            [](a64::Assembler& a, uint32_t) {
                a.fmla(vd2(0), vd2(1), vd2(2));
            });
        snprintf(name, sizeof(name), "FMLA v2f64 acc-chain   (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // FMLA 2×f64 throughput: 4 chains
    {
        chain_sweep(base, loops, unroll, "FMLA v2f64 tput", { 4, 8, 16 },
            [](a64::Assembler& a, uint32_t nc) {
                a.fmov(dr(nc),     1.5); a.dup(vd2(nc),     kDRegs[nc].d(0));
                a.fmov(dr(nc + 1), 2.0); a.dup(vd2(nc + 1), kDRegs[nc+1].d(0));
                for (uint32_t i = 0; i < nc; ++i) {
                    a.fmov(dr(i), 1.0);
                    a.dup(vd2(i), kDRegs[i].d(0));
                }
            },
            [](a64::Assembler& a, uint32_t nc, uint32_t u) {
                a.fmla(vd2(u % nc), vd2(nc), vd2(nc + 1));
            });
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section 5: Integer NEON 4×i32
// ════════════════════════════════════════════════════════════════════════════
//
// MOVI Vd.4s, #imm8 sets all 4 lanes of a 32-bit vector to the 8-bit
// zero-extended immediate. This is the standard way to initialise integer
// vector registers to small constants.
//
// Comparing with gen_integer scalar results:
//   If NEON ADD 4×i32 ≈ scalar ADD in clk/insn → NEON shares integer ALU.
//   If NEON ADD is slower → NEON integer has separate (fewer) ports.

static void run_neon_int_tests(const BenchmarkParams& base,
                                uint64_t loops, uint32_t unroll) {
    char name[80];

    // ADD 4×i32 latency
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.movi(vs4_src(), Imm(1));
                a.movi(vs4(0),    Imm(1));
            },
            [](a64::Assembler& a, uint32_t) {
                a.add(vs4(0), vs4(0), vs4_src());
            });
        snprintf(name, sizeof(name), "ADD  v4i32 latency     (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ADD 4×i32 throughput: 2..8 chains
    chain_sweep(base, loops, unroll, "ADD  v4i32 tput", kDefaultChains,
        [](a64::Assembler& a, uint32_t nc) {
            a.movi(vs4_src(), Imm(1));
            for (uint32_t i = 0; i < nc; ++i)
                a.movi(vs4(i), Imm(static_cast<uint64_t>(i + 1)));
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.add(vs4(u % nc), vs4(u % nc), vs4_src());
        });

    // MLA 4×i32 latency (accumulator chain: v0 += v1×v2)
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.movi(vs4(0), Imm(1));  // acc
                a.movi(vs4(1), Imm(3));  // mul A
                a.movi(vs4(2), Imm(7));  // mul B
            },
            [](a64::Assembler& a, uint32_t) {
                a.mla(vs4(0), vs4(1), vs4(2));
            });
        snprintf(name, sizeof(name), "MLA  v4i32 acc-chain   (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // MLA 4×i32 throughput: 4 chains
    {
        chain_sweep(base, loops, unroll, "MLA  v4i32 tput", { 4, 8, 16 },
            [](a64::Assembler& a, uint32_t nc) {
                a.movi(vs4(nc),     Imm(3));
                a.movi(vs4(nc + 1), Imm(7));
                for (uint32_t i = 0; i < nc; ++i) a.movi(vs4(i), Imm(1));
            },
            [](a64::Assembler& a, uint32_t nc, uint32_t u) {
                a.mla(vs4(u % nc), vs4(nc), vs4(nc + 1));
            });
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section 6: Mixed port pressure
// ════════════════════════════════════════════════════════════════════════════
//
// Interleaved scalar FP and NEON vector FP instructions test whether they
// compete for the same execution ports. On M1 Firestorm, scalar FP and NEON
// vector share the same FP pipeline — mixing them should show clear contention.

static void run_mixed_fp_tests(const BenchmarkParams& base,
                                uint64_t loops, uint32_t unroll) {
    char name[80];

    // ── Scalar FADD + vector FADD interleaved (4 scalar + 2 vector chains) ─
    if (unroll >= 6) {
        const uint32_t au = (unroll / 6) * 6;
        auto fn = build_loop(loops, au,
            [](a64::Assembler& a) {
                a.fmov(s_src(), 1.0);
                a.dup(vs4_src(), s16.s(0));
                for (uint32_t i = 0; i < 4; ++i) a.fmov(sr(i), 1.0);
                a.fmov(sr(4), 1.0); a.dup(vs4(4), s4.s(0));
                a.fmov(sr(5), 1.0); a.dup(vs4(5), s5.s(0));
            },
            [](a64::Assembler& a, uint32_t u) {
                switch (u % 6) {
                    case 0: a.fadd(sr(0), sr(0), s_src());       break;
                    case 1: a.fadd(sr(1), sr(1), s_src());       break;
                    case 2: a.fadd(vs4(4), vs4(4), vs4_src());   break;
                    case 3: a.fadd(sr(2), sr(2), s_src());       break;
                    case 4: a.fadd(sr(3), sr(3), s_src());       break;
                    case 5: a.fadd(vs4(5), vs4(5), vs4_src());   break;
                    default: break;
                }
            });
        snprintf(name, sizeof(name),
                 "FADD scalar+vec mix  (4s+2v, %ux unroll)", au);
        run_one(name, fn, params_for(base, loops, au));
    }

    // ── Scalar FMUL + NEON FMLA interleaved (3 FMUL + 3 FMLA chains) ──────
    // FMUL and FMLA may use different sub-units; this probes port sharing
    // between plain multiply and fused multiply-accumulate.
    if (unroll >= 6) {
        const uint32_t au = (unroll / 6) * 6;
        // Layout: s0..s2 = scalar FMUL chains, v3..v5 = NEON FMLA chains
        //         s16 = scalar mult constant, v6 = vector mult A, v7 = mult B
        auto fn = build_loop(loops, au,
            [](a64::Assembler& a) {
                a.fmov(s_src(), 1.5);
                for (uint32_t i = 0; i < 3; ++i) a.fmov(sr(i), 1.0);
                a.fmov(sr(6), 1.5); a.dup(vs4(6), s6.s(0));
                a.fmov(sr(7), 2.0); a.dup(vs4(7), s7.s(0));
                for (uint32_t i = 3; i < 6; ++i) {
                    a.fmov(sr(i), 1.0); a.dup(vs4(i), kSRegs[i].s(0));
                }
            },
            [](a64::Assembler& a, uint32_t u) {
                switch (u % 6) {
                    case 0: a.fmul(sr(0), sr(0), s_src());     break;
                    case 1: a.fmla(vs4(3), vs4(6), vs4(7));    break;
                    case 2: a.fmul(sr(1), sr(1), s_src());     break;
                    case 3: a.fmla(vs4(4), vs4(6), vs4(7));    break;
                    case 4: a.fmul(sr(2), sr(2), s_src());     break;
                    case 5: a.fmla(vs4(5), vs4(6), vs4(7));    break;
                    default: break;
                }
            });
        snprintf(name, sizeof(name),
                 "FMUL+FMLA mix        (3s+3v, %ux unroll)", au);
        run_one(name, fn, params_for(base, loops, au));
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section 7: Cross-domain latency (GPR ↔ FP/SIMD register file)
// ════════════════════════════════════════════════════════════════════════════
//
// These tests measure the latency penalty for moving values between the
// integer (GPR) and floating-point/SIMD execution domains.
//
// On all ARM64 microarchitectures, GPR and SIMD/FP registers are physically
// separate files with dedicated execution ports. Moving a value from one to
// the other crosses an interconnect that has non-zero latency.
//
// FMOV Dn, Xn — copies integer bits from a GPR into the lower 64 bits of
//   a SIMD/FP register (no conversion; the bits are reinterpreted as FP only
//   by subsequent FP instructions).
//
// FMOV Xn, Dn — reverse direction.
//
// SCVTF Dn, Xn — convert a signed 64-bit integer in Xn to IEEE-754 double
//   precision in Dn. This both crosses the domain and performs a conversion.
//
// FCVTZS Xn, Dn — convert a double-precision float in Dn to a signed 64-bit
//   integer in Xn with truncation toward zero.
//
// ── Measurement approach ──────────────────────────────────────────────────
//
// Because each FMOV produces a result in a different domain from its input,
// a single FMOV cannot be chained with itself. Instead, tests use round-trip
// pairs: two complementary instructions that form a full dependency chain
// through both domains. With unroll=2N alternating instructions:
//
//   GPR→FP pair:   FMOV D0, X0 → FMOV X0, D0 (repeated N times)
//   Conv pair:     SCVTF D0, X0 → FCVTZS X0, D0 (repeated N times)
//
// The reported clk/insn is the average latency per instruction in the pair.
// If both directions have equal latency L, clk/insn = L.
//
// ── Architecture differentiation ─────────────────────────────────────────
//
// Apple M-series: domain crossing via FMOV is reportedly 0–1 extra cycles
//   over baseline. The forwarding network is tightly integrated.
//
// Cortex-A76/A78/X1: typically 0–2 cycle domain crossing overhead.
//
// Qualcomm Oryon: characteristics not yet published.

static void run_crossdomain_tests(const BenchmarkParams& base,
                                   uint64_t loops, uint32_t unroll) {
    char name[80];

    // Ensure even unroll: tests use pairs of complementary instructions.
    const uint32_t u2 = (unroll >= 2) ? (unroll / 2) * 2 : 2;

    // ── FMOV round-trip: GPR → FP → GPR ──────────────────────────────────
    // Chain: X0 → (FMOV D0,X0) → D0 → (FMOV X0,D0) → X0 → ...
    // clk/insn = avg(latency_GPR→FP, latency_FP→GPR).
    {
        auto fn = build_loop(loops, u2,
            [](a64::Assembler& a) {
                // Seed: a 64-bit pattern that reads back as 1.0 in double.
                a.mov(x0, Imm(0x3FF0000000000000LL));
                a.fmov(d0, x0);
            },
            [](a64::Assembler& a, uint32_t u) {
                if (u & 1) a.fmov(x0, d0);   // FP → GPR
                else       a.fmov(d0, x0);   // GPR → FP
            });
        snprintf(name, sizeof(name),
                 "FMOV GPR↔FP round-trip (%ux)", u2);
        run_one(name, fn, params_for(base, loops, u2));
    }

    // ── SCVTF / FCVTZS round-trip: integer → double → integer ────────────
    // Chain: X0 → (SCVTF D0,X0) → D0 → (FCVTZS X0,D0) → X0 → ...
    // Initial value X0 = 1 is stable: 1 → 1.0 → 1 → 1.0 → ...
    // clk/insn = avg(latency_SCVTF, latency_FCVTZS).
    {
        auto fn = build_loop(loops, u2,
            [](a64::Assembler& a) {
                a.mov(x0, Imm(1));
                a.scvtf(d0, x0);   // seed d0 = 1.0
            },
            [](a64::Assembler& a, uint32_t u) {
                if (u & 1) a.fcvtzs(x0, d0);  // double → int64 (truncate)
                else       a.scvtf (d0, x0);  // int64 → double
            });
        snprintf(name, sizeof(name),
                 "SCVTF/FCVTZS d64 round-trip (%ux)", u2);
        run_one(name, fn, params_for(base, loops, u2));
    }

    // ── FJCVTZS round-trip (FEAT_JSCVT) ───────────────────────────────────
    // FJCVTZS W0, D0 is the JavaScript ToInt32 conversion: truncate toward
    // zero, wrap modulo 2^32 instead of saturating, and set NZCV. Same chain
    // shape as the SCVTF/FCVTZS round-trip above, so the difference between
    // the two lines is what the JavaScript semantics cost.
    if (cpu_has(CpuFeature::JSCVT)) {
        auto fn = build_loop(loops, u2,
            [](a64::Assembler& a) {
                a.mov(w0, Imm(1));
                a.scvtf(d0, w0);   // seed d0 = 1.0
            },
            [](a64::Assembler& a, uint32_t u) {
                if (u & 1) a.fjcvtzs(w0, d0);  // double → int32 (JS semantics)
                else       a.scvtf  (d0, w0);  // int32 → double
            });
        snprintf(name, sizeof(name),
                 "SCVTF/FJCVTZS d64 round-trip (%ux)", u2);
        run_one(name, fn, params_for(base, loops, u2));
    } else {
        skip_feature(CpuFeature::JSCVT, "FJCVTZS");
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section 8: FP width conversions — FCVTL / FCVTN / FCVT
// ════════════════════════════════════════════════════════════════════════════
//
// FCVTL widens the low half of a vector (4×f16 → 4×f32, or 2×f32 → 2×f64);
// FCVTN narrows into the low half and zeroes the high half. FCVTL2/FCVTN2
// use the high half instead, and FCVTN2 merges into its destination, so a
// chain of FCVTN2 on one register is serialized by that merge even when
// the source is constant. FCVT is the scalar form (s ↔ d).
//
// Round trips alternate the two directions through one register, so
// clk/insn is the average of the widening and narrowing latencies. A value
// of 1.0 survives every conversion exactly.

static void run_conversion_tests(const BenchmarkParams& base,
                                 uint64_t loops, uint32_t unroll) {
    char name[80];
    const uint32_t u2 = (unroll >= 2) ? (unroll / 2) * 2 : 2;

    // ── FCVTL / FCVTN f16 ↔ f32 round trip ───────────────────────────────
    {
        auto fn = build_loop(loops, u2,
            [](a64::Assembler& a) { a.movi(kVRegs[0].h4(), Imm(0x3C), Imm(8)); },   // fp16(1.0) ×4
            [](a64::Assembler& a, uint32_t u) {
                if (u & 1) a.fcvtn(kVRegs[0].h4(), kVRegs[0].s4());
                else       a.fcvtl(kVRegs[0].s4(), kVRegs[0].h4());
            });
        snprintf(name, sizeof(name), "FCVTL/FCVTN f16↔f32 round-trip (%ux)", u2);
        run_one(name, fn, params_for(base, loops, u2));
    }

    // ── FCVTL2 / FCVTN2 f16 ↔ f32 round trip (high halves) ───────────────
    {
        auto fn = build_loop(loops, u2,
            [](a64::Assembler& a) { a.movi(kVRegs[0].h8(), Imm(0x3C), Imm(8)); },
            [](a64::Assembler& a, uint32_t u) {
                if (u & 1) a.fcvtn2(kVRegs[0].h8(), kVRegs[0].s4());
                else       a.fcvtl2(kVRegs[0].s4(), kVRegs[0].h8());
            });
        snprintf(name, sizeof(name), "FCVTL2/FCVTN2 f16↔f32 round-trip (%ux)", u2);
        run_one(name, fn, params_for(base, loops, u2));
    }

    // ── FCVTL / FCVTN f32 ↔ f64 round trip ───────────────────────────────
    {
        auto fn = build_loop(loops, u2,
            [](a64::Assembler& a) { a.movi(kVRegs[0].s4(), Imm(0x3F), Imm(24)); }, // f32(1.0) ×4
            [](a64::Assembler& a, uint32_t u) {
                if (u & 1) a.fcvtn(kVRegs[0].s2(), kVRegs[0].d2());
                else       a.fcvtl(kVRegs[0].d2(), kVRegs[0].s2());
            });
        snprintf(name, sizeof(name), "FCVTL/FCVTN f32↔f64 round-trip (%ux)", u2);
        run_one(name, fn, params_for(base, loops, u2));
    }

    // ── FCVT scalar s ↔ d round trip ─────────────────────────────────────
    {
        auto fn = build_loop(loops, u2,
            [](a64::Assembler& a) { a.fmov(sr(0), 1.0); },
            [](a64::Assembler& a, uint32_t u) {
                if (u & 1) a.fcvt(sr(0), dr(0));
                else       a.fcvt(dr(0), sr(0));
            });
        snprintf(name, sizeof(name), "FCVT s↔d round-trip           (%ux)", u2);
        run_one(name, fn, params_for(base, loops, u2));
    }

    // ── FCVTN2 merge chain ───────────────────────────────────────────────
    // Constant source; the only dependency is the destination's low half,
    // which FCVTN2 must preserve. Latency here is the merge cost.
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.movi(kVRegs[0].h8(), Imm(0x3C), Imm(8));
                a.movi(kVRegs[1].s4(), Imm(0x3F), Imm(24));
            },
            [](a64::Assembler& a, uint32_t) {
                a.fcvtn2(kVRegs[0].h8(), kVRegs[1].s4());
            });
        snprintf(name, sizeof(name), "FCVTN2 dest-merge chain (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── Throughput: independent conversions from one constant source ─────
    // FCVTL and FCVTN write their whole destination, so cycling the
    // destination over nc registers gives nc independent streams.
    chain_sweep(base, loops, unroll, "FCVTL v4s (f16→f32) tput", { 2, 3, 4, 6, 8, 12, 16 },
        [](a64::Assembler& a, uint32_t nc) {
            a.movi(kVRegs[nc].h4(), Imm(0x3C), Imm(8));
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.fcvtl(kVRegs[u % nc].s4(), kVRegs[nc].h4());
        });
    chain_sweep(base, loops, unroll, "FCVTN v4h (f32→f16) tput", { 2, 3, 4, 6, 8, 12, 16 },
        [](a64::Assembler& a, uint32_t nc) {
            a.movi(kVRegs[nc].s4(), Imm(0x3F), Imm(24));
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.fcvtn(kVRegs[u % nc].h4(), kVRegs[nc].s4());
        });
    chain_sweep(base, loops, unroll, "FCVTL v2d (f32→f64) tput", { 2, 3, 4, 6, 8, 12, 16 },
        [](a64::Assembler& a, uint32_t nc) {
            a.movi(kVRegs[nc].s4(), Imm(0x3F), Imm(24));
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.fcvtl(kVRegs[u % nc].d2(), kVRegs[nc].s2());
        });
}

// ════════════════════════════════════════════════════════════════════════════
// Section 9: Advanced SIMD — dot product, widening multiply, and FP16
// ════════════════════════════════════════════════════════════════════════════
//
// ── SDOT / UDOT (ARMv8.2-A DotProd extension) ────────────────────────────
//
// SDOT Vd.4S, Vn.16B, Vm.16B performs 4 independent signed int8 dot
// products of 4-element groups:
//   Vd[i] += Vn[4i..4i+3] · Vm[4i..4i+3]   (for i in 0..3)
//
// This is the primary instruction for quantized neural network inference
// on ARM (analogous to VNNI on x86). On Apple M-series and Snapdragon X1,
// it typically delivers 1 instruction per cycle throughput with multiple units.
//
// ── SMLAL / UMLAL (widening multiply-accumulate) ──────────────────────────
//
// SMLAL Vd.4S, Vn.4H, Vm.4H — signed 16×16 → 32-bit widening multiply-add.
//   Vd[i] += Vn[i] * Vm[i]  (for i in 0..3, inputs 16-bit, acc 32-bit)
//
// Used in fixed-point DSP / audio codecs. On modern Apple Silicon it likely
// shares the same MAC pipeline as FMLA.
//
// ── FMLA 8×f16 (FP16 FMA) ────────────────────────────────────────────────
//
// FMLA Vd.8H, Vn.8H, Vm.8H — fp16 fused multiply-accumulate (8 lanes).
// Requires FEAT_FP16 (checked at runtime).
//
// Apple M-series supports fp16 natively in the FP pipeline. If f16 and f32
// FMA share the same units (same latency / same saturation count), then
// fp16 doubles the FLOPS throughput of f32 for the same pipeline width.
//
// ── FMLAL 4S (FP16 multiply → FP32 accumulate) ───────────────────────────
//
// FMLAL Vd.4S, Vn.4H, Vm.4H — multiply 4 fp16 pairs, accumulate to f32.
// Used in mixed-precision ML (compute in fp16, accumulate in fp32 to avoid
// overflow). Requires __ARM_FEATURE_FP16_FML.

static void run_advanced_simd_tests(const BenchmarkParams& base,
                                     uint64_t loops, uint32_t unroll) {
    char name[80];

    if (cpu_has(CpuFeature::DotProd)) {

        // ── SDOT v4s latency ──────────────────────────────────────────────────
        // SDOT V0.4S, V1.16B, V2.16B — V0 is the accumulator (chains).
        // V1 and V2 are constant signed-byte data.
        {
            auto fn = build_loop(loops, unroll,
                [](a64::Assembler& a) {
                    a.movi(kVRegs[2].b16(), Imm(0x02));
                    a.movi(kVRegs[1].b16(), Imm(0x03));
                    a.movi(kVRegs[0].s4(),  Imm(0));
                },
                [](a64::Assembler& a, uint32_t) {
                    a.sdot(kVRegs[0].s4(), kVRegs[1].b16(), kVRegs[2].b16());
                });
            snprintf(name, sizeof(name), "SDOT v4s latency      (%ux unroll)", unroll);
            run_one(name, fn, params_for(base, loops, unroll));
        }

        // ── SDOT v4s throughput: sweep 2..6 chains ────────────────────────────
        {
            chain_sweep(base, loops, unroll, "SDOT v4s tput", { 2, 3, 4, 6, 8, 12, 16 },
                [](a64::Assembler& a, uint32_t nc) {
                    a.movi(kVRegs[nc + 1].b16(), Imm(0x02));
                    a.movi(kVRegs[nc    ].b16(), Imm(0x03));
                    for (uint32_t i = 0; i < nc; ++i)
                        a.movi(kVRegs[i].s4(), Imm(0));
                },
                [](a64::Assembler& a, uint32_t nc, uint32_t u) {
                    a.sdot(kVRegs[u % nc].s4(), kVRegs[nc].b16(), kVRegs[nc + 1].b16());
                });
        }

        // ── UDOT v4s latency (unsigned) ───────────────────────────────────────
        {
            auto fn = build_loop(loops, unroll,
                [](a64::Assembler& a) {
                    a.movi(kVRegs[2].b16(), Imm(0x02));
                    a.movi(kVRegs[1].b16(), Imm(0x03));
                    a.movi(kVRegs[0].s4(),  Imm(0));
                },
                [](a64::Assembler& a, uint32_t) {
                    a.udot(kVRegs[0].s4(), kVRegs[1].b16(), kVRegs[2].b16());
                });
            snprintf(name, sizeof(name), "UDOT v4s latency      (%ux unroll)", unroll);
            run_one(name, fn, params_for(base, loops, unroll));
        }

    } else {
        skip_feature(CpuFeature::DotProd, "SDOT/UDOT");
    }

    // ── SMLAL v4s latency (int16×int16 → int32 widening accumulate) ───────
    // SMLAL V0.4S, V1.4H, V2.4H — V0 chains; V1, V2 constant (16-bit int)
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.movi(kVRegs[2].h4(), Imm(0x03));
                a.movi(kVRegs[1].h4(), Imm(0x07));
                a.movi(kVRegs[0].s4(), Imm(0));
            },
            [](a64::Assembler& a, uint32_t) {
                a.smlal(kVRegs[0].s4(), kVRegs[1].h4(), kVRegs[2].h4());
            });
        snprintf(name, sizeof(name), "SMLAL v4s latency     (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    if (cpu_has(CpuFeature::FP16)) {

        // ── FMLA 8×f16 latency ────────────────────────────────────────────────
        // FMLA V0.8H, V1.8H, V2.8H — fp16 FMA (8 lanes). V0 accumulator chains.
        // Init all regs via MOVI with 0x3C, LSL #8 → 0x3C00 = fp16(1.0).
        {
            auto fn = build_loop(loops, unroll,
                [](a64::Assembler& a) {
                    a.movi(kVRegs[2].h8(), Imm(0x3C), Imm(8));  // fp16(1.0) in all lanes
                    a.movi(kVRegs[1].h8(), Imm(0x3C), Imm(8));
                    a.movi(kVRegs[0].h8(), Imm(0x3C), Imm(8));
                },
                [](a64::Assembler& a, uint32_t) {
                    a.fmla(kVRegs[0].h8(), kVRegs[1].h8(), kVRegs[2].h8());
                });
            snprintf(name, sizeof(name), "FMLA v8f16 acc-chain  (%ux unroll)", unroll);
            run_one(name, fn, params_for(base, loops, unroll));
        }

        // ── FMLA 8×f16 throughput: 4 chains ──────────────────────────────────
        {
            chain_sweep(base, loops, unroll, "FMLA v8f16 tput", { 4, 8, 16 },
                [](a64::Assembler& a, uint32_t nc) {
                    a.movi(kVRegs[nc    ].h8(), Imm(0x3C), Imm(8));
                    a.movi(kVRegs[nc + 1].h8(), Imm(0x3C), Imm(8));
                    for (uint32_t i = 0; i < nc; ++i)
                        a.movi(kVRegs[i].h8(), Imm(0x3C), Imm(8));
                },
                [](a64::Assembler& a, uint32_t nc, uint32_t u) {
                    a.fmla(kVRegs[u % nc].h8(), kVRegs[nc].h8(), kVRegs[nc + 1].h8());
                });
        }

    } else {
        skip_feature(CpuFeature::FP16, "FMLA v8f16");
    }

    if (cpu_has(CpuFeature::FHM)) {

        // ── FMLAL v4s latency (f16×f16 → f32 widening accumulate) ────────────
        // FMLAL V0.4S, V1.4H, V2.4H — V0.4S is the f32 accumulator (chains).
        // V1 and V2 are fp16 inputs. Useful for mixed-precision ML inference.
        {
            auto fn = build_loop(loops, unroll,
                [](a64::Assembler& a) {
                    a.movi(kVRegs[2].h4(), Imm(0x3C), Imm(8));  // fp16(1.0) in 4 lanes
                    a.movi(kVRegs[1].h4(), Imm(0x3C), Imm(8));
                    a.movi(kVRegs[0].s4(), Imm(0));              // f32(0.0) accumulator
                },
                [](a64::Assembler& a, uint32_t) {
                    a.fmlal(kVRegs[0].s4(), kVRegs[1].h4(), kVRegs[2].h4());
                });
            snprintf(name, sizeof(name), "FMLAL v4s latency     (%ux unroll)", unroll);
            run_one(name, fn, params_for(base, loops, unroll));
        }

    } else {
        skip_feature(CpuFeature::FHM, "FMLAL");
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Section 11: Population count (NEON CNT) and emulation idioms
// ════════════════════════════════════════════════════════════════════════════
//
// ARM64 has no scalar POPCNT instruction. The idiomatic emulation of x86's
// POPCNT round-trips through NEON:
//
//     fmov  d0, x0        ; GPR → FP (cross-domain ~5 clk on Apple M)
//     cnt   v0.16b, v0.16b; per-byte popcount
//     addv  b0, v0.16b    ; horizontal sum across bytes (saturates a 6-bit total)
//     fmov  x0, d0        ; FP → GPR
//
// This is what x86→ARM64 emulators (Prism, Rosetta) emit for POPCNT, and
// what hand-written portable code uses when targeting ARM64. Measuring the
// end-to-end cost gives a realistic "POPCNT replacement" number.
//
// We also measure CTZ via the standard RBIT+CLZ idiom — ARM64 has no CTZ
// instruction either, but the two-step replacement is cheap (both 1 cyc).
//
// All instructions in this section (CNT, ADDV, FMOV, RBIT, CLZ) are
// baseline ARMv8.0-A. JIT-emitted; no runtime feature detection required.

static void run_popcount_idiom_tests(const BenchmarkParams& base,
                                     uint64_t loops, uint32_t unroll) {
    char name[80];

    // ── NEON CNT v16b latency ─────────────────────────────────────────────
    // CNT V0.16B, V0.16B: per-byte popcount of v0 (16 lanes), result in v0.
    // Chain via v0 → v0. Operates on 8-bit lanes; output ∈ [0,8] per lane.
    // Initialised to 0x55 (popcount=4) so the chain converges to 0x03 (= 3,
    // popcount=2) and then 0x02 (popcount=1) and stabilises at 0x01 — all
    // valid working values that exercise the priority encoder.
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.movi(kVRegs[0].b16(), Imm(0x55));
            },
            [](a64::Assembler& a, uint32_t) {
                a.cnt(kVRegs[0].b16(), kVRegs[0].b16());
            });
        snprintf(name, sizeof(name), "CNT v16b latency      (%ux unroll)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── NEON CNT v16b throughput sweep ────────────────────────────────────
    // N independent CNT chains across v0..v(N-1).
    chain_sweep(base, loops, unroll, "CNT v16b tput", kDefaultChains,
        [](a64::Assembler& a, uint32_t nc) {
            for (uint32_t i = 0; i < nc; ++i)
                a.movi(kVRegs[i].b16(), Imm(0x55));
        },
        [](a64::Assembler& a, uint32_t nc, uint32_t u) {
            a.cnt(kVRegs[u % nc].b16(), kVRegs[u % nc].b16());
        });

    // ── Scalar POPCNT emulation idiom (the x86 replacement) ───────────────
    // Four-instruction chain: GPR → FP → CNT → ADDV → FP → GPR.
    // Each unrolled iteration runs the full sequence; the chain runs through
    // x0, so each iteration's FMOV(d0,x0) sees the previous iteration's
    // popcount-sum result. Reported clk/insn = (sum of all 4 latencies) / 4.
    //
    // Apple M5 expectation: ~3–4 clk per insn (cross-domain FMOVs dominate;
    // CNT and ADDV are both ~2–3 cyc each). End-to-end ~14 clk per POPCNT
    // operation — illustrates why scalar POPCNT-heavy x86 code is so much
    // slower under emulation than native.
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.mov(x0, Imm(0xDEADBEEFCAFEBABEULL));
            },
            [](a64::Assembler& a, uint32_t u) {
                switch (u & 3) {
                    case 0: a.fmov(d0, x0);                                 break;
                    case 1: a.cnt (kVRegs[0].b16(), kVRegs[0].b16());       break;
                    // ADDV Bd, Vn.16B — horizontal sum across all 16 bytes.
                    case 2: a.addv(b0, kVRegs[0].b16());                    break;
                    case 3: a.fmov(x0, d0);                                 break;
                }
            });
        snprintf(name, sizeof(name),
                 "POPCNT idiom (FMOV+CNT+ADDV+FMOV) (%ux)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    // ── CTZ (count trailing zeros) emulation idiom: RBIT then CLZ ─────────
    // ARM64 has no CTZ; the canonical replacement is RBIT (bit-reverse)
    // followed by CLZ. Both are baseline ARMv8.0 and typically 1 clk each,
    // so the two-instruction chain reports ~1 clk/insn (= ~2 clk per CTZ).
    {
        auto fn = build_loop(loops, unroll,
            [](a64::Assembler& a) {
                a.mov(x0, Imm(0xDEADBEEFCAFEBABEULL));
            },
            [](a64::Assembler& a, uint32_t u) {
                if (u & 1) a.clz (x0, x0);
                else       a.rbit(x0, x0);
            });
        snprintf(name, sizeof(name),
                 "CTZ idiom (RBIT+CLZ chain) (%ux)", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }
}

// ════════════════════════════════════════════════════════════════════════════
// Public entry point
// ════════════════════════════════════════════════════════════════════════════

// ════════════════════════════════════════════════════════════════════════════
// Section: permutes (TBL against the one-instruction forms)
// ════════════════════════════════════════════════════════════════════════════
//
// A translator can lower a fixed byte shuffle (x86 PSHUFD/PSHUFB with a
// constant) to TBL with the index in a register, or search for a ZIP / UZP /
// TRN / EXT / REV / DUP / INS that does it in one instruction. This prices
// both: latency through the shuffled register, and throughput over
// independent chains. TBL's index (v28) reverses the bytes, so every lane
// moves.
//
// Oryon (X2, Windows micro): TBL of one register, ZIP, TRN, UZP, EXT, REV64,
// DUP and INS all ~2 clk latency, 4 per clk; no reason to avoid TBL there.

static void load_tbl_index(a64::Assembler& a, const Vec& idx) {
    a.mov(x9, Imm(0x08090A0B0C0D0E0Full));
    a.fmov(idx.d(), x9);
    a.mov(x9, Imm(0x0001020304050607ull));
    a.ins(idx.d(1), x9);
}

static void run_permute_tests(const BenchmarkParams& base, uint64_t loops, uint32_t unroll) {
    char name[96];
    const Vec idx = vr(20);   // v28

    struct Perm { const char* label; void (*op)(a64::Assembler&, const Vec&, const Vec&); };
    static const Perm perms[] = {
        { "TBL  16b, 1 reg",  [](a64::Assembler& a, const Vec& d, const Vec& i) { a.tbl(d.b16(), d.b16(), i.b16()); } },
        { "TBX  16b, 1 reg",  [](a64::Assembler& a, const Vec& d, const Vec& i) { a.tbx(d.b16(), d.b16(), i.b16()); } },
        { "ZIP1 4s",          [](a64::Assembler& a, const Vec& d, const Vec&)   { a.zip1(d.s4(), d.s4(), d.s4()); } },
        { "ZIP2 4s",          [](a64::Assembler& a, const Vec& d, const Vec&)   { a.zip2(d.s4(), d.s4(), d.s4()); } },
        { "UZP1 4s",          [](a64::Assembler& a, const Vec& d, const Vec&)   { a.uzp1(d.s4(), d.s4(), d.s4()); } },
        { "TRN1 8h",          [](a64::Assembler& a, const Vec& d, const Vec&)   { a.trn1(d.h8(), d.h8(), d.h8()); } },
        { "EXT  16b, #8",     [](a64::Assembler& a, const Vec& d, const Vec&)   { a.ext(d.b16(), d.b16(), d.b16(), Imm(8)); } },
        { "REV64 4s",         [](a64::Assembler& a, const Vec& d, const Vec&)   { a.rev64(d.s4(), d.s4()); } },
        { "DUP  4s, s[1]",    [](a64::Assembler& a, const Vec& d, const Vec&)   { a.dup(d.s4(), d.s(1)); } },
        { "INS  s[1], s[0]",  [](a64::Assembler& a, const Vec& d, const Vec&)   { a.ins(d.s(1), d.s(0)); } },
        { "ORR  16b (MOV)",   [](a64::Assembler& a, const Vec& d, const Vec&)   { a.orr(d.b16(), d.b16(), d.b16()); } },
    };

    for (const Perm& p : perms) {
        auto op = p.op;
        auto fn = build_loop(loops, unroll,
            [idx](a64::Assembler& a) { load_tbl_index(a, idx); a.movi(vr(0).s4(), Imm(1)); },
            [op, idx](a64::Assembler& a, uint32_t) { op(a, vr(0), idx); });
        snprintf(name, sizeof(name), "%-16s latency   (%ux unroll)", p.label, unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }
    // TBL / TBX over two table registers (v0, v1): latency through v0.
    {
        auto fn = build_loop(loops, unroll,
            [idx](a64::Assembler& a) {
                load_tbl_index(a, idx);
                a.movi(vr(0).s4(), Imm(1));
                a.movi(vr(1).s4(), Imm(2));
            },
            [idx](a64::Assembler& a, uint32_t) { a.tbl(v0.b16(), v0.b16(), v1.b16(), idx.b16()); });
        snprintf(name, sizeof(name), "%-16s latency   (%ux unroll)", "TBL  16b, 2 regs", unroll);
        run_one(name, fn, params_for(base, loops, unroll));
    }

    static const uint32_t kPermChains[] = { 4, 8, 12 };
    for (const Perm& p : perms) {
        auto op = p.op;
        char prefix[48];
        snprintf(prefix, sizeof(prefix), "%-16s tput", p.label);
        chain_sweep(base, loops, unroll, prefix, kPermChains,
            [idx](a64::Assembler& a, uint32_t nc) {
                load_tbl_index(a, idx);
                for (uint32_t i = 0; i < nc; ++i) a.movi(vr(i).s4(), Imm(i + 1));
            },
            [op, idx](a64::Assembler& a, uint32_t nc, uint32_t u) { op(a, vr(u % nc), idx); });
    }
}

void run_fp_simd_tests(const BenchmarkParams& base_params) {
    const uint64_t loops  = base_params.loops;
    const uint32_t unroll = base_params.instructions_per_loop;

    section("Scalar f32");
    run_scalar_f32_tests(base_params, loops, unroll);

    section("Scalar f64");
    run_scalar_f64_tests(base_params, loops, unroll);

    section("NEON 4×f32");
    run_neon_f32_tests(base_params, loops, unroll);

    section("NEON 2×f64");
    run_neon_f64_tests(base_params, loops, unroll);

    section("NEON integer 4×i32");
    run_neon_int_tests(base_params, loops, unroll);

    section("Mixed FP port pressure");
    run_mixed_fp_tests(base_params, loops, unroll);

    section("Cross-domain latency (GPR ↔ FP)");
    run_crossdomain_tests(base_params, loops, unroll);

    section("FP width conversions (FCVTL / FCVTN / FCVT)");
    run_conversion_tests(base_params, loops, unroll);

    section("Cryptography extensions");
    run_crypto_tests(base_params);

    section("Advanced SIMD (dot-product / widening / FP16)");
    run_advanced_simd_tests(base_params, loops, unroll);

    section("FEAT_I8MM (int8 matrix multiply)");
    run_i8mm_tests(base_params);

    section("FEAT_BF16 (bfloat16 dot / matrix multiply)");
    run_bf16_tests(base_params);

    section("Population count / POPCNT idiom");
    run_popcount_idiom_tests(base_params, loops, unroll);

    section("Permutes (TBL vs ZIP / UZP / TRN / EXT / REV / DUP / INS)");
    run_permute_tests(base_params, loops, unroll);
}

} // namespace arm64bench::gen
