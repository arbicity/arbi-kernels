// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// CPU unit tests for Hopper sm_90a WGMMA (s8->s32 zero-drain) Dense Trellis R=6..10:
//   - 128B SMEM swizzle bijection & 32-bank conflict-free STS.128 proof
//   - perm_row_wgmma / inv_perm_row_wgmma bijection & 32-contiguous-col thread mapping
//   - 64-bit WGMMA matrix descriptor bit-field encoding & K-step advancement
//   - H100 227 KiB SMEM budget checks across R=6..10
//   - sm_90a dispatch eligibility routing vs sm_80/86/89/100/120
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>

#include "dense/streamk/_streamk_trellis_sm90_math.h"

namespace sm90 = arbi::streamk::trellis_sm90;

static void test_swz128_bijection_and_banks()
{
    // 1. Bijection over 128 rows x 128 bytes = 16,384 bytes
    std::array<bool, sm90::kTileN * sm90::kTileK> seen{};
    for (int r = 0; r < sm90::kTileN; ++r) {
        for (int c = 0; c < sm90::kTileK; ++c) {
            const int off = sm90::swz128_offset(r, c);
            assert(off >= 0 && off < sm90::kTileN * sm90::kTileK);
            assert(!seen[static_cast<size_t>(off)]);
            seen[static_cast<size_t>(off)] = true;
        }
    }

    // 2. For every row r, the 8 16-byte chunks hit all 32 SMEM banks with zero conflicts
    for (int r = 0; r < sm90::kTileN; ++r) {
        uint32_t bank_mask = 0u;
        for (int ch = 0; ch < 8; ++ch) {
            const int byte_off = r * sm90::kTileK + sm90::swz128(r, ch);
            assert((byte_off & 15) == 0);
            const int b0 = (byte_off >> 2) & 31;
            for (int w = 0; w < 4; ++w) {
                const uint32_t bit = 1u << ((b0 + w) & 31);
                assert((bank_mask & bit) == 0u);
                bank_mask |= bit;
            }
        }
        assert(bank_mask == 0xFFFFFFFFu);
    }

    // 3. 1024B swizzle atom periodicity: swz128(r + 8, ch) == swz128(r, ch)
    for (int r = 0; r < sm90::kTileN - 8; ++r) {
        for (int ch = 0; ch < 8; ++ch) {
            assert(sm90::swz128(r + 8, ch) == sm90::swz128(r, ch));
        }
    }
}

static void test_perm_row_wgmma_and_sts128_banks()
{
    // 1. Bijection & exact inverse on [0..127]
    std::array<bool, 128> seen{};
    for (int c = 0; c < 128; ++c) {
        const int p = sm90::perm_row_wgmma(c);
        assert(p >= 0 && p < 128);
        assert(!seen[static_cast<size_t>(p)]);
        seen[static_cast<size_t>(p)] = true;
        assert(sm90::inv_perm_row_wgmma(p) == c);
    }

    // 2. WGMMA m64n128k32 accumulator ownership:
    //    thread (t in 0..3) at (ni in 0..15, e in 0..1) reads B row p = 8*ni + 2*t + e,
    //    which must hold contiguous output column c = 32*t + 2*ni + e.
    for (int t = 0; t < 4; ++t) {
        for (int ni = 0; ni < 16; ++ni) {
            for (int e = 0; e < 2; ++e) {
                const int p = 8 * ni + 2 * t + e;
                const int expected_c = 32 * t + 2 * ni + e;
                assert(sm90::inv_perm_row_wgmma(p) == expected_c);
                assert(sm90::perm_row_wgmma(expected_c) == p);
            }
        }
    }

    // 3. Bank-conflict-free STS.128 during trellis decode:
    //    For every warp ns in [0..7], sub in [0..3], r in [0..3], the 8 lanes kq=0..7
    //    writing 16B at p * 128 + swz128(p, kq) cover all 32 SMEM banks with 0 conflicts.
    for (int ns = 0; ns < 8; ++ns) {
        for (int sub = 0; sub < 4; ++sub) {
            for (int r = 0; r < 4; ++r) {
                const int p = sm90::perm_row_wgmma(ns * 16 + sub + r * 4);
                uint32_t bank_mask = 0u;
                for (int kq = 0; kq < 8; ++kq) {
                    const int off = p * sm90::kTileK + sm90::swz128(p, kq);
                    const int b0 = (off >> 2) & 31;
                    for (int w = 0; w < 4; ++w) {
                        bank_mask |= (1u << ((b0 + w) & 31));
                    }
                }
                assert(bank_mask == 0xFFFFFFFFu);
            }
        }
    }
}

static void test_wgmma_desc_128b()
{
    for (uint32_t addr = 0u; addr < 227u * 1024u; addr += 1024u) {
        const uint64_t desc = sm90::encode_wgmma_desc_128b(addr);
        const uint64_t start_addr = desc & 0x3FFFu;
        const uint64_t lbo = (desc >> 16) & 0x3FFFu;
        const uint64_t sbo = (desc >> 32) & 0x3FFFu;
        const uint64_t base_off = (desc >> 49) & 0x7u;
        const uint64_t swizzle = (desc >> 62) & 0x3u;

        assert(start_addr == ((addr & 0x3FFFFu) >> 4));
        assert(lbo == 1u);
        assert(sbo == 64u);
        assert(base_off == 0u);
        assert(swizzle == 1u);

        // K-step advance (ks = 0..3): advances start_addr by 2*ks (32 bytes/step) without carry
        for (int ks = 0; ks < sm90::kKStepsPerTile; ++ks) {
            const uint64_t dk = sm90::wgmma_desc_advance_k32(desc, ks);
            assert((dk & 0x3FFFu) == start_addr + static_cast<uint64_t>(2 * ks));
            assert((dk >> 14) == (desc >> 14));
        }
    }
}

static void test_smem_budget_and_dispatch()
{
    // H100 227 KiB budget checks for R=6..10
    static_assert(sm90::sm90_smem_fits<6>(sm90::kMaxSmemOptinH100));
    static_assert(sm90::sm90_smem_fits<7>(sm90::kMaxSmemOptinH100));
    static_assert(sm90::sm90_smem_fits<8>(sm90::kMaxSmemOptinH100));
    static_assert(sm90::sm90_smem_fits<9>(sm90::kMaxSmemOptinH100));
    static_assert(sm90::sm90_smem_fits<10>(sm90::kMaxSmemOptinH100));

    // Must not claim to fit in 99 KiB (sm_86/89/120)
    static_assert(!sm90::sm90_smem_fits<6>(99 * 1024));
    static_assert(!sm90::sm90_smem_fits<10>(99 * 1024));

    // Dispatch routing: sm_90a eligible iff cc==90, R in 6..10, act_mode==0, K%128==0, K>0, smem>=192KiB
    for (int r = 6; r <= 10; ++r) {
        assert(sm90::sm90_wgmma_eligible(90, r, 0, 128, 227 * 1024));
        assert(sm90::sm90_wgmma_eligible(90, r, 0, 4096, 227 * 1024));
        // Non-Hopper archs must NOT route to sm_90a WGMMA
        assert(!sm90::sm90_wgmma_eligible(80, r, 0, 4096, 163 * 1024));
        assert(!sm90::sm90_wgmma_eligible(86, r, 0, 4096, 99 * 1024));
        assert(!sm90::sm90_wgmma_eligible(89, r, 0, 4096, 99 * 1024));
        assert(!sm90::sm90_wgmma_eligible(100, r, 0, 4096, 227 * 1024));
        assert(!sm90::sm90_wgmma_eligible(120, r, 0, 4096, 99 * 1024));
        // Non-row scale modes (block/group scales) must fall back
        assert(!sm90::sm90_wgmma_eligible(90, r, 1, 4096, 227 * 1024));
        assert(!sm90::sm90_wgmma_eligible(90, r, 2, 4096, 227 * 1024));
        assert(!sm90::sm90_wgmma_eligible(90, r, 3, 4096, 227 * 1024));
        // K not divisible by 128 or K == 0
        assert(!sm90::sm90_wgmma_eligible(90, r, 0, 64, 227 * 1024));
        assert(!sm90::sm90_wgmma_eligible(90, r, 0, 0, 227 * 1024));
        // Insufficient SMEM
        assert(!sm90::sm90_wgmma_eligible(90, r, 0, 4096, 99 * 1024));
    }
    // Unsupported R values
    for (int r : {4, 5, 11, 12}) {
        assert(!sm90::sm90_wgmma_eligible(90, r, 0, 4096, 227 * 1024));
    }
}

int main()
{
    test_swz128_bijection_and_banks();
    test_perm_row_wgmma_and_sts128_banks();
    test_wgmma_desc_128b();
    test_smem_budget_and_dispatch();
    std::printf(
        "PASS test_sm90_wgmma_trellis_cpu: swz128, perm_row_wgmma, wgmma_desc_128b, "
        "smem(R6=%d..R10=%d <= %d), dispatch routing\n",
        sm90::sm90_total_smem_bytes<6>(),
        sm90::sm90_total_smem_bytes<10>(),
        sm90::kMaxSmemOptinH100);
    return 0;
}
