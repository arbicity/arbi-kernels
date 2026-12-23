// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City
//
// How the trellis prefill's 256x128 tile grid splits between whole-tile CTAs (gemm_dp_kernel, one CTA a tile) and
// stream-K CTAs (gemm_sk_kernel, which share the remaining tiles' K steps). Pure host arithmetic, so a CPU test
// compiles it as is (tests/test_streamk_trellis_split.py).
#pragma once

#include <algorithm>
#include <cstdint>

namespace arbi::streamk::trellis_split {

// A tile's finisher reads and zeroes each other part, which costs about as much as a few K steps, so a stream-K
// share is at least this many steps.
inline constexpr int kMinSteps = 32;

// A split is two launches. A wave run as whole tiles saves a little on each K step over streaming it (no partials,
// no finisher), which pays for the second launch only from about this many steps a tile on.
inline constexpr int kMinWholeSteps = 96;

// The tiles that stream their K steps; the rest run whole. Under two waves every tile streams: a whole-tile wave
// would leave the rest less than a wave to spread. Past that the whole waves run as tiles and the tail streams alone
// when it gives every SM kMinSteps, else with one whole wave; and every tile streams when the waves left whole are
// too short to pay for the second launch.
constexpr int sk_tiles(int tiles, int k_tiles, int sms, bool block_wide = false, int min_whole_steps = kMinWholeSteps)
{
    const int tail = tiles % sms;
    if (tail == 0) return 0;
    const int64_t whole = tiles / sms;
    // When a grid fills >= (whole + 0.75) waves (e.g., 320 tiles on 170 SMs = 1.88 waves),
    // running all tiles whole in gemm_dp_kernel avoids Stream-K partial-sum writes/reads and
    // CTA-wide __syncthreads() per K-step at > 87% wave efficiency.
    // For block-scaled activations (kActBlock/B64/B32), gemm_dp_kernel runs 0-spill with per-warp
    // mbarriers whereas gemm_sk_kernel uses CTA barriers + spills, so extend pure-DP to >= 0.75 waves
    // at whole == 0 (e.g., 128 tiles on 170 SMs) and >= (whole + 0.5) waves for K <= 2048 (k_tiles <= 32).
    if ((whole >= 1 || block_wide) && tail * 4 >= sms * 3) return 0;
    if (block_wide && whole >= 1 && tail * 2 >= sms && k_tiles <= 32) return 0;
    // When a short-K grid has fewer total K-steps than Stream-K needs to exceed `tiles` CTAs
    // (e.g., 128 tiles x 8 k-tiles on 170 SMs -> only 64 SK CTAs vs 128 DP CTAs), running all
    // tiles whole in gemm_dp_kernel utilizes strictly more SMs with zero partial-sum traffic.
    if (whole == 0 && static_cast<int64_t>(tiles) * k_tiles <= static_cast<int64_t>(tiles) * (kMinSteps / 2)) return 0;
    if (whole < 2) return tiles;
    if (static_cast<int64_t>(tail) * k_tiles >= static_cast<int64_t>(sms) * kMinSteps &&
        whole * k_tiles >= min_whole_steps)
        return tail;
    if ((whole - 1) * k_tiles >= min_whole_steps) return sms + tail;
    return tiles;
}

// The CTAs the streamed tiles' steps spread over, each an even share: at least kMinSteps a CTA, halved where that
// would idle over half the SMs, at most one CTA an SM and one a partials slot.
constexpr int sk_ctas(int streamed_tiles, int k_tiles, int sms, int max_slots)
{
    if (streamed_tiles <= 0) return 0;
    const int64_t steps = static_cast<int64_t>(streamed_tiles) * k_tiles;
    int64_t ctas = std::min<int64_t>(sms, steps / kMinSteps);
    if (2 * ctas < sms) ctas = std::min<int64_t>(sms, steps / (kMinSteps / 2));
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(ctas, max_slots)));
}

}  // namespace arbi::streamk::trellis_split
