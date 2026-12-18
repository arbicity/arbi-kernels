// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Arbi City (Dmitri Evseev <dmitri.evseev@arbi.city>)
//
// HOW THE UNIT IS CUT, as the two linkage words and the one KEEP/SKIP table
// every width ladder below is written against. It is first because every
// other slice of this kernel is compiled once per width and has to say which
// width it is being compiled for.
//
// A SLICE OF ONE TRANSLATION UNIT, not a module: `arbi_i8_gemm.cu` names
// these in cut order and every one of them is compiled once per exl3 width.
// The includes below are what this slice actually reads.
#pragma once

//: THE HALF-RATE CELLS (`EXL3_I8_TU_HALF_CELL` = the rate code 3, 5 or 7: K = 1.5, 2.5, 3.5) carry the
//: grouped (routed-expert) launch and nothing else, in the mul1 codebook only: the half rate exists
//: in no other, and a dense linear never reaches them (`moe_gemm` is the one entry). They are cells
//: of the cut like any other -- private linkage, one entry point the hub routes to -- of NO whole
//: width, so every width table below reads SKIP and the dense ladder is not compiled (ladder.cuh).
#ifdef EXL3_I8_TU_HALF_CELL
#define EXL3_I8_TU_CELL 0
#define EXL3_I8_TU_HALF 1
#endif

//: ARBI 2D L=16 trellis MoE cells (`EXL3_I8_TU_ARBI_CELL` = rate R in {6, 7, 8, 9, 10}):
//: carry the grouped (routed-expert) launch for `EXL3_I8_CB_ARBI_W20TB` and nothing else.
#ifdef EXL3_I8_TU_ARBI_CELL
#define EXL3_I8_TU_CELL 0
#define EXL3_I8_TU_ARBI 1
#endif

//: Eight cells link into one extension, so everything in a cell that is not its
//: one entry point must be private to it. The hub carries the copy the module
//: binds; a cell's is dead code the linker drops.
#ifdef EXL3_I8_TU_CELL
#define EXL3_I8_CELL_PRIVATE static
#else
#define EXL3_I8_CELL_PRIVATE
#endif

//: LINKS ACROSS THE CELLS, AND NOWHERE ELSE. The cut needs a handful of symbols
//: with external linkage -- the eight dispatch entry points and the probe state
//: they write -- and external linkage in an ELF shared object means EXPORTED
//: unless it is said otherwise. Two full builds can be resident at once (the
//: plain one and an `I8_STREAM_K` or `I8_MCG_INT_CONTROL` twin resolve to
//: different extension NAMES but the same symbol names), and if either were
//: ever dlopened with RTLD_GLOBAL one build's hub would bind the other's cells
//: -- a mainloop from the wrong build, silently. CPython opens extensions
//: RTLD_LOCAL, so this is defence rather than a fix; it costs nothing and it is
//: the difference between "cannot happen" and "does not happen today".
#define EXL3_I8_TU_LINK __attribute__((visibility("hidden")))

//: A CELL IS DEVICE CODE AND THE HOST LAUNCH AROUND IT, NOTHING OF TORCH. Its entry point
//: takes raw pointers, sizes and a stream (`EXL3_I8_MOE_DISPATCH_PARAMS`, the dense
//: dispatch alike); only the hub binds tensors. So a cell does not include
//: `torch/extension.h` (`arbi_i8_gemm.cu`), which each of the 21 cell units used to parse
//: in both of nvcc's passes, and the three host checks the slices spell in torch's names
//: are defined here without it. They throw what torch's would surface as: the hub's
//: binding turns any std::exception into Python's RuntimeError, carrying the same message.
//: The hub and the one-unit builds keep torch's own. Device code is untouched: no slice
//: conditions on a torch macro, and tests/test_exl3_int8_split_tu.py holds a cell to
//: naming nothing of torch.
#ifdef EXL3_I8_TU_CELL
//: What the slices' host code reads of the standard library, which torch's headers used to bring.
#include <algorithm>
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
//: `arbi_pdl.cuh` then skips torch's headers and checks with the C10_CUDA_CHECK below.
#define ARBI_PDL_TORCH_FREE 1
template <typename... Parts>
[[noreturn]] __attribute__((noinline, cold)) static void exl3_i8_cell_fail(const char* what,
                                                                          const Parts&... parts)
{
    std::ostringstream msg;
    if constexpr (sizeof...(parts) == 0)
        msg << "Expected " << what << " to be true, but got false.";
    else
        (msg << ... << parts);
    throw std::runtime_error(msg.str());
}
#define TORCH_CHECK(cond, ...)                                                         \
    do {                                                                               \
        if (__builtin_expect(!(cond), 0)) exl3_i8_cell_fail(#cond, ##__VA_ARGS__);     \
    } while (0)
#define AT_CUDA_CHECK(expr)                                                            \
    do {                                                                               \
        const cudaError_t _exl3_i8_err = (expr);                                       \
        if (__builtin_expect(_exl3_i8_err != cudaSuccess, 0))                          \
            exl3_i8_cell_fail(#expr, "CUDA error: ", cudaGetErrorString(_exl3_i8_err)); \
    } while (0)
#define C10_CUDA_CHECK(expr) AT_CUDA_CHECK(expr)
#endif

//: KEEP for this cell's own width, SKIP for the other seven. Spelled as a table
//: rather than a comparison because the selection happens INSIDE macro bodies,
//: where `#if` cannot go -- the same token paste `EXL3_I8_WG_IDENT_8_##MAXW`
//: below already uses for the eight-bit arm.
#ifdef EXL3_I8_TU_CELL
#define EXL3_I8_TU_W_1 SKIP
#define EXL3_I8_TU_W_2 SKIP
#define EXL3_I8_TU_W_3 SKIP
#define EXL3_I8_TU_W_4 SKIP
#define EXL3_I8_TU_W_5 SKIP
#define EXL3_I8_TU_W_6 SKIP
#define EXL3_I8_TU_W_7 SKIP
#define EXL3_I8_TU_W_8 SKIP
#if EXL3_I8_TU_CELL == 1
#undef EXL3_I8_TU_W_1
#define EXL3_I8_TU_W_1 KEEP
#elif EXL3_I8_TU_CELL == 2
#undef EXL3_I8_TU_W_2
#define EXL3_I8_TU_W_2 KEEP
#elif EXL3_I8_TU_CELL == 3
#undef EXL3_I8_TU_W_3
#define EXL3_I8_TU_W_3 KEEP
#elif EXL3_I8_TU_CELL == 4
#undef EXL3_I8_TU_W_4
#define EXL3_I8_TU_W_4 KEEP
#elif EXL3_I8_TU_CELL == 5
#undef EXL3_I8_TU_W_5
#define EXL3_I8_TU_W_5 KEEP
#elif EXL3_I8_TU_CELL == 6
#undef EXL3_I8_TU_W_6
#define EXL3_I8_TU_W_6 KEEP
#elif EXL3_I8_TU_CELL == 7
#undef EXL3_I8_TU_W_7
#define EXL3_I8_TU_W_7 KEEP
#elif EXL3_I8_TU_CELL == 8
#undef EXL3_I8_TU_W_8
#define EXL3_I8_TU_W_8 KEEP
#elif EXL3_I8_TU_CELL == 0
// a half-rate cell: no whole width (see EXL3_I8_TU_HALF_CELL)
#else
#error "EXL3_I8_TU_CELL must name an exl3 width, 1..8"
#endif
#elif defined(EXL3_I8_ONLY_BITS)
//: A NARROWED BUILD IS ONE UNIT and names its width the same way a cell does,
//: so the weight-group ladders narrow with the trellis one. Without this the
//: identity, grid and LUT arms stay KEEP at every width and are most of what a
//: narrowed build compiles.
#if EXL3_I8_ONLY_BITS == 1
#define EXL3_I8_TU_W_1 KEEP
#else
#define EXL3_I8_TU_W_1 SKIP
#endif
#if EXL3_I8_ONLY_BITS == 2
#define EXL3_I8_TU_W_2 KEEP
#else
#define EXL3_I8_TU_W_2 SKIP
#endif
#if EXL3_I8_ONLY_BITS == 3
#define EXL3_I8_TU_W_3 KEEP
#else
#define EXL3_I8_TU_W_3 SKIP
#endif
#if EXL3_I8_ONLY_BITS == 4
#define EXL3_I8_TU_W_4 KEEP
#else
#define EXL3_I8_TU_W_4 SKIP
#endif
#if EXL3_I8_ONLY_BITS == 5
#define EXL3_I8_TU_W_5 KEEP
#else
#define EXL3_I8_TU_W_5 SKIP
#endif
#if EXL3_I8_ONLY_BITS == 6
#define EXL3_I8_TU_W_6 KEEP
#else
#define EXL3_I8_TU_W_6 SKIP
#endif
#if EXL3_I8_ONLY_BITS == 7
#define EXL3_I8_TU_W_7 KEEP
#else
#define EXL3_I8_TU_W_7 SKIP
#endif
#if EXL3_I8_ONLY_BITS == 8
#define EXL3_I8_TU_W_8 KEEP
#else
#define EXL3_I8_TU_W_8 SKIP
#endif
#else
#define EXL3_I8_TU_W_1 KEEP
#define EXL3_I8_TU_W_2 KEEP
#define EXL3_I8_TU_W_3 KEEP
#define EXL3_I8_TU_W_4 KEEP
#define EXL3_I8_TU_W_5 KEEP
#define EXL3_I8_TU_W_6 KEEP
#define EXL3_I8_TU_W_7 KEEP
#define EXL3_I8_TU_W_8 KEEP
#endif

//: THE SAME TABLE ON THE CODEBOOK AXIS, for the trellis codebooks (1-3) and the
//: GGUF ones the weight-group arms instantiate. `EXL3_I8_ONLY_CB` already
//: narrows the trellis ladder (`LAUNCHC`); this is what narrows the
//: weight-group one, whose cases name
//: their codebook inside macro bodies where `#if` cannot go. Keyed on the
//: NUMBER, so `EXL3_I8_TU_CB(cb)` expands its argument first: a case passes the
//: codebook by its `EXL3_I8_CB_GGUF_*` name. A codebook missing from this table
//: pastes to an undefined token and the selector macro fails to expand, which
//: breaks the build rather than dropping an arm.
//: `tests/test_exl3_int8_narrowed_build.py` holds the list against
//: `EXL3_I8_CB_IS_GGUF`.
#ifdef EXL3_I8_ONLY_CB
#if EXL3_I8_ONLY_CB == 1
#define EXL3_I8_TU_CB_1 KEEP
#else
#define EXL3_I8_TU_CB_1 SKIP
#endif
#if EXL3_I8_ONLY_CB == 2
#define EXL3_I8_TU_CB_2 KEEP
#else
#define EXL3_I8_TU_CB_2 SKIP
#endif
#if EXL3_I8_ONLY_CB == 3
#define EXL3_I8_TU_CB_3 KEEP
#else
#define EXL3_I8_TU_CB_3 SKIP
#endif
#if EXL3_I8_ONLY_CB == 20
#define EXL3_I8_TU_CB_20 KEEP
#else
#define EXL3_I8_TU_CB_20 SKIP
#endif
#if EXL3_I8_ONLY_CB == 21
#define EXL3_I8_TU_CB_21 KEEP
#else
#define EXL3_I8_TU_CB_21 SKIP
#endif
#if EXL3_I8_ONLY_CB == 22
#define EXL3_I8_TU_CB_22 KEEP
#else
#define EXL3_I8_TU_CB_22 SKIP
#endif
#if EXL3_I8_ONLY_CB == 23
#define EXL3_I8_TU_CB_23 KEEP
#else
#define EXL3_I8_TU_CB_23 SKIP
#endif
#if EXL3_I8_ONLY_CB == 24
#define EXL3_I8_TU_CB_24 KEEP
#else
#define EXL3_I8_TU_CB_24 SKIP
#endif
#if EXL3_I8_ONLY_CB == 25
#define EXL3_I8_TU_CB_25 KEEP
#else
#define EXL3_I8_TU_CB_25 SKIP
#endif
#if EXL3_I8_ONLY_CB == 26
#define EXL3_I8_TU_CB_26 KEEP
#else
#define EXL3_I8_TU_CB_26 SKIP
#endif
#if EXL3_I8_ONLY_CB == 27
#define EXL3_I8_TU_CB_27 KEEP
#else
#define EXL3_I8_TU_CB_27 SKIP
#endif
#if EXL3_I8_ONLY_CB == 28
#define EXL3_I8_TU_CB_28 KEEP
#else
#define EXL3_I8_TU_CB_28 SKIP
#endif
#if EXL3_I8_ONLY_CB == 29
#define EXL3_I8_TU_CB_29 KEEP
#else
#define EXL3_I8_TU_CB_29 SKIP
#endif
#if EXL3_I8_ONLY_CB == 30
#define EXL3_I8_TU_CB_30 KEEP
#else
#define EXL3_I8_TU_CB_30 SKIP
#endif
#if EXL3_I8_ONLY_CB == 31
#define EXL3_I8_TU_CB_31 KEEP
#else
#define EXL3_I8_TU_CB_31 SKIP
#endif
#if EXL3_I8_ONLY_CB == 32
#define EXL3_I8_TU_CB_32 KEEP
#else
#define EXL3_I8_TU_CB_32 SKIP
#endif
#if EXL3_I8_ONLY_CB == 33
#define EXL3_I8_TU_CB_33 KEEP
#else
#define EXL3_I8_TU_CB_33 SKIP
#endif
#if EXL3_I8_ONLY_CB == 34
#define EXL3_I8_TU_CB_34 KEEP
#else
#define EXL3_I8_TU_CB_34 SKIP
#endif
#if EXL3_I8_ONLY_CB == 35
#define EXL3_I8_TU_CB_35 KEEP
#else
#define EXL3_I8_TU_CB_35 SKIP
#endif
#if EXL3_I8_ONLY_CB == 36
#define EXL3_I8_TU_CB_36 KEEP
#else
#define EXL3_I8_TU_CB_36 SKIP
#endif
#if EXL3_I8_ONLY_CB == 37
#define EXL3_I8_TU_CB_37 KEEP
#else
#define EXL3_I8_TU_CB_37 SKIP
#endif
#else
#define EXL3_I8_TU_CB_1 KEEP
#define EXL3_I8_TU_CB_2 KEEP
#define EXL3_I8_TU_CB_3 KEEP
#define EXL3_I8_TU_CB_20 KEEP
#define EXL3_I8_TU_CB_21 KEEP
#define EXL3_I8_TU_CB_22 KEEP
#define EXL3_I8_TU_CB_23 KEEP
#define EXL3_I8_TU_CB_24 KEEP
#define EXL3_I8_TU_CB_25 KEEP
#define EXL3_I8_TU_CB_26 KEEP
#define EXL3_I8_TU_CB_27 KEEP
#define EXL3_I8_TU_CB_28 KEEP
#define EXL3_I8_TU_CB_29 KEEP
#define EXL3_I8_TU_CB_30 KEEP
#define EXL3_I8_TU_CB_31 KEEP
#define EXL3_I8_TU_CB_32 KEEP
#define EXL3_I8_TU_CB_33 KEEP
#define EXL3_I8_TU_CB_34 KEEP
#define EXL3_I8_TU_CB_35 KEEP
#define EXL3_I8_TU_CB_36 KEEP
#define EXL3_I8_TU_CB_37 KEEP
#endif
#define EXL3_I8_TU_CB_X(cb) EXL3_I8_TU_CB_##cb
#define EXL3_I8_TU_CB0(cb) EXL3_I8_TU_CB_X(cb)

//: Both axes at once: a weight-group instantiation is KEEP only when its width
//: AND its codebook are.
#define EXL3_I8_TU_AND_KEEP_KEEP KEEP
#define EXL3_I8_TU_AND_KEEP_SKIP SKIP
#define EXL3_I8_TU_AND_SKIP_KEEP SKIP
#define EXL3_I8_TU_AND_SKIP_SKIP SKIP
#define EXL3_I8_TU_AND_X(a, b) EXL3_I8_TU_AND_##a##_##b
#define EXL3_I8_TU_AND(a, b) EXL3_I8_TU_AND_X(a, b)
#define EXL3_I8_TU_WCB0_X(W, cb) EXL3_I8_TU_AND(EXL3_I8_TU_W_##W, EXL3_I8_TU_CB0(cb))
#define EXL3_I8_TU_WCB0(W, cb) EXL3_I8_TU_WCB0_X(W, cb)

//: THE SERVED-ONLY BUILD: the cut build, with every ladder narrowed to what ONE
//: boot can reach. `int8_served_set.py` derives that set from every Python
//: selector a served boot runs -- the shipped pins, the prefill ladder, the
//: verify bands, the stream-K and raced tables, `gguf_serving_shapes` at every
//: flag value -- for the (width, codebook) pairs the checkpoint binds, and
//: hands it to nvcc as defines:
//:
//:   EXL3_I8_SV_S<shape_id>=1   a ladder case this boot can select
//:   EXL3_I8_SV_P<bits>_<cb>=1  a (width, codebook) pair a bound linear decodes
//:   EXL3_I8_SV_C<cb>=1         a codebook of any of those pairs
//:   EXL3_I8_SV_W<bits>=1       a width of any of those pairs (the cells built)
//:
//: DEFINES AND NOT A GENERATED HEADER, because the defines are on the compile
//: line: torch's ninja rebuilds when they move, and the extension NAME carries
//: their digest (`int8_served_set.served_extension_name`), so two sets can never
//: share an artifact. A header outside `csrc` would be invisible to the source
//: digest the prebake and the fleet share key on.
//:
//: What is NOT in the set is refused by name, never decoded some other way: a
//: dropped shape reaches the ladder's own `default`, a dropped pair or fold mode
//: reaches the refusal in `EXL3_I8_SV_LAUNCH1` / `LAUNCHX3`.
#ifdef EXL3_I8_SERVED_ONLY
#if defined(EXL3_I8_ONLY_BITS) || defined(EXL3_I8_ONLY_CB)
#error "EXL3_I8_SERVED_ONLY is its own narrowing; it does not compose with EXL3_I8_ONLY_*"
#endif
#if !defined(EXL3_I8_TU_CELL) && !defined(EXL3_I8_TU_HUB)
#error "EXL3_I8_SERVED_ONLY builds the cut units (a cell per served width and the hub)"
#endif
#define EXL3_I8_SV_ALL 0
//: "Is this define set to 1", as KEEP/SKIP, from inside a macro body: a set
//: define pastes to the probe, which supplies a second argument; an unset one
//: pastes to an undefined name, and the fallback is the second argument.
#define EXL3_I8_SV_SECOND(a, b, ...) b
#define EXL3_I8_SV_SECOND_X(...) EXL3_I8_SV_SECOND(__VA_ARGS__)
#define EXL3_I8_SV_PROBE_1 ~, KEEP
#define EXL3_I8_SV_SEL_X(x) EXL3_I8_SV_SECOND_X(EXL3_I8_SV_PROBE_##x, SKIP, ~)
#define EXL3_I8_SV_SEL(x) EXL3_I8_SV_SEL_X(x)
#define EXL3_I8_SV_PAIR_X(W, cb) EXL3_I8_SV_SEL(EXL3_I8_SV_P##W##_##cb)
#define EXL3_I8_SV_PAIR(W, cb) EXL3_I8_SV_PAIR_X(W, cb)
#define EXL3_I8_SV_CB_X(cb) EXL3_I8_SV_SEL(EXL3_I8_SV_C##cb)
#undef EXL3_I8_TU_CB0
#define EXL3_I8_TU_CB0(cb) EXL3_I8_SV_CB_X(cb)
#undef EXL3_I8_TU_WCB0_X
#define EXL3_I8_TU_WCB0_X(W, cb) EXL3_I8_TU_AND(EXL3_I8_TU_W_##W, EXL3_I8_SV_PAIR(W, cb))
#else
#define EXL3_I8_SV_ALL 1
#endif
//: For `#if`, where an unset define reads as 0: a ladder case is compiled when
//: the build is not served-only or the case is in the set.
#define EXL3_I8_SV_X(n) (EXL3_I8_SV_ALL || EXL3_I8_SV_S##n)
#define EXL3_I8_SV(n) EXL3_I8_SV_X(n)
#define EXL3_I8_SV_WIDTH_X(k) (EXL3_I8_SV_ALL || EXL3_I8_SV_W##k)
#define EXL3_I8_SV_WIDTH(k) EXL3_I8_SV_WIDTH_X(k)
//: The same for a half-rate cell, named by its rate code R2 (3, 5, 7): `EXL3_I8_SV_H<R2>=1`.
#define EXL3_I8_SV_HALF_X(r) (EXL3_I8_SV_ALL || EXL3_I8_SV_H##r)
#define EXL3_I8_SV_HALF(r) EXL3_I8_SV_HALF_X(r)
//: The same for an ARBI trellis MoE cell, named by its rate R (6..10): `EXL3_I8_SV_ARBI_R<R>=1`.
#define EXL3_I8_SV_ARBI_X(r) (EXL3_I8_SV_ALL || EXL3_I8_SV_ARBI_R##r)
#define EXL3_I8_SV_ARBI(r) EXL3_I8_SV_ARBI_X(r)

//: A HEAVY CELL IS TWO UNITS (``EXL3_I8_TU_PART`` 0 and 1, ``int8_kernel._TU_SPLIT_BITS``).
//: The 4-bit cell carries the trellis ladder AND every GGUF codebook whose tile is
//: four bits wide (the sixteen-entry LUTs, the grids labelled four, the identity
//: mappings), so it compiled alone for minutes after the other cells finished: the
//: build's critical path was that one unit. Cut on the CODEBOOK axis, because the
//: codebook is a template parameter of every kernel the cell instantiates: the two
//: parts instantiate disjoint kernel sets, each kernel exactly as the whole cell
//: compiled it. Part 0 keeps the trellis codebooks and the identity mappings (and
//: the MoE arm, which decodes a trellis codebook); part 1 the LUT and grid
//: codebooks. Part 0 exports the cell's entry point and hands a part-1 codebook to
//: part 1's (``arbi_i8_ladder.cuh``), so a caller sees one cell. The rule is ONE
//: expression, read by the tables below at preprocessing and by that hand-off at
//: run time, so the two cannot disagree.
#define EXL3_I8_TU_CB_PART(cb) \
    ((cb) == 20 || (cb) == 21 || ((cb) >= 26 && (cb) <= 37) ? 1 : 0)
#if defined(EXL3_I8_TU_PART)
#if !defined(EXL3_I8_TU_CELL)
#error "EXL3_I8_TU_PART cuts a cell; it needs EXL3_I8_TU_CELL"
#endif
#if EXL3_I8_TU_PART != 0 && EXL3_I8_TU_PART != 1
#error "EXL3_I8_TU_PART is 0 or 1"
#endif
#if EXL3_I8_TU_CB_PART(1) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_1 KEEP
#else
#define EXL3_I8_TU_PCB_1 SKIP
#endif
#if EXL3_I8_TU_CB_PART(2) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_2 KEEP
#else
#define EXL3_I8_TU_PCB_2 SKIP
#endif
#if EXL3_I8_TU_CB_PART(3) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_3 KEEP
#else
#define EXL3_I8_TU_PCB_3 SKIP
#endif
#if EXL3_I8_TU_CB_PART(20) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_20 KEEP
#else
#define EXL3_I8_TU_PCB_20 SKIP
#endif
#if EXL3_I8_TU_CB_PART(21) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_21 KEEP
#else
#define EXL3_I8_TU_PCB_21 SKIP
#endif
#if EXL3_I8_TU_CB_PART(22) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_22 KEEP
#else
#define EXL3_I8_TU_PCB_22 SKIP
#endif
#if EXL3_I8_TU_CB_PART(23) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_23 KEEP
#else
#define EXL3_I8_TU_PCB_23 SKIP
#endif
#if EXL3_I8_TU_CB_PART(24) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_24 KEEP
#else
#define EXL3_I8_TU_PCB_24 SKIP
#endif
#if EXL3_I8_TU_CB_PART(25) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_25 KEEP
#else
#define EXL3_I8_TU_PCB_25 SKIP
#endif
#if EXL3_I8_TU_CB_PART(26) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_26 KEEP
#else
#define EXL3_I8_TU_PCB_26 SKIP
#endif
#if EXL3_I8_TU_CB_PART(27) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_27 KEEP
#else
#define EXL3_I8_TU_PCB_27 SKIP
#endif
#if EXL3_I8_TU_CB_PART(28) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_28 KEEP
#else
#define EXL3_I8_TU_PCB_28 SKIP
#endif
#if EXL3_I8_TU_CB_PART(29) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_29 KEEP
#else
#define EXL3_I8_TU_PCB_29 SKIP
#endif
#if EXL3_I8_TU_CB_PART(30) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_30 KEEP
#else
#define EXL3_I8_TU_PCB_30 SKIP
#endif
#if EXL3_I8_TU_CB_PART(31) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_31 KEEP
#else
#define EXL3_I8_TU_PCB_31 SKIP
#endif
#if EXL3_I8_TU_CB_PART(32) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_32 KEEP
#else
#define EXL3_I8_TU_PCB_32 SKIP
#endif
#if EXL3_I8_TU_CB_PART(33) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_33 KEEP
#else
#define EXL3_I8_TU_PCB_33 SKIP
#endif
#if EXL3_I8_TU_CB_PART(34) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_34 KEEP
#else
#define EXL3_I8_TU_PCB_34 SKIP
#endif
#if EXL3_I8_TU_CB_PART(35) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_35 KEEP
#else
#define EXL3_I8_TU_PCB_35 SKIP
#endif
#if EXL3_I8_TU_CB_PART(36) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_36 KEEP
#else
#define EXL3_I8_TU_PCB_36 SKIP
#endif
#if EXL3_I8_TU_CB_PART(37) == EXL3_I8_TU_PART
#define EXL3_I8_TU_PCB_37 KEEP
#else
#define EXL3_I8_TU_PCB_37 SKIP
#endif
#define EXL3_I8_TU_PCB_X(cb) EXL3_I8_TU_PCB_##cb
#define EXL3_I8_TU_PCB(cb) EXL3_I8_TU_PCB_X(cb)
#else
#define EXL3_I8_TU_PCB(cb) KEEP
#endif
//: The selectors every ladder reads: the width/codebook (or served) table, AND this
//: part's codebooks.
#define EXL3_I8_TU_CB(cb) EXL3_I8_TU_AND(EXL3_I8_TU_CB0(cb), EXL3_I8_TU_PCB(cb))
#define EXL3_I8_TU_WCB(W, cb) EXL3_I8_TU_AND(EXL3_I8_TU_WCB0(W, cb), EXL3_I8_TU_PCB(cb))
