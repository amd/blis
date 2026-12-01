/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are
   met:
    - Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.
    - Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.
    - Neither the name(s) of the copyright holder(s) nor the names of its
      contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
   HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
   SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
   LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
   DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
   THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
   (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
   OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

*/

/*
 * bli_trsv_impl.h — shared TRSV kernel implementation for zen (AVX2) and zen4 (AVX-512).
 *
 * Prerequisites (must be defined / included before this header):
 *   ARCH_SIMD_BITS       — 256 (AVX2) or 512 (AVX-512); selects the ISA in bli_pp_common.h
 *   TRSV_ARCH_SUFFIX     — arch token used in generated function names (zen_int / zen4_int)
 *   TRSV_MT_*            — multithreaded solve tuning: block sizes and thresholds
 *                          (listed in the "Multithreaded solve" region)
 *   bli_pp_common.h      — ISA abstraction layer and compile-time loops
 *
 * Two kernel forms (the form token, n or t, is pasted into the macro names):
 *   n — axpy / column-oriented (bli_?trsv_unf_var2 equivalent). Per NR block:
 *       solve the NR x NR diagonal block, then update the rows still to be solved
 *       with a GEMV-N style rank-NR update  x2 -= A21 * x1.
 *       Needs unit stride down the columns of op(A).
 *   t — dot / row-oriented (bli_?trsv_unf_var1 equivalent). Per NR block:
 *       subtract a GEMV-T style set of NR dot products  x1 -= A10 * x0,
 *       then solve the NR x NR diagonal block.
 *       Needs unit stride along the rows of op(A).
 * Upper/lower, trans/no-trans and conj-trans are reduced to an effective
 * lower/upper solve on op(A) exactly as the unf variants do; the diagonal
 * type and the conjugation of A are runtime arguments of the kernel.
 *
 * Shape parameters (any values covered by the bli_pp_common.h tables):
 *   NR — triangular block size: x elements solved per block and columns
 *        (n) / dot products (t) fused into one pass of the rectangular update.
 *   MR — rows of the rectangular update handled per unrolled tile; full tiles
 *        are used when MR is a multiple of ELEM_PER_REG, followed by
 *        single-register tiles and one masked tail.
 * The block partition is chosen so the partial (m % NR) block is the one with
 * an empty rectangular update (solved last for n, first for t), so only the
 * full-NR block code is unrolled and no NR-fringe kernels are needed.
 *
 * Large m with more than one thread available (bli_trsv_mt_nt) is solved by
 * a blocked multithreaded driver built from the same pieces (see the
 * "Multithreaded solve" region).
 *
 * Generated functions with TRSV_ARCH_SUFFIX=<arch>:
 *   root:   bli_<ch>trsv_<form>_<arch>             (bli_?trsv_unf_var1/var2 signature)
 *   kernel: bli_<ch>trsv_<form>_<arch>_<MR>x<NR>   (static, inlined into the root)
 *   MT:     bli_<ch>trsv_<form>_<arch>_<MR>x<NR>_mt_run (static, OpenMP driver;
 *           ..._mt per-thread body and ..._upd block update inlined into it)
 */

#ifndef BLI_TRSV_IMPL_H
#define BLI_TRSV_IMPL_H

#ifndef TRSV_ARCH_SUFFIX
  #error "TRSV_ARCH_SUFFIX must be defined (e.g. zen_int / zen4_int) before including bli_trsv_impl.h"
#endif

#ifdef BLIS_ENABLE_OPENMP
  #if !BLIS_OS_WINDOWS
    #include <sched.h>
  #endif
#endif

// =============================================================================
// #region Name hooks and compile-time lookups
// =============================================================================

/* Root: bli_<ch>trsv_<form>_<arch> */
#define ROOT_FNAME(ch, form) \
    PASTEMAC(ch, PASTECH3(trsv_, form, _, TRSV_ARCH_SUFFIX))

/* Kernel: bli_<ch>trsv_<form>_<arch>_<MR>x<NR> */
#define KER_FNAME(ch, form, MR, NR) \
    PASTEMAC(ch, PASTECH4(trsv_, form, _, TRSV_ARCH_SUFFIX, PASTECH3(_, MR, x, NR)))

#define IS_DOT_n 0
#define IS_DOT_t 1
#define IS_DOT(form) PASTECH(IS_DOT_, form)

/* Unblocked variant of the same form, used when the x buffer cannot be acquired. */
#define UNB_VAR_n trsv_unb_var2
#define UNB_VAR_t trsv_unb_var1
#define UNB_VAR(ch, form) PASTEMAC(ch, PASTECH(UNB_VAR_, form))

/* Pivot index (0-based) solved at step (1-based): forward for L, backward for U. */
#define PIVOT_AT_STEP_L(NR, step) ((step) - 1)
#define PIVOT_AT_STEP_U(NR, step) ((NR) - (step))
#define PIVOT_AT_STEP(uplo, NR, step) PASTECH(PIVOT_AT_STEP_, uplo)(NR, step)

/*
 * Whether position itr lies forward (solved later) or backward (already solved)
 * of position pivot in the solve order of uplo.
 */
#define SOLVE_FORWARD_L(itr, pivot)  ((itr) > (pivot))
#define SOLVE_FORWARD_U(itr, pivot)  ((itr) < (pivot))
#define SOLVE_FORWARD(uplo, itr, pivot)  PASTECH(SOLVE_FORWARD_, uplo)(itr, pivot)
#define SOLVE_BACKWARD(uplo, itr, pivot) PASTECH(SOLVE_FORWARD_, uplo)(pivot, itr)

/* Element (r, c) of the diagonal block: column-major view for n, row-major view for t. */
#define A11_n(r, c) (*(a11 + (r) + (c) * ld_a))
#define A11_t(r, c) (*(a11 + (r) * ld_a + (c)))

/* GEMV-like rectangular update of a form for a datatype. */
#define GEMV_UPDATE(form, ch) PASTECH3(GEMV_UPDATE_, form, _, ch)

// #endregion

// ─────────────────────────────────────────────────────────────────────────────
// #region Diagonal-block solves (scalar, shared by all datatypes)
// ─────────────────────────────────────────────────────────────────────────────

/*
 * The NR x NR block is solved on chi[0..NR-1], a local copy of x1 that the
 * full unroll below (constant indices only) keeps in registers. The level-0
 * scalar macros make the same text work for s/d/c/z; a_cj holds
 * cj(A11(r, c)) with cj selected by conja (a no-op for real types).
 *
 * Uses caller-scope: a11, ld_a, chi[NR], nonunit, conja, a_cj,
 *                    mchi (n form), rho (t form).
 */
#define LOAD_CHI(_u0, _u1, _u2, itr)  chi[(itr) - 1] = x1[(itr) - 1];
#define STORE_CHI(_u0, _u1, _u2, itr) x1[(itr) - 1] = chi[(itr) - 1];

/*
 * TRSV_COL_SOLVE — axpy-form step (1-based) of the block solve, on column pivot:
 *   chi[pivot] /= cj(A11[pivot,pivot])           (non-unit diagonal only)
 *   chi[itr]   -= chi[pivot] * cj(A11[itr,pivot]) for every itr forward of pivot (COL_AXPY)
 * Called by PP_LOOP(NR, TRSV_COL_SOLVE, ch, NR, uplo).
 */
#define COL_AXPY(ch, uplo, pivot, itr)                                                            \
    if ( SOLVE_FORWARD(uplo, (itr) - 1, pivot) )                                                  \
    {                                                                                             \
        PASTEMAC(ch, copycjs)( conja, A11_n((itr) - 1, pivot), a_cj );                            \
        PASTEMAC(ch, axpys)( mchi, a_cj, chi[(itr) - 1] );                                        \
    }

#define TRSV_COL_SOLVE(ch, NR, uplo, step)                                                        \
    {                                                                                             \
        enum { pivot = PIVOT_AT_STEP(uplo, NR, step) };                                           \
        if ( nonunit )                                                                            \
        {                                                                                         \
            PASTEMAC(ch, copycjs)( conja, A11_n(pivot, pivot), a_cj );                            \
            PASTEMAC(ch, invscals)( a_cj, chi[pivot] );                                           \
        }                                                                                         \
        PASTEMAC(ch, neg2s)( chi[pivot], mchi );                                                  \
        PP_ILOOP(NR, COL_AXPY, ch, uplo, pivot)                                                   \
    }

/*
 * TRSV_ROW_SOLVE — dot-form step (1-based) of the block solve, on row pivot:
 *   chi[pivot] -= sum_{itr backward of pivot} cj(A11[pivot,itr]) * chi[itr] (ROW_DOT)
 *   chi[pivot] /= cj(A11[pivot,pivot])            (non-unit diagonal only)
 * Called by PP_LOOP(NR, TRSV_ROW_SOLVE, ch, NR, uplo).
 */
#define ROW_DOT(ch, uplo, pivot, itr)                                                             \
    if ( SOLVE_BACKWARD(uplo, (itr) - 1, pivot) )                                                 \
    {                                                                                             \
        PASTEMAC(ch, copycjs)( conja, A11_t(pivot, (itr) - 1), a_cj );                            \
        PASTEMAC(ch, dots)( a_cj, chi[(itr) - 1], rho );                                          \
    }

#define TRSV_ROW_SOLVE(ch, NR, uplo, step)                                                        \
    {                                                                                             \
        enum { pivot = PIVOT_AT_STEP(uplo, NR, step) };                                           \
        PASTEMAC(ch, set0s)( rho );                                                               \
        PP_ILOOP(NR, ROW_DOT, ch, uplo, pivot)                                                    \
        PASTEMAC(ch, subs)( rho, chi[pivot] );                                                    \
        if ( nonunit )                                                                            \
        {                                                                                         \
            PASTEMAC(ch, copycjs)( conja, A11_t(pivot, pivot), a_cj );                            \
            PASTEMAC(ch, invscals)( a_cj, chi[pivot] );                                           \
        }                                                                                         \
    }

/*
 * Partial diagonal block of runtime size f < NR (the m % NR rows), solved in
 * place on x1 with the same steps as above. Its rectangular update is empty by
 * construction of the block partition.
 */
#define TRSV_COL_SOLVE_PARTIAL(ch, uplo, f)                                                       \
    for ( dim_t step = 0; step < (f); ++step )                                                    \
    {                                                                                             \
        const dim_t pivot = PIVOT_AT_STEP(uplo, (f), step + 1);                                   \
        if ( nonunit )                                                                            \
        {                                                                                         \
            PASTEMAC(ch, copycjs)( conja, A11_n(pivot, pivot), a_cj );                            \
            PASTEMAC(ch, invscals)( a_cj, x1[pivot] );                                            \
        }                                                                                         \
        PASTEMAC(ch, neg2s)( x1[pivot], mchi );                                                   \
        for ( dim_t itr = 0; itr < (f); ++itr )                                                   \
            if ( SOLVE_FORWARD(uplo, itr, pivot) )                                                \
            {                                                                                     \
                PASTEMAC(ch, copycjs)( conja, A11_n(itr, pivot), a_cj );                          \
                PASTEMAC(ch, axpys)( mchi, a_cj, x1[itr] );                                       \
            }                                                                                     \
    }

#define TRSV_ROW_SOLVE_PARTIAL(ch, uplo, f)                                                       \
    for ( dim_t step = 0; step < (f); ++step )                                                    \
    {                                                                                             \
        const dim_t pivot = PIVOT_AT_STEP(uplo, (f), step + 1);                                   \
        PASTEMAC(ch, set0s)( rho );                                                               \
        for ( dim_t itr = 0; itr < (f); ++itr )                                                   \
            if ( SOLVE_BACKWARD(uplo, itr, pivot) )                                               \
            {                                                                                     \
                PASTEMAC(ch, copycjs)( conja, A11_t(pivot, itr), a_cj );                          \
                PASTEMAC(ch, dots)( a_cj, x1[itr], rho );                                         \
            }                                                                                     \
        PASTEMAC(ch, subs)( rho, x1[pivot] );                                                     \
        if ( nonunit )                                                                            \
        {                                                                                         \
            PASTEMAC(ch, copycjs)( conja, A11_t(pivot, pivot), a_cj );                            \
            PASTEMAC(ch, invscals)( a_cj, x1[pivot] );                                            \
        }                                                                                         \
    }

// #endregion

// ─────────────────────────────────────────────────────────────────────────────
// #region Loop bodies shared by the GEMV-like updates
// ─────────────────────────────────────────────────────────────────────────────

/*
 * PP_LOOP / PP_ILOOP expand to ACT(A, B, M, 1) ... ACT(A, B, M, N), so every
 * unrolled body must be a named function-like macro, and nested bodies must
 * use different loop families (see bli_pp_common.h).
 *
 * The complex t form keeps the accumulator pair of row j in yv[2j], yv[2j+1],
 * so real and complex zeroing are the same loop (over NR or 2*NR registers).
 */

/* yv[i-1] = 0 */
#define ZERO_ACC(ch_s, _u1, _u2, i) yv[(i) - 1] = PASTECH(SIMD_SETZERO_P_, ch_s)();

/* Full-register (full) or masked-tail (masked, uses caller-scope mask) access. */
#define VLOAD_full(ch_s, ptr)       PASTECH(SIMD_LOADU_P_, ch_s)( ptr )
#define VLOAD_masked(ch_s, ptr)     PASTECH(SIMD_MLOADU_P_, ch_s)( mask, ptr )
#define VSTORE_full(ch_s, ptr, v)   PASTECH(SIMD_STOREU_P_, ch_s)( ptr, v )
#define VSTORE_masked(ch_s, ptr, v) PASTECH(SIMD_MSTOREU_P_, ch_s)( ptr, mask, v )
#define VLOAD(ld, ch_s, ptr)        PASTECH(VLOAD_, ld)(ch_s, ptr)
#define VSTORE(ld, ch_s, ptr, v)    PASTECH(VSTORE_, ld)(ch_s, ptr, v)

// #endregion

// ─────────────────────────────────────────────────────────────────────────────
// #region n-form GEMV-like update:  y -= A * chi
// ─────────────────────────────────────────────────────────────────────────────

/*
 * GEMV-N tile structure (cf. S_GEMV_N_Y_LOOP / Z_GEMV_N_Y_LOOP) with alpha = -1
 * and beta = 1 folded in: y is loaded as-is and every column is applied with an
 * FNMADD, so no beta multiply and no x negation are needed. Full MR tiles,
 * then single-register tiles, then one masked tail of m_left < EPR rows, all
 * through the same row-register body (ld = full / masked).
 *
 * Uses caller-scope: abuf (A rows to update, column 0 of the block), ybuf,
 * m_up (rows to update), ld_a, chi[NR], conja, EPR.
 */

/* Real: xv[i-1] = broadcast(chi[i-1]). */
#define BCAST_CHI_R(ch, _u1, _u2, i) xv[(i) - 1] = PASTECH(SIMD_SET1_P_, ch)( chi[(i) - 1] );

/* Real: yv[k1-1] -= A[row-register k1, column l1] * chi[l1-1]. */
#define A_LOOP_n_R(ch, k1, ld, l1)                                                                \
    yv[(k1) - 1] = PASTECH(SIMD_FNMADD_P_, ch)(                                                   \
        VLOAD(ld, ch, abuf + ((k1) - 1) * EPR + ((l1) - 1) * ld_a ), xv[(l1) - 1], yv[(k1) - 1] );

/* Real: row register k1 — load y, NR FNMADDs, store. */
#define Y_LOOP_n_R(ch, NR, ld, k1)                                                                \
    yv[(k1) - 1] = VLOAD(ld, ch, ybuf + ((k1) - 1) * EPR );                                       \
    PP_ILOOP(NR, A_LOOP_n_R, ch, k1, ld)                                                          \
    VSTORE(ld, ch, ybuf + ((k1) - 1) * EPR, yv[(k1) - 1] );

#define GEMV_UPDATE_n_s(ctype, ch, ch_s, MR, NR)                                                  \
    {                                                                                             \
        PASTECH(SIMD_VEC_, ch) xv[NR];                                                            \
        PASTECH(SIMD_VEC_, ch) yv[PP_DIV(MR, EPR_OF(ch)) + 1];                                    \
        const dim_t mloop_full = ( (MR) >= EPR && (MR) % EPR == 0 ) ? m_up / (MR) : 0;            \
        const dim_t mloop_epr  = ( m_up - mloop_full * (MR) ) / EPR;                              \
        const dim_t m_left     = m_up % EPR;                                                      \
        PP_LOOP(NR, BCAST_CHI_R, ch, 0, 0)                                                        \
        for ( dim_t it = 0; it < mloop_full; ++it )                                               \
        {                                                                                         \
            PP_LOOP(PP_DIV(MR, EPR_OF(ch)), Y_LOOP_n_R, ch, NR, full)                             \
            abuf += (MR);                                                                         \
            ybuf += (MR);                                                                         \
        }                                                                                         \
        for ( dim_t it = 0; it < mloop_epr; ++it )                                                \
        {                                                                                         \
            Y_LOOP_n_R(ch, NR, full, 1)                                                           \
            abuf += EPR;                                                                          \
            ybuf += EPR;                                                                          \
        }                                                                                         \
        if ( m_left )                                                                             \
        {                                                                                         \
            const PASTECH(SIMD_MASK_, ch) mask = PASTECH(SIMD_MASK_FIRST_N_, ch)( m_left );       \
            Y_LOOP_n_R(ch, NR, masked, 1)                                                         \
        }                                                                                         \
    }
#define GEMV_UPDATE_n_d GEMV_UPDATE_n_s

/*
 * Complex: two accumulators per row register, combined once per tile:
 *   yr = y  - A * re(chi),   yi = -A * im(chi),   p = swap_re_im(yi)
 *   no conj:   y = [yr.re - p.re, yr.im + p.im]           FMADDSUB(yr, 1, p)
 *   conj(A):   yr starts from conj(y), then
 *              y = [p.re + yr.re, p.im - yr.im]           FMSUBADD(p, 1, yr)
 * PERM (the (re, im) swap mask of ch) and onev come from GEMV_UPDATE_n_c.
 */
#define CONJ_V_n(ch_s, v)                                                                         \
    PASTECH(SIMD_FMSUBADD_P_, ch_s)( PASTECH(SIMD_SETZERO_P_, ch_s)(), PASTECH(SIMD_SETZERO_P_, ch_s)(), (v) )
#define COMBINE_n(ch_s, yr, yi)                                                                   \
    ( bli_is_conj( conja ) ? PASTECH(SIMD_FMSUBADD_P_, ch_s)( (yi), onev, (yr) )                  \
                           : PASTECH(SIMD_FMADDSUB_P_, ch_s)( (yr), onev, (yi) ) )

/* Complex: xr[i-1], xi[i-1] = broadcast(re(chi[i-1])), broadcast(im(chi[i-1])). */
#define BCAST_CHI_C(ch_s, _u1, _u2, i)                                                            \
    xr[(i) - 1] = PASTECH(SIMD_SET1_P_, ch_s)( chis[2 * ((i) - 1)    ] );                         \
    xi[(i) - 1] = PASTECH(SIMD_SET1_P_, ch_s)( chis[2 * ((i) - 1) + 1] );

#define A_LOOP_n_C(ch_s, k1, ld, l1)                                                              \
    av = VLOAD(ld, ch_s, (PASTEMAC(ch_s, ctype)*)( abuf + ((k1) - 1) * EPR + ((l1) - 1) * ld_a ) ); \
    yr = PASTECH(SIMD_FNMADD_P_, ch_s)( av, xr[(l1) - 1], yr );                                   \
    yi = PASTECH(SIMD_FNMADD_P_, ch_s)( av, xi[(l1) - 1], yi );

#define Y_LOOP_n_C(ch_s, NR, ld, k1)                                                              \
    {                                                                                             \
        PASTECH(SIMD_VEC_, ch_s) yr, yi, av;                                                      \
        yr = VLOAD(ld, ch_s, (PASTEMAC(ch_s, ctype)*)( ybuf + ((k1) - 1) * EPR ) );               \
        if ( bli_is_conj( conja ) ) yr = CONJ_V_n( ch_s, yr );                                    \
        yi = PASTECH(SIMD_SETZERO_P_, ch_s)();                                                    \
        PP_ILOOP(NR, A_LOOP_n_C, ch_s, k1, ld)                                                    \
        yi = PASTECH(SIMD_PERMUTE_P_, ch_s)( yi, PERM );                                          \
        yr = COMBINE_n( ch_s, yr, yi );                                                           \
        VSTORE(ld, ch_s, (PASTEMAC(ch_s, ctype)*)( ybuf + ((k1) - 1) * EPR ), yr );               \
    }

#define GEMV_UPDATE_n_c(ctype, ch, ch_s, MR, NR)                                                  \
    {                                                                                             \
        enum { PERM = PASTECH(PERM_MASK_, ch) };                                                  \
        PASTECH(SIMD_VEC_, ch_s) xr[NR], xi[NR];                                                  \
        const PASTECH(SIMD_VEC_, ch_s) onev = PASTECH(SIMD_SET1_P_, ch_s)( 1.0 );                 \
        const PASTEMAC(ch, ctyper)* chis = (const PASTEMAC(ch, ctyper)*)chi;                      \
        const dim_t mloop_full = ( (MR) >= EPR && (MR) % EPR == 0 ) ? m_up / (MR) : 0;            \
        const dim_t mloop_epr  = ( m_up - mloop_full * (MR) ) / EPR;                              \
        const dim_t m_left     = m_up % EPR;                                                      \
        PP_LOOP(NR, BCAST_CHI_C, ch_s, 0, 0)                                                      \
        for ( dim_t it = 0; it < mloop_full; ++it )                                               \
        {                                                                                         \
            PP_LOOP(PP_DIV(MR, EPR_OF(ch)), Y_LOOP_n_C, ch_s, NR, full)                           \
            abuf += (MR);                                                                         \
            ybuf += (MR);                                                                         \
        }                                                                                         \
        for ( dim_t it = 0; it < mloop_epr; ++it )                                                \
        {                                                                                         \
            Y_LOOP_n_C(ch_s, NR, full, 1)                                                         \
            abuf += EPR;                                                                          \
            ybuf += EPR;                                                                          \
        }                                                                                         \
        if ( m_left )                                                                             \
        {                                                                                         \
            const PASTECH(SIMD_MASK_, ch_s) mask = PASTECH(SIMD_MASK_FIRST_N_, ch_s)( 2 * m_left ); \
            Y_LOOP_n_C(ch_s, NR, masked, 1)                                                       \
        }                                                                                         \
    }
#define GEMV_UPDATE_n_z GEMV_UPDATE_n_c

// #endregion

// ─────────────────────────────────────────────────────────────────────────────
// #region t-form GEMV-like update:  chi -= A * x
// ─────────────────────────────────────────────────────────────────────────────

/*
 * GEMV-T tile structure (cf. S_GEMV_T_X_LOOP_INTR / Z_GEMV_T_X_LOOP): NR
 * accumulators, one per row of A, each reduced horizontally at the end and
 * subtracted from chi. Full MR tiles, single-register tiles and one masked
 * tail go through the same chunk body (ld = full / masked).
 *
 * Uses caller-scope: abuf (row 0 of the block, first column to reduce over),
 * xbuf, m_up (reduction length), ld_a, chi[NR], conja, EPR.
 */

/* Real: yv[j-1] += A[row j, chunk r] * x[chunk r]. */
#define A_LOOP_t_R(ch, r, ld, j)                                                                  \
    yv[(j) - 1] = PASTECH(SIMD_FMADD_P_, ch)(                                                     \
        VLOAD(ld, ch, abuf + ((j) - 1) * ld_a + ((r) - 1) * EPR ), xv0, yv[(j) - 1] );

#define X_LOOP_t_R(ch, NR, ld, r)                                                                 \
    {                                                                                             \
        const PASTECH(SIMD_VEC_, ch) xv0 = VLOAD(ld, ch, xbuf + ((r) - 1) * EPR );                \
        PP_ILOOP(NR, A_LOOP_t_R, ch, r, ld)                                                       \
    }

#define REDUCE_t_R(ch, _u1, _u2, j)                                                               \
    chi[(j) - 1] -= PASTECH(SIMD_REDUCE_ADD_P_, ch)( yv[(j) - 1] );

#define GEMV_UPDATE_t_s(ctype, ch, ch_s, MR, NR)                                                  \
    {                                                                                             \
        PASTECH(SIMD_VEC_, ch) yv[NR];                                                            \
        const dim_t mloop_full = ( (MR) >= EPR && (MR) % EPR == 0 ) ? m_up / (MR) : 0;            \
        const dim_t mloop_epr  = ( m_up - mloop_full * (MR) ) / EPR;                              \
        const dim_t m_left     = m_up % EPR;                                                      \
        PP_LOOP(NR, ZERO_ACC, ch, 0, 0)                                                           \
        for ( dim_t it = 0; it < mloop_full; ++it )                                               \
        {                                                                                         \
            PP_LOOP(PP_DIV(MR, EPR_OF(ch)), X_LOOP_t_R, ch, NR, full)                             \
            abuf += (MR);                                                                         \
            xbuf += (MR);                                                                         \
        }                                                                                         \
        for ( dim_t it = 0; it < mloop_epr; ++it )                                                \
        {                                                                                         \
            X_LOOP_t_R(ch, NR, full, 1)                                                           \
            abuf += EPR;                                                                          \
            xbuf += EPR;                                                                          \
        }                                                                                         \
        if ( m_left )                                                                             \
        {                                                                                         \
            const PASTECH(SIMD_MASK_, ch) mask = PASTECH(SIMD_MASK_FIRST_N_, ch)( m_left );       \
            X_LOOP_t_R(ch, NR, masked, 1)                                                         \
        }                                                                                         \
        PP_LOOP(NR, REDUCE_t_R, ch, 0, 0)                                                         \
    }
#define GEMV_UPDATE_t_d GEMV_UPDATE_t_s

/*
 * Complex: yv[2j] += A * x and yv[2j+1] += A * swap_re_im(x), lane-wise;
 * HSUM_<ch> / HSUM_<ch>_CONJ (bli_pp_common.h, pair offset 1) turn the pair
 * into sum(A*x) / sum(conj(A)*x).
 * PERM comes from GEMV_UPDATE_t_c.
 */
#define A_LOOP_t_C(ch_s, r, ld, j)                                                                \
    av = VLOAD(ld, ch_s, (PASTEMAC(ch_s, ctype)*)( abuf + ((j) - 1) * ld_a + ((r) - 1) * EPR ) ); \
    yv[2 * ((j) - 1)    ] = PASTECH(SIMD_FMADD_P_, ch_s)( av, xv0, yv[2 * ((j) - 1)    ] );       \
    yv[2 * ((j) - 1) + 1] = PASTECH(SIMD_FMADD_P_, ch_s)( av, xv1, yv[2 * ((j) - 1) + 1] );

#define X_LOOP_t_C(ch_s, NR, ld, r)                                                               \
    {                                                                                             \
        PASTECH(SIMD_VEC_, ch_s) av;                                                              \
        const PASTECH(SIMD_VEC_, ch_s) xv0 =                                                      \
            VLOAD(ld, ch_s, (PASTEMAC(ch_s, ctype)*)( xbuf + ((r) - 1) * EPR ) );                 \
        const PASTECH(SIMD_VEC_, ch_s) xv1 = PASTECH(SIMD_PERMUTE_P_, ch_s)( xv0, PERM );         \
        PP_ILOOP(NR, A_LOOP_t_C, ch_s, r, ld)                                                     \
    }

#define REDUCE_t_C(ch, _u1, _u2, j)                                                               \
    {                                                                                             \
        const dim_t ii = 2 * ((j) - 1);                                                           \
        if ( bli_is_conj( conja ) ) { PASTECH2(HSUM_, ch, _CONJ)(1) }                             \
        else                        { PASTECH(HSUM_, ch)(1) }                                     \
        PASTEMAC(ch, subs)( temp, chi[(j) - 1] );                                                 \
    }

#define GEMV_UPDATE_t_c(ctype, ch, ch_s, MR, NR)                                                  \
    {                                                                                             \
        enum { PERM = PASTECH(PERM_MASK_, ch) };                                                  \
        PASTECH(SIMD_VEC_, ch_s) yv[2 * (NR)];                                                    \
        ctype temp;                                                                               \
        const dim_t mloop_full = ( (MR) >= EPR && (MR) % EPR == 0 ) ? m_up / (MR) : 0;            \
        const dim_t mloop_epr  = ( m_up - mloop_full * (MR) ) / EPR;                              \
        const dim_t m_left     = m_up % EPR;                                                      \
        PP_LOOP(PP_MUL(NR, 2), ZERO_ACC, ch_s, 0, 0)                                              \
        for ( dim_t it = 0; it < mloop_full; ++it )                                               \
        {                                                                                         \
            PP_LOOP(PP_DIV(MR, EPR_OF(ch)), X_LOOP_t_C, ch_s, NR, full)                           \
            abuf += (MR);                                                                         \
            xbuf += (MR);                                                                         \
        }                                                                                         \
        for ( dim_t it = 0; it < mloop_epr; ++it )                                                \
        {                                                                                         \
            X_LOOP_t_C(ch_s, NR, full, 1)                                                         \
            abuf += EPR;                                                                          \
            xbuf += EPR;                                                                          \
        }                                                                                         \
        if ( m_left )                                                                             \
        {                                                                                         \
            const PASTECH(SIMD_MASK_, ch_s) mask = PASTECH(SIMD_MASK_FIRST_N_, ch_s)( 2 * m_left ); \
            X_LOOP_t_C(ch_s, NR, masked, 1)                                                       \
        }                                                                                         \
        PP_LOOP(NR, REDUCE_t_C, ch, 0, 0)                                                         \
    }
#define GEMV_UPDATE_t_z GEMV_UPDATE_t_c

// #endregion

// ─────────────────────────────────────────────────────────────────────────────
// #region Kernels
// ─────────────────────────────────────────────────────────────────────────────

/*
 * Effective problem seen by a kernel (transpose already folded in by the root):
 *   op(A) lower (is_lower) or upper, element (i,k) at
 *     a[i + k*ld_a]  (n form, unit column stride)
 *     a[i*ld_a + k]  (t form, unit row stride)
 *   cj(A) used where cj = conj if conja, x contiguous and already scaled by alpha.
 */

/*
 * n form. lower: blocks [i, i+NR) forward from 0, each solved and then used to
 * update the rows below it; the trailing m % NR rows are the last block and
 * need no update. upper: blocks backward from m-NR down to m % NR, each
 * updating the rows above it; the leading m % NR rows are the last block.
 */
#define GENTFUNC_KER_n(ctype, ch, ch_s, MR, NR)                                                   \
static inline __attribute__(( always_inline )) void KER_FNAME(ch, n, MR, NR)                      \
     (                                                                                            \
       bool is_lower, bool nonunit, conj_t conja, dim_t m,                                        \
       ctype* restrict a, inc_t ld_a, ctype* restrict x                                           \
     )                                                                                            \
{                                                                                                 \
    const dim_t EPR   = EPR_OF(ch);                                                               \
    const dim_t m_rem = m % (NR);                                                                 \
    ctype  chi[NR];                                                                               \
    ctype  mchi;                                                                                  \
    ctype  a_cj;                                                                                  \
    ctype* a11;                                                                                   \
    ctype* x1;                                                                                    \
                                                                                                  \
    if ( is_lower )                                                                               \
    {                                                                                             \
        for ( dim_t i = 0; i + (NR) <= m; i += (NR) )                                             \
        {                                                                                         \
            a11 = a + i + i * ld_a;                                                               \
            x1  = x + i;                                                                          \
            PP_LOOP(NR, LOAD_CHI, 0, 0, 0)                                                        \
            PP_LOOP(NR, TRSV_COL_SOLVE, ch, NR, L)                                                \
            PP_LOOP(NR, STORE_CHI, 0, 0, 0)                                                       \
            {                                                                                     \
                ctype* restrict abuf = a11 + (NR);    /* A21 */                                   \
                ctype* restrict ybuf = x1 + (NR);     /* x2  */                                   \
                const dim_t     m_up = m - i - (NR);                                              \
                GEMV_UPDATE(n, ch)(ctype, ch, ch_s, MR, NR)                                       \
            }                                                                                     \
        }                                                                                         \
        if ( m_rem )                                                                              \
        {                                                                                         \
            a11 = a + ( m - m_rem ) * ( 1 + ld_a );                                               \
            x1  = x + ( m - m_rem );                                                              \
            TRSV_COL_SOLVE_PARTIAL(ch, L, m_rem)                                                  \
        }                                                                                         \
    }                                                                                             \
    else                                                                                          \
    {                                                                                             \
        for ( dim_t i = m - (NR); i >= m_rem; i -= (NR) )                                         \
        {                                                                                         \
            a11 = a + i + i * ld_a;                                                               \
            x1  = x + i;                                                                          \
            PP_LOOP(NR, LOAD_CHI, 0, 0, 0)                                                        \
            PP_LOOP(NR, TRSV_COL_SOLVE, ch, NR, U)                                                \
            PP_LOOP(NR, STORE_CHI, 0, 0, 0)                                                       \
            {                                                                                     \
                ctype* restrict abuf = a + i * ld_a;  /* A01 */                                   \
                ctype* restrict ybuf = x;             /* x0  */                                   \
                const dim_t     m_up = i;                                                         \
                GEMV_UPDATE(n, ch)(ctype, ch, ch_s, MR, NR)                                       \
            }                                                                                     \
        }                                                                                         \
        a11 = a;                                                                                  \
        x1  = x;                                                                                  \
        TRSV_COL_SOLVE_PARTIAL(ch, U, m_rem)                                                      \
    }                                                                                             \
}

/*
 * t form. lower: the leading m % NR rows are the first block (no update), then
 * blocks [i, i+NR) forward, each first reduced against the solved rows above it
 * and then solved. upper: the trailing m % NR rows first, then blocks backward
 * down to row 0, each reduced against the solved rows below it.
 */
#define GENTFUNC_KER_t(ctype, ch, ch_s, MR, NR)                                                   \
static inline __attribute__(( always_inline )) void KER_FNAME(ch, t, MR, NR)                      \
     (                                                                                            \
       bool is_lower, bool nonunit, conj_t conja, dim_t m,                                        \
       ctype* restrict a, inc_t ld_a, ctype* restrict x                                           \
     )                                                                                            \
{                                                                                                 \
    const dim_t EPR   = EPR_OF(ch);                                                               \
    const dim_t m_rem = m % (NR);                                                                 \
    ctype  chi[NR];                                                                               \
    ctype  rho;                                                                                   \
    ctype  a_cj;                                                                                  \
    ctype* a11;                                                                                   \
    ctype* x1;                                                                                    \
                                                                                                  \
    if ( is_lower )                                                                               \
    {                                                                                             \
        a11 = a;                                                                                  \
        x1  = x;                                                                                  \
        TRSV_ROW_SOLVE_PARTIAL(ch, L, m_rem)                                                      \
        for ( dim_t i = m_rem; i < m; i += (NR) )                                                 \
        {                                                                                         \
            a11 = a + i + i * ld_a;                                                               \
            x1  = x + i;                                                                          \
            PP_LOOP(NR, LOAD_CHI, 0, 0, 0)                                                        \
            {                                                                                     \
                ctype* restrict abuf = a + i * ld_a;  /* A10 */                                   \
                ctype* restrict xbuf = x;             /* x0  */                                   \
                const dim_t     m_up = i;                                                         \
                GEMV_UPDATE(t, ch)(ctype, ch, ch_s, MR, NR)                                       \
            }                                                                                     \
            PP_LOOP(NR, TRSV_ROW_SOLVE, ch, NR, L)                                                \
            PP_LOOP(NR, STORE_CHI, 0, 0, 0)                                                       \
        }                                                                                         \
    }                                                                                             \
    else                                                                                          \
    {                                                                                             \
        if ( m_rem )                                                                              \
        {                                                                                         \
            a11 = a + ( m - m_rem ) * ( 1 + ld_a );                                               \
            x1  = x + ( m - m_rem );                                                              \
            TRSV_ROW_SOLVE_PARTIAL(ch, U, m_rem)                                                  \
        }                                                                                         \
        for ( dim_t i = m - m_rem - (NR); i >= 0; i -= (NR) )                                     \
        {                                                                                         \
            a11 = a + i + i * ld_a;                                                               \
            x1  = x + i;                                                                          \
            PP_LOOP(NR, LOAD_CHI, 0, 0, 0)                                                        \
            {                                                                                     \
                ctype* restrict abuf = a11 + (NR);    /* A12 */                                   \
                ctype* restrict xbuf = x1 + (NR);     /* x2  */                                   \
                const dim_t     m_up = m - i - (NR);                                              \
                GEMV_UPDATE(t, ch)(ctype, ch, ch_s, MR, NR)                                       \
            }                                                                                     \
            PP_LOOP(NR, TRSV_ROW_SOLVE, ch, NR, U)                                                \
            PP_LOOP(NR, STORE_CHI, 0, 0, 0)                                                       \
        }                                                                                         \
    }                                                                                             \
}

#define GENTFUNC_KER(ctype, ch, form, MR, NR) \
    PASTECH(GENTFUNC_KER_, form)(ctype, ch, PASTECH(CH_S_, ch), MR, NR)

// #endregion

// ─────────────────────────────────────────────────────────────────────────────
// #region Multithreaded solve (OpenMP)
// ─────────────────────────────────────────────────────────────────────────────

/*
 * Blocked solve over nt threads. op(A) is cut into blocks of b rows (b a
 * multiple of NR), numbered k = 0 .. nb-1 in solve order; the one partial
 * block of m % b rows sits where the single-thread kernel puts its partial
 * NR block (solved last for n, first for t). Block k is owned by thread
 * k % nt for the whole call, so each thread always reads the same rows of A
 * (which stay in its L2/L3 across calls) and writes a disjoint part of x.
 *
 * One shared counter n_solved (blocks solved so far, release/acquire) orders
 * the solve; there are no barriers. Each thread applies the GEMV-like update
 * from every solved block k to every block j > k it owns, in increasing k
 * per block, one b x b update at a time, and always serves its next block to
 * solve first: as soon as block k is published, the owner of k + 1 applies
 * it, solves k + 1 and publishes (lookahead), so the critical path is one
 * b x b update + one b x b solve + one counter hand-off per block, and the
 * rest of the updates fill the time in between.
 *
 * Updates of a block from earlier blocks reuse the GEMV_UPDATE_<form> bodies
 * and the diagonal solves reuse the single-thread kernel on the b x b block,
 * in the same order as the single-thread kernel: the n form is bitwise
 * identical to it for every nt; the t form splits each dot product into one
 * partial reduction per block of columns.
 */

/* Per-thread body bli_<ch>trsv_<form>_<arch>_<MR>x<NR>_mt, update helper ..._upd. */
#define MT_BODY_FNAME(ch, form, MR, NR) PASTECH(KER_FNAME(ch, form, MR, NR), _mt)
#define UPD_FNAME(ch, form, MR, NR)     PASTECH(KER_FNAME(ch, form, MR, NR), _upd)

/*
 * Tuning parameters, defined per arch by the instantiation file:
 *   TRSV_MT_B_<ch>_<form> — base rows per block b0 of each type and form (a
 *                           multiple of NR); a small b0 keeps the per-block
 *                           critical path short
 *   TRSV_MT_MIN_M         — smaller m always runs on one thread
 *   TRSV_MT_GROW_ROWS     — with at least this many rows per thread the solve is
 *                           bound by each thread streaming its rows of A instead,
 *   TRSV_MT_GROW_FACTOR   — blocks of GROW_FACTOR * b0 rows (longer contiguous
 *                           runs of A per column / row) stream faster
 */
#if !defined( TRSV_MT_B_s_n ) || !defined( TRSV_MT_B_s_t ) || \
    !defined( TRSV_MT_B_d_n ) || !defined( TRSV_MT_B_d_t ) || \
    !defined( TRSV_MT_B_c_n ) || !defined( TRSV_MT_B_c_t ) || \
    !defined( TRSV_MT_B_z_n ) || !defined( TRSV_MT_B_z_t )
  #error "TRSV_MT_B_<ch>_<form> must be defined for ch in s/d/c/z and form in n/t before including bli_trsv_impl.h"
#endif
#if !defined( TRSV_MT_MIN_M ) || !defined( TRSV_MT_GROW_ROWS ) || \
    !defined( TRSV_MT_GROW_FACTOR )
  #error "TRSV_MT_MIN_M, TRSV_MT_GROW_ROWS and TRSV_MT_GROW_FACTOR must be defined before including bli_trsv_impl.h"
#endif

/*
 * Optional shared default: yield after this many idle polls. A limit of 256
 * was chosen over 64/1000 to preserve normal latency while preventing
 * pathological oversubscription collapse.
 */
#ifndef TRSV_MT_PAUSE_LIMIT
  #define TRSV_MT_PAUSE_LIMIT 256u
#endif

/* Base block size b0 of a type and form. */
#define MT_B0(ch, form) PASTECH3(TRSV_MT_B_, ch, _, form)

/* Block size for an m x m solve on nt threads. */
static inline dim_t bli_trsv_mt_b( dim_t b0, dim_t m, dim_t nt )
{
    return ( m >= TRSV_MT_GROW_ROWS * nt ) ? TRSV_MT_GROW_FACTOR * b0 : b0;
}

/* Shared progress counter, alone in its cache line. */
typedef struct { dim_t v; } __attribute__(( aligned( 64 ) )) trsv_mt_counter_t;

/*
 * Rows [*off, *off + *len) of block k in solve order. The partial block of
 * m - (nb - 1) * b rows is block nb - 1 for n (is_dot false) and block 0 for t.
 * A function rather than a macro: written as a macro, the same expressions
 * compile to different per-thread body code (~5% slower n form at 64 threads).
 */
static inline void bli_trsv_mt_block
     (
       bool is_dot, bool is_lower, dim_t m, dim_t b, dim_t nb, dim_t k,
       dim_t* off, dim_t* len
     )
{
    const dim_t s   = m - ( nb - 1 ) * b;
    const dim_t pos = ( is_dot && k > 0 ) ? s + ( k - 1 ) * b : k * b;
    *len = ( is_dot ? k == 0 : k == nb - 1 ) ? s : b;
    *off = is_lower ? pos : m - pos - *len;
}

/* Block k of the per-thread body (its m, b, nb, is_lower) into off, len. */
#define MT_BLOCK(form, k, off, len) \
    bli_trsv_mt_block( IS_DOT(form), is_lower, m, b, nb, k, &(off), &(len) )

#ifdef BLIS_ENABLE_OPENMP
/* Let the owner of the next unpublished block run after bounded spinning. */
static inline void bli_trsv_mt_os_yield( void )
{
  #if BLIS_OS_WINDOWS
    ( void )SwitchToThread();
  #else
    ( void )sched_yield();
  #endif
}
#endif

/*
 * n form: y[r] -= sum_c cj(A(off_r + r, off_c + c)) * xk[c] for the len_r
 * values y of block rows [off_r, off_r + len_r) and the len_c solved values
 * xk of block columns [off_c, off_c + len_c) (len_c a multiple of NR), one
 * NR-column pass at a time in single-thread kernel order (forward for lower,
 * backward for upper).
 */
#define GENTFUNC_UPD_n(ctype, ch, ch_s, MR, NR)                                                   \
static inline __attribute__(( always_inline )) void UPD_FNAME(ch, n, MR, NR)                      \
     (                                                                                            \
       bool is_lower, conj_t conja, dim_t off_r, dim_t len_r, dim_t off_c, dim_t len_c,           \
       ctype* restrict a, inc_t ld_a, ctype* restrict y, const ctype* restrict xk                 \
     )                                                                                            \
{                                                                                                 \
    const dim_t EPR = EPR_OF(ch);                                                                 \
    ctype chi[NR];                                                                                \
    for ( dim_t g = 0; g < len_c; g += (NR) )                                                     \
    {                                                                                             \
        const dim_t c  = is_lower ? g : len_c - (NR) - g;                                         \
        const ctype* x1 = xk + c;                                                                 \
        PP_LOOP(NR, LOAD_CHI, 0, 0, 0)                                                            \
        ctype* restrict abuf = a + off_r + ( off_c + c ) * ld_a;                                  \
        ctype* restrict ybuf = y;                                                                 \
        const dim_t     m_up = len_r;                                                             \
        GEMV_UPDATE(n, ch)(ctype, ch, ch_s, MR, NR)                                               \
    }                                                                                             \
}

/*
 * t form: same update, one NR-row pass at a time over rows [off_r, off_r + len_r)
 * (len_r a multiple of NR), each reducing over the len_c solved columns.
 */
#define GENTFUNC_UPD_t(ctype, ch, ch_s, MR, NR)                                                   \
static inline __attribute__(( always_inline )) void UPD_FNAME(ch, t, MR, NR)                      \
     (                                                                                            \
       bool is_lower, conj_t conja, dim_t off_r, dim_t len_r, dim_t off_c, dim_t len_c,           \
       ctype* restrict a, inc_t ld_a, ctype* restrict y, const ctype* restrict xk                 \
     )                                                                                            \
{                                                                                                 \
    ( void )is_lower;                                                                             \
    const dim_t EPR = EPR_OF(ch);                                                                 \
    ctype chi[NR];                                                                                \
    for ( dim_t g = 0; g < len_r; g += (NR) )                                                     \
    {                                                                                             \
        ctype* x1 = y + g;                                                                        \
        PP_LOOP(NR, LOAD_CHI, 0, 0, 0)                                                            \
        {                                                                                         \
            ctype* restrict abuf = a + ( off_r + g ) * ld_a + off_c;                              \
            const ctype* restrict xbuf = xk;                                                      \
            const dim_t     m_up = len_c;                                                         \
            GEMV_UPDATE(t, ch)(ctype, ch, ch_s, MR, NR)                                           \
        }                                                                                         \
        PP_LOOP(NR, STORE_CHI, 0, 0, 0)                                                           \
    }                                                                                             \
}

/* x of block k (rows from off_k): at xw + k * b with a workspace, else in place. */
#define MT_XBLK( k, off_k ) ( xw != NULL ? xw + (k) * b : x + (off_k) )

/* Work of thread tid of nt (see the region comment). */
#define GENTFUNC_MT_BODY(ctype, ch, form, MR, NR)                                                 \
static inline __attribute__(( always_inline )) void MT_BODY_FNAME(ch, form, MR, NR)               \
     (                                                                                            \
       dim_t tid, dim_t nt, dim_t b,                                                              \
       bool is_lower, bool nonunit, conj_t conja, dim_t m,                                        \
       ctype* restrict a, inc_t ld_a, ctype* restrict x, ctype* restrict xw, dim_t* n_solved      \
     )                                                                                            \
{                                                                                                 \
    const dim_t nb    = ( m + b - 1 ) / b;                                                        \
    const dim_t n_own = ( nb - tid + nt - 1 ) / nt;   /* own blocks tid + i * nt, i < n_own */    \
    dim_t off_k, len_k, off_j, len_j;                                                             \
                                                                                                  \
    for ( dim_t j = tid; j < nb && xw != NULL; j += nt )                                          \
    {                                                                                             \
        MT_BLOCK( form, j, off_j, len_j );                                                        \
        memcpy( xw + j * b, x + off_j, len_j * sizeof( ctype ) );                                 \
    }                                                                                             \
                                                                                                  \
    /* Own block i_next is the next one this thread solves and has blocks
       [0, a_next) applied. The other own blocks get the solved blocks in
       sweeps: block k_sw goes to own blocks i_sw, i_sw + 1, ..., n_own - 1
       (those in (i_next, i_sw) already have it). Each step does one b x b
       update, the next own blocks first, so a newly solved block reaches
       the next solve with at most one update of delay. */                                        \
    dim_t i_next = 0, a_next = 0;                                                                 \
    dim_t i_sw   = 1, k_sw   = 0;                                                                 \
    dim_t avail = 0;                                                                              \
    unsigned int idle_pauses = 0;                                                                 \
    while ( i_next < n_own )                                                                      \
    {                                                                                             \
        const dim_t jn    = tid + i_next * nt;                                                    \
        /* a_next never passes the frontier triangular region. Refresh only after the
           next block catches it, avoiding a shared load after every update. */                   \
        if ( a_next == avail )                                                                    \
            avail = __atomic_load_n( n_solved, __ATOMIC_ACQUIRE );                                \
        /* First advance the next block to the published frontier; this keeps
           the serial solve chain on the shortest path. */                                        \
        if ( a_next < avail )                                                                     \
        {                                                                                         \
            idle_pauses = 0;                                                                      \
            MT_BLOCK( form, a_next, off_k, len_k );                                               \
            MT_BLOCK( form, jn,     off_j, len_j );                                               \
            UPD_FNAME(ch, form, MR, NR)( is_lower, conja, off_j, len_j, off_k, len_k, a, ld_a,    \
                                         MT_XBLK( jn, off_j ), MT_XBLK( a_next, off_k ) );        \
            ++a_next;                                                                             \
        }                                                                                         \
        /* All predecessors of jn are now applied, so solving and publishing
           jn is correct and releases the next thread in the chain. */                            \
        else if ( a_next == jn )                                                                  \
        {                                                                                         \
            idle_pauses = 0;                                                                      \
            MT_BLOCK( form, jn, off_j, len_j );                                                   \
            KER_FNAME(ch, form, MR, NR)( is_lower, nonunit, conja, len_j,                         \
                                         a + off_j * ( 1 + ld_a ), ld_a, MT_XBLK( jn, off_j ) );  \
            __atomic_store_n( n_solved, jn + 1, __ATOMIC_RELEASE );                               \
            avail = jn + 1;                                                                       \
            ++i_next;                                                                             \
            a_next = ( i_next < i_sw ) ? k_sw + 1 : k_sw;                                         \
            if ( i_sw <= i_next ) i_sw = i_next + 1;                                              \
        }                                                                                         \
        /* Otherwise use published blocks on later owned work. The k_sw/i_sw
           sweep preserves update order while filling lookahead idle time. */                     \
        else if ( i_sw < n_own && k_sw < avail )                                                  \
        {                                                                                         \
            idle_pauses = 0;                                                                      \
            MT_BLOCK( form, k_sw,            off_k, len_k );                                      \
            MT_BLOCK( form, tid + i_sw * nt, off_j, len_j );                                      \
            UPD_FNAME(ch, form, MR, NR)( is_lower, conja, off_j, len_j, off_k, len_k, a, ld_a,    \
                                         MT_XBLK( tid + i_sw * nt, off_j ),                       \
                                         MT_XBLK( k_sw, off_k ) );                                \
            if ( ++i_sw == n_own ) { ++k_sw; i_sw = i_next + 1; }                                 \
        }                                                                                         \
        else if ( ++idle_pauses >= TRSV_MT_PAUSE_LIMIT )                                          \
        {                                                                                         \
            idle_pauses = 0;                                                                      \
            bli_trsv_mt_os_yield();                                                               \
        }                                                                                         \
        else _mm_pause();                                                                         \
    }                                                                                             \
                                                                                                  \
    for ( dim_t j = tid; j < nb && xw != NULL; j += nt )                                          \
    {                                                                                             \
        MT_BLOCK( form, j, off_j, len_j );                                                        \
        memcpy( x + off_j, xw + j * b, len_j * sizeof( ctype ) );                                 \
    }                                                                                             \
}

/*
 * Multithreaded root step bli_<ch>trsv_<form>_<arch>_<MR>x<NR>_mt_run: runs
 * the body on nt threads (on however many the OpenMP runtime provides; one
 * thread falls back to the single-thread kernel) with a constant conj
 * argument, as the single-thread call does.
 */
#define MT_FNAME(ch, form, MR, NR) PASTECH(KER_FNAME(ch, form, MR, NR), _mt_run)

#ifdef BLIS_ENABLE_OPENMP

#define GENTFUNC_MT(ctype, ch, form, MR, NR)                                                      \
static void MT_FNAME(ch, form, MR, NR)                                                            \
     (                                                                                            \
       bool is_lower, bool nonunit, conj_t conja, dim_t m,                                        \
       ctype* restrict a, inc_t ld_a, ctype* restrict x, dim_t nt                                 \
     )                                                                                            \
{                                                                                                 \
    const dim_t b  = bli_trsv_mt_b( MT_B0(ch, form), m, nt );                                     \
    const bool  cj = bli_is_complex( PASTEMAC(ch, type) ) && bli_is_conj( conja );                \
    trsv_mt_counter_t n_solved = { 0 };                                                           \
                                                                                                  \
    /* The n form stores a block's x on every column pass, so blocks owned by
       different threads must not share a cache line. Block boundaries are at
       x + k * b (lower) / x + m - k * b (upper), with b * sizeof( ctype ) a
       multiple of 64; when those are not line aligned the solve runs in a
       workspace (page-aligned pool block) with block k at xw + k * b. */                         \
    rntm_t rntm;                                                                                  \
    mem_t  mem_xw;                                                                                \
    ctype* xw = NULL;                                                                             \
    if ( !IS_DOT(form) && ( uintptr_t )( is_lower ? x : x + m ) % 64 != 0 )                       \
    {                                                                                             \
        mem_xw.pblk.buf = NULL;   mem_xw.pblk.block_size = 0;                                     \
        mem_xw.buf_type = 0;      mem_xw.size = 0;                                                \
        mem_xw.pool = NULL;                                                                       \
        bli_rntm_init_from_global( &rntm );                                                       \
        bli_rntm_set_num_threads_only( 1, &rntm );                                                \
        bli_pba_rntm_set_pba( &rntm );                                                            \
        bli_pba_acquire_m( &rntm, ( ( m + b - 1 ) / b ) * b * sizeof( ctype ),                    \
                           BLIS_BUFFER_FOR_B_PANEL, &mem_xw );                                    \
        if ( bli_mem_is_alloc( &mem_xw ) ) xw = bli_mem_buffer( &mem_xw );                        \
    }                                                                                             \
                                                                                                  \
    _Pragma( "omp parallel num_threads(nt)" )                                                     \
    {                                                                                             \
        const dim_t tid     = omp_get_thread_num();                                               \
        const dim_t nt_real = omp_get_num_threads();                                              \
        if ( nt_real == 1 )                                                                       \
        {                                                                                         \
            if ( cj ) KER_FNAME(ch, form, MR, NR)( is_lower, nonunit, BLIS_CONJUGATE, m, a, ld_a, x ); \
            else      KER_FNAME(ch, form, MR, NR)( is_lower, nonunit, BLIS_NO_CONJUGATE, m, a, ld_a, x ); \
        }                                                                                         \
        else if ( cj )                                                                            \
            MT_BODY_FNAME(ch, form, MR, NR)( tid, nt_real, b, is_lower, nonunit, BLIS_CONJUGATE,  \
                                             m, a, ld_a, x, xw, &n_solved.v );                    \
        else                                                                                      \
            MT_BODY_FNAME(ch, form, MR, NR)( tid, nt_real, b, is_lower, nonunit, BLIS_NO_CONJUGATE, \
                                             m, a, ld_a, x, xw, &n_solved.v );                    \
    }                                                                                             \
    if ( xw != NULL ) bli_pba_release( &rntm, &mem_xw );                                          \
}

#define GENTFUNC_MT_ALL(ctype, ch, form, MR, NR)                                                  \
    PASTECH(GENTFUNC_UPD_, form)(ctype, ch, PASTECH(CH_S_, ch), MR, NR)                           \
    GENTFUNC_MT_BODY(ctype, ch, form, MR, NR)                                                     \
    GENTFUNC_MT(ctype, ch, form, MR, NR)

#else /* !BLIS_ENABLE_OPENMP: bli_trsv_mt_nt() is always 1, so this is never called. */

#define GENTFUNC_MT_ALL(ctype, ch, form, MR, NR)                                                  \
static void MT_FNAME(ch, form, MR, NR)                                                            \
     (                                                                                            \
       bool is_lower, bool nonunit, conj_t conja, dim_t m,                                        \
       ctype* restrict a, inc_t ld_a, ctype* restrict x, dim_t nt                                 \
     )                                                                                            \
{                                                                                                 \
    ( void )nt;                                                                                   \
    KER_FNAME(ch, form, MR, NR)( is_lower, nonunit, conja, m, a, ld_a, x );                       \
}

#endif

/*
 * Threads for an m x m solve of a form: 1 below TRSV_MT_MIN_M, without
 * OpenMP, or on the untuned AVX2 architecture tier. Otherwise the BLIS thread
 * count is limited by the canonical AOCL dynamic TRSV policy
 * (bli_nthreads_l2, BLIS_TRSV_KER) and by the number of blocks.
 */
static inline dim_t bli_trsv_mt_nt( num_t dt, bool is_dot, dim_t m, dim_t b )
{
    dim_t nt = 1;
#ifdef BLIS_ENABLE_OPENMP
    const arch_t arch_id = bli_arch_query_id_internal();
    if ( m >= TRSV_MT_MIN_M &&
         bli_arch_isa_tier( arch_id ) == BLIS_ISA_TIER_AVX512 )
    {
        bli_nthreads_l2( BLIS_TRSV_KER, dt, is_dot ? BLIS_TRANSPOSE : BLIS_NO_TRANSPOSE,
                         arch_id, m, m, &nt );
        nt = bli_min( nt, ( m + b - 1 ) / b );
    }
#else
    ( void )dt; ( void )is_dot; ( void )m; ( void )b;
#endif
    return nt;
}

// #endregion

// ─────────────────────────────────────────────────────────────────────────────
// #region Root kernels and the master GENERATE macro
// ─────────────────────────────────────────────────────────────────────────────

/*
 * GENERATE_ROOT_KERNEL: root bli_<ch>trsv_<form>_<arch>, a drop-in for
 * bli_?trsv_unf_var2 (n) / bli_?trsv_unf_var1 (t) when op(A) has unit stride
 * along the direction the form streams (checked by the caller):
 *   n: rs_a == 1 for no-transpose, cs_a == 1 for (conj-)transpose
 *   t: cs_a == 1 for no-transpose, rs_a == 1 for (conj-)transpose
 * Any incx is accepted.
 */
#define GENERATE_ROOT_KERNEL(ctype, ch, form, MR, NR)                                             \
void ROOT_FNAME(ch, form)                                                                         \
     (                                                                                            \
       uplo_t  uploa,                                                                             \
       trans_t transa,                                                                            \
       diag_t  diaga,                                                                             \
       dim_t   m,                                                                                 \
       ctype*  alpha,                                                                             \
       ctype*  a, inc_t rs_a, inc_t cs_a,                                                         \
       ctype*  x, inc_t incx,                                                                     \
       cntx_t* cntx                                                                               \
     )                                                                                            \
{                                                                                                 \
    if ( bli_zero_dim1( m ) ) return;                                                             \
    if ( cntx == NULL ) cntx = bli_gks_query_cntx();                                              \
                                                                                                  \
    /* Fold the transpose into the strides and the triangle, as the unf
       variants do: the kernel sees a lower or upper op(A) with element (i,k)
       at a[i + k*ld_a] (n) or a[i*ld_a + k] (t), conjugated if conja. */                         \
    const bool   notrans  = bli_does_notrans( transa );                                           \
    const inc_t  rs_at    = notrans ? rs_a : cs_a;                                                \
    const inc_t  cs_at    = notrans ? cs_a : rs_a;                                                \
    const inc_t  ld_a     = IS_DOT(form) ? rs_at : cs_at;                                         \
    const bool   is_lower = bli_is_lower( notrans ? uploa : bli_uplo_toggled( uploa ) );          \
    const bool   nonunit  = bli_is_nonunit_diag( diaga );                                         \
    const conj_t conja    = bli_extract_conj( transa );                                           \
                                                                                                  \
    /* x points to logical x[0]; BLAS frontends rebase negative increments to
       the high end of their storage before calling this kernel. The kernel
       needs a contiguous, alpha-scaled x (xs): unit-stride x is scaled in
       place (skipped for alpha == 1); strided x is scaled into a packed
       buffer in one pass, which costs O(m) against the O(m^2) solve. If no
       buffer can be acquired, the unblocked variant handles the original x. */                  \
    rntm_t rntm;                                                                                  \
    mem_t  mem_bufx;                                                                              \
    ctype* xs = x;                                                                                \
    if ( incx == 1 )                                                                              \
    {                                                                                             \
        if ( !PASTEMAC(ch, eq1)( *alpha ) )                                                       \
            PASTEMAC2(ch, scalv, BLIS_TAPI_EX_SUF)( BLIS_NO_CONJUGATE, m, alpha, x, 1, cntx, NULL ); \
    }                                                                                             \
    else                                                                                          \
    {                                                                                             \
        mem_bufx.pblk.buf = NULL;   mem_bufx.pblk.block_size = 0;                                 \
        mem_bufx.buf_type = 0;      mem_bufx.size = 0;                                            \
        mem_bufx.pool = NULL;                                                                     \
        bli_rntm_init_from_global( &rntm );                                                       \
        bli_rntm_set_num_threads_only( 1, &rntm );                                                \
        bli_pba_rntm_set_pba( &rntm );                                                            \
        bli_pba_acquire_m( &rntm, m * sizeof( ctype ), BLIS_BUFFER_FOR_B_PANEL, &mem_bufx );      \
        if ( !bli_mem_is_alloc( &mem_bufx ) )                                                     \
        {                                                                                         \
            UNB_VAR(ch, form)( uploa, transa, diaga, m, alpha, a, rs_a, cs_a, x, incx, cntx );    \
            return;                                                                               \
        }                                                                                         \
        xs = bli_mem_buffer( &mem_bufx );                                                         \
        PASTECH(ch, scal2v_ker_ft) scal2v_kr_ptr =                                                \
            bli_cntx_get_l1v_ker_dt( PASTEMAC(ch, type), BLIS_SCAL2V_KER, cntx );                 \
        scal2v_kr_ptr( BLIS_NO_CONJUGATE, m, alpha, x, incx, xs, 1, cntx );                       \
    }                                                                                             \
                                                                                                  \
    /* Block solves + GEMV-like updates over NR blocks (see GENTFUNC_KER_<form>;
       the partial m % NR block is placed where its update is empty). A
       constant conj argument gives one inlined kernel copy per conjugation;
       real types do not read it and keep a single copy. Large m with more
       than one thread available takes the blocked multithreaded solve. */                        \
    const dim_t nt = bli_trsv_mt_nt( PASTEMAC(ch, type), IS_DOT(form), m, MT_B0(ch, form) );      \
    if ( nt > 1 )                                                                                 \
        MT_FNAME(ch, form, MR, NR)( is_lower, nonunit, conja, m, a, ld_a, xs, nt );               \
    else if ( bli_is_complex( PASTEMAC(ch, type) ) && bli_is_conj( conja ) )                      \
        KER_FNAME(ch, form, MR, NR)( is_lower, nonunit, BLIS_CONJUGATE, m, a, ld_a, xs );         \
    else                                                                                          \
        KER_FNAME(ch, form, MR, NR)( is_lower, nonunit, BLIS_NO_CONJUGATE, m, a, ld_a, xs );      \
                                                                                                  \
    /* Strided x: copy the solution back and release the buffer. */                               \
    if ( xs != x )                                                                                \
    {                                                                                             \
        PASTECH(ch, copyv_ker_ft) copyv_kr_ptr =                                                  \
            bli_cntx_get_l1v_ker_dt( PASTEMAC(ch, type), BLIS_COPYV_KER, cntx );                  \
        copyv_kr_ptr( BLIS_NO_CONJUGATE, m, xs, 1, x, incx, cntx );                               \
        bli_pba_release( &rntm, &mem_bufx );                                                      \
    }                                                                                             \
}

/*
 * GENERATE_KERNEL: master macro for one datatype, both forms with the same
 * (MR, NR):
 *   1. GENTFUNC_KER         — static kernel bli_<ch>trsv_<form>_<arch>_<MR>x<NR>
 *   2. GENTFUNC_MT_ALL      — static multithreaded driver ..._<MR>x<NR>_mt_run
 *   3. GENERATE_ROOT_KERNEL — root bli_<ch>trsv_<form>_<arch> calling them
 * A form needing its own shape can use the three macros directly instead.
 */
#define GENERATE_KERNEL(ctype, ch, MR, NR)                                                        \
    GENTFUNC_KER(ctype, ch, n, MR, NR)                                                            \
    GENTFUNC_MT_ALL(ctype, ch, n, MR, NR)                                                         \
    GENERATE_ROOT_KERNEL(ctype, ch, n, MR, NR)                                                    \
    GENTFUNC_KER(ctype, ch, t, MR, NR)                                                            \
    GENTFUNC_MT_ALL(ctype, ch, t, MR, NR)                                                         \
    GENERATE_ROOT_KERNEL(ctype, ch, t, MR, NR)

// #endregion

#endif /* BLI_TRSV_IMPL_H */
