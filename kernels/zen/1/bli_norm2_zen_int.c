/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2021 - 2026, Advanced Micro Devices, Inc. All rights reserved.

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
#include "immintrin.h"
#include "blis.h"

// Union data structure to access AVX registers
// One 256-bit AVX register holds 8 SP elements. 
typedef union
{
    __m256  v;
    float   f[8] __attribute__( ( aligned( 64 ) ) );
} v8sf_t;

// Union data structure to access AVX registers
// One 256-bit AVX register holds 4 DP elements. 
typedef union
{
    __m256d v;
    double  d[4] __attribute__( ( aligned( 64 ) ) );
} v4df_t;

// Union data structure to access SSE registers
// One 128-bit AVX register holds 2 DP elements.
typedef union
{
    __m128d v;
    double  d[2] __attribute__( ( aligned( 64 ) ) );
} v2df_t;

// Return a mask which indicates either:
// v <= t or v >= T
#define CMP256_sf( v, t, T ) \
	_mm256_or_ps( _mm256_cmp_ps( v, t, _CMP_LE_OS ), _mm256_cmp_ps( v, T, _CMP_GE_OS ) );

#define CMP256_df( v, t, T ) \
	_mm256_or_pd( _mm256_cmp_pd( v, t, _CMP_LE_OS ), _mm256_cmp_pd( v, T, _CMP_GE_OS ) );

#define CMP128_df( v, t, T ) \
	_mm_or_pd( _mm_cmp_pd( v, t, _CMP_LE_OS ), _mm_cmp_pd( v, T, _CMP_GE_OS ) );

// Returns true if any of the values in the mask vector a is true, 
// and false, otherwise.
// In more detail, __mm256_testz_ps() performs the bitwise (a AND b) operation and returns:
//    1 if the sign bit of all bitwise operations is 0,
//    0 if at least one of the sign bits of each bitwise operation is 1.
// The sign bit of (a AND a) will be 1 iff the sign bit of a is 1, and 0 otherwise.
// That means that __mm256_testz_ps(a,a) returns:
//    1 if the sign bit of all elements in a is 0,
//    0 if at least one of the sign bits of a is 1.
// Because of the negation, bli_horizontal_or_sf() returns:
//    0 if the sign bit of all elements in a is 0,
//    1 if at least one of the sign bits of a is 1. 
// Since a is the result of a masking operation, bli_horizontal_or_sf() returns:
//    0 (false) if the mask is false for all elements in a,
//    1 (true)  if the mask is true for at least one element in a.
static inline bool bli_horizontal_or_sf( __m256  a ) { return ! _mm256_testz_ps( a, a ); }
static inline bool bli_horizontal_or_df( __m256d a ) { return ! _mm256_testz_pd( a, a ); }
static inline bool bli_horizontal_or_df_128( __m128d a ) { return ! _mm_testz_pd( a, a ); }

float horizontal_add_sf(__m256 const a) {
    __m256 t1 = _mm256_hadd_ps(a, a);
    __m256 t2 = _mm256_hadd_ps(t1,t1);
    __m128 t3 = _mm256_extractf128_ps(t2,1);
    __m128 t4 = _mm_add_ss(_mm256_castps256_ps128(t2),t3);
    return _mm_cvtss_f32(t4); // sign extend to 32 bits
}

// Optimized function that computes the Frobenius norm using AVX2 intrinsics.
void bli_snorm2fv_zen_int_unb_var1
    (
       bool is_sqrt_computed,
       dim_t    n,
       float*   x, inc_t incx,
       float* norm,
       double *accumulated_sum,
       cntx_t*  cntx
    )
{
    AOCL_DTL_TRACE_ENTRY( AOCL_DTL_LEVEL_TRACE_3 );

    if ( n <= 0 )
    {
        if ( is_sqrt_computed == true ) *norm = 0.0f;
        else                            *accumulated_sum = 0.0;

        AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
        return;
    }

    // Every element is x[0], so the sum of squares is n * x[0]^2.
    if ( incx == 0 )
    {
        const double v  = (double)x[0];
        const double sq = (double)n * v * v;

        if ( is_sqrt_computed == true ) *norm = (float)sqrt( sq );
        else                            *accumulated_sum = sq;

        AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
        return;
    }

    // Eight independent accumulators hide the FMA latency, leaving the other
    // eight ymm registers for the loaded values.
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    __m256d acc2 = _mm256_setzero_pd();
    __m256d acc3 = _mm256_setzero_pd();
    __m256d acc4 = _mm256_setzero_pd();
    __m256d acc5 = _mm256_setzero_pd();
    __m256d acc6 = _mm256_setzero_pd();
    __m256d acc7 = _mm256_setzero_pd();

    dim_t i = 0;

    if ( incx == 1 )
    {
        // 32 elements per iteration, one accumulator per 4 elements.
        for ( ; ( i + 32 ) <= n; i += 32 )
        {
            __m256d d0 = _mm256_cvtps_pd( _mm_loadu_ps( x + i ) );
            __m256d d1 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 4 ) );
            __m256d d2 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 8 ) );
            __m256d d3 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 12 ) );
            __m256d d4 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 16 ) );
            __m256d d5 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 20 ) );
            __m256d d6 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 24 ) );
            __m256d d7 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 28 ) );

            acc0 = _mm256_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm256_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm256_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm256_fmadd_pd( d3, d3, acc3 );
            acc4 = _mm256_fmadd_pd( d4, d4, acc4 );
            acc5 = _mm256_fmadd_pd( d5, d5, acc5 );
            acc6 = _mm256_fmadd_pd( d6, d6, acc6 );
            acc7 = _mm256_fmadd_pd( d7, d7, acc7 );
        }

        // At most 31 elements remain, so each block below runs at most once.
        // 16 elements.
        if ( ( i + 16 ) <= n )
        {
            __m256d d0 = _mm256_cvtps_pd( _mm_loadu_ps( x + i ) );
            __m256d d1 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 4 ) );
            __m256d d2 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 8 ) );
            __m256d d3 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 12 ) );

            acc0 = _mm256_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm256_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm256_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm256_fmadd_pd( d3, d3, acc3 );

            i += 16;
        }

        // 8 elements.
        if ( ( i + 8 ) <= n )
        {
            __m256d d0 = _mm256_cvtps_pd( _mm_loadu_ps( x + i ) );
            __m256d d1 = _mm256_cvtps_pd( _mm_loadu_ps( x + i + 4 ) );

            acc4 = _mm256_fmadd_pd( d0, d0, acc4 );
            acc5 = _mm256_fmadd_pd( d1, d1, acc5 );

            i += 8;
        }

        // 4 elements.
        if ( ( i + 4 ) <= n )
        {
            __m256d d0 = _mm256_cvtps_pd( _mm_loadu_ps( x + i ) );

            acc6 = _mm256_fmadd_pd( d0, d0, acc6 );

            i += 4;
        }

        // Remaining 1 to 3 elements through a masked load; masked-off lanes
        // read as zero and do not contribute to the accumulator.
        if ( i < n )
        {
            __m128i m = _mm_cmpgt_epi32( _mm_set1_epi32( (int)( n - i ) ),
                                         _mm_setr_epi32( 0, 1, 2, 3 ) );
            __m256d d0 = _mm256_cvtps_pd( _mm_maskload_ps( x + i, m ) );

            acc7 = _mm256_fmadd_pd( d0, d0, acc7 );
        }
    }
    else if ( incx >= 2 && incx < 8 )
    {
        // When we have strides below 8, it means that each vector load
        // can have more than one element. In this case, it is faster
        // to use masks and process the non-zero elements rather than
        // to use the gather operation which is a micro-code and is
        // found to be less efficient in this path

        const dim_t cnt  = ( 8 + incx - 1 ) / incx; // number of elements in each 8-float window
        const dim_t step = cnt * incx; // distance between the starts of consecutive windows

        // Compute the mask which marks which positions in the
        // 8-float window contain the strided vector elements
        uint32_t wmask = 0;
        for ( dim_t j = 0; j < cnt; ++j )
        {
            wmask |= 1u << ( j * incx );
        }

        const __m256i lane   = _mm256_setr_epi32( 0, 1, 2, 3, 4, 5, 6, 7 );

        // lookup pattern, sets up one bit to high in the each of the possible
        // float locations in the window i.e. positions [0, 7]
        const __m256i bitsel = _mm256_setr_epi32( 1, 2, 4, 8, 16, 32, 64, 128 );

        // Expand the lane-selection bitmask into a per-lane mask for masked loads.
        // The AND isolates each lane's selector bit; equality makes selected lanes all ones.
#define BLI_SNORM2_MASK( bits ) \
        _mm256_cmpeq_epi32( \
            _mm256_and_si256( _mm256_set1_epi32( (int)( bits ) ), bitsel ), \
            bitsel )

        // create the lane vector mask which controls which elements
        // are loaded into the SIMD regiser
        const __m256i wm = BLI_SNORM2_MASK( wmask );

        // wm masks the strided elements in each 8-float window. which is used for loading,
        // While, pidx compacts the selected values into the low lanes before conversion:
        // _mm256_cvtps_pd converts the low four floats to four doubles.
        // Since this path has 2 <= incx < 8, each window has at most four selected values.
        // e.g. For incx = 3: pidx = [0, 3, 6, 1, 1, 1, 1, 1].
        // The permutation is applied by _mm256_permutevar8x32_ps.
        const __m256i pidx = _mm256_blendv_epi8( _mm256_set1_epi32( 1 ),
                                 _mm256_mullo_epi32( lane, _mm256_set1_epi32( (int)incx ) ),
                                 _mm256_cmpgt_epi32( _mm256_set1_epi32( (int)cnt ), lane ) );

        // Packs the strided elements of the 8-float window at p into the low
        // lanes of a __m256d; lanes masked off by mk are not read and come out zero.
        // e.g. incx = 3, window [x0 0 0 x1 0 0 x2 0] -> [x0 x1 x2 0] as doubles
#define BLI_SNORM2_WIN( p, mk ) \
        _mm256_cvtps_pd( _mm256_castps256_ps128( \
            _mm256_permutevar8x32_ps( _mm256_maskload_ps( ( p ), ( mk ) ), pidx ) ) )

        // 8 windows per iteration, one accumulator per window.
        for ( ; ( i + 8 * cnt ) <= n; i += 8 * cnt, x += 8 * step )
        {
            __m256d d0 = BLI_SNORM2_WIN( x,               wm );
            __m256d d1 = BLI_SNORM2_WIN( x + step,        wm );
            __m256d d2 = BLI_SNORM2_WIN( x + 2 * step,    wm );
            __m256d d3 = BLI_SNORM2_WIN( x + 3 * step,    wm );
            __m256d d4 = BLI_SNORM2_WIN( x + 4 * step,    wm );
            __m256d d5 = BLI_SNORM2_WIN( x + 5 * step,    wm );
            __m256d d6 = BLI_SNORM2_WIN( x + 6 * step,    wm );
            __m256d d7 = BLI_SNORM2_WIN( x + 7 * step,    wm );

            acc0 = _mm256_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm256_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm256_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm256_fmadd_pd( d3, d3, acc3 );
            acc4 = _mm256_fmadd_pd( d4, d4, acc4 );
            acc5 = _mm256_fmadd_pd( d5, d5, acc5 );
            acc6 = _mm256_fmadd_pd( d6, d6, acc6 );
            acc7 = _mm256_fmadd_pd( d7, d7, acc7 );
        }

        for ( ; ( i + cnt ) <= n; i += cnt, x += step )
        {
            __m256d d0 = BLI_SNORM2_WIN( x, wm );
            acc0 = _mm256_fmadd_pd( d0, d0, acc0 );
        }

        // Last 1 to cnt - 1 elements; the mask keeps loads inside the vector.
        if ( i < n )
        {
            const __m256i mk = BLI_SNORM2_MASK( wmask & ( ( 1u << ( ( n - i - 1 ) * incx + 1 ) ) - 1u ) );
            __m256d d0 = BLI_SNORM2_WIN( x, mk );
            acc1 = _mm256_fmadd_pd( d0, d0, acc1 );
        }
#undef BLI_SNORM2_WIN
#undef BLI_SNORM2_MASK
    }
    // Remaining strides: incx >= 8 (a window holds at most one element) and
    // negative incx (the window path needs incx > 0).
    else
    {
        // Strided elements are gathered straight into registers
        // four at a time, and widened to double. 64-bit indices
        const __m256i vidx = _mm256_set_epi64x( 3 * incx, 2 * incx, incx, 0 );

        // 32 elements per iteration, one accumulator per 4 elements.
        for ( ; ( i + 32 ) <= n; i += 32 )
        {
            __m256d d0 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + i * incx, vidx, 4 ) );
            __m256d d1 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 4 ) * incx, vidx, 4 ) );
            __m256d d2 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 8 ) * incx, vidx, 4 ) );
            __m256d d3 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 12 ) * incx, vidx, 4 ) );
            __m256d d4 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 16 ) * incx, vidx, 4 ) );
            __m256d d5 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 20 ) * incx, vidx, 4 ) );
            __m256d d6 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 24 ) * incx, vidx, 4 ) );
            __m256d d7 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 28 ) * incx, vidx, 4 ) );

            acc0 = _mm256_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm256_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm256_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm256_fmadd_pd( d3, d3, acc3 );
            acc4 = _mm256_fmadd_pd( d4, d4, acc4 );
            acc5 = _mm256_fmadd_pd( d5, d5, acc5 );
            acc6 = _mm256_fmadd_pd( d6, d6, acc6 );
            acc7 = _mm256_fmadd_pd( d7, d7, acc7 );
        }

        // At most 31 elements remain, so each block below runs at most once.
        // 16 elements.
        if ( ( i + 16 ) <= n )
        {
            __m256d d0 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + i * incx, vidx, 4 ) );
            __m256d d1 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 4 ) * incx, vidx, 4 ) );
            __m256d d2 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 8 ) * incx, vidx, 4 ) );
            __m256d d3 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 12 ) * incx, vidx, 4 ) );

            acc0 = _mm256_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm256_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm256_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm256_fmadd_pd( d3, d3, acc3 );

            i += 16;
        }

        // 8 elements.
        if ( ( i + 8 ) <= n )
        {
            __m256d d0 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + i * incx, vidx, 4 ) );
            __m256d d1 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + ( i + 4 ) * incx, vidx, 4 ) );

            acc4 = _mm256_fmadd_pd( d0, d0, acc4 );
            acc5 = _mm256_fmadd_pd( d1, d1, acc5 );

            i += 8;
        }

        // 4 elements.
        if ( ( i + 4 ) <= n )
        {
            __m256d d0 = _mm256_cvtps_pd( _mm256_i64gather_ps( x + i * incx, vidx, 4 ) );

            acc6 = _mm256_fmadd_pd( d0, d0, acc6 );

            i += 4;
        }

        // Remaining 1 to 3 elements through a masked gather; masked-off lanes
        // do not access memory and read as zero.
        if ( i < n )
        {
            __m128 m = _mm_castsi128_ps( _mm_cmpgt_epi32( _mm_set1_epi32( (int)( n - i ) ),
                                                          _mm_setr_epi32( 0, 1, 2, 3 ) ) );
            __m256d d0 = _mm256_cvtps_pd( _mm256_mask_i64gather_ps( _mm_setzero_ps(), x + i * incx,
                                                                    vidx, m, 4 ) );

            acc7 = _mm256_fmadd_pd( d0, d0, acc7 );
        }
    }

    // Combine the accumulators and reduce them in double precision.
    acc0 = _mm256_add_pd( _mm256_add_pd( acc0, acc1 ), _mm256_add_pd( acc2, acc3 ) );
    acc4 = _mm256_add_pd( _mm256_add_pd( acc4, acc5 ), _mm256_add_pd( acc6, acc7 ) );
    acc0 = _mm256_add_pd( acc0, acc4 );

    __m128d sum = _mm_add_pd( _mm256_castpd256_pd128( acc0 ),
                              _mm256_extractf128_pd( acc0, 1 ) );
    sum = _mm_add_sd( sum, _mm_unpackhi_pd( sum, sum ) );
    double sumsq = _mm_cvtsd_f64( sum );

    if( is_sqrt_computed == true )
    {
        // Square root in double precision, a single conversion to float at the end.
        *norm = (float)sqrt( sumsq );
    }
    else
    {
        // for the parallel computation case, we first compute partial sums and
        // the square root will be computed at the end, where the threads reduce
        // their individual sums, so in this case we just return the accumulated sum
        *accumulated_sum = sumsq;
    }

    AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
}

// Optimized function that computes the Frobenius norm using AVX2 intrinsics.
void bli_scnorm2fv_zen_int_unb_var1
    (
       dim_t    n,
       scomplex*   x, inc_t incx,
       float* norm,
       cntx_t*  cntx
    )
{
    AOCL_DTL_TRACE_ENTRY( AOCL_DTL_LEVEL_TRACE_3 );

    float sumsq = 0.0f;
    dim_t i = 0;

    scomplex *xt = x;

    // Compute the sum of squares on 3 accumulators to avoid overflow
    // and underflow, depending on the vector element value.
    // Accumulator for small values; using scaling to avoid underflow.
    float sum_sml = 0.0f;
   // Accumulator for medium values; no scaling required.
    float sum_med = 0.0f;
    // Accumulator for big values; using scaling to avoid overflow.
    float sum_big = 0.0f;

    // Constants chosen to minimize roundoff, according to Blue's algorithm.
    const float thres_sml = powf( ( float )FLT_RADIX,    ceilf( ( FLT_MIN_EXP - 1 )  * 0.5f ) );
    const float thres_big = powf( ( float )FLT_RADIX,   floorf( ( FLT_MAX_EXP - 23)  * 0.5f ) );
    const float scale_sml = powf( ( float )FLT_RADIX, - floorf( ( FLT_MIN_EXP - 24 ) * 0.5f ) );
    const float scale_big = powf( ( float )FLT_RADIX,  - ceilf( ( FLT_MAX_EXP + 23 ) * 0.5f ) );

    float scale = 1.0f;
    float abs_chi;
    bool isbig = false;

    if ( ( n >= 64 ) && ( incx == 1 ) )
    {
        // Constants used for comparisons.
        v8sf_t temp, thres_sml_vec, thres_big_vec, zerov;
        temp.v = _mm256_set1_ps( -0.0f );
        thres_sml_vec.v = _mm256_set1_ps( thres_sml );
        thres_big_vec.v = _mm256_set1_ps( thres_big );
        v8sf_t x0v, x1v, x2v, x3v;
        v8sf_t y0v, y1v, y2v, y3v;
        v8sf_t mask_vec0, mask_vec1, mask_vec2, mask_vec3;
        zerov.v  = _mm256_setzero_ps();

        // Partial sums used for scaling.
        v8sf_t sum_sml_vec0, sum_sml_vec1, sum_sml_vec2, sum_sml_vec3;
        sum_sml_vec0.v = _mm256_setzero_ps();
        sum_sml_vec1.v = _mm256_setzero_ps();
        sum_sml_vec2.v = _mm256_setzero_ps();
        sum_sml_vec3.v = _mm256_setzero_ps();

        v8sf_t sum_med_vec0, sum_med_vec1, sum_med_vec2, sum_med_vec3;
        sum_med_vec0.v = _mm256_setzero_ps();
        sum_med_vec1.v = _mm256_setzero_ps();
        sum_med_vec2.v = _mm256_setzero_ps();
        sum_med_vec3.v = _mm256_setzero_ps();

        v8sf_t sum_big_vec0, sum_big_vec1, sum_big_vec2, sum_big_vec3;
        sum_big_vec0.v = _mm256_setzero_ps();
        sum_big_vec1.v = _mm256_setzero_ps();
        sum_big_vec2.v = _mm256_setzero_ps();
        sum_big_vec3.v = _mm256_setzero_ps();

        for (; ( i + 16 ) <= n; i = i + 16)
        {
            x0v.v = _mm256_loadu_ps( (float*) xt );
            x1v.v = _mm256_loadu_ps( (float*) (xt + 4) );
            x2v.v = _mm256_loadu_ps( (float*) (xt + 8) );
            x3v.v = _mm256_loadu_ps( (float*) (xt + 12) );

            // Getting the abs of the vector elements.
            x0v.v = _mm256_andnot_ps( temp.v, x0v.v );
            x1v.v = _mm256_andnot_ps( temp.v, x1v.v );
            x2v.v = _mm256_andnot_ps( temp.v, x2v.v );
            x3v.v = _mm256_andnot_ps( temp.v, x3v.v );

            // Check if any of the values is a NaN and if so, return.
            mask_vec0.v = _mm256_cmp_ps(x0v.v, x0v.v, _CMP_UNORD_Q);
            mask_vec1.v = _mm256_cmp_ps(x1v.v, x1v.v, _CMP_UNORD_Q);
            mask_vec2.v = _mm256_cmp_ps(x2v.v, x2v.v, _CMP_UNORD_Q);
            mask_vec3.v = _mm256_cmp_ps(x3v.v, x3v.v, _CMP_UNORD_Q);
            if ( bli_horizontal_or_sf( mask_vec0.v ) || bli_horizontal_or_sf( mask_vec1.v )
              || bli_horizontal_or_sf( mask_vec2.v ) || bli_horizontal_or_sf( mask_vec3.v ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Mask vectors which indicate whether
            // xi<=thres_sml or xi>=thres_big.
            mask_vec0.v = CMP256_sf( x0v.v, thres_sml_vec.v, thres_big_vec.v );
            mask_vec1.v = CMP256_sf( x1v.v, thres_sml_vec.v, thres_big_vec.v );
            mask_vec2.v = CMP256_sf( x2v.v, thres_sml_vec.v, thres_big_vec.v );
            mask_vec3.v = CMP256_sf( x3v.v, thres_sml_vec.v, thres_big_vec.v );

            if ( !bli_horizontal_or_sf( mask_vec0.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec0.v = _mm256_fmadd_ps( x0v.v, x0v.v, sum_med_vec0.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec0.v = _mm256_cmp_ps( x0v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec0.v ) )
                {
                    isbig = true;
                    // Fill sum_med vector without scaling.
                    y0v.v = _mm256_blendv_ps( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_med_vec0.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y0v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec0.v );
                    y0v.v = _mm256_mul_ps( x0v.v, y0v.v );
                    sum_big_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_big_vec0.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec0.v = _mm256_cmp_ps( x0v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y0v.v = _mm256_blendv_ps( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_med_vec0.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y0v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec0.v );
                        y0v.v = _mm256_mul_ps( x0v.v, y0v.v );
                        sum_sml_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_sml_vec0.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
                
            }
            if ( !bli_horizontal_or_sf( mask_vec1.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec1.v = _mm256_fmadd_ps( x1v.v, x1v.v, sum_med_vec1.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec1.v = _mm256_cmp_ps( x1v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec1.v ) )
                {
                    isbig = true;
                    // Fill sum_med vector without scaling.
                    y1v.v = _mm256_blendv_ps( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_med_vec1.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y1v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec1.v );
                    y1v.v = _mm256_mul_ps( x1v.v, y1v.v );
                    sum_big_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_big_vec1.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec1.v = _mm256_cmp_ps( x1v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y1v.v = _mm256_blendv_ps( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_med_vec1.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y1v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec1.v );
                        y1v.v = _mm256_mul_ps( x1v.v, y1v.v );
                        sum_sml_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_sml_vec1.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }
            if ( !bli_horizontal_or_sf( mask_vec2.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec2.v = _mm256_fmadd_ps( x2v.v, x2v.v, sum_med_vec2.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec2.v = _mm256_cmp_ps( x2v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec2.v ) )
                {
                    isbig = true;
                    // Fill sum_med vector without scaling.
                    y2v.v = _mm256_blendv_ps( x2v.v, zerov.v, mask_vec2.v );
                    sum_med_vec2.v = _mm256_fmadd_ps( y2v.v, y2v.v, sum_med_vec2.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y2v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec2.v );
                    y2v.v = _mm256_mul_ps( x2v.v, y2v.v );
                    sum_big_vec2.v = _mm256_fmadd_ps( y2v.v, y2v.v, sum_big_vec2.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {                    
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec2.v = _mm256_cmp_ps( x2v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y2v.v = _mm256_blendv_ps( x2v.v, zerov.v, mask_vec2.v );
                    sum_med_vec2.v = _mm256_fmadd_ps( y2v.v, y2v.v, sum_med_vec2.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y2v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec2.v );
                        y2v.v = _mm256_mul_ps( x2v.v, y2v.v );
                        sum_sml_vec2.v = _mm256_fmadd_ps( y2v.v, y2v.v, sum_sml_vec2.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }

            if ( !bli_horizontal_or_sf( mask_vec3.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec3.v = _mm256_fmadd_ps( x3v.v, x3v.v, sum_med_vec3.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec3.v = _mm256_cmp_ps( x3v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec3.v ) )
                {
                    isbig = true;
                    // Fill sum_med vector without scaling.
                    y3v.v = _mm256_blendv_ps( x3v.v, zerov.v, mask_vec3.v );
                    sum_med_vec3.v = _mm256_fmadd_ps( y3v.v, y3v.v, sum_med_vec3.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y3v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec3.v );
                    y3v.v = _mm256_mul_ps( x3v.v, y3v.v );
                    sum_big_vec3.v = _mm256_fmadd_ps( y3v.v, y3v.v, sum_big_vec3.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec3.v = _mm256_cmp_ps( x3v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y3v.v = _mm256_blendv_ps( x3v.v, zerov.v, mask_vec3.v );
                    sum_med_vec3.v = _mm256_fmadd_ps( y3v.v, y3v.v, sum_med_vec3.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y3v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec3.v );
                        y3v.v = _mm256_mul_ps( x3v.v, y3v.v );
                        sum_sml_vec3.v = _mm256_fmadd_ps( y3v.v, y3v.v, sum_sml_vec3.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }
            xt += 16;
        }

        for (; ( i + 12 ) <= n; i = i + 12)
        {
            x0v.v = _mm256_loadu_ps( (float*)xt );
            x1v.v = _mm256_loadu_ps( (float*) (xt + 4) );
            x2v.v = _mm256_loadu_ps( (float*) (xt + 8) );

            // Getting the abs of the vector elements.
            x0v.v = _mm256_andnot_ps( temp.v, x0v.v );
            x1v.v = _mm256_andnot_ps( temp.v, x1v.v );
            x2v.v = _mm256_andnot_ps( temp.v, x2v.v );

            // Check if any of the values is a NaN and if so, return.
            mask_vec0.v = _mm256_cmp_ps(x0v.v, x0v.v, _CMP_UNORD_Q);
            mask_vec1.v = _mm256_cmp_ps(x1v.v, x1v.v, _CMP_UNORD_Q);
            mask_vec2.v = _mm256_cmp_ps(x2v.v, x2v.v, _CMP_UNORD_Q);
            if ( bli_horizontal_or_sf( mask_vec0.v ) || bli_horizontal_or_sf( mask_vec1.v )
              || bli_horizontal_or_sf( mask_vec2.v ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Mask vectors which indicate whether
            // xi<=thres_sml or xi>=thres_big.
            mask_vec0.v = CMP256_sf( x0v.v, thres_sml_vec.v, thres_big_vec.v );
            mask_vec1.v = CMP256_sf( x1v.v, thres_sml_vec.v, thres_big_vec.v );
            mask_vec2.v = CMP256_sf( x2v.v, thres_sml_vec.v, thres_big_vec.v );

            if ( !bli_horizontal_or_sf( mask_vec0.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec0.v = _mm256_fmadd_ps( x0v.v, x0v.v, sum_med_vec0.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec0.v = _mm256_cmp_ps( x0v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec0.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    y0v.v = _mm256_blendv_ps( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_med_vec0.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y0v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec0.v );
                    y0v.v = _mm256_mul_ps( x0v.v, y0v.v );
                    sum_big_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_big_vec0.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec0.v = _mm256_cmp_ps( x0v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y0v.v = _mm256_blendv_ps( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_med_vec0.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y0v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec0.v );
                        y0v.v = _mm256_mul_ps( x0v.v, y0v.v );
                        sum_sml_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_sml_vec0.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }
            if ( !bli_horizontal_or_sf( mask_vec1.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec1.v = _mm256_fmadd_ps( x1v.v, x1v.v, sum_med_vec1.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec1.v = _mm256_cmp_ps( x1v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec1.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    y1v.v = _mm256_blendv_ps( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_med_vec1.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y1v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec1.v );
                    y1v.v = _mm256_mul_ps( x1v.v, y1v.v );
                    sum_big_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_big_vec1.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec1.v = _mm256_cmp_ps( x1v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y1v.v = _mm256_blendv_ps( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_med_vec1.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y1v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec1.v );
                        y1v.v = _mm256_mul_ps( x1v.v, y1v.v );
                        sum_sml_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_sml_vec1.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }
            if ( !bli_horizontal_or_sf( mask_vec2.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec2.v = _mm256_fmadd_ps( x2v.v, x2v.v, sum_med_vec2.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec2.v = _mm256_cmp_ps( x2v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec2.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    y2v.v = _mm256_blendv_ps( x2v.v, zerov.v, mask_vec2.v );
                    sum_med_vec2.v = _mm256_fmadd_ps( y2v.v, y2v.v, sum_med_vec2.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y2v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec2.v );
                    y2v.v = _mm256_mul_ps( x2v.v, y2v.v );
                    sum_big_vec2.v = _mm256_fmadd_ps( y2v.v, y2v.v, sum_big_vec2.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec2.v = _mm256_cmp_ps( x2v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y2v.v = _mm256_blendv_ps( x2v.v, zerov.v, mask_vec2.v );
                    sum_med_vec2.v = _mm256_fmadd_ps( y2v.v, y2v.v, sum_med_vec2.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y2v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec2.v );
                        y2v.v = _mm256_mul_ps( x2v.v, y2v.v );
                        sum_sml_vec2.v = _mm256_fmadd_ps( y2v.v, y2v.v, sum_sml_vec2.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }
            
            xt += 12;
        }
        
        for (; ( i + 8 ) <= n; i = i + 8)
        {
            x0v.v = _mm256_loadu_ps( (float*)xt );
            x1v.v = _mm256_loadu_ps( (float*) (xt + 4) );

            // Getting the abs of the vector elements.
            x0v.v = _mm256_andnot_ps( temp.v, x0v.v );
            x1v.v = _mm256_andnot_ps( temp.v, x1v.v );

            // Check if any of the values is a NaN and if so, return.
            mask_vec0.v = _mm256_cmp_ps(x0v.v, x0v.v, _CMP_UNORD_Q);
            mask_vec1.v = _mm256_cmp_ps(x1v.v, x1v.v, _CMP_UNORD_Q);
            if ( bli_horizontal_or_sf( mask_vec0.v ) || bli_horizontal_or_sf( mask_vec1.v ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }
            // Mask vectors which indicate whether
            // xi<=thres_sml or xi>=thres_big.
            mask_vec0.v = CMP256_sf( x0v.v, thres_sml_vec.v, thres_big_vec.v );
            mask_vec1.v = CMP256_sf( x1v.v, thres_sml_vec.v, thres_big_vec.v );

            if ( !bli_horizontal_or_sf( mask_vec0.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec0.v = _mm256_fmadd_ps( x0v.v, x0v.v, sum_med_vec0.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec0.v = _mm256_cmp_ps( x0v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec0.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    y0v.v = _mm256_blendv_ps( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_med_vec0.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y0v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec0.v );
                    y0v.v = _mm256_mul_ps( x0v.v, y0v.v );
                    sum_big_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_big_vec0.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec0.v = _mm256_cmp_ps( x0v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y0v.v = _mm256_blendv_ps( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_med_vec0.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y0v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec0.v );
                        y0v.v = _mm256_mul_ps( x0v.v, y0v.v );
                        sum_sml_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_sml_vec0.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }
            if ( !bli_horizontal_or_sf( mask_vec1.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec1.v = _mm256_fmadd_ps( x1v.v, x1v.v, sum_med_vec1.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec1.v = _mm256_cmp_ps( x1v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec1.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    y1v.v = _mm256_blendv_ps( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_med_vec1.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y1v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec1.v );
                    y1v.v = _mm256_mul_ps( x1v.v, y1v.v );
                    sum_big_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_big_vec1.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec1.v = _mm256_cmp_ps( x1v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y1v.v = _mm256_blendv_ps( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_med_vec1.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y1v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec1.v );
                        y1v.v = _mm256_mul_ps( x1v.v, y1v.v );
                        sum_sml_vec1.v = _mm256_fmadd_ps( y1v.v, y1v.v, sum_sml_vec1.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }
            xt += 8;
        }
        // This seems to not be improving performance.
        #if 0
        for (; ( i + 4 ) <= n; i = i + 4)
        {
            x0v.v = _mm256_loadu_ps( (float*)xt );

            // Getting the abs of the vector elements.
            x0v.v = _mm256_andnot_ps( temp.v, x0v.v );

            // Check if any of the values is a NaN and if so, return.
            mask_vec0.v = _mm256_cmp_ps(x0v.v, x0v.v, _CMP_UNORD_Q);
            if ( bli_horizontal_or_sf( mask_vec0.v ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }
            // Mask vectors which indicate whether
            // xi<=thres_sml or xi>=thres_big.
            mask_vec0.v = CMP256_sf( x0v.v, thres_sml_vec.v, thres_big_vec.v );

            if ( !bli_horizontal_or_sf( mask_vec0.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec0.v = _mm256_fmadd_ps( x0v.v, x0v.v, sum_med_vec0.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec0.v = _mm256_cmp_ps( x0v.v, thres_big_vec.v, _CMP_GT_OQ );

                if ( bli_horizontal_or_sf( mask_vec0.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    y0v.v = _mm256_blendv_ps( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_med_vec0.v );

                    // Fill sum_big vector using scaling.
                    temp.v = _mm256_set1_ps( scale_big );
                    y0v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec0.v );
                    y0v.v = _mm256_mul_ps( x0v.v, y0v.v );
                    sum_big_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_big_vec0.v );
                    temp.v = _mm256_set1_ps( -0.0 );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec0.v = _mm256_cmp_ps( x0v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    y0v.v = _mm256_blendv_ps( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_med_vec0.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        temp.v = _mm256_set1_ps( scale_sml );
                        y0v.v = _mm256_blendv_ps( zerov.v, temp.v, mask_vec0.v );
                        y0v.v = _mm256_mul_ps( x0v.v, y0v.v );
                        sum_sml_vec0.v = _mm256_fmadd_ps( y0v.v, y0v.v, sum_sml_vec0.v );
                        temp.v = _mm256_set1_ps( -0.0 );
                    }
                }
            }
            xt += 4;
        }
        #endif

        sum_sml_vec0.v = _mm256_add_ps( sum_sml_vec0.v, sum_sml_vec1.v );
        sum_sml_vec2.v = _mm256_add_ps( sum_sml_vec2.v, sum_sml_vec3.v );
        sum_sml_vec0.v = _mm256_add_ps( sum_sml_vec0.v, sum_sml_vec2.v ); 
        sum_sml = horizontal_add_sf(sum_sml_vec0.v);

        sum_med_vec0.v = _mm256_add_ps( sum_med_vec0.v, sum_med_vec1.v );
        sum_med_vec2.v = _mm256_add_ps( sum_med_vec2.v, sum_med_vec3.v );
        sum_med_vec0.v = _mm256_add_ps( sum_med_vec0.v, sum_med_vec2.v );
        sum_med = horizontal_add_sf(sum_med_vec0.v);

        sum_big_vec0.v = _mm256_add_ps( sum_big_vec0.v, sum_big_vec1.v );
        sum_big_vec2.v = _mm256_add_ps( sum_big_vec2.v, sum_big_vec3.v );
        sum_big_vec0.v = _mm256_add_ps( sum_big_vec0.v, sum_big_vec2.v );
        sum_big = horizontal_add_sf(sum_big_vec0.v);
    }

    double chi_r, chi_i;
    // Put first the most likely to happen to avoid evaluations on if statements.
    for ( ; i < n; i++)
    {
        // Get real and imaginary component of the vector element.
        bli_csgets(*xt, chi_r, chi_i);
        // Start with accumulating the real component of the vector element.
        abs_chi = bli_fabs( chi_r );
        // If any of the elements is NaN, then return NaN as a result.
        if ( bli_isnan( abs_chi ) )
        {
            *norm = abs_chi;

            AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
            return;
        }
        // Most likely case: medium values, not over/under-flow.
        if ( ( abs_chi <= thres_big ) && ( abs_chi >= thres_sml ) )
        {
            sum_med += abs_chi * abs_chi;
        }
        // Case where there could be an overflow. Scaling is required.
        else if ( abs_chi > thres_big )
        {
            sum_big += ( abs_chi * scale_big ) * ( abs_chi * scale_big );
            isbig = true;
        }
        // Case where there could be an underflow. Scaling is required.
        else if (  ( !isbig ) && ( abs_chi < thres_sml ) )
        {
            sum_sml += ( abs_chi * scale_sml ) * ( abs_chi * scale_sml );
        }
        // Accumulate the imaginary component of the vector element.
        abs_chi = bli_fabs( chi_i );
        // If any of the elements is NaN, then return NaN as a result.
        if ( bli_isnan( abs_chi ) )
        {
            *norm = abs_chi;

            AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
            return;
        }
        // Most likely case: medium values, not over/under-flow.
        if ( ( abs_chi <= thres_big ) && ( abs_chi >= thres_sml ) )
        {
            sum_med += abs_chi * abs_chi;
        }
        // Case where there could be an overflow. Scaling is required.
        else if ( abs_chi > thres_big )
        {
            sum_big += ( abs_chi * scale_big ) * ( abs_chi * scale_big );
            isbig = true;
        }
        // Case where there could be an underflow. Scaling is required.
        else if (  ( !isbig ) && ( abs_chi < thres_sml ) )
        {
            sum_sml += ( abs_chi * scale_sml ) * ( abs_chi * scale_sml );
        }

        xt += incx;
    }
    
    // Combine accumulators.
    if ( isbig )
    {
        // Combine sum_big and sum_med if sum_med > 0.
        if ( sum_med > 0.0f )
        {
            sum_big += ( sum_med * scale_big ) * scale_big;
        }
        scale = 1.0f / scale_big;
        sumsq = sum_big;
    }
    else if ( sum_sml > 0.0f )
    {
        // Combine sum_med and sum_sml if sum_sml>0.
        if ( sum_med > 0.0f )
        {
            sum_med = sqrtf( sum_med );
            sum_sml = sqrtf( sum_sml ) / scale_sml;
            float ymin, ymax;
            if ( sum_sml > sum_med )
            {
                ymin = sum_med;
                ymax = sum_sml;
            }
            else
            {
                ymin = sum_sml;
                ymax = sum_med;
            }
            scale = 1.0f;
            sumsq = ymax * ymax * ( 1.0f + ( ymin / ymax ) * ( ymin / ymax ) );
        }
        else
        {
            scale = 1.0f / scale_sml;
            sumsq = sum_sml;
        }
    }
    else
    {
        // If all values are mid-range:
        scale = 1.0f;
        sumsq = sum_med;
    }

    *norm = scale * sqrtf( sumsq );

    AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );

    return;
}

// Optimized function that computes the Frobenius norm using AVX2 intrinsics.
void bli_dnorm2fv_zen_int_unb_var1
    (
       dim_t    n,
       double*   x, inc_t incx,
       double* norm,
       cntx_t*  cntx
    )
{
    AOCL_DTL_TRACE_ENTRY( AOCL_DTL_LEVEL_TRACE_3 );

    double sumsq = 0;

    double *xt = x;

    // Compute the sum of squares on 3 accumulators to avoid overflow
    // and underflow, depending on the vector element value.
    // Accumulator for small values; using scaling to avoid underflow.
    double sum_sml = 0;
    // Accumulator for medium values; no scaling required.
    double sum_med = 0;
    // Accumulator for big values; using scaling to avoid overflow.
    double sum_big = 0;

    // Constants chosen to minimize roundoff, according to Blue's algorithm.
    const double thres_sml = pow( ( double )FLT_RADIX,    ceil( ( DBL_MIN_EXP - 1 )  * 0.5 ) );
    const double thres_big = pow( ( double )FLT_RADIX,   floor( ( DBL_MAX_EXP - 52)  * 0.5 ) );
    const double scale_sml = pow( ( double )FLT_RADIX, - floor( ( DBL_MIN_EXP - 53 ) * 0.5 ) );
    const double scale_big = pow( ( double )FLT_RADIX,  - ceil( ( DBL_MAX_EXP + 52 ) * 0.5 ) );

    double scale;
    bool isbig = false;

    dim_t i = 0;

    if( incx == 1 )
    {
        // AVX-2 code-section
        // Partial sums used for scaling.
        v4df_t sum_med_vec0, sum_big_vec0, sum_sml_vec0;
        v4df_t sum_med_vec1, sum_big_vec1, sum_sml_vec1;

        // Vectors used for comparisons and getting absolute values.
        v4df_t thres_sml_vec, thres_big_vec, scale_sml_vec, scale_big_vec;
        v4df_t temp, zerov;
        
        sum_med_vec0.v = _mm256_setzero_pd();
        sum_big_vec0.v = _mm256_setzero_pd();
        sum_sml_vec0.v = _mm256_setzero_pd();
        sum_med_vec1.v = _mm256_setzero_pd();
        sum_big_vec1.v = _mm256_setzero_pd();
        sum_sml_vec1.v = _mm256_setzero_pd();

        // Pre-broadcasting the thresholds and scale factors before entering the loops
        thres_sml_vec.v = _mm256_broadcast_sd( &thres_sml );
        thres_big_vec.v = _mm256_broadcast_sd( &thres_big );
        scale_sml_vec.v = _mm256_broadcast_sd( &scale_sml );
        scale_big_vec.v = _mm256_broadcast_sd( &scale_big );

        // This is used to convert the values in a vector to their absolute value
        temp.v = _mm256_set1_pd( -0.0 );

        // Vectors used for loading from memory and setting masks
        v4df_t x0v, x1v, mask_vec0, mask_vec1;

        for ( ; ( i + 8 ) <= n; i = i + 8 )
        {
            x0v.v = _mm256_loadu_pd( xt );
            x1v.v = _mm256_loadu_pd( xt + 4 );

            // Check if any of the values is a NaN and if so, return.
            mask_vec0.v = _mm256_cmp_pd( x0v.v, x0v.v, _CMP_UNORD_Q );
            mask_vec1.v = _mm256_cmp_pd( x1v.v, x1v.v, _CMP_UNORD_Q );

            // Checking for the presence of at least one NaN
            if ( bli_horizontal_or_df( mask_vec0.v ) || bli_horizontal_or_df( mask_vec1.v ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Getting the abs of the vector elements.
            x0v.v = _mm256_andnot_pd( temp.v, x0v.v );
            x1v.v = _mm256_andnot_pd( temp.v, x1v.v );

            // Mask vectors which indicate whether
            // xi <= thres_sml or xi >= thres_big.
            mask_vec0.v = CMP256_df( x0v.v, thres_sml_vec.v, thres_big_vec.v );
            mask_vec1.v = CMP256_df( x1v.v, thres_sml_vec.v, thres_big_vec.v );

            if ( !bli_horizontal_or_df( mask_vec0.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec0.v = _mm256_fmadd_pd( x0v.v, x0v.v, sum_med_vec0.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec0.v = _mm256_cmp_pd( x0v.v, thres_big_vec.v, _CMP_GT_OQ );
                zerov.v = _mm256_setzero_pd();

                if ( bli_horizontal_or_df( mask_vec0.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec0.v );

                    // Fill sum_big vector using scaling.
                    zerov.v = _mm256_setzero_pd();
                    zerov.v = _mm256_blendv_pd( zerov.v, scale_big_vec.v, mask_vec0.v );
                    zerov.v = _mm256_mul_pd( x0v.v, zerov.v );
                    sum_big_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_big_vec0.v );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec0.v = _mm256_cmp_pd( x0v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec0.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        zerov.v = _mm256_setzero_pd();
                        zerov.v = _mm256_blendv_pd( zerov.v, scale_sml_vec.v, mask_vec0.v );
                        zerov.v = _mm256_mul_pd( x0v.v, zerov.v );
                        sum_sml_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_sml_vec0.v );
                    }
                }
            }

            if ( !bli_horizontal_or_df( mask_vec1.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec1.v = _mm256_fmadd_pd( x1v.v, x1v.v, sum_med_vec1.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec1.v = _mm256_cmp_pd( x1v.v, thres_big_vec.v, _CMP_GT_OQ );

                zerov.v = _mm256_setzero_pd();

                if ( bli_horizontal_or_df( mask_vec1.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec1.v );

                    // Fill sum_big vector using scaling.
                    zerov.v = _mm256_setzero_pd();
                    zerov.v = _mm256_blendv_pd( zerov.v, scale_big_vec.v, mask_vec1.v ); 
                    zerov.v = _mm256_mul_pd( x1v.v, zerov.v );
                    sum_big_vec1.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_big_vec1.v );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec1.v = _mm256_cmp_pd( x1v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec1.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        zerov.v = _mm256_setzero_pd();
                        zerov.v = _mm256_blendv_pd( zerov.v, scale_sml_vec.v, mask_vec1.v );
                        zerov.v = _mm256_mul_pd( x1v.v, zerov.v );
                        sum_sml_vec1.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_sml_vec1.v );
                    }
                }
            }

            xt += 8;
        }

        for ( ; ( i + 4 ) <= n; i = i + 4 )
        {
            x0v.v = _mm256_loadu_pd( xt );

            // Getting the abs of the vector elements.
            x0v.v = _mm256_andnot_pd( temp.v, x0v.v );

            // Check if any of the values is a NaN and if so, return.
            mask_vec0.v = _mm256_cmp_pd( x0v.v, x0v.v, _CMP_UNORD_Q );

            if ( bli_horizontal_or_df( mask_vec0.v ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Mask vectors which indicate whether
            // xi<=thres_sml or xi>=thres_big.
            mask_vec0.v = CMP256_df( x0v.v, thres_sml_vec.v, thres_big_vec.v );

            if ( !bli_horizontal_or_df( mask_vec0.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec0.v = _mm256_fmadd_pd( x0v.v, x0v.v, sum_med_vec0.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec0.v = _mm256_cmp_pd( x0v.v, thres_big_vec.v, _CMP_GT_OQ );
                zerov.v = _mm256_setzero_pd();

                if ( bli_horizontal_or_df( mask_vec0.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec0.v );

                    // Fill sum_big vector using scaling.
                    zerov.v = _mm256_setzero_pd();
                    zerov.v = _mm256_blendv_pd( zerov.v, scale_big_vec.v, mask_vec0.v ); 
                    zerov.v = _mm256_mul_pd( x0v.v, zerov.v );
                    sum_big_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_big_vec0.v );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec0.v = _mm256_cmp_pd( x0v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec0.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        zerov.v = _mm256_setzero_pd();
                        zerov.v = _mm256_blendv_pd( zerov.v, scale_sml_vec.v, mask_vec0.v );
                        zerov.v = _mm256_mul_pd( x0v.v, zerov.v );
                        sum_sml_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_sml_vec0.v );
                    }
                }
            }
            xt += 4;
        }

        sum_sml_vec0.v = _mm256_add_pd( sum_sml_vec0.v, sum_sml_vec1.v );
        sum_med_vec0.v = _mm256_add_pd( sum_med_vec0.v, sum_med_vec1.v );
        sum_big_vec0.v = _mm256_add_pd( sum_big_vec0.v, sum_big_vec1.v );

        sum_sml += sum_sml_vec0.v[0] + sum_sml_vec0.v[1]
                + sum_sml_vec0.v[2] + sum_sml_vec0.v[3];
        sum_med += sum_med_vec0.v[0] + sum_med_vec0.v[1]
                + sum_med_vec0.v[2] + sum_med_vec0.v[3];
        sum_big += sum_big_vec0.v[0] + sum_big_vec0.v[1]
                + sum_big_vec0.v[2] + sum_big_vec0.v[3];
    }

    // Dealing with fringe cases
    double abs_chi;
    for( ; i < n; i += 1 )
    {
        abs_chi = bli_fabs( *xt );
        // Any thread encountering a NAN sets the sum_med accumulator to NAN
        if ( bli_isnan( abs_chi ) )
        {
            *norm = NAN;

            AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
            return;
        }
        // Most likely case: medium values, not over/under-flow.
        else if ( ( abs_chi <= thres_big ) && ( abs_chi >= thres_sml ) )
        {
            sum_med += abs_chi * abs_chi;
        }
        // Case where there could be an overflow. Scaling is required.
        else if ( abs_chi > thres_big )
        {
            sum_big += ( abs_chi * scale_big ) * ( abs_chi * scale_big );
            isbig = true;
        }
        // Case where there could be an underflow. Scaling is required.
        else if (  ( !isbig ) && ( abs_chi < thres_sml ) )
        {
            sum_sml += ( abs_chi * scale_sml ) * ( abs_chi * scale_sml );
        }

        xt += incx;
    }

    // Combine accumulators.
    if ( isbig )
    {
        // Combine sum_big and sum_med if sum_med > 0.
        if ( sum_med > 0.0 )
        {
            sum_big += ( sum_med * scale_big ) * scale_big;
        }
        scale = 1.0 / scale_big;
        sumsq = sum_big;
    }

    else if ( sum_sml > 0.0 )
    {
        // Combine sum_med and sum_sml if sum_sml>0.
        if ( sum_med > 0.0 )
        {
            sum_med = sqrt( sum_med );
            sum_sml = sqrt( sum_sml ) / scale_sml;
            double ymin, ymax;
            if ( sum_sml > sum_med )
            {
                ymin = sum_med;
                ymax = sum_sml;
            }
            else
            {
                ymin = sum_sml;
                ymax = sum_med;
            }
            scale = 1.0;
            sumsq = ymax * ymax * ( 1.0 + ( ymin / ymax ) * ( ymin / ymax ) );
        }
        else
        {
            scale = 1.0 / scale_sml;
            sumsq = sum_sml;
        }
    }
    else
    {
        // If all values are mid-range:
        scale = 1.0;
        sumsq = sum_med;
    }

    *norm = scale * sqrt( sumsq );

    AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );

    return;
}

// Optimized function that computes the Frobenius norm using AVX2 intrinsics.
void bli_dznorm2fv_zen_int_unb_var1
    (
       dim_t    n,
       dcomplex*   x, inc_t incx,
       double* norm,
       cntx_t*  cntx
    )
{
    AOCL_DTL_TRACE_ENTRY( AOCL_DTL_LEVEL_TRACE_3 );

    double sumsq = 0;

    dcomplex *xt = x;

    // Compute the sum of squares on 3 accumulators to avoid overflow
    // and underflow, depending on the vector element value.
    // Accumulator for small values; using scaling to avoid underflow.
    double sum_sml = 0;
    // Accumulator for medium values; no scaling required.
    double sum_med = 0;
    // Accumulator for big values; using scaling to avoid overflow.
    double sum_big = 0;

    // Constants chosen to minimize roundoff, according to Blue's algorithm.
    const double thres_sml = pow( ( double )FLT_RADIX,    ceil( ( DBL_MIN_EXP - 1 )  * 0.5 ) );
    const double thres_big = pow( ( double )FLT_RADIX,   floor( ( DBL_MAX_EXP - 52)  * 0.5 ) );
    const double scale_sml = pow( ( double )FLT_RADIX, - floor( ( DBL_MIN_EXP - 53 ) * 0.5 ) );
    const double scale_big = pow( ( double )FLT_RADIX,  - ceil( ( DBL_MAX_EXP + 52 ) * 0.5 ) );

    double scale;
    bool isbig = false;

    dim_t i = 0;

    if ( incx == 1 )
    {
        // Partial sums used for scaling.
        v4df_t sum_med_vec0, sum_big_vec0, sum_sml_vec0;
        v4df_t sum_med_vec1, sum_big_vec1, sum_sml_vec1;

        // Vectors used for comparisons and getting absolute values.
        v4df_t thres_sml_vec, thres_big_vec, scale_sml_vec, scale_big_vec;
        v4df_t temp, zerov;
        
        sum_med_vec0.v = _mm256_setzero_pd();
        sum_big_vec0.v = _mm256_setzero_pd();
        sum_sml_vec0.v = _mm256_setzero_pd();
        sum_med_vec1.v = _mm256_setzero_pd();
        sum_big_vec1.v = _mm256_setzero_pd();
        sum_sml_vec1.v = _mm256_setzero_pd();

        // Pre-broadcasting the thresholds and scale factors before entering the loops
        thres_sml_vec.v = _mm256_broadcast_sd( &thres_sml );
        thres_big_vec.v = _mm256_broadcast_sd( &thres_big );
        scale_sml_vec.v = _mm256_broadcast_sd( &scale_sml );
        scale_big_vec.v = _mm256_broadcast_sd( &scale_big );

        // This is used to convert the values in a vector to their absolute value
        temp.v = _mm256_set1_pd( -0.0 );

        // Vectors used for loading from memory and setting masks
        v4df_t x0v, x1v, mask_vec0, mask_vec1;

        for ( ; ( i + 4 ) <= n; i += 4 )
        {
            x0v.v = _mm256_loadu_pd( ( const double * )xt );
            x1v.v = _mm256_loadu_pd( ( const double * )( xt + 2 ) );

            // Check if any of the values is a NaN and if so, return.
            mask_vec0.v = _mm256_cmp_pd( x0v.v, x0v.v, _CMP_UNORD_Q );
            mask_vec1.v = _mm256_cmp_pd( x1v.v, x1v.v, _CMP_UNORD_Q );

            // Checking for the presence of at least one NaN
            if ( bli_horizontal_or_df( mask_vec0.v ) || bli_horizontal_or_df( mask_vec1.v ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Getting the abs of the vector elements.
            x0v.v = _mm256_andnot_pd( temp.v, x0v.v );
            x1v.v = _mm256_andnot_pd( temp.v, x1v.v );

            // Mask vectors which indicate whether
            // xi <= thres_sml or xi >= thres_big.
            mask_vec0.v = CMP256_df( x0v.v, thres_sml_vec.v, thres_big_vec.v );
            mask_vec1.v = CMP256_df( x1v.v, thres_sml_vec.v, thres_big_vec.v );

            if ( !bli_horizontal_or_df( mask_vec0.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec0.v = _mm256_fmadd_pd( x0v.v, x0v.v, sum_med_vec0.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec0.v = _mm256_cmp_pd( x0v.v, thres_big_vec.v, _CMP_GT_OQ );
                zerov.v = _mm256_setzero_pd();

                if ( bli_horizontal_or_df( mask_vec0.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec0.v );

                    // Fill sum_big vector using scaling.
                    zerov.v = _mm256_setzero_pd();
                    zerov.v = _mm256_blendv_pd( zerov.v, scale_big_vec.v, mask_vec0.v );
                    zerov.v = _mm256_mul_pd( x0v.v, zerov.v );
                    sum_big_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_big_vec0.v );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec0.v = _mm256_cmp_pd( x0v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec0.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        zerov.v = _mm256_setzero_pd();
                        zerov.v = _mm256_blendv_pd( zerov.v, scale_sml_vec.v, mask_vec0.v );
                        zerov.v = _mm256_mul_pd( x0v.v, zerov.v );
                        sum_sml_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_sml_vec0.v );
                    }
                }
            }

            if ( !bli_horizontal_or_df( mask_vec1.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec1.v = _mm256_fmadd_pd( x1v.v, x1v.v, sum_med_vec1.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec1.v = _mm256_cmp_pd( x1v.v, thres_big_vec.v, _CMP_GT_OQ );

                zerov.v = _mm256_setzero_pd();

                if ( bli_horizontal_or_df( mask_vec1.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec1.v );

                    // Fill sum_big vector using scaling.
                    zerov.v = _mm256_setzero_pd();
                    zerov.v = _mm256_blendv_pd( zerov.v, scale_big_vec.v, mask_vec1.v ); 
                    zerov.v = _mm256_mul_pd( x1v.v, zerov.v );
                    sum_big_vec1.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_big_vec1.v );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec1.v = _mm256_cmp_pd( x1v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x1v.v, zerov.v, mask_vec1.v );
                    sum_med_vec1.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec1.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        zerov.v = _mm256_setzero_pd();
                        zerov.v = _mm256_blendv_pd( zerov.v, scale_sml_vec.v, mask_vec1.v );
                        zerov.v = _mm256_mul_pd( x1v.v, zerov.v );
                        sum_sml_vec1.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_sml_vec1.v );
                    }
                }
            }

            xt += 4;
        }

        for ( ; ( i + 2 ) <= n; i += 2 )
        {
            x0v.v = _mm256_loadu_pd( ( const double * )xt );

            // Getting the abs of the vector elements.
            x0v.v = _mm256_andnot_pd( temp.v, x0v.v );

            // Check if any of the values is a NaN and if so, return.
            mask_vec0.v = _mm256_cmp_pd( x0v.v, x0v.v, _CMP_UNORD_Q );

            if ( bli_horizontal_or_df( mask_vec0.v ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Mask vectors which indicate whether
            // xi<=thres_sml or xi>=thres_big.
            mask_vec0.v = CMP256_df( x0v.v, thres_sml_vec.v, thres_big_vec.v );

            if ( !bli_horizontal_or_df( mask_vec0.v ) )
            {
                // Scaling is not necessary; only medium values.
                sum_med_vec0.v = _mm256_fmadd_pd( x0v.v, x0v.v, sum_med_vec0.v );
            }
            else
            {
                // Mask vector which indicate whether xi > thres_big.
                mask_vec0.v = _mm256_cmp_pd( x0v.v, thres_big_vec.v, _CMP_GT_OQ );
                zerov.v = _mm256_setzero_pd();

                if ( bli_horizontal_or_df( mask_vec0.v ) )
                {
                    isbig = true;

                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec0.v );

                    // Fill sum_big vector using scaling.
                    zerov.v = _mm256_setzero_pd();
                    zerov.v = _mm256_blendv_pd( zerov.v, scale_big_vec.v, mask_vec0.v ); 
                    zerov.v = _mm256_mul_pd( x0v.v, zerov.v );
                    sum_big_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_big_vec0.v );
                }
                else
                {
                    // Mask vector which indicates whether xi > thres_small.
                    mask_vec0.v = _mm256_cmp_pd( x0v.v, thres_sml_vec.v, _CMP_LT_OQ );
                    // Fill sum_med vector without scaling.
                    zerov.v = _mm256_blendv_pd( x0v.v, zerov.v, mask_vec0.v );
                    sum_med_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_med_vec0.v );

                    // Accumulate small values only if there have not been any big values so far.
                    if ( !isbig )
                    {
                        // Fill sum_sml vector using scaling.
                        zerov.v = _mm256_setzero_pd();
                        zerov.v = _mm256_blendv_pd( zerov.v, scale_sml_vec.v, mask_vec0.v );
                        zerov.v = _mm256_mul_pd( x0v.v, zerov.v );
                        sum_sml_vec0.v = _mm256_fmadd_pd( zerov.v, zerov.v, sum_sml_vec0.v );
                    }
                }
            }
            xt += 2;
        }

        sum_sml_vec0.v = _mm256_add_pd( sum_sml_vec0.v, sum_sml_vec1.v );
        sum_med_vec0.v = _mm256_add_pd( sum_med_vec0.v, sum_med_vec1.v );
        sum_big_vec0.v = _mm256_add_pd( sum_big_vec0.v, sum_big_vec1.v );

        sum_sml += sum_sml_vec0.v[0] + sum_sml_vec0.v[1]
                + sum_sml_vec0.v[2] + sum_sml_vec0.v[3];
        sum_med += sum_med_vec0.v[0] + sum_med_vec0.v[1]
                + sum_med_vec0.v[2] + sum_med_vec0.v[3];
        sum_big += sum_big_vec0.v[0] + sum_big_vec0.v[1]
                + sum_big_vec0.v[2] + sum_big_vec0.v[3];
    }

    // Scalar loop to handle the fringe cases
    double chi_r, chi_i;
    double abs_chi;
    for ( ; i < n; i++)
    {
        // Get real and imaginary component of the vector element.
        bli_zdgets(*xt, chi_r, chi_i);

        // Start with accumulating the real component of the vector element.
        abs_chi = bli_fabs( chi_r );
        // If any of the elements is NaN, then return NaN as a result.
        if ( bli_isnan( abs_chi ) )
        {
            *norm = abs_chi;

            AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
            return;
        }
        // Most likely case: medium values, not over/under-flow.
        if ( ( abs_chi <= thres_big ) && ( abs_chi >= thres_sml ) )
        {
            sum_med += abs_chi * abs_chi;
        }
        // Case where there could be an overflow. Scaling is required.
        else if ( abs_chi > thres_big )
        {
            sum_big += ( abs_chi * scale_big ) * ( abs_chi * scale_big );
            isbig = true;
        }
        // Case where there could be an underflow. Scaling is required.
        else if ( ( !isbig ) && ( abs_chi < thres_sml ) )
        {
            sum_sml += ( abs_chi * scale_sml ) * ( abs_chi * scale_sml );
        }

        // Accumulate the imaginary component of the vector element.
        abs_chi = bli_fabs( chi_i );
        // If any of the elements is NaN, then return NaN as a result.
        if ( bli_isnan( abs_chi ) )
        {
            *norm = abs_chi;

            AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
            return;
        }
        // Most likely case: medium values, not over/under-flow.
        if ( ( abs_chi <= thres_big ) && ( abs_chi >= thres_sml ) )
        {
            sum_med += abs_chi * abs_chi;
        }
        // Case where there could be an overflow. Scaling is required.
        else if ( abs_chi > thres_big )
        {
            sum_big += ( abs_chi * scale_big ) * ( abs_chi * scale_big );
            isbig = true;
        }
        // Case where there could be an underflow. Scaling is required.
        else if ( ( !isbig ) && ( abs_chi < thres_sml ) )
        {
            sum_sml += ( abs_chi * scale_sml ) * ( abs_chi * scale_sml );
        }

        xt += incx;
    }

    // Combine accumulators.
    if ( isbig )
    {
        // Combine sum_big and sum_med if sum_med > 0.
        if ( sum_med > 0.0 )
        {
            sum_big += ( sum_med * scale_big ) * scale_big;
        }
        scale = 1.0 / scale_big;
        sumsq = sum_big;
    }

    else if ( sum_sml > 0.0 )
    {
        // Combine sum_med and sum_sml if sum_sml>0.
        if ( sum_med > 0.0 )
        {
            sum_med = sqrt( sum_med );
            sum_sml = sqrt( sum_sml ) / scale_sml;
            double ymin, ymax;
            if ( sum_sml > sum_med )
            {
                ymin = sum_med;
                ymax = sum_sml;
            }
            else
            {
                ymin = sum_sml;
                ymax = sum_med;
            }
            scale = 1.0;
            sumsq = ymax * ymax * ( 1.0 + ( ymin / ymax ) * ( ymin / ymax ) );
        }
        else
        {
            scale = 1.0 / scale_sml;
            sumsq = sum_sml;
        }
    }

    else
    {
        // If all values are mid-range:
        scale = 1.0;
        sumsq = sum_med;
    }

    *norm = scale * sqrt( sumsq );

    AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );

    return;
}
