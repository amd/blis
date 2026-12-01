/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2024 - 2026, Advanced Micro Devices, Inc. All rights reserved.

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
// One 512-bit AVX register holds 8 DP elements. 
typedef union
{
    __m512d v;
    double  d[8] __attribute__( ( aligned( 64 ) ) );
} v8df_t;

/*
    Optimized kernel that computes the Frobenius norm using AVX512 intrinsics.
    The kernel takes in the following input parameters :
    *   n    - Size of the vector
    *   x    - Pointer to the vector's memory
    *   incx - Input stride of the vector
    *   norm - Pointer to the result's memory
    *   cntx - Context, set based on the configuration 
*/
void bli_dnorm2fv_zen4_int_unb_var1
    (
       dim_t    n,
       double*   x, inc_t incx,
       double* norm,
       cntx_t*  cntx
    )
{
    AOCL_DTL_TRACE_ENTRY( AOCL_DTL_LEVEL_TRACE_3 );

    // Local variables and pointers used for the computation
    double sumsq = 0;

    // Local pointer alias to the input vector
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
    const double thresh_sml = pow( ( double )FLT_RADIX,    ceil( ( DBL_MIN_EXP - 1 )  * 0.5 ) );
    const double thresh_big = pow( ( double )FLT_RADIX,   floor( ( DBL_MAX_EXP - 52)  * 0.5 ) );
    const double scale_sml = pow( ( double )FLT_RADIX, - floor( ( DBL_MIN_EXP - 53 ) * 0.5 ) );
    const double scale_big = pow( ( double )FLT_RADIX,  - ceil( ( DBL_MAX_EXP + 52 ) * 0.5 ) );

    // Scaling factor to be set and used in the final accumulation
    double scale;

    // Boolean to check if any value > thresh_big has been encountered
    bool isbig = false;

    // Iterator
    dim_t i = 0;

    // In case of unit-strided input
    if( incx == 1 )
    {
        // AVX-512 code-section
        // Declaring registers for loading, accumulation, thresholds and scale factors
        v8df_t x_vec[4], sum_sml_vec[4], sum_med_vec[4], sum_big_vec[4], temp[4];
        v8df_t thresh_sml_vec, thresh_big_vec, scale_sml_vec, scale_big_vec;
        v8df_t zero_reg;

        // Masks to be used in computation
        __mmask8 k_mask[8];

        // Containers to hold the results of operations on mask registers
        // Bitwise operations on 8-bit mask registers would return an
        // unsigned char as its result(0 or 1)
        unsigned char truth_val[4];

        // Setting the thresholds and scaling factors
        thresh_sml_vec.v = _mm512_set1_pd( thresh_sml );
        thresh_big_vec.v = _mm512_set1_pd( thresh_big );
        scale_sml_vec.v = _mm512_set1_pd( scale_sml );
        scale_big_vec.v = _mm512_set1_pd( scale_big );

        // Resetting the accumulators
        sum_sml_vec[0].v = _mm512_setzero_pd();
        sum_sml_vec[1].v = _mm512_setzero_pd();
        sum_sml_vec[2].v = _mm512_setzero_pd();
        sum_sml_vec[3].v = _mm512_setzero_pd();

        sum_med_vec[0].v = _mm512_setzero_pd();
        sum_med_vec[1].v = _mm512_setzero_pd();
        sum_med_vec[2].v = _mm512_setzero_pd();
        sum_med_vec[3].v = _mm512_setzero_pd();

        sum_big_vec[0].v = _mm512_setzero_pd();
        sum_big_vec[1].v = _mm512_setzero_pd();
        sum_big_vec[2].v = _mm512_setzero_pd();
        sum_big_vec[3].v = _mm512_setzero_pd();

        zero_reg.v = _mm512_setzero_pd();

        // Computing in blocks of 32
        for ( ; ( i + 32 ) <= n; i = i + 32 )
        {
            // Set temp[0..3] to zero
            temp[0].v = _mm512_setzero_pd();
            temp[1].v = _mm512_setzero_pd();
            temp[2].v = _mm512_setzero_pd();
            temp[3].v = _mm512_setzero_pd();

            // Loading the vectors
            x_vec[0].v = _mm512_loadu_pd( xt );
            x_vec[1].v = _mm512_loadu_pd( xt + 8 );
            x_vec[2].v = _mm512_loadu_pd( xt + 16 );
            x_vec[3].v = _mm512_loadu_pd( xt + 24 );

            // Comparing to check for NaN
            // Bits in the mask are set if NaN is encountered
            k_mask[0] = _mm512_cmp_pd_mask( x_vec[0].v, x_vec[0].v, _CMP_UNORD_Q );
            k_mask[1] = _mm512_cmp_pd_mask( x_vec[1].v, x_vec[1].v, _CMP_UNORD_Q );
            k_mask[2] = _mm512_cmp_pd_mask( x_vec[2].v, x_vec[2].v, _CMP_UNORD_Q );
            k_mask[3] = _mm512_cmp_pd_mask( x_vec[3].v, x_vec[3].v, _CMP_UNORD_Q );

            // Checking if any bit in the masks are set
            // The truth_val is set to 0 if any bit in the mask is 1
            // Thus, truth_val[0] = 0 if x_vec[0].v or x_vec[1].v has NaN
            //       truth_val[1] = 0 if x_vec[2].v or x_vec[3].v has NaN
            truth_val[0] = _kortestz_mask8_u8( k_mask[0], k_mask[1] );
            truth_val[1] = _kortestz_mask8_u8( k_mask[2], k_mask[3] );

            // Set norm to NaN and return early, if either truth_val[0] or truth_val[1] is set to 0
            if( !( truth_val[0] && truth_val[1] ) )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Getting the absolute values of elements in the vectors
            x_vec[0].v = _mm512_abs_pd( x_vec[0].v );
            x_vec[1].v = _mm512_abs_pd( x_vec[1].v );
            x_vec[2].v = _mm512_abs_pd( x_vec[2].v );
            x_vec[3].v = _mm512_abs_pd( x_vec[3].v );

            // Setting the masks by comparing with thresh_sml_vec.v
            // That is, k_mask[0][i] = 1 if x_vec[0].v[i] > thresh_sml_vec.v
            //          k_mask[1][i] = 1 if x_vec[1].v[i] > thresh_sml_vec.v
            //          k_mask[2][i] = 1 if x_vec[2].v[i] > thresh_sml_vec.v
            //          k_mask[3][i] = 1 if x_vec[3].v[i] > thresh_sml_vec.v
            k_mask[0] = _mm512_cmp_pd_mask( x_vec[0].v, thresh_sml_vec.v, _CMP_GT_OS );
            k_mask[1] = _mm512_cmp_pd_mask( x_vec[1].v, thresh_sml_vec.v, _CMP_GT_OS );
            k_mask[2] = _mm512_cmp_pd_mask( x_vec[2].v, thresh_sml_vec.v, _CMP_GT_OS );
            k_mask[3] = _mm512_cmp_pd_mask( x_vec[3].v, thresh_sml_vec.v, _CMP_GT_OS );

            // Setting the masks by comparing with thresh_big_vec.v
            // That is, k_mask[4][i] = 1 if x_vec[0].v[i] < thresh_big_vec.v
            //          k_mask[5][i] = 1 if x_vec[1].v[i] < thresh_big_vec.v
            //          k_mask[6][i] = 1 if x_vec[2].v[i] < thresh_big_vec.v
            //          k_mask[7][i] = 1 if x_vec[3].v[i] < thresh_big_vec.v
            k_mask[4] = _mm512_cmp_pd_mask( x_vec[0].v, thresh_big_vec.v, _CMP_LT_OS );
            k_mask[5] = _mm512_cmp_pd_mask( x_vec[1].v, thresh_big_vec.v, _CMP_LT_OS );
            k_mask[6] = _mm512_cmp_pd_mask( x_vec[2].v, thresh_big_vec.v, _CMP_LT_OS );
            k_mask[7] = _mm512_cmp_pd_mask( x_vec[3].v, thresh_big_vec.v, _CMP_LT_OS );

            // Setting the masks to filter only the elements within the thresholds
            // k_mask[0 ... 3] contain masks for elements > thresh_sml
            // k_mask[4 ... 7] contain masks for elements < thresh_big
            // Thus, AND operation on these would give elements within these thresholds
            k_mask[4] = _kand_mask8( k_mask[0], k_mask[4] );
            k_mask[5] = _kand_mask8( k_mask[1], k_mask[5] );
            k_mask[6] = _kand_mask8( k_mask[2], k_mask[6] );
            k_mask[7] = _kand_mask8( k_mask[3], k_mask[7] );

            // Setting booleans to check for underflow/overflow handling
            // In case of having values outside threshold, the associated
            // bit in k_mask[4 ... 7] is 0.
            // Thus, truth_val[0] = 0 if x_vec[0].v has elements outside thresholds
            //       truth_val[1] = 0 if x_vec[1].v has elements outside thresholds
            //       truth_val[2] = 0 if x_vec[2].v has elements outside thresholds
            //       truth_val[3] = 0 if x_vec[3].v has elements outside thresholds
            truth_val[0] = _kortestc_mask8_u8( k_mask[4], k_mask[4] );
            truth_val[1] = _kortestc_mask8_u8( k_mask[5], k_mask[5] );
            truth_val[2] = _kortestc_mask8_u8( k_mask[6], k_mask[6] );
            truth_val[3] = _kortestc_mask8_u8( k_mask[7], k_mask[7] );

            // Computing using masked fmadds, that carries over values from
            // accumulator register if the mask bit is 0
            sum_med_vec[0].v = _mm512_mask3_fmadd_pd( x_vec[0].v, x_vec[0].v, sum_med_vec[0].v, k_mask[4] );
            sum_med_vec[1].v = _mm512_mask3_fmadd_pd( x_vec[1].v, x_vec[1].v, sum_med_vec[1].v, k_mask[5] );
            sum_med_vec[2].v = _mm512_mask3_fmadd_pd( x_vec[2].v, x_vec[2].v, sum_med_vec[2].v, k_mask[6] );
            sum_med_vec[3].v = _mm512_mask3_fmadd_pd( x_vec[3].v, x_vec[3].v, sum_med_vec[3].v, k_mask[7] );

            // In case of having elements outside the threshold
            if( !( truth_val[0] && truth_val[1] && truth_val[2] && truth_val[3] ) )
            {
                // Acquiring the masks for numbers greater than thresh_big
                // k_mask[4 ... 7] contain masks for elements within the thresholds
                // k_mask[0 ... 3] contain masks for elements > thresh_sml. This would
                // include both elements < thresh_big and >= thresh_big
                // XOR on these will produce masks for elements >= thresh_big
                // That is, k_mask[4][i] = 1 if x_vec[0].v[i] >= thresh_big_vec.v
                //          k_mask[5][i] = 1 if x_vec[1].v[i] >= thresh_big_vec.v
                //          k_mask[6][i] = 1 if x_vec[2].v[i] >= thresh_big_vec.v
                //          k_mask[7][i] = 1 if x_vec[3].v[i] >= thresh_big_vec.v
                k_mask[4] = _kxor_mask8( k_mask[0], k_mask[4] );
                k_mask[5] = _kxor_mask8( k_mask[1], k_mask[5] );
                k_mask[6] = _kxor_mask8( k_mask[2], k_mask[6] );
                k_mask[7] = _kxor_mask8( k_mask[3], k_mask[7] );

                // Inverting k_mask[0 ... 3], to obtain masks for elements <= thresh_sml
                // That is, k_mask[0][i] = 1 if x_vec[0].v[i] <= thresh_sml_vec.v
                //          k_mask[1][i] = 1 if x_vec[1].v[i] <= thresh_sml_vec.v
                //          k_mask[2][i] = 1 if x_vec[2].v[i] <= thresh_sml_vec.v
                //          k_mask[3][i] = 1 if x_vec[3].v[i] <= thresh_sml_vec.v
                k_mask[0] = _knot_mask8( k_mask[0] );
                k_mask[1] = _knot_mask8( k_mask[1] );
                k_mask[2] = _knot_mask8( k_mask[2] );
                k_mask[3] = _knot_mask8( k_mask[3] );

                // Checking whether we have values greater than thresh_big
                // The truth_val is set to 0 if any bit in the mask is 1
                // Thus, truth_val[2] = 0 if x_vec[0].v or x_vec[1].v has elements >= thresh_big_vec.v
                //       truth_val[3] = 0 if x_vec[2].v or x_vec[3].v has elements >= thresh_big_vec.v
                truth_val[2] = _kortestz_mask8_u8( k_mask[4], k_mask[5] );
                truth_val[3] = _kortestz_mask8_u8( k_mask[6], k_mask[7] );

                // In case of having values greater than thresh_big
                if( !( truth_val[2] && truth_val[3] ) )
                {
                    // Set isbig to true
                    isbig = true;

                    // Computing by breaking it into masked muls and fmadds
                    // This computation involves only the elements that
                    // are greater than thresh_big

                    // Scale the required elements in x_vec[0..3] by scale_smal
                    temp[0].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[4], scale_big_vec.v, x_vec[0].v );
                    temp[1].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[5], scale_big_vec.v, x_vec[1].v );
                    temp[2].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[6], scale_big_vec.v, x_vec[2].v );
                    temp[3].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[7], scale_big_vec.v, x_vec[3].v );

                    // Square and add the elements to the accumulators
                    sum_big_vec[0].v = _mm512_fmadd_pd( temp[0].v, temp[0].v, sum_big_vec[0].v );
                    sum_big_vec[1].v = _mm512_fmadd_pd( temp[1].v, temp[1].v, sum_big_vec[1].v );
                    sum_big_vec[2].v = _mm512_fmadd_pd( temp[2].v, temp[2].v, sum_big_vec[2].v );
                    sum_big_vec[3].v = _mm512_fmadd_pd( temp[3].v, temp[3].v, sum_big_vec[3].v );
                }
                else if( !isbig )
                {
                    // Computing by breaking it into muls and adds
                    // This computation involves only the elements that
                    // are lesser than thresh_sml, if needed

                    // Scale the required elements in x_vec[0..3] by scale_smal
                    temp[0].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[0], scale_sml_vec.v, x_vec[0].v );
                    temp[1].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[1], scale_sml_vec.v, x_vec[1].v );
                    temp[2].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[2], scale_sml_vec.v, x_vec[2].v );
                    temp[3].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[3], scale_sml_vec.v, x_vec[3].v );

                    // Square and add the elements to the accumulators
                    sum_sml_vec[0].v = _mm512_fmadd_pd( temp[0].v, temp[0].v, sum_sml_vec[0].v );
                    sum_sml_vec[1].v = _mm512_fmadd_pd( temp[1].v, temp[1].v, sum_sml_vec[1].v );
                    sum_sml_vec[2].v = _mm512_fmadd_pd( temp[2].v, temp[2].v, sum_sml_vec[2].v );
                    sum_sml_vec[3].v = _mm512_fmadd_pd( temp[3].v, temp[3].v, sum_sml_vec[3].v );
                }
            }

            // Updating the pointer for the next iteration
            xt += 32;
        }

        // Computing in blocks of 16
        for ( ; ( i + 16 ) <= n; i = i + 16 )
        {
            // Set temp[0..1] to zero
            temp[0].v = _mm512_setzero_pd();
            temp[1].v = _mm512_setzero_pd();

            // Loading the vectors
            x_vec[0].v = _mm512_loadu_pd( xt );
            x_vec[1].v = _mm512_loadu_pd( xt + 8 );

            // Comparing to check for NaN
            // Bits in the mask are set if NaN is encountered
            k_mask[0] = _mm512_cmp_pd_mask( x_vec[0].v, x_vec[0].v, _CMP_UNORD_Q );
            k_mask[1] = _mm512_cmp_pd_mask( x_vec[1].v, x_vec[1].v, _CMP_UNORD_Q );

            // Checking if any bit in the masks are set
            // The truth_val is set to 0 if any bit in the mask is 1
            // Thus, truth_val[0] = 0 if x_vec[0].v or x_vec[1].v has NaN
            truth_val[0] = _kortestz_mask8_u8( k_mask[0], k_mask[1] );

            // Set norm to NaN and return early, if either truth_val[0] or truth_val[1] is set to 0
            if( !truth_val[0] )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Getting the absolute values of elements in the vectors
            x_vec[0].v = _mm512_abs_pd( x_vec[0].v );
            x_vec[1].v = _mm512_abs_pd( x_vec[1].v );

            // Setting the masks by comparing with thresh_sml_vec.v
            // That is, k_mask[0][i] = 1 if x_vec[0].v[i] > thresh_sml_vec.v
            //          k_mask[1][i] = 1 if x_vec[1].v[i] > thresh_sml_vec.v
            k_mask[0] = _mm512_cmp_pd_mask( x_vec[0].v, thresh_sml_vec.v, _CMP_GT_OS );
            k_mask[1] = _mm512_cmp_pd_mask( x_vec[1].v, thresh_sml_vec.v, _CMP_GT_OS );

            // Setting the masks by comparing with thresh_big_vec.v
            // That is, k_mask[4][i] = 1 if x_vec[0].v[i] < thresh_big_vec.v
            //          k_mask[5][i] = 1 if x_vec[1].v[i] < thresh_big_vec.v
            k_mask[4] = _mm512_cmp_pd_mask( x_vec[0].v, thresh_big_vec.v, _CMP_LT_OS );
            k_mask[5] = _mm512_cmp_pd_mask( x_vec[1].v, thresh_big_vec.v, _CMP_LT_OS );

            // Setting the masks to filter only the elements within the thresholds
            // k_mask[0 ... 1] contain masks for elements > thresh_sml
            // k_mask[4 ... 5] contain masks for elements < thresh_big
            // Thus, AND operation on these would give elements within these thresholds
            k_mask[4] = _kand_mask8( k_mask[0], k_mask[4] );
            k_mask[5] = _kand_mask8( k_mask[1], k_mask[5] );

            // Setting booleans to check for underflow/overflow handling
            // In case of having values outside threshold, the associated
            // bit in k_mask[4 ... 7] is 0.
            // Thus, truth_val[0] = 0 if x_vec[0].v has elements outside thresholds
            //       truth_val[1] = 0 if x_vec[1].v has elements outside thresholds
            truth_val[0] = _kortestc_mask8_u8( k_mask[4], k_mask[4] );
            truth_val[1] = _kortestc_mask8_u8( k_mask[5], k_mask[5] );

            // Computing using masked fmadds, that carries over values from
            // accumulator register if the mask bit is 0
            sum_med_vec[0].v = _mm512_mask3_fmadd_pd( x_vec[0].v, x_vec[0].v, sum_med_vec[0].v, k_mask[4] );
            sum_med_vec[1].v = _mm512_mask3_fmadd_pd( x_vec[1].v, x_vec[1].v, sum_med_vec[1].v, k_mask[5] );

            // In case of having elements outside the threshold
            if( !( truth_val[0] && truth_val[1] ) )
            {
                // Acquiring the masks for numbers greater than thresh_big
                // k_mask[4 ... 5] contain masks for elements within the thresholds
                // k_mask[0 ... 1] contain masks for elements > thresh_sml. This would
                // include both elements < thresh_big and >= thresh_big
                // XOR on these will produce masks for elements >= thresh_big
                // That is, k_mask[4][i] = 1 if x_vec[0].v[i] >= thresh_big_vec.v
                //          k_mask[5][i] = 1 if x_vec[1].v[i] >= thresh_big_vec.v
                k_mask[4] = _kxor_mask8( k_mask[0], k_mask[4] );
                k_mask[5] = _kxor_mask8( k_mask[1], k_mask[5] );

                // Inverting k_mask[0 ... 1], to obtain masks for elements <= thresh_sml
                // That is, k_mask[0][i] = 1 if x_vec[0].v[i] <= thresh_sml_vec.v
                //          k_mask[1][i] = 1 if x_vec[1].v[i] <= thresh_sml_vec.v
                k_mask[0] = _knot_mask8( k_mask[0] );
                k_mask[1] = _knot_mask8( k_mask[1] );

                // Checking whether we have values greater than thresh_big
                // The truth_val is set to 0 if any bit in the mask is 1
                // Thus, truth_val[2] = 0 if x_vec[0].v or x_vec[1].v has elements >= thresh_big_vec.v
                truth_val[2] = _kortestz_mask8_u8( k_mask[4], k_mask[5] );

                // In case of having values greater than thresh_big
                if( !truth_val[2] )
                {
                    // Set isbig to true
                    isbig = true;

                    // Computing by breaking it into masked muls and fmadds
                    // This computation involves only the elements that
                    // are greater than thresh_big

                    // Scale the required elements in x_vec[0..3] by scale_smal
                    temp[0].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[4], scale_big_vec.v, x_vec[0].v );
                    temp[1].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[5], scale_big_vec.v, x_vec[1].v );

                    // Square and add the elements to the accumulators
                    sum_big_vec[0].v = _mm512_fmadd_pd( temp[0].v, temp[0].v, sum_big_vec[0].v );
                    sum_big_vec[1].v = _mm512_fmadd_pd( temp[1].v, temp[1].v, sum_big_vec[1].v );
                }
                else if( !isbig )
                {
                    // Computing by breaking it into muls and adds
                    // This computation involves only the elements that
                    // are lesser than thresh_sml, if needed

                    // Scale the required elements in x_vec[0..3] by scale_smal
                    temp[0].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[0], scale_sml_vec.v, x_vec[0].v );
                    temp[1].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[1], scale_sml_vec.v, x_vec[1].v );

                    // Square and add the elements to the accumulators
                    sum_sml_vec[0].v = _mm512_fmadd_pd( temp[0].v, temp[0].v, sum_sml_vec[0].v );
                    sum_sml_vec[1].v = _mm512_fmadd_pd( temp[1].v, temp[1].v, sum_sml_vec[1].v );
                }
            }

            // Updating the pointer for the next iteration
            xt += 16;
        }
        for ( ; ( i + 8 ) <= n; i = i + 8 )
        {
            // Set temp[0].v to zero
            temp[0].v = _mm512_setzero_pd();

            // Loading the vectors
            x_vec[0].v = _mm512_loadu_pd( xt );

            // Comparing to check for NaN
            // Bits in the mask are set if NaN is encountered
            k_mask[0] = _mm512_cmp_pd_mask( x_vec[0].v, x_vec[0].v, _CMP_UNORD_Q );

            // Checking if any bit in the masks are set
            // The truth_val is set to 0 if any bit in the mask is 1
            // Thus, truth_val[0] = 0 if x_vec[0].v or x_vec[1].v has NaN
            truth_val[0] = _kortestz_mask8_u8( k_mask[0], k_mask[0] );

            // Set norm to NaN and return early, if either truth_val[0] or truth_val[1] is set to 0
            if( !truth_val[0] )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Getting the absolute values of elements in the vectors
            x_vec[0].v = _mm512_abs_pd( x_vec[0].v );

            // Setting the masks by comparing with thresh_sml_vec.v
            // That is, k_mask[0][i] = 1 if x_vec[0].v[i] > thresh_sml_vec.v
            k_mask[0] = _mm512_cmp_pd_mask( x_vec[0].v, thresh_sml_vec.v, _CMP_GT_OS );

            // Setting the masks by comparing with thresh_big_vec.v
            // That is, k_mask[4][i] = 1 if x_vec[0].v[i] < thresh_big_vec.v
            k_mask[4] = _mm512_cmp_pd_mask( x_vec[0].v, thresh_big_vec.v, _CMP_LT_OS );

            // Setting the masks to filter only the elements within the thresholds
            // k_mask[0] contain masks for elements > thresh_sml
            // k_mask[4] contain masks for elements < thresh_big
            // Thus, AND operation on these would give elements within these thresholds
            k_mask[4] = _kand_mask8( k_mask[0], k_mask[4] );

            // Setting booleans to check for underflow/overflow handling
            // In case of having values outside threshold, the associated
            // bit in k_mask[4] is 0.
            // Thus, truth_val[0] = 0 if x_vec[0].v has elements outside thresholds
            truth_val[0] = _kortestc_mask8_u8( k_mask[4], k_mask[4] );

            // Computing using masked fmadds, that carries over values from
            // accumulator register if the mask bit is 0
            sum_med_vec[0].v = _mm512_mask3_fmadd_pd( x_vec[0].v, x_vec[0].v, sum_med_vec[0].v, k_mask[4] );

            // In case of having elements outside the threshold
            if( !truth_val[0] )
            {
                // Acquiring the masks for numbers greater than thresh_big
                // k_mask[4 ... 5] contain masks for elements within the thresholds
                // k_mask[0 ... 1] contain masks for elements > thresh_sml. This would
                // include both elements < thresh_big and >= thresh_big
                // XOR on these will produce masks for elements >= thresh_big
                // That is, k_mask[4][i] = 1 if x_vec[0].v[i] >= thresh_big_vec.v
                //          k_mask[5][i] = 1 if x_vec[1].v[i] >= thresh_big_vec.v
                k_mask[4] = _kxor_mask8( k_mask[0], k_mask[4] );

                // Inverting k_mask[0 ... 1], to obtain masks for elements <= thresh_sml
                // That is, k_mask[0][i] = 1 if x_vec[0].v[i] <= thresh_sml_vec.v
                //          k_mask[1][i] = 1 if x_vec[1].v[i] <= thresh_sml_vec.v
                k_mask[0] = _knot_mask8( k_mask[0] );

                // Checking whether we have values greater than thresh_big
                // The truth_val is set to 0 if any bit in the mask is 1
                // Thus, truth_val[2] = 0 if x_vec[0].v or x_vec[1].v has elements >= thresh_big_vec.v
                truth_val[2] = _kortestz_mask8_u8( k_mask[4], k_mask[4] );

                // In case of having values greater than thresh_big
                if( !truth_val[2] )
                {
                    // Set isbig to true
                    isbig = true;

                    // Computing by breaking it into masked muls and fmadds
                    // This computation involves only the elements that
                    // are greater than thresh_big

                    // Scale the required elements in x_vec[0..3] by scale_smal
                    temp[0].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[4], scale_big_vec.v, x_vec[0].v );

                    // Square and add the elements to the accumulators
                    sum_big_vec[0].v = _mm512_fmadd_pd( temp[0].v, temp[0].v, sum_big_vec[0].v );
                }
                else if( !isbig )
                {
                    // Computing by breaking it into muls and adds
                    // This computation involves only the elements that
                    // are lesser than thresh_sml, if needed

                    // Scale the required elements in x_vec[0..3] by scale_smal
                    temp[0].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[0], scale_sml_vec.v, x_vec[0].v );

                    // Square and add the elements to the accumulators
                    sum_sml_vec[0].v = _mm512_fmadd_pd( temp[0].v, temp[0].v, sum_sml_vec[0].v );
                }
            }

            // Updating the pointer for the next iteration
            xt += 8;
        }
        if( i < n )
        {
            // Set temp[0].v to zero
            temp[0].v = _mm512_setzero_pd();

            // Setting the mask to load
            k_mask[0] = ( 1 << ( n - i ) ) - 1;

            // Loading the vectors
            x_vec[0].v = _mm512_maskz_loadu_pd( k_mask[0], xt );

            // Comparing to check for NaN
            // Bits in the mask are set if NaN is encountered
            k_mask[0] = _mm512_cmp_pd_mask( x_vec[0].v, x_vec[0].v, _CMP_UNORD_Q );

            // Checking if any bit in the masks are set
            // The truth_val is set to 0 if any bit in the mask is 1
            // Thus, truth_val[0] = 0 if x_vec[0].v or x_vec[1].v has NaN
            truth_val[0] = _kortestz_mask8_u8( k_mask[0], k_mask[0] );

            // Set norm to NaN and return early, if either truth_val[0] or truth_val[1] is set to 0
            if( !truth_val[0] )
            {
                *norm = NAN;

                AOCL_DTL_TRACE_EXIT( AOCL_DTL_LEVEL_TRACE_3 );
                return;
            }

            // Getting the absolute values of elements in the vectors
            x_vec[0].v = _mm512_abs_pd( x_vec[0].v );

            // Setting the masks by comparing with thresh_sml_vec.v
            // That is, k_mask[0][i] = 1 if x_vec[0].v[i] > thresh_sml_vec.v
            k_mask[0] = _mm512_cmp_pd_mask( x_vec[0].v, thresh_sml_vec.v, _CMP_GT_OS );

            // Setting the masks by comparing with thresh_big_vec.v
            // That is, k_mask[4][i] = 1 if x_vec[0].v[i] < thresh_big_vec.v
            k_mask[4] = _mm512_cmp_pd_mask( x_vec[0].v, thresh_big_vec.v, _CMP_LT_OS );

            // Setting the masks to filter only the elements within the thresholds
            // k_mask[0] contain masks for elements > thresh_sml
            // k_mask[4] contain masks for elements < thresh_big
            // Thus, AND operation on these would give elements within these thresholds
            k_mask[4] = _kand_mask8( k_mask[0], k_mask[4] );

            // Setting booleans to check for underflow/overflow handling
            // In case of having values outside threshold, the associated
            // bit in k_mask[4] is 0.
            // Thus, truth_val[0] = 0 if x_vec[0].v has elements outside thresholds
            truth_val[0] = _kortestc_mask8_u8( k_mask[4], k_mask[4] );

            // Computing using masked fmadds, that carries over values from
            // accumulator register if the mask bit is 0
            sum_med_vec[0].v = _mm512_mask3_fmadd_pd( x_vec[0].v, x_vec[0].v, sum_med_vec[0].v, k_mask[4] );

            // In case of having elements outside the threshold
            if( !truth_val[0] )
            {
                // Acquiring the masks for numbers greater than thresh_big
                // k_mask[4 ... 5] contain masks for elements within the thresholds
                // k_mask[0 ... 1] contain masks for elements > thresh_sml. This would
                // include both elements < thresh_big and >= thresh_big
                // XOR on these will produce masks for elements >= thresh_big
                // That is, k_mask[4][i] = 1 if x_vec[0].v[i] >= thresh_big_vec.v
                //          k_mask[5][i] = 1 if x_vec[1].v[i] >= thresh_big_vec.v
                k_mask[4] = _kxor_mask8( k_mask[0], k_mask[4] );

                // Inverting k_mask[0 ... 1], to obtain masks for elements <= thresh_sml
                // That is, k_mask[0][i] = 1 if x_vec[0].v[i] <= thresh_sml_vec.v
                //          k_mask[1][i] = 1 if x_vec[1].v[i] <= thresh_sml_vec.v
                k_mask[0] = _knot_mask8( k_mask[0] );

                // Checking whether we have values greater than thresh_big
                // The truth_val is set to 0 if any bit in the mask is 1
                // Thus, truth_val[2] = 0 if x_vec[0].v or x_vec[1].v has elements >= thresh_big_vec.v
                truth_val[2] = _kortestz_mask8_u8( k_mask[4], k_mask[4] );

                // In case of having values greater than thresh_big
                if( !truth_val[2] )
                {
                    // Set isbig to true
                    isbig = true;

                    // Computing by breaking it into masked muls and fmadds
                    // This computation involves only the elements that
                    // are greater than thresh_big

                    // Scale the required elements in x_vec[0..3] by scale_smal
                    temp[0].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[4], scale_big_vec.v, x_vec[0].v );

                    // Square and add the elements to the accumulators
                    sum_big_vec[0].v = _mm512_fmadd_pd( temp[0].v, temp[0].v, sum_big_vec[0].v );
                }
                else if( !isbig )
                {
                    // Computing by breaking it into muls and adds
                    // This computation involves only the elements that
                    // are lesser than thresh_sml, if needed

                    // Scale the required elements in x_vec[0..3] by scale_smal
                    temp[0].v = _mm512_mask_mul_pd( zero_reg.v, k_mask[0], scale_sml_vec.v, x_vec[0].v );

                    // Square and add the elements to the accumulators
                    sum_sml_vec[0].v = _mm512_fmadd_pd( temp[0].v, temp[0].v, sum_sml_vec[0].v );
                }
            }
        }

        // Reduction step
        // Combining the results of accumulators for each category
        sum_med_vec[0].v = _mm512_add_pd( sum_med_vec[0].v, sum_med_vec[1].v );
        sum_med_vec[2].v = _mm512_add_pd( sum_med_vec[2].v, sum_med_vec[3].v );
        sum_med_vec[0].v = _mm512_add_pd( sum_med_vec[0].v, sum_med_vec[2].v );

        sum_big_vec[0].v = _mm512_add_pd( sum_big_vec[0].v, sum_big_vec[1].v );
        sum_big_vec[2].v = _mm512_add_pd( sum_big_vec[2].v, sum_big_vec[3].v );
        sum_big_vec[0].v = _mm512_add_pd( sum_big_vec[0].v, sum_big_vec[2].v );

        sum_sml_vec[0].v = _mm512_add_pd( sum_sml_vec[0].v, sum_sml_vec[1].v );
        sum_sml_vec[2].v = _mm512_add_pd( sum_sml_vec[2].v, sum_sml_vec[3].v );
        sum_sml_vec[0].v = _mm512_add_pd( sum_sml_vec[0].v, sum_sml_vec[2].v );

        // Final accumulation on the scalars
        sum_sml += sum_sml_vec[0].d[0] + sum_sml_vec[0].d[1] + sum_sml_vec[0].d[2] + sum_sml_vec[0].d[3]
                 + sum_sml_vec[0].d[4] + sum_sml_vec[0].d[5] + sum_sml_vec[0].d[6] + sum_sml_vec[0].d[7]; 
        sum_med += sum_med_vec[0].d[0] + sum_med_vec[0].d[1] + sum_med_vec[0].d[2] + sum_med_vec[0].d[3]
                 + sum_med_vec[0].d[4] + sum_med_vec[0].d[5] + sum_med_vec[0].d[6] + sum_med_vec[0].d[7]; 
        sum_big += sum_big_vec[0].d[0] + sum_big_vec[0].d[1] + sum_big_vec[0].d[2] + sum_big_vec[0].d[3]
                 + sum_big_vec[0].d[4] + sum_big_vec[0].d[5] + sum_big_vec[0].d[6] + sum_big_vec[0].d[7]; 
    }
    // Dealing with non-unit strided inputs
    else
    {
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
            else if ( ( abs_chi <= thresh_big ) && ( abs_chi >= thresh_sml ) )
            {
                sum_med += abs_chi * abs_chi;
            }
            // Case where there could be an overflow. Scaling is required.
            else if ( abs_chi > thresh_big )
            {
                sum_big += ( abs_chi * scale_big ) * ( abs_chi * scale_big );
                isbig = true;
            }
            // Case where there could be an underflow. Scaling is required.
            else if (  ( !isbig ) && ( abs_chi < thresh_sml ) )
            {
                sum_sml += ( abs_chi * scale_sml ) * ( abs_chi * scale_sml );
            }

            xt += incx;
        }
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


void bli_snorm2fv_zen4_int_unb_var1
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

    // Eight independent accumulators hide the FMA latency.
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    __m512d acc2 = _mm512_setzero_pd();
    __m512d acc3 = _mm512_setzero_pd();
    __m512d acc4 = _mm512_setzero_pd();
    __m512d acc5 = _mm512_setzero_pd();
    __m512d acc6 = _mm512_setzero_pd();
    __m512d acc7 = _mm512_setzero_pd();

    dim_t i = 0;

    if ( incx == 1 )
    {
        // 128 elements per iteration, one accumulator per 8 elements.
        for ( ; ( i + 128 ) <= n; i += 128 )
        {
            __m512d d0  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i ) );
            __m512d d1  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 8 ) );
            __m512d d2  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 16 ) );
            __m512d d3  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 24 ) );
            __m512d d4  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 32 ) );
            __m512d d5  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 40 ) );
            __m512d d6  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 48 ) );
            __m512d d7  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 56 ) );
            __m512d d8  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 64 ) );
            __m512d d9  = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 72 ) );
            __m512d d10 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 80 ) );
            __m512d d11 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 88 ) );
            __m512d d12 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 96 ) );
            __m512d d13 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 104 ) );
            __m512d d14 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 112 ) );
            __m512d d15 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 120 ) );

            acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm512_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm512_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm512_fmadd_pd( d3, d3, acc3 );
            acc4 = _mm512_fmadd_pd( d4, d4, acc4 );
            acc5 = _mm512_fmadd_pd( d5, d5, acc5 );
            acc6 = _mm512_fmadd_pd( d6, d6, acc6 );
            acc7 = _mm512_fmadd_pd( d7, d7, acc7 );
            acc0 = _mm512_fmadd_pd( d8, d8, acc0 );
            acc1 = _mm512_fmadd_pd( d9, d9, acc1 );
            acc2 = _mm512_fmadd_pd( d10, d10, acc2 );
            acc3 = _mm512_fmadd_pd( d11, d11, acc3 );
            acc4 = _mm512_fmadd_pd( d12, d12, acc4 );
            acc5 = _mm512_fmadd_pd( d13, d13, acc5 );
            acc6 = _mm512_fmadd_pd( d14, d14, acc6 );
            acc7 = _mm512_fmadd_pd( d15, d15, acc7 );
        }

        // At most 127 elements remain, so each block below runs at most once.
        // 64 elements.
        if ( ( i + 64 ) <= n )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i ) );
            __m512d d1 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 8 ) );
            __m512d d2 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 16 ) );
            __m512d d3 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 24 ) );
            __m512d d4 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 32 ) );
            __m512d d5 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 40 ) );
            __m512d d6 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 48 ) );
            __m512d d7 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 56 ) );

            acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm512_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm512_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm512_fmadd_pd( d3, d3, acc3 );
            acc4 = _mm512_fmadd_pd( d4, d4, acc4 );
            acc5 = _mm512_fmadd_pd( d5, d5, acc5 );
            acc6 = _mm512_fmadd_pd( d6, d6, acc6 );
            acc7 = _mm512_fmadd_pd( d7, d7, acc7 );

            i += 64;
        }

        // 32 elements.
        if ( ( i + 32 ) <= n )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i ) );
            __m512d d1 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 8 ) );
            __m512d d2 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 16 ) );
            __m512d d3 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 24 ) );

            acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm512_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm512_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm512_fmadd_pd( d3, d3, acc3 );

            i += 32;
        }

        // 16 elements.
        if ( ( i + 16 ) <= n )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i ) );
            __m512d d1 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i + 8 ) );

            acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm512_fmadd_pd( d1, d1, acc1 );

            i += 16;
        }

        // 8 elements.
        if ( ( i + 8 ) <= n )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm256_loadu_ps( x + i ) );
            acc2 = _mm512_fmadd_pd( d0, d0, acc2 );

            i += 8;
        }

        // Remaining 1 to 7 elements through a masked load; masked-off lanes
        // read as zero and do not contribute to the accumulator.
        if ( i < n )
        {
            __mmask8 m = (__mmask8)( ( 1u << ( n - i ) ) - 1u );
            __m512d d0 = _mm512_cvtps_pd( _mm256_maskz_loadu_ps( m, x + i ) );

            acc3 = _mm512_fmadd_pd( d0, d0, acc3 );
        }
    }
    else if ( incx >= 2 && incx < 16 )
    {
        // When we have strides below 16, it means that each vector load
        // can have more than one element. In this case, it is faster
        // to use masks and process the non-zero elements rather than
        // to use the gather operation which is a micro-code and is
        // found to be less efficient in this path

        const dim_t cnt  = ( 16 + incx - 1 ) / incx; // number of elements in each 16-float window
        const dim_t step = cnt * incx; // distance between the starts of consecutive windows

        // Compute the mask marking positions in the 16-float window that contain
        // strided vector elements.
        uint32_t wmask = 0;
        for ( dim_t j = 0; j < cnt; ++j )
        {
            wmask |= 1u << ( j * incx );
        }

        // Convert the position bitmask to the mask used by masked loads.
        const __mmask16 wm = (__mmask16)wmask;

        // Lane j takes window element j * incx; unused lanes take lane 1, which
        // is never selected for incx > 1 and so loads as zero.
        const __m512i lane = _mm512_set_epi32( 15, 14, 13, 12, 11, 10, 9, 8,
                                                7,  6,  5,  4,  3,  2, 1, 0 );

        // _mm512_mask_blend_epi32( k, a, b ) selects per lane: result[j] = k[j] ? b[j] : a[j].
        // Here k has the low cnt bits set, a is all 1s and b is lane * incx, so lanes
        // 0..cnt-1 take j * incx and lanes cnt..15 take 1.
        // e.g. incx = 3: cnt = 6, so lanes 0-5 take 0, 3, 6, 9, 12, 15 and
        // lanes 6-15 take 1, giving pidx = [0 3 6 9 12 15 1 1 1 1 1 1 1 1 1 1]
        const __m512i pidx = _mm512_mask_blend_epi32( (__mmask16)( ( 1u << cnt ) - 1u ),
                                 _mm512_set1_epi32( 1 ), // [1, 1, 1, .. 1]
                                 _mm512_mullo_epi32( lane, _mm512_set1_epi32( (int)incx ) ) ); // computes [0, incx, 2*incx .. 15*incx]

        // BLI_SNORM2_WIN( p, mk ) packs the strided elements of the 16-float window
        // starting at p into the low lanes of a __m512d; unused lanes are zero.
        //   _mm512_maskz_loadu_ps  - loads 16 contiguous floats from p; lanes whose bit in mk
        //                            is 0 are zeroed and not read from memory.
        //   _mm512_permutexvar_ps  - result[j] = v[pidx[j]]; moves the loaded elements into
        //                            lanes 0..cnt-1 and fills the rest from lane 1 (zero).
        //   _mm512_castps512_ps256 - keeps the low 8 floats (no instruction; cnt <= 8).
        //   _mm512_cvtps_pd        - converts those 8 floats to 8 doubles.
        // e.g. incx = 3, cnt = 6, with x0..x5 the strided elements in the window:
        //   load    : [x0 0 0 x1 0 0 x2 0 0 x3 0 0 x4 0 0 x5]
        //   permute : [x0 x1 x2 x3 x4 x5 0 0 0 0 0 0 0 0 0 0]
        //   result  : [x0 x1 x2 x3 x4 x5 0 0] as doubles
#define BLI_SNORM2_WIN( p, mk ) \
        _mm512_cvtps_pd( _mm512_castps512_ps256( \
            _mm512_permutexvar_ps( pidx, _mm512_maskz_loadu_ps( ( mk ), ( p ) ) ) ) )

        // YMM variant: cnt <= 4 elements fit in a __m256d (for better throughput on zen4).
#define BLI_SNORM2_WIN_Y( p, mk ) \
        _mm256_cvtps_pd( _mm512_castps512_ps128( \
            _mm512_permutexvar_ps( pidx, _mm512_maskz_loadu_ps( ( mk ), ( p ) ) ) ) )

        if ( cnt <= 4 )
        {
            // 256-bit ops avoid the double-pumping that 512-bit ops incur on Zen4.
            for ( ; ( i + 8 * cnt ) <= n; i += 8 * cnt, x += 8 * step )
            {
                __m256d d0 = BLI_SNORM2_WIN_Y( x,               wm );
                __m256d d1 = BLI_SNORM2_WIN_Y( x + step,        wm );
                __m256d d2 = BLI_SNORM2_WIN_Y( x + 2 * step,    wm );
                __m256d d3 = BLI_SNORM2_WIN_Y( x + 3 * step,    wm );
                __m256d d4 = BLI_SNORM2_WIN_Y( x + 4 * step,    wm );
                __m256d d5 = BLI_SNORM2_WIN_Y( x + 5 * step,    wm );
                __m256d d6 = BLI_SNORM2_WIN_Y( x + 6 * step,    wm );
                __m256d d7 = BLI_SNORM2_WIN_Y( x + 7 * step,    wm );

                acc0 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d0, d0, _mm512_castpd512_pd256( acc0 ) ) );
                acc1 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d1, d1, _mm512_castpd512_pd256( acc1 ) ) );
                acc2 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d2, d2, _mm512_castpd512_pd256( acc2 ) ) );
                acc3 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d3, d3, _mm512_castpd512_pd256( acc3 ) ) );
                acc4 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d4, d4, _mm512_castpd512_pd256( acc4 ) ) );
                acc5 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d5, d5, _mm512_castpd512_pd256( acc5 ) ) );
                acc6 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d6, d6, _mm512_castpd512_pd256( acc6 ) ) );
                acc7 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d7, d7, _mm512_castpd512_pd256( acc7 ) ) );
            }

            for ( ; ( i + cnt ) <= n; i += cnt, x += step )
            {
                __m256d d0 = BLI_SNORM2_WIN_Y( x, wm );
                acc0 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d0, d0, _mm512_castpd512_pd256( acc0 ) ) );
            }

            // Last 1 to cnt - 1 elements; the mask keeps loads inside the vector.
            if ( i < n )
            {
                const __mmask16 mk = (__mmask16)( wmask & ( ( 1u << ( ( n - i - 1 ) * incx + 1 ) ) - 1u ) );
                __m256d d0 = BLI_SNORM2_WIN_Y( x, mk );
                acc1 = _mm512_zextpd256_pd512( _mm256_fmadd_pd( d0, d0, _mm512_castpd512_pd256( acc1 ) ) );
            }
        }
        else
        {
            for ( ; ( i + 8 * cnt ) <= n; i += 8 * cnt, x += 8 * step )
            {
                __m512d d0 = BLI_SNORM2_WIN( x,               wm );
                __m512d d1 = BLI_SNORM2_WIN( x + step,        wm );
                __m512d d2 = BLI_SNORM2_WIN( x + 2 * step,    wm );
                __m512d d3 = BLI_SNORM2_WIN( x + 3 * step,    wm );
                __m512d d4 = BLI_SNORM2_WIN( x + 4 * step,    wm );
                __m512d d5 = BLI_SNORM2_WIN( x + 5 * step,    wm );
                __m512d d6 = BLI_SNORM2_WIN( x + 6 * step,    wm );
                __m512d d7 = BLI_SNORM2_WIN( x + 7 * step,    wm );

                acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
                acc1 = _mm512_fmadd_pd( d1, d1, acc1 );
                acc2 = _mm512_fmadd_pd( d2, d2, acc2 );
                acc3 = _mm512_fmadd_pd( d3, d3, acc3 );
                acc4 = _mm512_fmadd_pd( d4, d4, acc4 );
                acc5 = _mm512_fmadd_pd( d5, d5, acc5 );
                acc6 = _mm512_fmadd_pd( d6, d6, acc6 );
                acc7 = _mm512_fmadd_pd( d7, d7, acc7 );
            }

            for ( ; ( i + cnt ) <= n; i += cnt, x += step )
            {
                __m512d d0 = BLI_SNORM2_WIN( x, wm );
                acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            }

            // Last 1 to cnt - 1 elements; the mask keeps loads inside the vector.
            if ( i < n )
            {
                const __mmask16 mk = (__mmask16)( wmask & ( ( 1u << ( ( n - i - 1 ) * incx + 1 ) ) - 1u ) );
                __m512d d0 = BLI_SNORM2_WIN( x, mk );
                acc1 = _mm512_fmadd_pd( d0, d0, acc1 );
            }
        }
#undef BLI_SNORM2_WIN
#undef BLI_SNORM2_WIN_Y
    }
    // Remaining strides: incx >= 16 (a 16-float window holds at most one element, so
    // there is nothing to pack) and negative incx (the window path needs incx > 0).
    // Gather is the general way to fetch strided elements here. The window path above
    // avoids it for incx < 16 because gathers are slow on Zen. For incx >= 16 every
    // element is on its own cache line, so the cost is mostly memory latency and
    // memory-level parallelism rather than the gather instruction.
    else
    {
        // Strided elements are gathered straight into registers, eight at a time,
        // and widened to double. 64-bit indices avoid overflow for large strides.
        const __m512i vidx = _mm512_set_epi64( 7 * incx, 6 * incx, 5 * incx, 4 * incx,
                                               3 * incx, 2 * incx, 1 * incx, 0 );

        for ( ; ( i + 128 ) <= n; i += 128 )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + i * incx, 4 ) );
            __m512d d1 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 8 ) * incx, 4 ) );
            __m512d d2 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 16 ) * incx, 4 ) );
            __m512d d3 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 24 ) * incx, 4 ) );
            __m512d d4 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 32 ) * incx, 4 ) );
            __m512d d5 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 40 ) * incx, 4 ) );
            __m512d d6 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 48 ) * incx, 4 ) );
            __m512d d7 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 56 ) * incx, 4 ) );
            __m512d d8 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 64 ) * incx, 4 ) );
            __m512d d9 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 72 ) * incx, 4 ) );
            __m512d d10 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 80 ) * incx, 4 ) );
            __m512d d11 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 88 ) * incx, 4 ) );
            __m512d d12 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 96 ) * incx, 4 ) );
            __m512d d13 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 104 ) * incx, 4 ) );
            __m512d d14 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 112 ) * incx, 4 ) );
            __m512d d15 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 120 ) * incx, 4 ) );

            acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm512_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm512_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm512_fmadd_pd( d3, d3, acc3 );
            acc4 = _mm512_fmadd_pd( d4, d4, acc4 );
            acc5 = _mm512_fmadd_pd( d5, d5, acc5 );
            acc6 = _mm512_fmadd_pd( d6, d6, acc6 );
            acc7 = _mm512_fmadd_pd( d7, d7, acc7 );
            acc0 = _mm512_fmadd_pd( d8, d8, acc0 );
            acc1 = _mm512_fmadd_pd( d9, d9, acc1 );
            acc2 = _mm512_fmadd_pd( d10, d10, acc2 );
            acc3 = _mm512_fmadd_pd( d11, d11, acc3 );
            acc4 = _mm512_fmadd_pd( d12, d12, acc4 );
            acc5 = _mm512_fmadd_pd( d13, d13, acc5 );
            acc6 = _mm512_fmadd_pd( d14, d14, acc6 );
            acc7 = _mm512_fmadd_pd( d15, d15, acc7 );
        }

        // 64 elements.
        if ( ( i + 64 ) <= n )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + i * incx, 4 ) );
            __m512d d1 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 8 ) * incx, 4 ) );
            __m512d d2 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 16 ) * incx, 4 ) );
            __m512d d3 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 24 ) * incx, 4 ) );
            __m512d d4 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 32 ) * incx, 4 ) );
            __m512d d5 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 40 ) * incx, 4 ) );
            __m512d d6 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 48 ) * incx, 4 ) );
            __m512d d7 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 56 ) * incx, 4 ) );

            acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm512_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm512_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm512_fmadd_pd( d3, d3, acc3 );
            acc4 = _mm512_fmadd_pd( d4, d4, acc4 );
            acc5 = _mm512_fmadd_pd( d5, d5, acc5 );
            acc6 = _mm512_fmadd_pd( d6, d6, acc6 );
            acc7 = _mm512_fmadd_pd( d7, d7, acc7 );

            i += 64;
        }

        // 32 elements.
        if ( ( i + 32 ) <= n )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + i * incx, 4 ) );
            __m512d d1 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 8 ) * incx, 4 ) );
            __m512d d2 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 16 ) * incx, 4 ) );
            __m512d d3 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 24 ) * incx, 4 ) );

            acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm512_fmadd_pd( d1, d1, acc1 );
            acc2 = _mm512_fmadd_pd( d2, d2, acc2 );
            acc3 = _mm512_fmadd_pd( d3, d3, acc3 );

            i += 32;
        }

        // 16 elements.
        if ( ( i + 16 ) <= n )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + i * incx, 4 ) );
            __m512d d1 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + ( i + 8 ) * incx, 4 ) );

            acc0 = _mm512_fmadd_pd( d0, d0, acc0 );
            acc1 = _mm512_fmadd_pd( d1, d1, acc1 );

            i += 16;
        }

        // 8 elements.
        if ( ( i + 8 ) <= n )
        {
            __m512d d0 = _mm512_cvtps_pd( _mm512_i64gather_ps( vidx, x + i * incx, 4 ) );
            acc2 = _mm512_fmadd_pd( d0, d0, acc2 );

            i += 8;
        }

        // Remaining 1 to 7 elements through a masked gather; masked-off lanes
        // do not access memory and read as zero.
        if ( i < n )
        {
            __mmask8 m = (__mmask8)( ( 1u << ( n - i ) ) - 1u );
            __m512d d0 = _mm512_cvtps_pd( _mm512_mask_i64gather_ps( _mm256_setzero_ps(), m, vidx,
                                                                    x + i * incx, 4 ) );

            acc3 = _mm512_fmadd_pd( d0, d0, acc3 );
        }
    }

    // Combine the accumulators and reduce them in double precision.
    acc0  = _mm512_add_pd( _mm512_add_pd( acc0,  acc1  ), _mm512_add_pd( acc2,  acc3  ) );
    acc4  = _mm512_add_pd( _mm512_add_pd( acc4,  acc5  ), _mm512_add_pd( acc6,  acc7  ) );
    double sumsq = _mm512_reduce_add_pd( _mm512_add_pd( acc0, acc4 ) );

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