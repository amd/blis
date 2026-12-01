/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2023 - 2026, Advanced Micro Devices, Inc. All rights reserved.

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

#pragma once

#include "trsv.h"
#include "level2/ref_trsv.h"
#include "inc/check_error.h"
#include <stdexcept>
#include <algorithm>
#include "common/testing_helpers.h"
#include "inc/data_pool.h"

/*
 * Restoring through the public local setter writes back the previously
 * effective count and leaves BLIS in explicit thread-control mode; no API
 * restores an unset/environment-owned state. These tests require an explicit
 * count throughout, so preserving the effective count is sufficient.
 */
class trsvThreadGuard
{
public:
    explicit trsvThreadGuard( dim_t nt )
        : saved_nt_( (std::max)( dim_t(1), bli_thread_get_num_threads() ) )
    {
        bli_thread_set_num_threads_local( nt );
    }

    ~trsvThreadGuard()
    {
        bli_thread_set_num_threads_local( saved_nt_ );
    }

    trsvThreadGuard( const trsvThreadGuard& ) = delete;
    trsvThreadGuard& operator=( const trsvThreadGuard& ) = delete;

private:
    dim_t saved_nt_;
};

template<typename T>
void make_trsv_well_conditioned
     (
       char storage,
       char uploa,
       gtint_t n,
       T* a,
       gtint_t lda
     )
{
    using RT = typename testinghelpers::type_info<T>::real_type;
    if ( n == 0 ) return;

    const T scale = T{ RT(0.25) / RT(n) };
    for ( gtint_t j = 0; j < n; ++j )
    {
        for ( gtint_t i = 0; i < n; ++i )
        {
            const bool stored = ( uploa == 'l' || uploa == 'L' ) ? i >= j : i <= j;
            if ( !stored ) continue;

            const gtint_t ij = ( storage == 'c' || storage == 'C' )
                             ? i + j * lda : i * lda + j;
            if ( i == j ) a[ij] = a[ij] + T{ RT(2) };
            else          a[ij] = a[ij] * scale;
        }
    }
}

template<typename T>
T* trsv_blis_call_ptr( T* x_storage, gtint_t n, gtint_t incx )
{
    return incx < 0 && n > 0
         ? x_storage + ( n - 1 ) * std::abs( incx )
         : x_storage;
}

template<typename T>
void test_trsv(
                char storage,
                char uploa,
                char transa,
                char diaga,
                gtint_t n,
                T alpha,
                gtint_t lda_inc,
                gtint_t incx,
                double thresh,
                bool is_memory_test = false,
                bool is_evt_test = false,
                T evt_x = T{0},
                T evt_a = T{0},
                gtint_t x_offset = 0,
                bool align_x = false
             )
{
    // Compute the leading dimensions for matrix size calculation.
    gtint_t lda = testinghelpers::get_leading_dimension( storage, transa, n, n, lda_inc );

    //----------------------------------------------------------
    //        Initialize matrices with random integer numbers.
    //----------------------------------------------------------

    const dim_t size_a =
        testinghelpers::matsize(storage, transa, n, n, lda) * sizeof(T);
    const dim_t alloc_a = (std::max)( size_a, dim_t(sizeof(T)) );

    // A uses the default allocation; x may request an aligned base plus offset.
    testinghelpers::ProtectedBuffer a(alloc_a, false, is_memory_test );
    // Set index to a starting position for this test
    // Tiny bounds truncate to zero in integer-data builds; [1,3] guarantees
    // deterministic nonzero inputs, at the cost of sign variety.
    get_pool<T, 1, 3>().set_index(n, n, lda_inc);
    get_pool<T, 1, 3>().randomgenerators( storage, n, n, (T*)(a.greenzone_1), transa, lda );

    ASSERT_GE( x_offset, 0 );
    const dim_t dim_x = n == 0 ? 0 : testinghelpers::buff_dim(n, incx);
    const dim_t size_x = dim_x * sizeof(T);
    const dim_t alloc_x =
        (std::max)( size_x + dim_t(x_offset) * dim_t(sizeof(T)),
                    dim_t(sizeof(T)) );
    testinghelpers::ProtectedBuffer x(alloc_x, align_x, is_memory_test );
    T* x_storage = (T*)(x.greenzone_1) + x_offset;
    // Index already set in previous call
    get_pool<T, 1, 3>().randomgenerators( n, incx, x_storage );

    T* a_ptr = (T*)(a.greenzone_1);
    if ( align_x && x_offset > 0 )
    {
        EXPECT_EQ( uintptr_t(0), (uintptr_t)x.greenzone_1 % 64 );
        EXPECT_NE( uintptr_t(0), (uintptr_t)x_storage % 64 );
    }
    T* x_call = x_storage;
#ifdef TEST_BLIS_TYPED
    x_call = trsv_blis_call_ptr( x_storage, n, incx );
#endif

    // Keep unit- and non-unit-diagonal cases well-conditioned at MT sizes.
    make_trsv_well_conditioned<T>( storage, uploa, n, a_ptr, lda );

    if ( is_evt_test )
    {
        srand(SRAND_SEED);

        // add extreme values to the X vector
        x_storage[ (rand() % n) * std::abs(incx) ] = evt_x;

        // add extreme values to the A matrix
        dim_t n_idx = rand() % n;
        dim_t m_idx = (std::max)((dim_t)0, n_idx - 1);
        a_ptr[ m_idx + (n_idx * lda) ] = evt_a;
        a_ptr[ m_idx + (m_idx *lda) ] = evt_a;
    }

    // skipped making A triangular
    // A matrix being a non triangular matrix could be a better test
    // because we are expected to read only from the upper or lower triangular
    // part of the data, contents of the rest of the matrix should not change the
    // result.
    // testinghelpers::make_triangular<T>( storage, uploa, n, a_ptr, lda );

    // Create a copy of x so that we can check reference results.
    std::vector<T> x_ref(dim_x);
    memcpy(x_ref.data(), x_storage, size_x);
    //----------------------------------------------------------
    //                  Call BLIS function
    //----------------------------------------------------------
    // add signal handler for segmentation fault
    testinghelpers::ProtectedBuffer::start_signal_handler();
    try
    {
        trsv<T>( storage, uploa, transa, diaga, n, &alpha, a_ptr, lda, x_call, incx );
        if ( is_memory_test )
        {
            memcpy(a.greenzone_2, a.greenzone_1, size_a);
            T* x_storage_2 = (T*)x.greenzone_2 + x_offset;
            memcpy(x_storage_2, x_ref.data(), size_x);
            T* x_call_2 = x_storage_2;
#ifdef TEST_BLIS_TYPED
            x_call_2 = trsv_blis_call_ptr( x_storage_2, n, incx );
#endif
            trsv<T>( storage, uploa, transa, diaga, n, &alpha, (T*)a.greenzone_2, lda, x_call_2, incx );
        }
    }
    catch(const std::exception& e)
    {
        // reset to default signal handler
        testinghelpers::ProtectedBuffer::stop_signal_handler();

        // show failure in case seg fault was detected
        FAIL() << "Memory Test Failed";
    }
    // reset to default signal handler
    testinghelpers::ProtectedBuffer::stop_signal_handler();

    //----------------------------------------------------------
    //                  Call reference implementation.
    //----------------------------------------------------------
    testinghelpers::ref_trsv<T>( storage, uploa, transa, diaga, n, &alpha, a_ptr, lda, x_ref.data(), incx );

    //----------------------------------------------------------
    //              check component-wise error.
    //----------------------------------------------------------
    computediff<T>( "x", n, x_storage, x_ref.data(), incx, thresh, is_evt_test );

#ifdef CAN_TEST_INFO_VALUE
    gtint_t info = bli_info_get_info_value();
    computediff<gtint_t>( "info", info, 0 );
#endif
}

// Snapshot of TU-local Zen4 TRSV tuning: tests cannot consume the instantiation
// macros without exposing/coupling kernel internals. Retuning TRSV_MT_* requires
// updating these values and the b0 arguments at the call sites below.
// Growth cases are pairwise (n/lower/nonunit and t/upper/unit); ordinary API and
// UKR suites cover the cross-combinations and conjugation because growth only
// changes b.
static constexpr dim_t trsv_test_grow_rows   = 512;
static constexpr dim_t trsv_test_grow_factor = 4;

template<typename T>
void test_trsv_controlled_mt
     (
       num_t dt,
       bool is_dot,
       dim_t b0,
       dim_t requested_nt,
       char storage,
       char uploa,
       char transa,
       char diaga,
       gtint_t m,
       double thresh,
       bool require_growth,
       bool misaligned_workspace
     )
{
#if !defined(BLIS_ENABLE_OPENMP) || !defined(BLIS_KERNELS_ZEN4)
    ( void )dt; ( void )is_dot; ( void )b0; ( void )requested_nt;
    ( void )storage; ( void )uploa; ( void )transa; ( void )diaga;
    ( void )m; ( void )thresh; ( void )require_growth;
    ( void )misaligned_workspace;
    GTEST_SKIP() << "Zen AVX-512 TRSV multithreading is unavailable";
#else
    const arch_t arch_id = bli_arch_query_id();
    if ( arch_id != BLIS_ARCH_ZEN4 &&
         arch_id != BLIS_ARCH_ZEN5 &&
         arch_id != BLIS_ARCH_ZEN6 )
        GTEST_SKIP() << "Zen AVX-512 TRSV multithreading is unavailable";

    const dim_t saved_nt = (std::max)( dim_t(1), bli_thread_get_num_threads() );
    {
        trsvThreadGuard threads( requested_nt );
        ASSERT_EQ( requested_nt, bli_thread_get_num_threads() );

        dim_t actual_nt = 1;
        bli_nthreads_l2
        (
          BLIS_TRSV_KER, dt,
          is_dot ? BLIS_TRANSPOSE : BLIS_NO_TRANSPOSE,
          arch_id, m, m, &actual_nt
        );
        const dim_t base_blocks = ( m + b0 - 1 ) / b0;
        actual_nt = bli_min( actual_nt, base_blocks );
        if ( actual_nt != requested_nt )
            GTEST_SKIP() << "TRSV selector chose " << actual_nt
                         << " threads, requested " << requested_nt;

        ASSERT_GE( base_blocks, actual_nt );
        if ( require_growth )
        {
            ASSERT_GE( m, trsv_test_grow_rows * actual_nt );
            const dim_t grown_b = trsv_test_grow_factor * b0;
            ASSERT_GE( ( m + grown_b - 1 ) / grown_b, actual_nt );
        }
        if ( misaligned_workspace )
        {
            ASSERT_GT( actual_nt, 1 );
        }

        test_trsv<T>
        (
          storage, uploa, transa, diaga, m, T{1}, 3, 1, thresh,
          misaligned_workspace, false, T{0}, T{0},
          misaligned_workspace ? 1 : 0, misaligned_workspace
        );
    }
    EXPECT_EQ( saved_nt, bli_thread_get_num_threads() );
#endif
}

// Test-case logger : Used to print the test-case details based on parameters
template <typename T>
class trsvGenericPrint {
public:
    std::string operator()(
        testing::TestParamInfo<std::tuple<char,char,char,char,gtint_t,T,gtint_t,gtint_t,bool>> str) const {
        char storage     = std::get<0>(str.param);
        char uploa       = std::get<1>(str.param);
        char transa      = std::get<2>(str.param);
        char diaga       = std::get<3>(str.param);
        gtint_t n        = std::get<4>(str.param);
        T alpha          = std::get<5>(str.param);
        gtint_t incx     = std::get<6>(str.param);
        gtint_t lda_inc  = std::get<7>(str.param);
        bool is_mem_test = std::get<8>(str.param);

        std::string str_name = API_PRINT;
        str_name += "_stor_" + std::string(&storage, 1);
        str_name += "_uploa_" + std::string(&uploa, 1);
        str_name += "_transa_" + std::string(&transa, 1);
        str_name += "_diaga_" + std::string(&diaga, 1);
        str_name += "_n_" + std::to_string(n);
        str_name += "_alpha_" + testinghelpers::get_value_string(alpha);
        str_name += "_incx_" + testinghelpers::get_value_string(incx);
        gtint_t lda = testinghelpers::get_leading_dimension( storage, transa, n, n, lda_inc );
        str_name += "_lda_i" + std::to_string(lda_inc) + "_" + std::to_string(lda);
        str_name    = str_name + (is_mem_test ? "_mem_test_enabled" : "_mem_test_disabled");
        return str_name;
    }
};

template <typename T>
class trsvEVTPrint
{
public:
    std::string operator()(
        testing::TestParamInfo<std::tuple<char,char,char,char,gtint_t,T,gtint_t,T,T,gtint_t>> str) const {
        char storage    = std::get<0>(str.param);
        char uploa      = std::get<1>(str.param);
        char transa     = std::get<2>(str.param);
        char diaga      = std::get<3>(str.param);
        gtint_t n       = std::get<4>(str.param);
        T alpha         = std::get<5>(str.param);
        gtint_t incx    = std::get<6>(str.param);
        T xexval        = std::get<7>(str.param);
        T aexval        = std::get<8>(str.param);
        gtint_t lda_inc = std::get<9>(str.param);

        std::string str_name = API_PRINT;
        str_name += "_stor_" + std::string(&storage, 1);
        str_name += "_uploa_" + std::string(&uploa, 1);
        str_name += "_transa_" + std::string(&transa, 1);
        str_name += "_diaga_" + std::string(&diaga, 1);
        str_name += "_n_" + std::to_string(n);
        str_name += "_alpha_" + testinghelpers::get_value_string(alpha);
        str_name += "_incx_" + testinghelpers::get_value_string(incx);
        str_name    = str_name + "_ex_x_" + testinghelpers::get_value_string(xexval);
        str_name    = str_name + "_ex_a_" + testinghelpers::get_value_string(aexval);
        gtint_t lda = testinghelpers::get_leading_dimension( storage, transa, n, n, lda_inc );
        str_name += "_lda_i" + std::to_string(lda_inc) + "_" + std::to_string(lda);
        return str_name;
    }
};
