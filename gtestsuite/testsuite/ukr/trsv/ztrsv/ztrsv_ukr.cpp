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

#include "common/blis_version_defs.h"
#include <gtest/gtest.h>
#include "ukr/trsv/test_trsv_ukr.h"

using T = dcomplex;

class ztrsvGenericKernel :
    public testing::TestWithParam
    <
      std::tuple
      <
        ztrsv_ker_ft, char, char, char, char,
        gtint_t, T, gtint_t, gtint_t, bool
      >
    > {};

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST( ztrsvGenericKernel );

TEST_P( ztrsvGenericKernel, UKR )
{
    const auto& p = GetParam();
    const ztrsv_ker_ft ukr_fp = std::get<0>(p);
    const char storage = std::get<1>(p);
    const char uploa = std::get<2>(p);
    const char transa = std::get<3>(p);
    const char diaga = std::get<4>(p);
    const gtint_t n = std::get<5>(p);
    const T alpha = std::get<6>(p);
    const gtint_t incx = std::get<7>(p);
    const gtint_t lda_inc = std::get<8>(p);
    const bool is_memory_test = std::get<9>(p);

    const double thresh = alpha == T{0.0, 0.0}
                        ? 0.0 : 15.0 * n * testinghelpers::getEpsilon<T>();
    // Exported-root UKR coverage is deliberately single-threaded; the
    // datatype-specific API suites own scheduler/MT coverage.
    trsvThreadGuard threads( 1 );
    test_trsv_ukr<T, ztrsv_ker_ft>
    (
      ukr_fp, storage, uploa, transa, diaga, n, alpha, incx, lda_inc,
      thresh, is_memory_test
    );
}

#if defined(BLIS_KERNELS_ZEN) && defined(GTEST_AVX2FMA3)
INSTANTIATE_TEST_SUITE_P(
    bli_ztrsv_n_zen_int_Small,
    ztrsvGenericKernel,
    ::testing::Combine(
        ::testing::Values( bli_ztrsv_n_zen_int ),
        ::testing::Values( 'c' ),
        ::testing::Values( 'l', 'u' ),
        ::testing::Values( 'n' ),
        ::testing::Values( 'n', 'u' ),
        ::testing::Range( gtint_t(1), gtint_t(41), gtint_t(1) ),
        ::testing::Values( T{1.0, 0.0} ),
        ::testing::Values( gtint_t(1) ),
        ::testing::Values( gtint_t(3) ),
        ::testing::Values( false )
    ),
    (::trsvUKRPrint<T, ztrsv_ker_ft>())
);
INSTANTIATE_TEST_SUITE_P(
    bli_ztrsv_n_zen_int_Large,
    ztrsvGenericKernel,
    ::testing::Combine(
        ::testing::Values( bli_ztrsv_n_zen_int ),
        ::testing::Values( 'r' ),
        ::testing::Values( 'l' ),
        ::testing::Values( 't', 'c' ),
        ::testing::Values( 'u' ),
        ::testing::Values( 41, 63, 64, 65, 257 ),
        ::testing::Values( T{0.0, 0.0}, T{1.25, -0.75} ),
        ::testing::Values( gtint_t(2), gtint_t(-2) ),
        ::testing::Values( gtint_t(3) ),
        ::testing::Values( true )
    ),
    (::trsvUKRPrint<T, ztrsv_ker_ft>())
);
INSTANTIATE_TEST_SUITE_P(
    bli_ztrsv_t_zen_int_Small,
    ztrsvGenericKernel,
    ::testing::Combine(
        ::testing::Values( bli_ztrsv_t_zen_int ),
        ::testing::Values( 'r' ),
        ::testing::Values( 'l', 'u' ),
        ::testing::Values( 'n' ),
        ::testing::Values( 'n', 'u' ),
        ::testing::Range( gtint_t(1), gtint_t(41), gtint_t(1) ),
        ::testing::Values( T{1.0, 0.0} ),
        ::testing::Values( gtint_t(1) ),
        ::testing::Values( gtint_t(3) ),
        ::testing::Values( false )
    ),
    (::trsvUKRPrint<T, ztrsv_ker_ft>())
);
INSTANTIATE_TEST_SUITE_P(
    bli_ztrsv_t_zen_int_Large,
    ztrsvGenericKernel,
    ::testing::Combine(
        ::testing::Values( bli_ztrsv_t_zen_int ),
        ::testing::Values( 'c' ),
        ::testing::Values( 'u' ),
        ::testing::Values( 't', 'c' ),
        ::testing::Values( 'n' ),
        ::testing::Values( 41, 63, 64, 65, 257 ),
        ::testing::Values( T{0.0, 0.0}, T{-1.0, 0.0} ),
        ::testing::Values( gtint_t(2), gtint_t(-2) ),
        ::testing::Values( gtint_t(3) ),
        ::testing::Values( false )
    ),
    (::trsvUKRPrint<T, ztrsv_ker_ft>())
);
#endif

#if defined(BLIS_KERNELS_ZEN4) && defined(GTEST_AVX512)
INSTANTIATE_TEST_SUITE_P(
    bli_ztrsv_n_zen4_int_Small,
    ztrsvGenericKernel,
    ::testing::Combine(
        ::testing::Values( bli_ztrsv_n_zen4_int ),
        ::testing::Values( 'c' ),
        ::testing::Values( 'l', 'u' ),
        ::testing::Values( 'n' ),
        ::testing::Values( 'n', 'u' ),
        ::testing::Range( gtint_t(1), gtint_t(41), gtint_t(1) ),
        ::testing::Values( T{1.0, 0.0} ),
        ::testing::Values( gtint_t(1) ),
        ::testing::Values( gtint_t(3) ),
        ::testing::Values( false )
    ),
    (::trsvUKRPrint<T, ztrsv_ker_ft>())
);
INSTANTIATE_TEST_SUITE_P(
    bli_ztrsv_n_zen4_int_Large,
    ztrsvGenericKernel,
    ::testing::Combine(
        ::testing::Values( bli_ztrsv_n_zen4_int ),
        ::testing::Values( 'r' ),
        ::testing::Values( 'l' ),
        ::testing::Values( 't', 'c' ),
        ::testing::Values( 'u' ),
        ::testing::Values( 41, 63, 64, 65, 257 ),
        ::testing::Values( T{0.0, 0.0}, T{1.25, -0.75} ),
        ::testing::Values( gtint_t(2), gtint_t(-2) ),
        ::testing::Values( gtint_t(3) ),
        ::testing::Values( true )
    ),
    (::trsvUKRPrint<T, ztrsv_ker_ft>())
);
INSTANTIATE_TEST_SUITE_P(
    bli_ztrsv_t_zen4_int_Small,
    ztrsvGenericKernel,
    ::testing::Combine(
        ::testing::Values( bli_ztrsv_t_zen4_int ),
        ::testing::Values( 'r' ),
        ::testing::Values( 'l', 'u' ),
        ::testing::Values( 'n' ),
        ::testing::Values( 'n', 'u' ),
        ::testing::Range( gtint_t(1), gtint_t(41), gtint_t(1) ),
        ::testing::Values( T{1.0, 0.0} ),
        ::testing::Values( gtint_t(1) ),
        ::testing::Values( gtint_t(3) ),
        ::testing::Values( false )
    ),
    (::trsvUKRPrint<T, ztrsv_ker_ft>())
);
INSTANTIATE_TEST_SUITE_P(
    bli_ztrsv_t_zen4_int_Large,
    ztrsvGenericKernel,
    ::testing::Combine(
        ::testing::Values( bli_ztrsv_t_zen4_int ),
        ::testing::Values( 'c' ),
        ::testing::Values( 'u' ),
        ::testing::Values( 't', 'c' ),
        ::testing::Values( 'n' ),
        ::testing::Values( 41, 63, 64, 65, 257 ),
        ::testing::Values( T{0.0, 0.0}, T{-1.0, 0.0} ),
        ::testing::Values( gtint_t(2), gtint_t(-2) ),
        ::testing::Values( gtint_t(3) ),
        ::testing::Values( false )
    ),
    (::trsvUKRPrint<T, ztrsv_ker_ft>())
);
#endif
