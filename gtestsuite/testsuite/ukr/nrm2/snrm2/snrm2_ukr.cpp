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

#include <gtest/gtest.h>
#include <cmath>
#include "ukr/nrm2/test_nrm2_ukr.h"
#include "common/blis_version_defs.h"

using T = float;
using RT = typename testinghelpers::type_info<T>::real_type;

class snrm2Generic :
        public ::testing::TestWithParam<std::tuple<snrm2_ker_ft,         // Kernel pointer type
                                                   gtint_t,             // n
                                                   gtint_t,             // incx
                                                   bool>> {};           // is_memory_test

GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(snrm2Generic);

TEST_P( snrm2Generic, UKR )
{
    //----------------------------------------------------------
    // Initialize values from the parameters passed through
    // test suite instantiation (INSTANTIATE_TEST_SUITE_P).
    //----------------------------------------------------------
    snrm2_ker_ft ukr_fp = std::get<0>(GetParam());
    // vector length
    gtint_t n = std::get<1>(GetParam());
    // stride size for x
    gtint_t incx = std::get<2>(GetParam());
    // is_memory_test
    bool is_memory_test = std::get<3>(GetParam());

    // Set the threshold for the errors:
    double thresh = std::sqrt(n)*testinghelpers::getEpsilon<T>();

    //----------------------------------------------------------
    //     Call test body using these parameters
    //----------------------------------------------------------
    test_snrm2_ukr( ukr_fp, n, incx, thresh, is_memory_test );
}

#if defined(BLIS_KERNELS_ZEN) && defined(GTEST_AVX2FMA3)
/*
    Unit testing for functionality of bli_snorm2fv_zen_int_unb_var1 kernel.
    The code structure for bli_snorm2fv_zen_int_unb_var1( ... ) is as follows :
    For unit strides :
        Main loop    :  In blocks of 32 --> L32
        Fringe loops :  In blocks of 24 --> L24
                        In blocks of 16 --> L16
                        In blocks of 8  --> L8(Currently disabled)
                        Element-wise loop --> LScalar
    NOTE : The code to handle unit-strides is taken only if n >= 64.

    For non-unit strides : A single loop, to process element wise.
*/
// Unit testing with unit strides, across all loops.
#ifdef K_bli_snorm2fv_zen_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen_int_unb_var1_unitStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(// Testing the loops standalone
                              gtint_t(64),                 // size n, for L32
                              gtint_t(88),                 // 2*L32 + L24
                              gtint_t(80),                 // 2*L32 + L16
                              gtint_t(72),                 // 2*L32 + L8
                              gtint_t(71)),                // 2*L32 + 7(LScalar)
            ::testing::Values(gtint_t(1)),                 // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Unit testing with non-unit strides.
#ifdef K_bli_snorm2fv_zen_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen_int_unb_var1_nonUnitStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(// Testing the loops standalone
                              gtint_t(25),                 // n, size of the vector
                              gtint_t(41),
                              gtint_t(17),
                              gtint_t(9)),
            ::testing::Values(gtint_t(3), gtint_t(5)),     // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Unit stride with short vectors and every fringe size.
#ifdef K_bli_snorm2fv_zen_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen_int_unb_var1_smallUnitStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(
                              gtint_t(1),
                              gtint_t(2),
                              gtint_t(3),
                              gtint_t(4),
                              gtint_t(5),
                              gtint_t(6),
                              gtint_t(7),
                              gtint_t(8),
                              gtint_t(12),
                              gtint_t(15),
                              gtint_t(16),
                              gtint_t(17),
                              gtint_t(20),
                              gtint_t(24),
                              gtint_t(28),
                              gtint_t(31),
                              gtint_t(32),
                              gtint_t(33),
                              gtint_t(48),
                              gtint_t(63)),
            ::testing::Values(gtint_t(1)),   // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Unit stride with long vectors and mixed fringes.
#ifdef K_bli_snorm2fv_zen_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen_int_unb_var1_largeUnitStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(
                              gtint_t(96),
                              gtint_t(127),
                              gtint_t(128),
                              gtint_t(129),
                              gtint_t(200),
                              gtint_t(255),
                              gtint_t(1000)),
            ::testing::Values(gtint_t(1)),   // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Strides handled by the window path: full windows and masked tails.
#ifdef K_bli_snorm2fv_zen_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen_int_unb_var1_windowStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(
                              gtint_t(1),
                              gtint_t(2),
                              gtint_t(3),
                              gtint_t(4),
                              gtint_t(5),
                              gtint_t(7),
                              gtint_t(8),
                              gtint_t(9),
                              gtint_t(15),
                              gtint_t(16),
                              gtint_t(17),
                              gtint_t(31),
                              gtint_t(32),
                              gtint_t(33),
                              gtint_t(63),
                              gtint_t(64),
                              gtint_t(65),
                              gtint_t(100),
                              gtint_t(255)),
            ::testing::Values(gtint_t(2), gtint_t(3), gtint_t(4), gtint_t(5), gtint_t(6), gtint_t(7)),   // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Strides handled by the gather path: every block size and masked tail.
#ifdef K_bli_snorm2fv_zen_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen_int_unb_var1_gatherStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(
                              gtint_t(1),
                              gtint_t(2),
                              gtint_t(3),
                              gtint_t(4),
                              gtint_t(5),
                              gtint_t(7),
                              gtint_t(8),
                              gtint_t(9),
                              gtint_t(12),
                              gtint_t(16),
                              gtint_t(20),
                              gtint_t(31),
                              gtint_t(32),
                              gtint_t(33),
                              gtint_t(35),
                              gtint_t(36),
                              gtint_t(43),
                              gtint_t(63),
                              gtint_t(64),
                              gtint_t(100),
                              gtint_t(255)),
            ::testing::Values(gtint_t(8), gtint_t(9), gtint_t(15), gtint_t(16), gtint_t(17), gtint_t(100)),   // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

#endif

#if defined(BLIS_KERNELS_ZEN4) && defined(GTEST_AVX512)
/*
    Unit testing for functionality of bli_snorm2fv_zen4_int_unb_var1 kernel.
    The code structure for bli_snorm2fv_zen4_int_unb_var1( ... ) is as follows :
    For unit strides :
        Main loop    :  In blocks of 128 --> L128
        Fringe loops :  In blocks of 64  --> L64
                        In blocks of 32  --> L32
                        In blocks of 16  --> L16
                        In blocks of 8   --> L8
                        Masked load of 1 to 7 elements --> LMask

    For non-unit strides : Strides 2 through 15 use masked 16-float windows
                           and permutation; larger and negative strides use gathers.
*/
// Unit testing with unit strides, across all loops.
#ifdef K_bli_snorm2fv_zen4_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen4_int_unb_var1_unitStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen4_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(// Testing the loops standalone
                              gtint_t(128),                // size n, for L128
                              gtint_t(64),                 // L64
                              gtint_t(32),                 // L32
                              gtint_t(16),                 // L16
                              gtint_t(8),                  // L8
                              gtint_t(7),                  // LMask
                              gtint_t(1),                  // LMask
                              // Testing the loops with combinations
                              gtint_t(640),                // 5*L128
                              gtint_t(135),                // L128 + 7(LMask)
                              gtint_t(200),                // L128 + L64 + L8
                              gtint_t(255),                // L128 + L64 + L32 + L16 + L8 + 7(LMask)
                              gtint_t(767)),               // 5*L128 + L64 + L32 + L16 + L8 + 7(LMask)
            ::testing::Values(gtint_t(1)),                 // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Unit testing with non-unit strides, across all loops.
#ifdef K_bli_snorm2fv_zen4_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen4_int_unb_var1_nonUnitStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen4_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(gtint_t(128),                // L128
                              gtint_t(64),                 // L64
                              gtint_t(25),                 // L16 + L8 + 1(LMask)
                              gtint_t(9),                  // L8 + 1(LMask)
                              gtint_t(7),                  // LMask
                              gtint_t(255)),               // L128 + L64 + L32 + L16 + L8 + 7(LMask)
            ::testing::Values(gtint_t(3), gtint_t(5)),     // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Unit stride with short vectors and every fringe size.
#ifdef K_bli_snorm2fv_zen4_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen4_int_unb_var1_smallUnitStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen4_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(
                              gtint_t(1),
                              gtint_t(2),
                              gtint_t(3),
                              gtint_t(4),
                              gtint_t(5),
                              gtint_t(6),
                              gtint_t(7),
                              gtint_t(8),
                              gtint_t(9),
                              gtint_t(12),
                              gtint_t(15),
                              gtint_t(16),
                              gtint_t(17),
                              gtint_t(24),
                              gtint_t(31),
                              gtint_t(32),
                              gtint_t(33),
                              gtint_t(48),
                              gtint_t(63),
                              gtint_t(64),
                              gtint_t(65),
                              gtint_t(100),
                              gtint_t(127)),
            ::testing::Values(gtint_t(1)),   // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Unit stride with long vectors and mixed fringes.
#ifdef K_bli_snorm2fv_zen4_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen4_int_unb_var1_largeUnitStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen4_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(
                              gtint_t(128),
                              gtint_t(129),
                              gtint_t(191),
                              gtint_t(192),
                              gtint_t(255),
                              gtint_t(256),
                              gtint_t(1000)),
            ::testing::Values(gtint_t(1)),   // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Strides handled by the window path: full windows and masked tails.
#ifdef K_bli_snorm2fv_zen4_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen4_int_unb_var1_windowStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen4_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(
                              gtint_t(1),
                              gtint_t(2),
                              gtint_t(3),
                              gtint_t(4),
                              gtint_t(7),
                              gtint_t(8),
                              gtint_t(9),
                              gtint_t(15),
                              gtint_t(16),
                              gtint_t(17),
                              gtint_t(31),
                              gtint_t(32),
                              gtint_t(33),
                              gtint_t(63),
                              gtint_t(64),
                              gtint_t(65),
                              gtint_t(127),
                              gtint_t(128),
                              gtint_t(255)),
            ::testing::Values(gtint_t(2), gtint_t(3), gtint_t(4), gtint_t(5), gtint_t(6), gtint_t(7), gtint_t(8), gtint_t(9), gtint_t(10), gtint_t(11), gtint_t(12), gtint_t(13), gtint_t(14), gtint_t(15)),   // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

// Strides handled by the gather path: every block size and masked tail.
#ifdef K_bli_snorm2fv_zen4_int_unb_var1
INSTANTIATE_TEST_SUITE_P(
        bli_snorm2fv_zen4_int_unb_var1_gatherStrides,
        snrm2Generic,
        ::testing::Combine(
            ::testing::Values(K_bli_snorm2fv_zen4_int_unb_var1), // ukr function
            // m size of vector
            ::testing::Values(
                              gtint_t(1),
                              gtint_t(2),
                              gtint_t(7),
                              gtint_t(8),
                              gtint_t(9),
                              gtint_t(15),
                              gtint_t(16),
                              gtint_t(17),
                              gtint_t(31),
                              gtint_t(32),
                              gtint_t(33),
                              gtint_t(63),
                              gtint_t(64),
                              gtint_t(65),
                              gtint_t(127),
                              gtint_t(128),
                              gtint_t(135),
                              gtint_t(255)),
            ::testing::Values(gtint_t(16), gtint_t(17), gtint_t(31), gtint_t(32), gtint_t(100)),   // stride size for x
            ::testing::Values(true, false)                 // is_memory_test
        ),
        ::nrm2UKRPrint<float>()
    );
#endif

#endif
