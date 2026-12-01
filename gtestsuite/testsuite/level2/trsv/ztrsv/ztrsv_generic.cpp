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

#include <gtest/gtest.h>
#include "level2/trsv/test_trsv.h"

class ztrsvGeneric :
        public ::testing::TestWithParam<std::tuple<char,       // storage format
                                                   char,       // uplo
                                                   char,       // trans
                                                   char,       // diag
                                                   gtint_t,    // n
                                                   dcomplex,   // alpha
                                                   gtint_t,    // incx
                                                   gtint_t,    // ld_inc
                                                   bool>> {};  // is memory test

TEST_P( ztrsvGeneric, API )
{
    using T = dcomplex;
    //----------------------------------------------------------
    // Initialize values from the parameters passed through
    // test suite instantiation (INSTANTIATE_TEST_SUITE_P).
    //----------------------------------------------------------
    // matrix storage format(row major, column major)
    char storage = std::get<0>(GetParam());
    // denotes whether matrix A is u,l
    char uploa = std::get<1>(GetParam());
    // denotes whether matrix A is n,c,t,h
    char transa = std::get<2>(GetParam());
    // denotes whether matrix diag is u,n
    char diaga = std::get<3>(GetParam());
    // matrix size n
    gtint_t n  = std::get<4>(GetParam());
    // specifies alpha value
    T alpha = std::get<5>(GetParam());
    // increment for x (incx):
    gtint_t incx = std::get<6>(GetParam());
    // lda increment.
    // If increment is zero, then the array size matches the matrix size.
    // If increment are nonnegative, the array size is bigger than the matrix size.
    gtint_t lda_inc = std::get<7>(GetParam());
    bool is_mem_test = std::get<8>(GetParam());

    // Set the threshold for the errors:
    // Check gtestsuite trsv.h or netlib source code for reminder of the
    // functionality from which we estimate operation count per element
    // of output, and hence the multiplier for epsilon.
    double thresh;
    if (n == 0 || alpha == T{0.0})
        thresh = 0.0;
    else
    {
        // Threshold adjustment
#ifdef BLIS_INT_ELEMENT_TYPE
        double adj = 1.0;
#else
        double adj = 5.0;
#endif
        if(alpha == T{1.0})
          thresh = adj*2*n*testinghelpers::getEpsilon<T>();
        else
          thresh = adj*3*n*testinghelpers::getEpsilon<T>();
    }
    //----------------------------------------------------------
    //     Call test body using these parameters
    //----------------------------------------------------------

#ifdef OPENMP_NESTED_1diff
    #pragma omp parallel default(shared)
    {
	vary_num_threads();
        //std::cout << "Inside 1diff parallel regions\n";
        test_trsv<T>( storage, uploa, transa, diaga, n, alpha, lda_inc, incx, thresh, is_mem_test );
    }
#elif OPENMP_NESTED_2
    #pragma omp parallel default(shared)
    {
    #pragma omp parallel default(shared)
    {
        //std::cout << "Inside 2 parallel regions\n";
        test_trsv<T>( storage, uploa, transa, diaga, n, alpha, lda_inc, incx, thresh, is_mem_test );
    }
    }
#elif OPENMP_NESTED_1
    #pragma omp parallel default(shared)
    {
        //std::cout << "Inside 1 parallel region\n";
        test_trsv<T>( storage, uploa, transa, diaga, n, alpha, lda_inc, incx, thresh, is_mem_test );
    }
#else
        //std::cout << "Not inside parallel region\n";
        test_trsv<T>( storage, uploa, transa, diaga, n, alpha, lda_inc, incx, thresh, is_mem_test );
#endif
}

// Small: exhaustive m=1..40 with representative direct-dispatch forms.
INSTANTIATE_TEST_SUITE_P(
        SmallAxpy,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('c'),
            ::testing::Values('l'),
            ::testing::Values('n'),
            ::testing::Values('n'),
            ::testing::Range(gtint_t(1), gtint_t(41), gtint_t(1)),
            ::testing::Values(dcomplex{1.0,0.0}),
            ::testing::Values(gtint_t(1)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

#ifndef TEST_BLAS_LIKE
INSTANTIATE_TEST_SUITE_P(
        SmallDot,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('r'),
            ::testing::Values('u'),
            ::testing::Values('n'),
            ::testing::Values('u'),
            ::testing::Range(gtint_t(1), gtint_t(41), gtint_t(1)),
            ::testing::Values(dcomplex{1.0,0.0}),
            ::testing::Values(gtint_t(2)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

#endif

INSTANTIATE_TEST_SUITE_P(
        SmallTranspose,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('c'),
            ::testing::Values('l'),
            ::testing::Values('t','c'),
            ::testing::Values('n'),
            ::testing::Range(gtint_t(1), gtint_t(41), gtint_t(1)),
            ::testing::Values(dcomplex{1.0,0.0}),
            ::testing::Values(gtint_t(1)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

// Mid: sparse sizes below the datatype-specific dynamic MT threshold.
INSTANTIATE_TEST_SUITE_P(
        Mid,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('c'
#ifndef TEST_BLAS_LIKE
                             ,'r'
#endif
            ),
            ::testing::Values('l','u'),
            ::testing::Values('n','t','c'),
            ::testing::Values('n','u'),
            ::testing::Values(41,63,64,65,127,128,129,255),
            ::testing::Values(dcomplex{1.0,0.0}),
            ::testing::Values(gtint_t(1)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

INSTANTIATE_TEST_SUITE_P(
        MidPackedStrides,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('c'
#ifndef TEST_BLAS_LIKE
                             ,'r'
#endif
            ),
            ::testing::Values('l'),
            ::testing::Values('n','c'),
            ::testing::Values('u'),
            ::testing::Values(65,257),
            ::testing::Values(dcomplex{1.0,0.0}
#ifdef TEST_BLIS_TYPED
            , dcomplex{1.25,-0.75}
#endif
            ),
            ::testing::Values(gtint_t(2),gtint_t(-1),gtint_t(-2)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

// Large: one focused instance for each axpy/dot storage path.
INSTANTIATE_TEST_SUITE_P(
        LargeAxpyCol,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('c'),
            ::testing::Values('l'),
            ::testing::Values('n'),
            ::testing::Values('n'),
            ::testing::Values(319,320,321,511,512,513),
            ::testing::Values(dcomplex{1.0,0.0}),
            ::testing::Values(gtint_t(1)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

#ifndef TEST_BLAS_LIKE
INSTANTIATE_TEST_SUITE_P(
        LargeAxpyRow,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('r'),
            ::testing::Values('u'),
            ::testing::Values('c'),
            ::testing::Values('u'),
            ::testing::Values(319,320,321,511,512,513),
            ::testing::Values(dcomplex{1.0,0.0}),
            ::testing::Values(gtint_t(-1)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

INSTANTIATE_TEST_SUITE_P(
        LargeDotRow,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('r'),
            ::testing::Values('l'),
            ::testing::Values('n'),
            ::testing::Values('u'),
            ::testing::Values(319,320,321,511,512,513),
            ::testing::Values(dcomplex{1.0,0.0}),
            ::testing::Values(gtint_t(2)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

#endif

INSTANTIATE_TEST_SUITE_P(
        LargeDotCol,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('c'),
            ::testing::Values('u'),
            ::testing::Values('c'),
            ::testing::Values('n'),
            ::testing::Values(319,320,321,511,512,513),
            ::testing::Values(dcomplex{1.0,0.0}),
            ::testing::Values(gtint_t(-2)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(false)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

// EarlyReturn: m=0 and typed alpha=0, including negative copy stride.
INSTANTIATE_TEST_SUITE_P(
        EarlyReturn,
        ztrsvGeneric,
        ::testing::Combine(
            ::testing::Values('c'
#ifndef TEST_BLAS_LIKE
                             ,'r'
#endif
            ),
            ::testing::Values('l'),
            ::testing::Values('n','c'),
            ::testing::Values('n'),
            ::testing::Values(0,33,257),
            ::testing::Values(dcomplex{1.0,0.0}
#ifdef TEST_BLIS_TYPED
            , dcomplex{0.0,0.0}
#endif
            ),
            ::testing::Values(gtint_t(1),gtint_t(-2)),
            ::testing::Values(gtint_t(3)),
            ::testing::Values(true)
        ),
        ::trsvGenericPrint<dcomplex>()
    );

TEST( ztrsvWorkspace, EffectiveUpperMisalignedX )
{
    const gtint_t m = 512;
    test_trsv_controlled_mt<dcomplex>
    (
      BLIS_DCOMPLEX, false, 32, 2,
      'c', 'u', 'n', 'n', m,
      10.0 * m * testinghelpers::getEpsilon<dcomplex>(),
      false, true
    );
}

TEST( ztrsvBlockGrowth, AxpyEffectiveLowerNonunitTwoThreads )
{
    const gtint_t m = 1104;
    test_trsv_controlled_mt<dcomplex>
    (
      BLIS_DCOMPLEX, false, 32, 2,
      'c', 'l', 'n', 'n', m,
      10.0 * m * testinghelpers::getEpsilon<dcomplex>(),
      true, false
    );
}

TEST( ztrsvBlockGrowth, DotEffectiveUpperUnitEightThreads )
{
    const gtint_t m = 4104;
    // Physical lower A becomes effective upper op(A) under transpose.
    test_trsv_controlled_mt<dcomplex>
    (
      BLIS_DCOMPLEX, true, 64, 8,
      'c', 'l', 't', 'u', m,
      10.0 * m * testinghelpers::getEpsilon<dcomplex>(),
      true, false
    );
}
