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

#pragma once

#include "level2/trsv/test_trsv.h"

#define TRSV_UKR_FT( ctype, name ) \
typedef void (*name) \
     ( \
       uplo_t, trans_t, diag_t, dim_t, \
       ctype*, ctype*, inc_t, inc_t, ctype*, inc_t, cntx_t* \
     );

TRSV_UKR_FT( float,    strsv_ker_ft )
TRSV_UKR_FT( double,   dtrsv_ker_ft )
TRSV_UKR_FT( scomplex, ctrsv_ker_ft )
TRSV_UKR_FT( dcomplex, ztrsv_ker_ft )

#undef TRSV_UKR_FT

template<typename T, typename FT>
void test_trsv_ukr
     (
       FT ukr_fp,
       char storage,
       char uploa,
       char transa,
       char diaga,
       gtint_t n,
       T alpha,
       gtint_t incx,
       gtint_t lda_inc,
       double thresh,
       bool is_memory_test
     )
{
    const gtint_t lda =
        testinghelpers::get_leading_dimension( storage, 'n', n, n, lda_inc );
    const dim_t size_a =
        testinghelpers::matsize( storage, 'n', n, n, lda ) * sizeof(T);
    const dim_t size_x = testinghelpers::buff_dim( n, incx ) * sizeof(T);

    testinghelpers::ProtectedBuffer a_buf( size_a, false, is_memory_test );
    testinghelpers::ProtectedBuffer x_buf( size_x, false, is_memory_test );

    T* a = static_cast<T*>( a_buf.greenzone_1 );
    T* x_storage = static_cast<T*>( x_buf.greenzone_1 );
    T* x_call = trsv_blis_call_ptr( x_storage, n, incx );

    // Tiny bounds truncate to zero in integer-data builds; [1,3] guarantees
    // deterministic nonzero inputs, at the cost of sign variety.
    get_pool<T, 1, 3>().set_index( n, n, lda_inc );
    get_pool<T, 1, 3>().randomgenerators( storage, n, n, a, lda );
    get_pool<T, 1, 3>().randomgenerators( n, incx, x_storage );
    make_trsv_well_conditioned<T>( storage, uploa, n, a, lda );

    std::vector<T> x_ref( testinghelpers::buff_dim( n, incx ) );
    memcpy( x_ref.data(), x_storage, size_x );

    uplo_t uplo;
    trans_t trans;
    diag_t diag;
    testinghelpers::char_to_blis_uplo( uploa, &uplo );
    testinghelpers::char_to_blis_trans( transa, &trans );
    testinghelpers::char_to_blis_diag( diaga, &diag );

    const inc_t rs_a = ( storage == 'c' || storage == 'C' ) ? 1 : lda;
    const inc_t cs_a = ( storage == 'c' || storage == 'C' ) ? lda : 1;

    testinghelpers::ProtectedBuffer::start_signal_handler();
    try
    {
        ukr_fp
        (
          uplo, trans, diag, n, &alpha, a, rs_a, cs_a, x_call, incx, nullptr
        );
        if ( is_memory_test )
        {
            memcpy( a_buf.greenzone_2, a_buf.greenzone_1, size_a );
            memcpy( x_buf.greenzone_2, x_ref.data(), size_x );
            T* x_storage_2 = static_cast<T*>( x_buf.greenzone_2 );
            T* x_call_2 = trsv_blis_call_ptr( x_storage_2, n, incx );
            ukr_fp
            (
              uplo, trans, diag, n, &alpha,
              static_cast<T*>( a_buf.greenzone_2 ), rs_a, cs_a,
              x_call_2, incx, nullptr
            );
        }
    }
    catch ( const std::exception& )
    {
        testinghelpers::ProtectedBuffer::stop_signal_handler();
        FAIL() << "TRSV kernel memory test failed";
    }
    testinghelpers::ProtectedBuffer::stop_signal_handler();

    testinghelpers::ref_trsv<T>
    (
      storage, uploa, transa, diaga, n, &alpha, a, lda, x_ref.data(), incx
    );
    computediff<T>( "x", n, x_storage, x_ref.data(), incx, thresh );
}

template<typename T, typename FT>
class trsvUKRPrint
{
public:
    std::string operator()
    (
      testing::TestParamInfo
      <
        std::tuple
        <
          FT, char, char, char, char, gtint_t, T, gtint_t, gtint_t, bool
        >
      > info
    ) const
    {
        const auto& p = info.param;
        const char storage = std::get<1>(p);
        const char uploa = std::get<2>(p);
        const char transa = std::get<3>(p);
        const char diaga = std::get<4>(p);
        const gtint_t n = std::get<5>(p);
        const T alpha = std::get<6>(p);
        const gtint_t incx = std::get<7>(p);
        const gtint_t lda_inc = std::get<8>(p);
        const bool is_memory_test = std::get<9>(p);

        std::string name = "stor_" + std::string( 1, storage );
        name += "_uploa_" + std::string( 1, uploa );
        name += "_transa_" + std::string( 1, transa );
        name += "_diaga_" + std::string( 1, diaga );
        name += "_n_" + std::to_string( n );
        name += "_alpha_" + testinghelpers::get_value_string( alpha );
        name += "_incx_" + testinghelpers::get_value_string( incx );
        name += "_lda_i" + std::to_string( lda_inc );
        name += is_memory_test ? "_mem_test_enabled" : "_mem_test_disabled";
        return name;
    }
};
