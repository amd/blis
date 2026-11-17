/*

   BLIS
   An object-based framework for developing high-performance BLAS-like
   libraries.

   Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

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

#include "blis.h"
#define BLIS_ASM_SYNTAX_ATT
#include "bli_x86_asm_macros.h"

// The length is the per-thread chunk seen by the wrappers, not the caller's n.
// On Zen5 (EPYC 9755) the vector loops fall off once x and y together outgrow
// the 48 KiB L1 (~3400 doubles), and from there rep movsb beats the biway
// kernel at every length: 1.3-2.2x faster when the data is cache resident and
// 1.1-1.2x when it is cold, single threaded or up to one CCD. So the biway band
// is empty and rep takes over directly at this size. The limit is expressed in
// bytes so each datatype converts it to its own element count. Re-validate per
// microarchitecture.
#define REP_MOVS_THRESHOLD_BYTES ( 3368 * sizeof( double ) )

/*
    Copies nbytes bytes from x to y using the x86 fast-string (ERMSB) engine.
    x and y must not overlap; the copy proceeds strictly front to back.
*/
static void bli_copyv_zen5_rep_movsb
(
    void*       restrict y,
    const void* restrict x,
    size_t               nbytes
)
{
    /*
        rdi, rsi and rcx are read-write: rep movsb advances the two pointers
        and decrements the count to zero.

        Both the SysV and Windows x64 ABIs guarantee DF = 0 on function
        entry, so the direction flag does not need to be cleared.
    */
    if ( nbytes != 0 )
    {
        begin_asm()

        /*
            rdi  <-  y       (advanced by rep movsb)
            rsi  <-  x       (advanced by rep movsb)
            rcx  <-  nbytes  (decremented to zero)
        */
        //x86 rep movsb instruction internally uses rsi and rdi as the source and destination pointers
        //and rcx as the counter register
        rep_movsb()

        end_asm
        (
            : // output operands
            [y]      "+D"    (y), //compiler will fill rdi with y
            [x]      "+S"    (x), //compiler will fill rsi with x
            [nbytes] "+c"    (nbytes) //compiler will fill rcx with nbytes
            : // input operands
            : // register clobber list
            "memory"
        )
    }
}

/*
    Functionality
    -------------

    This function copies a vector x to a vector y for
    type double.

    y := conj?(x)

    Function Signature
    -------------------

    * 'conjx' - Variable specified if x needs to be conjugated
    * 'n' - Length of the array passed
    * 'x' - Double pointer pointing to an array
    * 'y' - Double pointer pointing to an array
    * 'incx' - Stride to point to the next element in x array
    * 'incy' - Stride to point to the next element in y array
    * 'cntx' - BLIS context object

    Exception
    ----------

    None

    Deviation from BLAS
    --------------------

    None

    Undefined behaviour
    -------------------

    1. The kernel results in undefined behaviour when n < 0, incx < 1 and incy < 1.
       The expectation is that these are standard BLAS exceptions and should be handled in
       a higher layer
*/

// This function is a wrapper function used to select the appropriate kernel based on the vector length and vector strides
void bli_dcopyv_zen5_asm
(
    conj_t           conjx,
    dim_t            n,
    double*  restrict x, dim_t incx,
    double*  restrict y, dim_t incy,
    cntx_t* restrict cntx
)
{
    AOCL_DTL_TRACE_ENTRY(AOCL_DTL_LEVEL_TRACE_2)

    // Initialize local pointers.
    double *x0 = x;
    double *y0 = y;
    uint64_t n0 = (uint64_t)n;

    /* Function pointer declaration for the function
       that will be used by this API. */
    dcopyv_ker_ft copyv_ker_ptr = NULL;    // DCOPYV kernel function pointer

    // Selecting the kernel based on the vector length
    if ( n0 <= REP_MOVS_THRESHOLD_BYTES / sizeof( double ) )
        copyv_ker_ptr = bli_dcopyv_zen4_asm;
    else
        copyv_ker_ptr = bli_dcopyv_zen5_rep_asm;

    // Invoke the function pointer.
    copyv_ker_ptr
    (
        conjx,
        n0,
        x0, incx,
        y0, incy,
        cntx
    );

    AOCL_DTL_TRACE_EXIT(AOCL_DTL_LEVEL_TRACE_2)
    return;
}
// --------------------------------------------------------------------------------------

/*
    Functionality
    -------------

    This function copies a vector x to a vector y for
    type double, using the x86 fast-string (ERMSB) engine
    rather than an explicit vector load/store loop.

    y := conj?(x)

    Function Signature
    -------------------

    * 'conjx' - Variable specified if x needs to be conjugated
    * 'n' - Length of the array passed
    * 'x' - Double pointer pointing to an array
    * 'y' - Double pointer pointing to an array
    * 'incx' - Stride to point to the next element in x array
    * 'incy' - Stride to point to the next element in y array
    * 'cntx' - BLIS context object

    Exception
    ----------

    None

    Deviation from BLAS
    --------------------

    None

    Undefined behaviour
    -------------------

    1. The kernel results in undefined behaviour when n < 0, incx < 1 and incy < 1.
       The expectation is that these are standard BLAS exceptions and should be handled in
       a higher layer

    2. x and y must not overlap. BLAS copy does not define overlapping semantics,
       and the copy below proceeds strictly front to back.
*/

// This function is used to copy the vector x to vector y using the fast-string engine
void bli_dcopyv_zen5_rep_asm
(
    conj_t           conjx,
    dim_t            n,
    double*  restrict x, dim_t incx,
    double*  restrict y, dim_t incy,
    cntx_t* restrict cntx
)
{
    AOCL_DTL_TRACE_ENTRY(AOCL_DTL_LEVEL_TRACE_3)

    // Initialize local pointers.
    double *x0 = x;
    double *y0 = y;

    // Typecast int to 64 bit
    uint64_t n0 = (uint64_t)n;

    // If the vector dimension is zero return early.
    if (bli_zero_dim1(n0))
    {
        AOCL_DTL_TRACE_EXIT(AOCL_DTL_LEVEL_TRACE_3)
        return;
    }

    if ( incx == 1 && incy == 1 )
    {
        bli_copyv_zen5_rep_movsb( y0, x0, ( size_t )n0 * sizeof( double ) );

        AOCL_DTL_TRACE_EXIT(AOCL_DTL_LEVEL_TRACE_3)
        return;
    }

    // Non-unit stride.
    for ( dim_t i = 0; i < n; ++i)
    {
        *y0 = *x0;

        x0 += incx;
        y0 += incy;
    }

    AOCL_DTL_TRACE_EXIT(AOCL_DTL_LEVEL_TRACE_3)
    return;
}
// --------------------------------------------------------------------------------------

/*
    Functionality
    -------------

    This function copies a vector x to a vector y for
    type float.

    y := conj?(x)

    Function Signature
    -------------------

    * 'conjx' - Variable specified if x needs to be conjugated
    * 'n' - Length of the array passed
    * 'x' - Float pointer pointing to an array
    * 'y' - Float pointer pointing to an array
    * 'incx' - Stride to point to the next element in x array
    * 'incy' - Stride to point to the next element in y array
    * 'cntx' - BLIS context object

    Exception
    ----------

    None

    Deviation from BLAS
    --------------------

    None

    Undefined behaviour
    -------------------

    1. The kernel results in undefined behaviour when n < 0, incx < 1 and incy < 1.
       The expectation is that these are standard BLAS exceptions and should be handled in
       a higher layer
*/

// This function is a wrapper function used to select the appropriate kernel based on the vector length and vector strides
void bli_scopyv_zen5_asm
(
    conj_t           conjx,
    dim_t            n,
    float*  restrict x, dim_t incx,
    float*  restrict y, dim_t incy,
    cntx_t* restrict cntx
)
{
    AOCL_DTL_TRACE_ENTRY(AOCL_DTL_LEVEL_TRACE_2)

    // Initialize local pointers.
    float *x0 = x;
    float *y0 = y;
    dim_t n0 = n;

    /* Function pointer declaration for the function
       that will be used by this API. */
    scopyv_ker_ft copyv_ker_ptr = NULL;    // SCOPYV kernel function pointer

    // Selecting the kernel based on the vector length
    if ( n0 <= REP_MOVS_THRESHOLD_BYTES / sizeof( float ) )
        copyv_ker_ptr = bli_scopyv_zen4_asm;
    else
        copyv_ker_ptr = bli_scopyv_zen5_rep_asm;

    // Invoke the function pointer.
    copyv_ker_ptr
    (
        conjx,
        n0,
        x0, incx,
        y0, incy,
        cntx
    );

    AOCL_DTL_TRACE_EXIT(AOCL_DTL_LEVEL_TRACE_2)
    return;
}
// --------------------------------------------------------------------------------------

/*
    Functionality
    -------------

    This function copies a vector x to a vector y for
    type float, using the x86 fast-string (ERMSB) engine
    rather than an explicit vector load/store loop.

    y := conj?(x)

    Function Signature
    -------------------

    * 'conjx' - Variable specified if x needs to be conjugated
    * 'n' - Length of the array passed
    * 'x' - Float pointer pointing to an array
    * 'y' - Float pointer pointing to an array
    * 'incx' - Stride to point to the next element in x array
    * 'incy' - Stride to point to the next element in y array
    * 'cntx' - BLIS context object

    Exception
    ----------

    None

    Deviation from BLAS
    --------------------

    None

    Undefined behaviour
    -------------------

    1. The kernel results in undefined behaviour when n < 0, incx < 1 and incy < 1.
       The expectation is that these are standard BLAS exceptions and should be handled in
       a higher layer

    2. x and y must not overlap. BLAS copy does not define overlapping semantics,
       and the copy below proceeds strictly front to back.
*/

// This function is used to copy the vector x to vector y using the fast-string engine
void bli_scopyv_zen5_rep_asm
(
    conj_t           conjx,
    dim_t            n,
    float*  restrict x, dim_t incx,
    float*  restrict y, dim_t incy,
    cntx_t* restrict cntx
)
{
    AOCL_DTL_TRACE_ENTRY(AOCL_DTL_LEVEL_TRACE_3)

    // Initialize local pointers.
    float *x0 = x;
    float *y0 = y;

    // Initialize local dimension.
    dim_t n0 = n;

    // If the vector dimension is zero return early.
    if (bli_zero_dim1(n0))
    {
        AOCL_DTL_TRACE_EXIT(AOCL_DTL_LEVEL_TRACE_3)
        return;
    }

    if ( incx == 1 && incy == 1 )
    {
        bli_copyv_zen5_rep_movsb( y0, x0, ( size_t )n0 * sizeof( float ) );

        AOCL_DTL_TRACE_EXIT(AOCL_DTL_LEVEL_TRACE_3)
        return;
    }

    // Non-unit stride.
    for ( dim_t i = 0; i < n; ++i)
    {
        *y0 = *x0;

        x0 += incx;
        y0 += incy;
    }

    AOCL_DTL_TRACE_EXIT(AOCL_DTL_LEVEL_TRACE_3)
    return;
}