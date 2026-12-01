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
 * zen TRSV kernel instantiation file.
 *
 * Tile parameters chosen for AVX2 (YMM registers, 256-bit wide):
 *   float   : MR=32 (4 YMM), NR=8
 *   double  : MR=16 (4 YMM), NR=8
 *   scomplex: MR=16 (4 YMM), NR=4
 *   dcomplex: MR=8  (4 YMM), NR=4
 */
#include "immintrin.h"
#include "blis.h"

#define ARCH_SIMD_BITS   256
#define TRSV_ARCH_SUFFIX zen_int

// Compile-time defaults required by the shared generator. AVX2 runtime MT is
// disabled pending tuning; these currently match the AVX-512 (zen4) values.
// Base rows per block, per type and form:
#define TRSV_MT_B_s_n 64
#define TRSV_MT_B_s_t 64
#define TRSV_MT_B_d_n 64
#define TRSV_MT_B_d_t 64
#define TRSV_MT_B_c_n 32
#define TRSV_MT_B_c_t 64
#define TRSV_MT_B_z_n 32
#define TRSV_MT_B_z_t 64
#define TRSV_MT_MIN_M       256   // smaller m runs on one thread
#define TRSV_MT_GROW_ROWS   512   // from this many rows per thread, blocks are
#define TRSV_MT_GROW_FACTOR 4     // this many times the base rows

#include "bli_pp_common.h"
#include "bli_trsv_impl.h"

// expands to: static kernels bli_<ch>trsv_{n,t}_zen_int_<MR>x<NR> and the roots
//             bli_<ch>trsv_n_zen_int / bli_<ch>trsv_t_zen_int
GENERATE_KERNEL(float,    s, 32, 8)
GENERATE_KERNEL(double,   d, 16, 8)
GENERATE_KERNEL(scomplex, c, 16, 4)
GENERATE_KERNEL(dcomplex, z,  8, 4)
