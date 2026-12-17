#pragma once
#if defined(__AVX2__)

#define BENCH_BOX_SIMD_AVX2
#define BENCH_BOX_SIMD_REG4I64
#define BENCH_BOX_SIMD_REG8I32
#define BENCH_BOX_SIMD_REG16I16
#define BENCH_BOX_SIMD_REG32I8

// MSVC does not define __FMA__, but /arch:AVX2 implies FMA
#if defined(__FMA__) || defined(_MSC_VER)
	#define BENCH_BOX_SIMD_FMA
#endif

#if defined(__F16C__)
	#define BENCH_BOX_SIMD_F16C
#endif

#include <bench_box/isa/isa_macro.h>
#include <cstdint>
#include <immintrin.h>

namespace bench_box {
	namespace simd {
		using reg4i64 = __m256i;

		using reg8i32 = __m256i;

		using reg16i16 = __m256i;

		using reg32i8 = __m256i;
	} // namespace simd
} // namespace bench_box

#include "avx2_f64.h"
#include "avx2_f32.h"
#include "avx2_i32.h"
#include "avx2_i64.h"
#include "avx2_i16.h"
#include "avx_vnni.h"
#include "avx_vnni_int8.h"
#include "avx_vnni_int16.h"
#include "avx_ifma.h"
#include "avx_ne_convert.h"
#include "avx2_gather.h"
#include "avx2_scatter.h"

#endif
