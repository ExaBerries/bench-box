#pragma once
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)

#define BENCH_BOX_SIMD_SSE2
#define BENCH_BOX_SIMD_REG2D
#define BENCH_BOX_SIMD_REG4F
#define BENCH_BOX_SIMD_REG4I32
#define BENCH_BOX_SIMD_REG8I16
#define BENCH_BOX_SIMD_REG16I8

#if defined(__SSE4_1__)
	#define BENCH_BOX_SIMD_SSE4_1
#endif

#include <bench_box/isa/isa_macro.h>
#include <cstdint>
#include <immintrin.h>

namespace bench_box {
	namespace simd {
		using reg2d = __m128d;
		using reg4f = __m128;
		using reg4i32 = __m128i;
		using reg8i16 = __m128i;
		using reg16i8 = __m128i;
	} // namespace simd
} // namespace bench_box

#include "sse2_f64.h"
#include "sse2_f32.h"
#include "sse2_i32.h"
#include "sse2_gather.h"

#endif
