#pragma once
#if defined(__AVXVNNI__)
#define BENCH_BOX_SIMD_AVX_VNNI

// GCC/MSVC name the VEX forms with an _avx_ suffix, Clang only provides the unsuffixed names.
#if defined(__clang__)
	#define BENCH_BOX_SIMD_VNNI_INTRIN(name) _mm256_##name##_epi32
#else
	#define BENCH_BOX_SIMD_VNNI_INTRIN(name) _mm256_##name##_avx_epi32
#endif

namespace bench_box {
	namespace simd {
		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbusd8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INTRIN(dpbusd)(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbusds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INTRIN(dpbusds)(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwssd8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INTRIN(dpwssd)(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwssds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INTRIN(dpwssds)(acc, a, b);
		}
	} // namespace simd
} // namespace bench_box

#undef BENCH_BOX_SIMD_VNNI_INTRIN
#endif
