#pragma once
#if defined(__AVXVNNIINT16__)
#define BENCH_BOX_SIMD_AVX_VNNI_INT16

// GCC/MSVC name the VEX forms with an _avx_ suffix, Clang only provides the unsuffixed names.
#if defined(__clang__)
	#define BENCH_BOX_SIMD_VNNI_INT16_INTRIN(name) _mm256_##name##_epi32
#else
	#define BENCH_BOX_SIMD_VNNI_INT16_INTRIN(name) _mm256_##name##_avx_epi32
#endif

namespace bench_box {
	namespace simd {
		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwsud8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INT16_INTRIN(dpwsud)(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwsuds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INT16_INTRIN(dpwsuds)(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwusd8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INT16_INTRIN(dpwusd)(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwusds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INT16_INTRIN(dpwusds)(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwuud8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INT16_INTRIN(dpwuud)(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwuuds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return BENCH_BOX_SIMD_VNNI_INT16_INTRIN(dpwuuds)(acc, a, b);
		}
	} // namespace simd
} // namespace bench_box

#undef BENCH_BOX_SIMD_VNNI_INT16_INTRIN
#endif
