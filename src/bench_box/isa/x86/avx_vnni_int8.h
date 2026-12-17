#pragma once
#if defined(__AVXVNNIINT8__)
#define BENCH_BOX_SIMD_AVX_VNNI_INT8

namespace bench_box {
	namespace simd {
		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbssd8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpbssd_epi32(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbssds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpbssds_epi32(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbsud8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpbsud_epi32(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbsuds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpbsuds_epi32(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbuud8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpbuud_epi32(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbuuds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpbuuds_epi32(acc, a, b);
		}
	} // namespace simd
} // namespace bench_box

#endif
