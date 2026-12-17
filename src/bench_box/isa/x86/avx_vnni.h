#pragma once
#if defined(__AVXVNNI__)
#define BENCH_BOX_SIMD_AVX_VNNI

namespace bench_box {
	namespace simd {
		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbusd8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpbusd_epi32(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpbusds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpbusds_epi32(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwssd8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpwssd_epi32(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 dpwssds8i32(const reg8i32& acc, const reg8i32& a, const reg8i32& b) noexcept {
			return _mm256_dpwssds_epi32(acc, a, b);
		}
	} // namespace simd
} // namespace bench_box

#endif
