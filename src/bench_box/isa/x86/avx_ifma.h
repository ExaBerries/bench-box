#pragma once
#if defined(__AVXIFMA__)
#define BENCH_BOX_SIMD_AVX_IFMA

namespace bench_box {
	namespace simd {
		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4i64 madd52lo4i64(const reg4i64& acc, const reg4i64& a, const reg4i64& b) noexcept {
			return _mm256_madd52lo_avx_epu64(acc, a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4i64 madd52hi4i64(const reg4i64& acc, const reg4i64& a, const reg4i64& b) noexcept {
			return _mm256_madd52hi_avx_epu64(acc, a, b);
		}
	} // namespace simd
} // namespace bench_box

#endif
