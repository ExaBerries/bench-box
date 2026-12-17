#pragma once
#if defined(__AVXNECONVERT__)
#define BENCH_BOX_SIMD_AVX_NE_CONVERT

#include <bit>

namespace bench_box {
	namespace simd {
		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f bcstnebf16_to_8f(const void* data) noexcept {
			return _mm256_bcstnebf16_ps(data);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f bcstnesh_to_8f(const void* data) noexcept {
			return _mm256_bcstnesh_ps(data);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f cvtneebf16_to_8f(const void* data) noexcept {
			return _mm256_cvtneebf16_ps(reinterpret_cast<const __m256bh*>(data));
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f cvtneobf16_to_8f(const void* data) noexcept {
			return _mm256_cvtneobf16_ps(reinterpret_cast<const __m256bh*>(data));
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f cvtneeph_to_8f(const void* data) noexcept {
			return _mm256_cvtneeph_ps(reinterpret_cast<const __m256h*>(data));
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f cvtneoph_to_8f(const void* data) noexcept {
			return _mm256_cvtneoph_ps(reinterpret_cast<const __m256h*>(data));
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4i32 cvt8f_to_8bf16(const reg8f& a) noexcept {
			return std::bit_cast<reg4i32>(_mm256_cvtneps_avx_pbh(a));
		}
	} // namespace simd
} // namespace bench_box

#endif
