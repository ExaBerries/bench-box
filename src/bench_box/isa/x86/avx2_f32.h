#pragma once

namespace bench_box {
	namespace simd {
		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f permutevar8f(const reg8f& a, const reg8i32& idx) noexcept {
			return _mm256_permutevar8x32_ps(a, idx);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4f cvt4d_to_4f(const reg4d& a) noexcept {
			return _mm256_cvtpd_ps(a);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f cvt8i32_to_8f(const reg8i32& a) noexcept {
			return _mm256_cvtepi32_ps(a);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f cast8i32_to_8f(const reg8i32& a) noexcept {
			return _mm256_castsi256_ps(a);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f cvt8bf16_to_8f(const reg8i16& a) noexcept {
			return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a), 16));
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 cast8f_to_8i32(const reg8f& a) noexcept {
			return _mm256_castps_si256(a);
		}

		#if defined(BENCH_BOX_SIMD_F16C)
			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f cvt8f16_to_8f(const reg4i32& a) noexcept {
				return _mm256_cvtph_ps(a);
			}
		#endif

		#if defined(BENCH_BOX_SIMD_FMA)
			// scalar fma into lane 0 only
			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4f fmadd4f_lo(const reg4f& a, const reg4f& b, const reg4f& c) noexcept {
				return _mm_fmadd_ss(a, b, c);
			}

			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4f fmadd4f(const reg4f& a, const reg4f& b, const reg4f& c) noexcept {
				return _mm_fmadd_ps(a, b, c);
			}

			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4f fmsub4f(const reg4f& a, const reg4f& b, const reg4f& c) noexcept {
				return _mm_fmsub_ps(a, b, c);
			}

			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4f fmnadd4f(const reg4f& a, const reg4f& b, const reg4f& c) noexcept {
				return _mm_fnmadd_ps(a, b, c);
			}

			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg4f fmnsub4f(const reg4f& a, const reg4f& b, const reg4f& c) noexcept {
				return _mm_fnmsub_ps(a, b, c);
			}

			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f fmadd8f(const reg8f& a, const reg8f& b, const reg8f& c) noexcept {
				return _mm256_fmadd_ps(a, b, c);
			}

			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f fmsub8f(const reg8f& a, const reg8f& b, const reg8f& c) noexcept {
				return _mm256_fmsub_ps(a, b, c);
			}

			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f fmnadd8f(const reg8f& a, const reg8f& b, const reg8f& c) noexcept {
				return _mm256_fnmadd_ps(a, b, c);
			}

			[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8f fmnsub8f(const reg8f& a, const reg8f& b, const reg8f& c) noexcept {
				return _mm256_fnmsub_ps(a, b, c);
			}
		#endif
	} // namespace simd
} // namespace bench_box
