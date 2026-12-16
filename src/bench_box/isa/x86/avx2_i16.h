#pragma once

namespace bench_box {
	namespace simd {

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg16i16 cvt16i8_to_16i16(const reg16i8& a) noexcept {
			return _mm256_cvtepi8_epi16(a);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg16i16 cvtu16i8_to_16i16(const reg16i8& a) noexcept {
			return _mm256_cvtepu8_epi16(a);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg8i32 madd16i16(const reg16i16& a, const reg16i16& b) noexcept {
			return _mm256_madd_epi16(a, b);
		}
	} // namespace simd
} // namespace bench_box
