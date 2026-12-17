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

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg32i8 broadcast32i8(const int8_t& value) noexcept {
			return _mm256_set1_epi8(static_cast<char>(value));
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg32i8 packs16i16(const reg16i16& a, const reg16i16& b) noexcept {
			return _mm256_packs_epi16(a, b);
		}

		[[nodiscard]] BENCH_BOX_ALWAYS_INLINE reg32i8 packus16i16(const reg16i16& a, const reg16i16& b) noexcept {
			return _mm256_packus_epi16(a, b);
		}
	} // namespace simd
} // namespace bench_box
