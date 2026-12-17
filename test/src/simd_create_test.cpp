#include <gtest/gtest.h>
#include <bench_box/isa/intrin.h>

#include <cstdint>
#include <cstring>

#if defined(BENCH_BOX_SIMD_SSE2)
TEST(SimdCreate, Sse2) {
	alignas(alignof(bench_box::simd::reg4f)) float floats[4] = {};
	bench_box::simd::store4f(floats[0], bench_box::simd::create4f(1.0f, 2.0f, 3.0f, 4.0f));
	EXPECT_FLOAT_EQ(floats[0], 1.0f);
	EXPECT_FLOAT_EQ(floats[1], 2.0f);
	EXPECT_FLOAT_EQ(floats[2], 3.0f);
	EXPECT_FLOAT_EQ(floats[3], 4.0f);

	alignas(alignof(bench_box::simd::reg2d)) double doubles[2] = {};
	bench_box::simd::store2d(doubles[0], bench_box::simd::create2d(5.0, 6.0));
	EXPECT_DOUBLE_EQ(doubles[0], 5.0);
	EXPECT_DOUBLE_EQ(doubles[1], 6.0);

	alignas(alignof(bench_box::simd::reg4i32)) std::int32_t ints[4] = {};
	bench_box::simd::store4i32(ints[0], bench_box::simd::create4i32(7, 8, 9, 10));
	EXPECT_EQ(ints[0], 7);
	EXPECT_EQ(ints[1], 8);
	EXPECT_EQ(ints[2], 9);
	EXPECT_EQ(ints[3], 10);
}
#endif

#if defined(BENCH_BOX_SIMD_AVX)
TEST(SimdCreate, Avx) {
	alignas(alignof(bench_box::simd::reg8f)) float floats[8] = {};
	bench_box::simd::store8f(floats[0], bench_box::simd::create8f(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f));
	for (int i = 0; i < 8; i++) {
		EXPECT_FLOAT_EQ(floats[i], static_cast<float>(i + 1));
	}

	alignas(alignof(bench_box::simd::reg4d)) double doubles[4] = {};
	bench_box::simd::store4d(doubles[0], bench_box::simd::create4d(9.0, 10.0, 11.0, 12.0));
	for (int i = 0; i < 4; i++) {
		EXPECT_DOUBLE_EQ(doubles[i], static_cast<double>(i + 9));
	}

	alignas(alignof(bench_box::simd::reg2i64)) std::int64_t ints[2] = {};
	bench_box::simd::store2i64(ints[0], bench_box::simd::create2i64(13, 14));
	EXPECT_EQ(ints[0], 13);
	EXPECT_EQ(ints[1], 14);
}
#endif

#if defined(BENCH_BOX_SIMD_AVX2)
TEST(SimdCreate, Avx2) {
	alignas(alignof(bench_box::simd::reg8i32)) std::int32_t ints32[8] = {};
	bench_box::simd::store8i32(ints32[0], bench_box::simd::create8i32(1, 2, 3, 4, 5, 6, 7, 8));
	for (int i = 0; i < 8; i++) {
		EXPECT_EQ(ints32[i], i + 1);
	}

	alignas(alignof(bench_box::simd::reg4i64)) std::int64_t ints64[4] = {};
	bench_box::simd::store4i64(ints64[0], bench_box::simd::create4i64(9, 10, 11, 12));
	for (int i = 0; i < 4; i++) {
		EXPECT_EQ(ints64[i], i + 9);
	}
}

TEST(SimdCreate, Avx2Bf16Convert) {
	alignas(16) std::uint16_t halves[8] = {0x0000, 0x3F80, 0xBF80, 0x4000, 0xC000, 0x3F00, 0xBF00, 0x4040};
	alignas(alignof(bench_box::simd::reg4i32)) std::int32_t words[4] = {};
	std::memcpy(words, halves, sizeof(halves));
	alignas(alignof(bench_box::simd::reg8f)) float out[8] = {};
	bench_box::simd::store8f(out[0], bench_box::simd::cvt8bf16_to_8f(bench_box::simd::load4i32(words[0])));
	const float expected[8] = {0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 0.5f, -0.5f, 3.0f};
	for (int i = 0; i < 8; i++) {
		EXPECT_FLOAT_EQ(out[i], expected[i]);
	}
}
#endif

#if defined(BENCH_BOX_SIMD_AVX512F)
TEST(SimdCreate, Avx512) {
	alignas(alignof(bench_box::simd::reg16f)) float floats[16] = {};
	bench_box::simd::store16f(floats[0], bench_box::simd::create16f(
		1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
		9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f
	));
	for (int i = 0; i < 16; i++) {
		EXPECT_FLOAT_EQ(floats[i], static_cast<float>(i + 1));
	}

	alignas(alignof(bench_box::simd::reg8d)) double doubles[8] = {};
	bench_box::simd::store8d(doubles[0], bench_box::simd::create8d(17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0));
	for (int i = 0; i < 8; i++) {
		EXPECT_DOUBLE_EQ(doubles[i], static_cast<double>(i + 17));
	}

	alignas(alignof(bench_box::simd::reg16i32)) std::int32_t ints32[16] = {};
	bench_box::simd::store16i32(ints32[0], bench_box::simd::create16i32(
		25, 26, 27, 28, 29, 30, 31, 32,
		33, 34, 35, 36, 37, 38, 39, 40
	));
	for (int i = 0; i < 16; i++) {
		EXPECT_EQ(ints32[i], i + 25);
	}

	alignas(alignof(bench_box::simd::reg8i64)) std::int64_t ints64[8] = {};
	bench_box::simd::store8i64(ints64[0], bench_box::simd::create8i64(41, 42, 43, 44, 45, 46, 47, 48));
	for (int i = 0; i < 8; i++) {
		EXPECT_EQ(ints64[i], i + 41);
	}
}

TEST(SimdCreate, Avx512CombineAndConvert) {
	alignas(alignof(bench_box::simd::reg8i32)) std::int32_t lo_data[8] = {1, 2, 3, 4, 5, 6, 7, 8};
	alignas(alignof(bench_box::simd::reg8i32)) std::int32_t hi_data[8] = {9, 10, 11, 12, 13, 14, 15, 16};
	alignas(alignof(bench_box::simd::reg16i32)) std::int32_t combined[16] = {};
	bench_box::simd::store16i32(combined[0], bench_box::simd::reg8i3216i32(
		bench_box::simd::load8i32(lo_data[0]),
		bench_box::simd::load8i32(hi_data[0])));
	for (int i = 0; i < 16; i++) {
		EXPECT_EQ(combined[i], i + 1);
	}

	alignas(16) std::int8_t bytes[16] = {-128, -127, -5, -1, 0, 1, 2, 7, 15, 31, 63, 100, 126, 127, -128, 42};
	alignas(alignof(bench_box::simd::reg4i32)) std::int32_t byte_words[4] = {};
	std::memcpy(byte_words, bytes, sizeof(byte_words));
	alignas(alignof(bench_box::simd::reg16i32)) std::int32_t widened[16] = {};
	bench_box::simd::store16i32(widened[0], bench_box::simd::cvt16i8_to_16i32(bench_box::simd::load4i32(byte_words[0])));
	for (int i = 0; i < 16; i++) {
		EXPECT_EQ(widened[i], static_cast<std::int32_t>(bytes[i]));
	}

	alignas(alignof(bench_box::simd::reg16i32)) std::int32_t wide[16] = {-200, -129, -128, -127, -5, -1, 0, 1, 5, 126, 127, 128, 200, 1000, -1000, 42};
	alignas(16) std::int8_t saturated[16] = {};
	bench_box::simd::storeu4i32(*reinterpret_cast<std::int32_t*>(saturated), bench_box::simd::cvt16i32_to_16i8_sat(bench_box::simd::load16i32(wide[0])));
	for (int i = 0; i < 16; i++) {
		EXPECT_EQ(static_cast<std::int32_t>(saturated[i]), wide[i] < -128 ? -128 : (wide[i] > 127 ? 127 : wide[i]));
	}

	alignas(16) std::int8_t truncated[16] = {};
	bench_box::simd::storeu4i32(*reinterpret_cast<std::int32_t*>(truncated), bench_box::simd::cvt16i32_to_16i8(bench_box::simd::load16i32(wide[0])));
	for (int i = 0; i < 16; i++) {
		EXPECT_EQ(static_cast<std::uint8_t>(truncated[i]), static_cast<std::uint8_t>(wide[i] & 0xFF));
	}

	alignas(32) std::uint16_t halves[16] = {
		0x3C00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800,
		0x4900, 0x4A00, 0x4B00, 0x4C00, 0xBC00, 0xB800, 0x0000, 0x3E00
	};
	alignas(alignof(bench_box::simd::reg8i32)) std::int32_t half_words_out[8] = {};
	std::memcpy(half_words_out, halves, sizeof(halves));
	alignas(alignof(bench_box::simd::reg16f)) float converted[16] = {};
	bench_box::simd::store16f(converted[0], bench_box::simd::cvt16f16_to_16f(bench_box::simd::loadu8i32(half_words_out[0])));
	const float expected_halfs[16] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, -1.0f, -0.5f, 0.0f, 1.5f};
	for (int i = 0; i < 16; i++) {
		EXPECT_FLOAT_EQ(converted[i], expected_halfs[i]);
	}
}

TEST(SimdCreate, Avx512Bf16Convert) {
	alignas(32) std::uint16_t halves[16] = {
		0x0000, 0x3F80, 0xBF80, 0x4000, 0xC000, 0x3F00, 0xBF00, 0x4040,
		0x4080, 0xC080, 0x3E80, 0xBE80, 0x3F40, 0xBF40, 0x3FC0, 0xBFC0
	};
	alignas(alignof(bench_box::simd::reg8i32)) std::int32_t words[8] = {};
	std::memcpy(words, halves, sizeof(halves));
	alignas(alignof(bench_box::simd::reg16f)) float out[16] = {};
	bench_box::simd::store16f(out[0], bench_box::simd::cvt16bf16_to_16f(bench_box::simd::loadu8i32(words[0])));
	const float expected[16] = {0.0f, 1.0f, -1.0f, 2.0f, -2.0f, 0.5f, -0.5f, 3.0f, 4.0f, -4.0f, 0.25f, -0.25f, 0.75f, -0.75f, 1.5f, -1.5f};
	for (int i = 0; i < 16; i++) {
		EXPECT_FLOAT_EQ(out[i], expected[i]);
	}
}
#endif
