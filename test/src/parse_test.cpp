#include <gtest/gtest.h>
#include <bench_box/parse.h>

TEST(Parse, sv_uint64) {
	using namespace bench_box;

	EXPECT_EQ(*parse_int<uint64_t>("123"), 123ull);
	EXPECT_EQ(*parse_int<uint64_t>("70"), 70ull);
	EXPECT_FALSE(parse_int<uint64_t>("-70"));
	EXPECT_FALSE(parse_int<uint64_t>("a0"));
	EXPECT_FALSE(parse_int<uint64_t>("abx"));;

	EXPECT_FALSE(parse_int<uint64_t>("64,128,192"));
	EXPECT_FALSE(parse_int<uint64_t>("12 "));
	EXPECT_FALSE(parse_int<uint64_t>("0x10"));
}

TEST(Parse, sv_uint32) {
	using namespace bench_box;

	EXPECT_EQ(*parse_int<uint32_t>("123"), 123u);
	EXPECT_EQ(*parse_int<uint32_t>("70"), 70u);
	EXPECT_FALSE(parse_int<uint32_t>("-70"));
	EXPECT_FALSE(parse_int<uint32_t>("abx"));
}

TEST(Parse, int_list) {
	using namespace bench_box;

	EXPECT_EQ(parse_int_list<uint32_t>("0,1,2"), (std::vector<uint32_t>{0u, 1u, 2u}));
	EXPECT_EQ(parse_int_list<uint64_t>("4,8"), (std::vector<uint64_t>{4ull, 8ull}));
	EXPECT_EQ(parse_int_list<uint32_t>(" 1 , 3 ", ", \t"), (std::vector<uint32_t>{1u, 3u}));
	EXPECT_EQ(parse_int_list<uint32_t>("1,,2"), (std::vector<uint32_t>{1u, 2u}));
	EXPECT_EQ(parse_int_list<uint32_t>("4294967295"), (std::vector<uint32_t>{4294967295u}));

	EXPECT_FALSE(parse_int_list<uint32_t>(""));
	EXPECT_FALSE(parse_int_list<uint32_t>(","));
	EXPECT_FALSE(parse_int_list<uint32_t>("1,x"));
	EXPECT_FALSE(parse_int_list<uint32_t>("-1"));
	EXPECT_FALSE(parse_int_list<uint32_t>("12 "));
	EXPECT_FALSE(parse_int_list<uint64_t>("4, 8")); // default separators are commas only
}
