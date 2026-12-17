#include <gtest/gtest.h>
#include <bench_box/threading/priority.h>
#include <bench_box/threading/threading.h>
#include <array>
#include <vector>

namespace bench_box {
	namespace {
		// 2 nodes x 1 llc x 2 cores x 2 threads, os ids 0..7
		[[nodiscard]] topology_tree make_test_tree() {
			topology_tree tree{};
			for (auto n = 0u; n < 2u; n++) {
				numa_node node{n};
				llc_group llc{n};
				for (auto c = 0u; c < 2u; c++) {
					core core{c, 0u, {}};
					for (auto t = 0u; t < 2u; t++) {
						const auto os_id = n * 4u + c * 2u + t;
						logical_processor lp{t, c, os_id, static_cast<uint16_t>(n)};
						core.threads.push_back(lp);
					}
					llc.cores.push_back(std::move(core));
				}
				node.llc_groups.push_back(std::move(llc));
				tree.numa_nodes.push_back(std::move(node));
			}
			tree.perf_level_count = 1u;
			return tree;
		}
	}
	TEST(Threading, ParsePriority) {
		EXPECT_EQ(parse_thread_priority("background"), thread_priority::background);
		EXPECT_EQ(parse_thread_priority("low"), thread_priority::low);
		EXPECT_EQ(parse_thread_priority("normal"), thread_priority::normal);
		EXPECT_EQ(parse_thread_priority("high"), thread_priority::high);
		EXPECT_EQ(parse_thread_priority("realtime"), thread_priority::realtime);

		EXPECT_EQ(parse_thread_priority("HIGH"), std::nullopt);
		EXPECT_EQ(parse_thread_priority("urgent"), std::nullopt);
		EXPECT_EQ(parse_thread_priority(""), std::nullopt);
	}

	TEST(Threading, PriorityNameRoundTrip) {
		constexpr auto priorities = std::to_array<thread_priority>({
			thread_priority::background,
			thread_priority::low,
			thread_priority::normal,
			thread_priority::high,
			thread_priority::realtime
		});

		for (const auto prio : priorities) {
			auto parsed = parse_thread_priority(thread_priority_name(prio));
			ASSERT_TRUE(parsed.has_value());
			EXPECT_EQ(parsed.value(), prio);
		}
	}

	TEST(Threading, ParseProcessorIds) {
		EXPECT_EQ(parse_processor_ids("0,1,2"), (std::vector<uint32_t>{0u, 1u, 2u}));
		EXPECT_EQ(parse_processor_ids("0 2"), (std::vector<uint32_t>{0u, 2u}));
		EXPECT_EQ(parse_processor_ids("0\t2"), (std::vector<uint32_t>{0u, 2u}));
		EXPECT_EQ(parse_processor_ids(" 1 , 3 "), (std::vector<uint32_t>{1u, 3u}));
		EXPECT_EQ(parse_processor_ids("1,,2"), (std::vector<uint32_t>{1u, 2u}));
		EXPECT_EQ(parse_processor_ids("4294967295"), (std::vector<uint32_t>{4294967295u}));

		EXPECT_EQ(parse_processor_ids(""), std::nullopt);
		EXPECT_EQ(parse_processor_ids(","), std::nullopt);
		EXPECT_EQ(parse_processor_ids("abc"), std::nullopt);
		EXPECT_EQ(parse_processor_ids("-1"), std::nullopt);
		EXPECT_EQ(parse_processor_ids("0x1"), std::nullopt);
		EXPECT_EQ(parse_processor_ids("1.5"), std::nullopt);
		EXPECT_EQ(parse_processor_ids("4294967296"), std::nullopt);
		EXPECT_EQ(parse_processor_ids("1 2x"), std::nullopt);
	}

	TEST(Threading, FindProcessorLocation) {
		const auto tree = make_test_tree();

		for (auto i = 0u; i < 8u; i++) {
			const auto loc = find_processor_location(tree, i);
			ASSERT_TRUE(loc.has_value());
			EXPECT_EQ(loc->os_id, i);
			EXPECT_EQ(loc->group_id, i / 4u);
		}

		EXPECT_EQ(find_processor_location(tree, 8), std::nullopt);
		EXPECT_EQ(find_processor_location(topology_tree{}, 0), std::nullopt);
	}

	TEST(Threading, CreateMappingIds) {
		const auto tree = make_test_tree();
		const std::vector<uint32_t> ids{5, 1, 3};
		const auto map = create_mapping_ids(tree, ids);

		ASSERT_EQ(map.size(), ids.size());
		for (std::size_t i = 0; i < ids.size(); i++) {
			EXPECT_EQ(map[i].os_id, ids[i]);
			EXPECT_EQ(map[i].group_id, ids[i] / 4u);
		}

		// ids not in the tree fall back to the raw os id
		const auto map_unknown = create_mapping_ids(tree, std::vector<uint32_t>{42});
		ASSERT_EQ(map_unknown.size(), 1u);
		EXPECT_EQ(map_unknown[0].os_id, 42u);
		EXPECT_EQ(map_unknown[0].group_id, 0u);

		EXPECT_TRUE(create_mapping_ids(tree, {}).empty());
	}
} // namespace bench_box
