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
					l2_group l2{n * 2u + c};
					core core{c, 0u, {}};
					for (auto t = 0u; t < 2u; t++) {
						const auto os_id = n * 4u + c * 2u + t;
						logical_processor lp{t, c, os_id, static_cast<uint16_t>(n)};
						core.threads.push_back(lp);
					}
					l2.cores.push_back(std::move(core));
					llc.l2_groups.push_back(std::move(l2));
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

	TEST(Threading, ParseProcessorList) {
		{
			const auto refs = parse_processor_list("0,1,2");
			ASSERT_TRUE(refs.has_value());
			ASSERT_EQ(refs->size(), 3u);
			for (std::size_t i = 0; i < refs->size(); i++) {
				EXPECT_FALSE((*refs)[i].has_group);
				EXPECT_EQ((*refs)[i].os_id, static_cast<uint32_t>(i));
			}
		}
		{
			const auto refs = parse_processor_list("1:2, 3");
			ASSERT_TRUE(refs.has_value());
			ASSERT_EQ(refs->size(), 2u);
			EXPECT_TRUE((*refs)[0].has_group);
			EXPECT_EQ((*refs)[0].group_id, 1u);
			EXPECT_EQ((*refs)[0].os_id, 2u);
			EXPECT_FALSE((*refs)[1].has_group);
			EXPECT_EQ((*refs)[1].os_id, 3u);
		}
		{
			const auto refs = parse_processor_list(" 1 , 2:3 ");
			ASSERT_TRUE(refs.has_value());
			ASSERT_EQ(refs->size(), 2u);
			EXPECT_EQ((*refs)[0].os_id, 1u);
			EXPECT_EQ((*refs)[1].os_id, 3u);
		}
		{
			const auto refs = parse_processor_list("1,,2");
			ASSERT_TRUE(refs.has_value());
			ASSERT_EQ(refs->size(), 2u);
			EXPECT_EQ((*refs)[1].os_id, 2u);
		}
		{
			const auto refs = parse_processor_list("4294967295");
			ASSERT_TRUE(refs.has_value());
			ASSERT_EQ(refs->size(), 1u);
			EXPECT_EQ((*refs)[0].os_id, 4294967295u);
		}

		EXPECT_FALSE(parse_processor_list("").has_value());
		EXPECT_FALSE(parse_processor_list(",").has_value());
		EXPECT_FALSE(parse_processor_list("abc").has_value());
		EXPECT_FALSE(parse_processor_list("-1").has_value());
		EXPECT_FALSE(parse_processor_list("0x1").has_value());
		EXPECT_FALSE(parse_processor_list("1.5").has_value());
		EXPECT_FALSE(parse_processor_list("4294967296").has_value());
		EXPECT_FALSE(parse_processor_list("1 2x").has_value());
		EXPECT_FALSE(parse_processor_list("1:").has_value());
		EXPECT_FALSE(parse_processor_list(":2").has_value());
		EXPECT_FALSE(parse_processor_list("1:2:3").has_value());
		EXPECT_FALSE(parse_processor_list("1:2x").has_value());
	}

	TEST(Threading, FindProcessorLocation) {
		const auto tree = make_test_tree();

		for (auto i = 0u; i < 8u; i++) {
			const auto loc = find_processor_location(tree, i);
			ASSERT_TRUE(loc.has_value());
			EXPECT_EQ(loc->os_id, i);
			EXPECT_EQ(loc->group_id, i / 4u);
		}

		// group filter: os 0-3 live in group 0, os 4-7 in group 1
		EXPECT_EQ(find_processor_location(tree, 5, 0u), std::nullopt);
		EXPECT_EQ(find_processor_location(tree, 5, 1u)->group_id, 1u);
		EXPECT_EQ(find_processor_location(tree, 1, 0u)->group_id, 0u);
		EXPECT_EQ(find_processor_location(tree, 1, 1u), std::nullopt);

		EXPECT_EQ(find_processor_location(tree, 8), std::nullopt);
		EXPECT_EQ(find_processor_location(topology_tree{}, 0), std::nullopt);
	}

	TEST(Threading, CreateMappingIds) {
		const auto tree = make_test_tree();

		// bare refs resolve through the tree
		const auto map = create_mapping_ids(tree, std::vector<processor_ref>{
			processor_ref{.os_id = 5u},
			processor_ref{.os_id = 1u}
		});
		ASSERT_EQ(map.size(), 2u);
		EXPECT_EQ(map[0].os_id, 5u);
		EXPECT_EQ(map[0].group_id, 1u);
		EXPECT_EQ(map[1].os_id, 1u);
		EXPECT_EQ(map[1].group_id, 0u);

		// group:id refs match exactly: os 5 only exists in group 1
		const auto map_grouped = create_mapping_ids(tree, std::vector<processor_ref>{processor_ref{.group_id = 1u, .os_id = 5u, .has_group = true}});
		ASSERT_EQ(map_grouped.size(), 1u);
		EXPECT_EQ(map_grouped[0].os_id, 5u);
		EXPECT_EQ(map_grouped[0].group_id, 1u);

		// a pair that doesn't exist doesn't resolve to another group's processor
		const auto map_mismatch = create_mapping_ids(tree, std::vector<processor_ref>{processor_ref{.group_id = 1u, .os_id = 1u, .has_group = true}});
		ASSERT_EQ(map_mismatch.size(), 1u);
		EXPECT_EQ(map_mismatch[0].os_id, 1u);
		EXPECT_EQ(map_mismatch[0].group_id, 1u);

		// unknown ids fall back to the raw ref
		const auto map_unknown = create_mapping_ids(tree, std::vector<processor_ref>{processor_ref{.os_id = 42u}});
		ASSERT_EQ(map_unknown.size(), 1u);
		EXPECT_EQ(map_unknown[0].os_id, 42u);
		EXPECT_EQ(map_unknown[0].group_id, 0u);

		EXPECT_TRUE(create_mapping_ids(tree, {}).empty());
	}
} // namespace bench_box
