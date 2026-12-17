#pragma once
#include <cstdint>
#include <charconv>
#include <cstddef>
#include <string_view>
#include <string>
#include <vector>
#include <optional>
#include <type_traits>
#include <concepts>

namespace bench_box {
	template <std::unsigned_integral T>
	inline std::optional<T> parse_int(std::string_view sv) noexcept {
		if (sv.empty()) {
			return std::nullopt;
		}
		T value = 0;
		auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), value);
		if (ec != std::errc() || ptr != sv.data() + sv.size()) {
			return std::nullopt;
		}
		return value;
	}

	[[nodiscard]] inline std::vector<std::string_view> split_tokens(std::string_view sv, std::string_view separators) noexcept {
		std::vector<std::string_view> tokens;
		std::size_t start = 0;
		while (start < sv.size()) {
			const auto delim = sv.find_first_of(separators, start);
			const auto end = delim == std::string_view::npos ? sv.size() : delim;
			if (end > start) {
				tokens.push_back(sv.substr(start, end - start));
			}
			if (delim == std::string_view::npos) {
				break;
			}
			start = delim + 1;
		}
		return tokens;
	}

	template <std::unsigned_integral T>
	inline std::optional<std::vector<T>> parse_int_list(std::string_view sv, std::string_view separators = ",") noexcept {
		std::vector<T> result;
		for (const auto token : split_tokens(sv, separators)) {
			const auto value = parse_int<T>(token);
			if (!value) {
				return std::nullopt;
			}
			result.push_back(*value);
		}
		if (result.empty()) {
			return std::nullopt;
		}
		return result;
	}

	inline std::optional<std::vector<std::string>> parse_list(std::string_view list_sv) noexcept {
		if (list_sv == "auto") {
			return std::nullopt;
		}
		std::vector<std::string> result;
		std::string_view sv = list_sv;
		size_t start = 0;
		while (true) {
			auto comma = sv.find(',', start);
			std::string token = std::string(sv.substr(start, comma - start));
			result.push_back(token);
			if (comma == std::string_view::npos) {
				break;
			}
			start = comma + 1;
		}
		return result;
	}
} // namespace bench_box
