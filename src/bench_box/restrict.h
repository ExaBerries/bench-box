#pragma once

#if defined(_MSC_VER)
	#define BENCH_BOX_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
	#define BENCH_BOX_RESTRICT __restrict__
#else
	#define BENCH_BOX_RESTRICT
#endif
