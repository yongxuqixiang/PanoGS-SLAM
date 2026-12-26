#pragma once

#include <cstdlib>
#include <cstring>

namespace Acceleration
{
inline bool enabled(const char* name)
{
	const char* value = std::getenv(name);
	return value && std::strcmp(value, "1") == 0;
}

enum class TileCull { Stock, Grouped, Rows };

inline TileCull tiles()
{
	const char* value = std::getenv("PANOGS_TILE_CULL");
	if (value)
	{
		if (std::strcmp(value, "1") == 0) return TileCull::Grouped;
		if (std::strcmp(value, "row") == 0) return TileCull::Rows;
	}
	return TileCull::Stock;
}

enum class Backward { Stock, Trim, Warp, Replay, ChunkedReplay };

inline Backward backward()
{
	const char* value = std::getenv("PANOGS_BACKWARD");
	if (value)
	{
		if (std::strcmp(value, "trim") == 0) return Backward::Trim;
		if (std::strcmp(value, "warp") == 0) return Backward::Warp;
		if (std::strcmp(value, "replay") == 0) return Backward::Replay;
		if (std::strcmp(value, "chunked") == 0) return Backward::ChunkedReplay;
	}
	return Backward::Stock;
}
}
