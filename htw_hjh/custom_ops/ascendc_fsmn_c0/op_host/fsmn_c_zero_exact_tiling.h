#ifndef F210_FSMN_C_ZERO_EXACT_TILING_H
#define F210_FSMN_C_ZERO_EXACT_TILING_H
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(FsmnCZeroExactTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, frames);
TILING_DATA_FIELD_DEF(uint32_t, alignedFrames);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FsmnCZeroExact, FsmnCZeroExactTilingData)
}
#endif
