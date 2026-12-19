"""Derive a small isolated 310B operator package from the upstream examples."""
from pathlib import Path
import shutil

root=Path(__file__).resolve().parent
src=root/'custom-ops-source/src/csrc/custom_ops'
dst=root/'fused_ops'
dst.mkdir(exist_ok=True)
for folder in ['cmake','scripts','framework']:
    shutil.copytree(src/folder,dst/folder,dirs_exist_ok=True)
shutil.copy2(src/'CMakeLists.txt',dst/'CMakeLists.txt')
for folder in ['op_host','op_kernel']:
    (dst/folder).mkdir(exist_ok=True)
    shutil.copy2(src/folder/'CMakeLists.txt',dst/folder/'CMakeLists.txt')
    for file in (src/folder).glob('silu_mul_custom*'):
        shutil.copy2(file,dst/folder/file.name)
    for file in (src/folder).glob('rms_norm1024_custom*'):
        text=file.read_text().replace('RmsNorm1024Custom','RmsNormNdCustom').replace('rms_norm1024_custom','rms_norm_nd_custom')
        if folder=='op_host' and file.suffix=='.h':
            text=text.replace('TILING_DATA_FIELD_DEF(uint32_t, size);','TILING_DATA_FIELD_DEF(uint32_t, size);\n  TILING_DATA_FIELD_DEF(uint32_t, width);\n  TILING_DATA_FIELD_DEF(float, epsilon);')
        elif folder=='op_host':
            text=text.replace('tiling.set_size(data_sz);','tiling.set_size(data_sz);\n  tiling.set_width(x1_shape->GetStorageShape().GetDim(x1_shape->GetStorageShape().GetDimNum()-1));\n  tiling.set_epsilon(*context->GetAttrs()->GetFloat(0));')
        else:
            text=text.replace('uint32_t totalLength) {','uint32_t totalLength, uint32_t width, float epsilon) {\n        HIDDEN_SIZE=width;\n        INV_HIDDEN_SIZE=1.0f/width;\n        EPSILON=epsilon;')
            text=text.replace('static constexpr uint32_t HIDDEN_SIZE = 1024;','uint32_t HIDDEN_SIZE;')
            text=text.replace('static constexpr float INV_HIDDEN_SIZE = 1.0f / 1024.0f;','float INV_HIDDEN_SIZE;')
            text=text.replace('static constexpr float EPSILON = 0.000001f;','float EPSILON;')
            text=text.replace('op.Init(x, gamma, out, tiling_data.size);','op.Init(x, gamma, out, tiling_data.size, tiling_data.width, tiling_data.epsilon);')
            # Match PyTorch Qwen: round normalized activation to fp16 BEFORE gamma multiply.
            text=text.replace('Mul(xFp32, sq, gammaFp32, HIDDEN_SIZE);','Cast(outFp16, sq, RoundMode::CAST_RINT, HIDDEN_SIZE);\n            PipeBarrier<PIPE_V>();\n            Cast(sq, outFp16, RoundMode::CAST_NONE, HIDDEN_SIZE);\n            PipeBarrier<PIPE_V>();\n            Mul(xFp32, sq, gammaFp32, HIDDEN_SIZE);')
        (dst/folder/file.name.replace('rms_norm1024_custom','rms_norm_nd_custom')).write_text(text)
shutil.copy2(src/'silu_mul_custom.json',dst/'silu_mul_custom.json')
(dst/'rms_norm_nd_custom.json').write_text((src/'rms_norm_1024_custom.json').read_text().replace('RmsNorm1024Custom','RmsNormNdCustom'))
print(dst)
