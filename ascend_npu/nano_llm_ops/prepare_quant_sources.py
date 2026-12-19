from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
base=root/'custom-ops-source/src/csrc/custom_ops'
dest=root/'quant_ops'; dest.mkdir(exist_ok=True)
for folder in ['cmake','scripts','framework']:
    shutil.copytree(base/folder,dest/folder,dirs_exist_ok=True)
shutil.copy2(base/'CMakeLists.txt',dest/'CMakeLists.txt')
for folder in ['op_host','op_kernel']:
    (dest/folder).mkdir(exist_ok=True)
    shutil.copy2(base/folder/'CMakeLists.txt',dest/folder/'CMakeLists.txt')
    for file in (base/folder).glob('matmul_w8a8_i32_custom*'):
        shutil.copy2(file,dest/folder/file.name)
shutil.copy2(base/'matmul_w8a8_i32_custom.json',dest/'matmul_w8a8_i32_custom.json')
text=(root/'build_fused.sh').read_text().replace('fused_ops','quant_ops').replace('fused-build','quant-build').replace('nano_perf','nano_quant')
text=text.replace("['RmsNormNdCustom_ascend310b','SiluMulCustom_ascend310b']","['MatmulW8a8I32Custom_ascend310b']")
(root/'build_quant.sh').write_text(text)
