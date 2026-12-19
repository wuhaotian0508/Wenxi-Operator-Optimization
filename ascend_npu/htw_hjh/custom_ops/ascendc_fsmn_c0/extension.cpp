#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"

at::Tensor fsmn_c0(const at::Tensor& x,const at::Tensor& weights,const at::Tensor& indices) {
 TORCH_CHECK(x.dim()==3 && x.size(0)==1 && x.size(1)==512,"original batch1 channel512 required");
 const auto frames=x.size(2)-10;
 TORCH_CHECK(frames>=1 && frames<=448,"unsupported frame count");
 TORCH_CHECK(x.scalar_type()==at::kHalf && weights.scalar_type()==at::kFloat && indices.scalar_type()==at::kInt,"dtype contract differs");
 TORCH_CHECK(weights.device()==x.device() && indices.device()==x.device(),"all operands must share the NPU");
 TORCH_CHECK(x.is_contiguous() && weights.is_contiguous() && indices.is_contiguous(),"contiguous operands required");
 TORCH_CHECK(weights.dim()==3 && weights.size(0)==11 && weights.size(1)==512 && weights.size(2)==1,"all11tap weights required");
 TORCH_CHECK(indices.numel()==16*((frames+15)/16*16),"coordinate-map size differs");
 auto output=at_npu::native::empty_with_format({1,512,1,frames},x.options(),3);
 at_npu::native::OpCommand cmd;
 cmd.Name("FsmnCZeroExact").Input(x).Input(weights).Input(indices).Output(output).Run();
 return output.squeeze(2);
}
TORCH_LIBRARY(f210_edge_fsmn,m) {m.def("fsmn_c0(Tensor x,Tensor weights,Tensor indices)->Tensor");}
TORCH_LIBRARY_IMPL(f210_edge_fsmn,PrivateUse1,m) {m.impl("fsmn_c0",&fsmn_c0);}
