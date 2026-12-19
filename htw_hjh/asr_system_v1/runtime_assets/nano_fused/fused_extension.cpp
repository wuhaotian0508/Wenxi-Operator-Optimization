#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/framework/OpCommand.h"

at::Tensor rms(const at::Tensor& x, const at::Tensor& weight, double eps) {
  TORCH_CHECK(x.scalar_type()==at::kHalf && weight.scalar_type()==at::kHalf, "fp16 required");
  TORCH_CHECK(x.size(-1)%16==0 && x.size(-1)<=4096, "unsupported row width");
  auto out=at::empty_like(x);
  at_npu::native::OpCommand cmd;
  cmd.Name("RmsNormNdCustom").Input(x).Input(weight).Output(out).Attr("epsilon",static_cast<float>(eps)).Run();
  return out;
}
at::Tensor silu_mul(const at::Tensor& gate,const at::Tensor& up) {
  TORCH_CHECK(gate.scalar_type()==at::kHalf && up.scalar_type()==at::kHalf, "fp16 required");
  auto out=at::empty_like(gate);
  at_npu::native::OpCommand cmd;
  cmd.Name("SiluMulCustom").Input(gate).Input(up).Output(out).Run();
  return out;
}
TORCH_LIBRARY(nano_perf,m) {
  m.def("rms(Tensor x, Tensor weight, float eps) -> Tensor");
  m.def("silu_mul(Tensor gate, Tensor up) -> Tensor");
}
TORCH_LIBRARY_IMPL(nano_perf,PrivateUse1,m) {
  m.impl("rms",&rms);
  m.impl("silu_mul",&silu_mul);
}
