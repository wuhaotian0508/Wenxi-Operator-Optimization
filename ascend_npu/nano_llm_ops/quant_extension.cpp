#include <ATen/ATen.h>
#include <torch/library.h>
#include "torch_npu/csrc/framework/OpCommand.h"
at::Tensor int8_mm(const at::Tensor& x,const at::Tensor& w) {
  TORCH_CHECK(x.dim()==2 && w.dim()==2 && x.size(1)==w.size(0),"matrix shape mismatch");
  TORCH_CHECK(x.scalar_type()==at::kChar && w.scalar_type()==at::kChar,"int8 required");
  auto out=at::empty({x.size(0),w.size(1)},x.options().dtype(at::kInt));
  at_npu::native::OpCommand cmd;
  cmd.Name("MatmulW8a8I32Custom").Input(x).Input(w).Output(out).Run();
  return out;
}
TORCH_LIBRARY(nano_quant,m) { m.def("mm(Tensor x, Tensor w) -> Tensor"); }
TORCH_LIBRARY_IMPL(nano_quant,PrivateUse1,m) {m.impl("mm",&int8_mm);}
