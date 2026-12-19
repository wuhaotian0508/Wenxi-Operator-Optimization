#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(RmsNormNdCustom)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(gamma, ge::TensorType::ALL())
    .OUTPUT(out, ge::TensorType::ALL())
    .ATTR(epsilon, Float, 1e-06)
    .OP_END_FACTORY_REG(RmsNormNdCustom);

REG_OP(SiluMulCustom)
    .INPUT(gate, ge::TensorType::ALL())
    .INPUT(up, ge::TensorType::ALL())
    .OUTPUT(out, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(SiluMulCustom);

}

#endif
