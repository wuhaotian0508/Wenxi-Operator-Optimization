#ifndef OP_PROTO_H_
#define OP_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge {

REG_OP(FsmnCZeroExact)
    .INPUT(x, ge::TensorType::ALL())
    .INPUT(weights, ge::TensorType::ALL())
    .INPUT(indices, ge::TensorType::ALL())
    .OUTPUT(out, ge::TensorType::ALL())
    .OP_END_FACTORY_REG(FsmnCZeroExact);

}

#endif
