#include "fsmn_c_zero_exact_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* context) {
  const auto& x=context->GetInputShape(0)->GetOriginShape();
  const auto& w=context->GetInputShape(1)->GetOriginShape();
  if(x.GetDimNum()!=3 || w.GetDimNum()!=3) return ge::GRAPH_FAILED;
  const int64_t batch=x.GetDim(0), channels=x.GetDim(1), frames=x.GetDim(2)-10;
  if(batch!=1 || channels!=512 || frames<1 || frames>448 ||
     w.GetDim(0)!=11 || w.GetDim(1)!=channels || w.GetDim(2)!=1) return ge::GRAPH_FAILED;
  const uint32_t aligned=(static_cast<uint32_t>(frames)+15)/16*16;
  if(context->GetInputShape(2)->GetOriginShape().GetShapeSize()!=16*aligned) return ge::GRAPH_FAILED;
  auto platform=platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  uint64_t ub=0;platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB,ub);
  const uint64_t needed=96*frames+320*aligned+1664;
  if(ub<needed+4096) return ge::GRAPH_FAILED;
  FsmnCZeroExactTilingData data;
  data.set_batch(batch);data.set_channels(channels);data.set_frames(frames);data.set_alignedFrames(aligned);
  // This kernel has one unconditional specialization (compiler-generated key0).
  context->SetBlockDim(1);context->SetTilingKey(0);
  data.SaveToBuffer(context->GetRawTilingData()->GetData(),context->GetRawTilingData()->GetCapacity());
  context->GetRawTilingData()->SetDataSize(data.GetDataSize());
  context->GetWorkspaceSizes(1)[0]=0;
  return ge::GRAPH_SUCCESS;
}
}
namespace ge {
static graphStatus FsmnInferShape(gert::InferShapeContext* context) {
  const auto* input=context->GetInputShape(0);
  if(!input) return GRAPH_FAILED;
  if(input->GetDimNum()==1 && input->GetDim(0)==-2) {
    *context->GetOutputShape(0)=*input;return GRAPH_SUCCESS;
  }
  if(input->GetDimNum()!=3) return GRAPH_FAILED;
  auto* out=context->GetOutputShape(0);out->SetDimNum(4);
  out->SetDim(0,input->GetDim(0));out->SetDim(1,input->GetDim(1));
  // GE also invokes this function with symbolic and minimum-range shapes.
  // Unknown lengths must remain -1, never become the invalid dimension -11.
  // Concrete runtime support is independently enforced by tiling and extension.
  const int64_t length=input->GetDim(2);
  out->SetDim(2,1);out->SetDim(3,length<0 ? -1 : std::max<int64_t>(0,length-10));
  return GRAPH_SUCCESS;
}
static graphStatus FsmnInferDataType(gert::InferDataTypeContext* context) {
  context->SetOutputDataType(0,DT_FLOAT16);return GRAPH_SUCCESS;
}
}
namespace ops {
class FsmnCZeroExact:public OpDef {
public:
 explicit FsmnCZeroExact(const char* name):OpDef(name) {
  this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
  this->Input("weights").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
  this->Input("indices").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
  this->Output("out").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_NC1HWC0});
  this->SetInferShape(ge::FsmnInferShape).SetInferDataType(ge::FsmnInferDataType);
  this->AICore().SetTiling(optiling::Tile).AddConfig("ascend310b");
 }
};
OP_ADD(FsmnCZeroExact);
}
