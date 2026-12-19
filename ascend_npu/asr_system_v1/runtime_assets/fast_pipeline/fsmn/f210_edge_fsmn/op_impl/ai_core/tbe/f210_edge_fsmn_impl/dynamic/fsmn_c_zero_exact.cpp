#include "kernel_operator.h"
using namespace AscendC;

// One launch retains ascending tap order, half-quantized operands and FP32
// accumulation. NCL source blocks of16 channels are DMA-aligned for any F.
// A16x16 UB transpose writes NC1HWC0 directly, including partial frame tiles.
class Fsmn {
public:
 __aicore__ inline void Init(GM_ADDR x,GM_ADDR weights,GM_ADDR indices,GM_ADDR output,
                            uint32_t batch,uint32_t channels,uint32_t frames,uint32_t alignedFrames) {
  b=batch;c=channels;f=frames;a=alignedFrames;t=f+10;n=16*a;
  xGm.SetGlobalBuffer((__gm__ half*)x,b*c*t);
  wGm.SetGlobalBuffer((__gm__ float*)weights,11*c);
  iGm.SetGlobalBuffer((__gm__ int32_t*)indices,n);
  yGm.SetGlobalBuffer((__gm__ half*)output,b*c*f);
  pipe.InitBuffer(x16Buf,16*t*sizeof(half));pipe.InitBuffer(x32Buf,16*t*sizeof(float));
  pipe.InitBuffer(indexBuf,n*sizeof(uint32_t));pipe.InitBuffer(gatherBuf,n*sizeof(float));
  pipe.InitBuffer(accumBuf,n*sizeof(float));pipe.InitBuffer(productBuf,n*sizeof(float));
  pipe.InitBuffer(halfBuf,n*sizeof(half));pipe.InitBuffer(packedBuf,n*sizeof(half));
  pipe.InitBuffer(weightBuf,11*16*sizeof(float));
 }
 __aicore__ inline void Process() {
  auto x16=x16Buf.Get<half>();auto x32=x32Buf.Get<float>();auto idx=indexBuf.Get<int32_t>();
  auto gathered=gatherBuf.Get<float>();auto accum=accumBuf.Get<float>();auto product=productBuf.Get<float>();
  auto halfOut=halfBuf.Get<half>();auto packed=packedBuf.Get<half>();auto weights=weightBuf.Get<float>();
  for(uint32_t group=GetBlockIdx();group<b*c/16;group+=GetBlockNum()) {
   DataCopy(idx,iGm,n);
   DataCopy(x16,xGm[group*16*t],16*t);
   DataCopyParams wp;wp.blockCount=11;wp.blockLen=2;wp.srcStride=(c-16)/8;wp.dstStride=0;
   DataCopy(weights,wGm[(group%(c/16))*16],wp);
   SetFlag<HardEvent::MTE2_V>(EVENT_ID0);WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
   SetFlag<HardEvent::MTE2_S>(EVENT_ID0);WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
   Cast(x32,x16,RoundMode::CAST_NONE,16*t);Duplicate(accum,0.0f,n);PipeBarrier<PIPE_V>();
   for(uint32_t tap=0;tap<11;++tap) {
    Gather(gathered,x32,idx.ReinterpretCast<uint32_t>(),0,n);PipeBarrier<PIPE_V>();
    for(uint32_t channel=0;channel<16;++channel) {
     const float coefficient=weights.GetValue(tap*16+channel);
     SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
     Muls(product[channel*a],gathered[channel*a],coefficient,a);
    }
    PipeBarrier<PIPE_V>();Add(accum,accum,product,n);PipeBarrier<PIPE_V>();
    if(tap!=10) {Adds(idx,idx,static_cast<int32_t>(sizeof(float)),n);PipeBarrier<PIPE_V>();}
   }
   Cast(halfOut,accum,RoundMode::CAST_RINT,n);PipeBarrier<PIPE_V>();
   for(uint32_t frame=0;frame<a;frame+=16) {
    LocalTensor<half> src[16],dst[16];
    for(uint32_t j=0;j<16;++j) {src[j]=halfOut[j*a+frame];dst[j]=packed[(frame+j)*16];}
    TransDataTo5HDParams params;params.dstHighHalf=false;params.srcHighHalf=false;
    params.repeatTimes=1;params.dstRepStride=0;params.srcRepStride=0;
    TransDataTo5HD<half>(dst,src,params);PipeBarrier<PIPE_V>();
   }
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(yGm[group*f*16],packed,f*16);
   SetFlag<HardEvent::MTE3_V>(EVENT_ID0);WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  }
 }
private:
 uint32_t b,c,f,a,t,n;
 GlobalTensor<half> xGm,yGm;GlobalTensor<float> wGm;GlobalTensor<int32_t> iGm;
 TPipe pipe;
 TBuf<TPosition::VECCALC> x16Buf,x32Buf,indexBuf,gatherBuf,accumBuf,productBuf,halfBuf,packedBuf,weightBuf;
};
extern "C" __global__ __aicore__ void fsmn_c_zero_exact(GM_ADDR x,GM_ADDR weights,GM_ADDR indices,
                                                      GM_ADDR output,GM_ADDR workspace,GM_ADDR tiling) {
 GET_TILING_DATA(data,tiling);
 Fsmn op;op.Init(x,weights,indices,output,data.batch,data.channels,data.frames,data.alignedFrames);op.Process();
}
