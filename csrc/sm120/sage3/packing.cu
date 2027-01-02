// Adapted from NVlabs/Sana Sol-Attn2 SM120 (Apache-2.0), see NOTICE.md.
// Copyright 2026 DeepBeepMeep. Changes include dense traversal, packing, calibration and conditioning correction.
#include "fragments.cuh"

namespace sage3_pack {

// Q stays in token order. K and V always use the same permutation.
enum OrderKind { Direct, Stripe, Suffix64, Suffix128, Mixed };

template<int Order>
__device__ __forceinline__ int position(int x, int n, int h, const float* control) {
    if constexpr (Order == Direct) return x;
    if constexpr (Order == Suffix64 || Order == Suffix128) {
        constexpr int count = Order == Suffix64 ? 64 : 128;
        return x >= n ? x : x < count ? n-count+x : x-count;
    }
    if constexpr (Order == Stripe)
        return x < (n&~511) ? (x&~511)+((x&15)<<5)+((x>>4)&31) : x;
    if (control[size_t(h+1)*((n+127)/128)*2304-1] > 0) return x;
    const int b=n>>4, j=x&15, i=x>>4;
    int a=i+((j*11)&15)*(b>>4);
    return x<(n&~15) ? j*b+(a>=b?a-b:a) : x;
}
using namespace sol120;
using word=uint32_t;

__device__ __forceinline__ word halves(float x, float y) {
    __half2 pair=__floats2half2_rn(x,y);
    return *reinterpret_cast<word*>(&pair);
}

// Transpose each 16x16 error block into the B fragment expected by two m16n8k16 instructions.
extern "C" __global__ void order_spread(const float* __restrict__ s, uint4* __restrict__ packed) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    int j=index&31, block=index>>5, b=block&7, g=(block>>3)&7;
    if(g>=b) return;
    int first=(block>>6)*16384+(16*g+2*(j&3))*128+16*b+(j>>2);
    s+=first;
    packed[index]=make_uint4(halves(s[0],s[128]),halves(s[1024],s[1152]),
                             halves(s[8],s[136]),halves(s[1032],s[1160]));
}

template<bool Half>
__device__ __forceinline__ void mma(float* d, uint4 a, word b, word c) {
    if constexpr(Half) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b),"r"(c));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b),"r"(c));
    }
}


__device__ __forceinline__ word score4(float a,float b,float c,float d,float scale,
                                       float &loss,word &er0,word &er1){
    word code,x,y;
    float inv;
    asm("rcp.approx.f32 %0,%1;":"=f"(inv):"f"(scale));
    __half2 rcp=__float2half2_rn(inv);
    __half2 ab=__hmul2(__floats2half2_rn(a,b),rcp);
    __half2 cd=__hmul2(__floats2half2_rn(c,d),rcp);
    asm("{ .reg .b8 c0,c1; cvt.rn.satfinite.e2m1x2.f16x2 c0,%3;"
        " cvt.rn.satfinite.e2m1x2.f16x2 c1,%4;"
        " cvt.rn.f16x2.e2m1x2 %1,c0; cvt.rn.f16x2.e2m1x2 %2,c1;"
        " mov.b32 %0,{c0,c1,0,0}; }"
        : "=r"(code),"=r"(x),"=r"(y):"r"(*reinterpret_cast<word*>(&ab)),"r"(*reinterpret_cast<word*>(&cd)));
    // Match the half2 error feedback and candidate scoring of the calibrated packer.
    __half2 sf=__float2half2_rn(-scale);
    __half2 e=__hfma2(*reinterpret_cast<__half2*>(&x),sf,__floats2half2_rn(a,b));
    __half2 f=__hfma2(*reinterpret_cast<__half2*>(&y),sf,__floats2half2_rn(c,d));
    er0=*reinterpret_cast<word*>(&e);
    er1=*reinterpret_cast<word*>(&f);
    float2 r=__half22float2(__hfma2(e,e,__hmul2(f,f)));
    loss=r.x+r.y;
    loss+=__shfl_xor_sync(ACTIVE,loss,1);
    loss+=__shfl_xor_sync(ACTIVE,loss,2);
    return code;
}

template<bool Center, int W, bool Stage, int Order, int Method, bool Joined=false>
__device__ __forceinline__ void pack(const BF* __restrict__ x,const float* __restrict__ mean,
                     const float* __restrict__ signs,const uint4* __restrict__ spread,
                     uint8_t* __restrict__ out,int n,int h,int pitch,float factor,const float* control,
                     const BF *prefix=nullptr,int p=0) {
    int head=blockIdx.y,lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int tile=blockIdx.x*W+warp;
    if(tile*16 >= (n+63)/64*64) return;
    __shared__ __align__(128) BF scratch[W][16][128];
    auto &buf=scratch[warp];
    // Load a row in 16-byte pieces, then distribute it among the four lanes of its quad.
#pragma unroll
    for(int i=0;i<8;i++){
        int row=lane/16+i*2, col=lane&15;
        int token=tile*16+row; if constexpr(Center) token=position<Order>(token,n,head,control);
        uint4 u=make_uint4(0,0,0,0);
        if(token<n) {
            if constexpr(Joined) {
                const BF *base = token<p ? prefix : x;
                int index = token<p ? token : token-p;
                u=reinterpret_cast<const uint4*>(base+(size_t(index)*h+head)*128)[col];
            } else u=reinterpret_cast<const uint4*>(x+(size_t(token)*h+head)*128)[col];
            BF *v=reinterpret_cast<BF*>(&u);
#pragma unroll
            for(int j=0;j<8;j++){
                int d=col*8+j;
                float val=__bfloat162float(v[j]);
                if constexpr(Center) val-=mean[head*128+d];
                v[j]=__float2bfloat16_rn(val*signs[head*128+d]);
            }
        }
        reinterpret_cast<uint4*>(buf[row])[col^(row&7)]=u;
    }
    __syncwarp();
    uint4 a[8],errors[7];
#pragma unroll
    for(int g=0;g<8;g++) {
        int row=lane&15,col=(g*2+lane/16)^(row&7);
        a[g]=load_matrix(reinterpret_cast<const uint8_t*>(&buf[row][col*8]));
    }
    // The low 8x8 signs repeat across the full Sylvester matrix.
    constexpr word flip=0x80008000u;
    int low=(lane&3)*2, col=lane>>2;
    word had=0x3f803f80u^((__popc(low&col)&1)*flip)^((col&1)<<31);
    int row0=tile*16+col;
    uint8_t *base=out+size_t(head)*pitch+(Center?(tile/4)*BLOCK_BYTES:tile*Q16_BYTES);
    uint8_t *records=reinterpret_cast<uint8_t*>(scratch);
    if constexpr(Stage){
        // After the last input matrix load, reuse the 16 KiB CTA buffer to collect
        // the byte writes. Copy the completed K64 or four Q16 records in vectors.
        __syncthreads();
        base=records+(Center?0:warp*Q16_BYTES);
    }
    word scales[2]={};
#pragma unroll
    for(int b=0;b<8;b++){
        float z[8]={},cor[8]={};
#pragma unroll
        for(int g=0;g<8;g++){
            word sign=had^((__popc(g&b)&1)*flip);
            mma<false>(z,a[g],sign,sign);
            mma<false>(z+4,a[g],sign,sign^flip);
        }
        // All future residuals are zero. Keep earlier residuals in registers in A layout.
#pragma unroll
        for(int g=0;g<b;g++){
            uint4 u=spread[((head*64+g*8+b)*32)+lane];
            mma<true>(cor,errors[g],u.x,u.y);
            mma<true>(cor+4,errors[g],u.z,u.w);
        }
#pragma unroll
        for(int j=0;j<8;j++) z[j]=fmaf(z[j],0.7071067811865475f,-cor[j]);
        float mx0=max_quad(fmaxf(fmaxf(fabsf(z[0]),fabsf(z[1])),fmaxf(fabsf(z[4]),fabsf(z[5]))));
        float mx1=max_quad(fmaxf(fmaxf(fabsf(z[2]),fabsf(z[3])),fmaxf(fabsf(z[6]),fabsf(z[7]))));

        word er[4];
#pragma unroll
        for(int r=0;r<2;r++) {
            float peak=r?mx1:mx0;
            int hi=int((__float_as_uint(peak*(1.f/6.f))+0xfffffu)>>20)-960;
            float best=INFINITY;
            word code=0,sc=0,err0=0,err1=0;
            int j=2*r;
#pragma unroll
            for(int opt=0;opt<Method;opt++){
                const int delta[10]={-1,0,4,5,3,-2,6,1,8,7};
                int ix=min(126,max(8,hi+delta[opt]));
                float score;
                word e0,e1;
                word bits=score4(z[j],z[j+1],z[j+4],z[j+5],__uint_as_float((ix+960u)<<20),score,e0,e1);
                if(opt==0 || score<best){
                    best=score;code=bits;sc=ix;err0=e0;err1=e1;
                }
            }
            er[r]=err0;
            er[r+2]=err1;
            word c0=code,c1=code>>8;
            scales[r]|=sc<<((b&3)*8);
            int loc=Center?permute((row0+r*8)&63):col+r*8;
            int off=((loc/8)*32+(b/2)*8+(loc&7))*16+(b&1)*8+(lane&3);
            base[off]=c0;
            base[off+4]=c1;
            if((b&3)==3) {
                int so=Center ? 4096+4*((b/4)*64+scale_offset(loc))
                              : 1024+4*(col*4+r+(b/4)*2);
                if(!(lane&3)) *reinterpret_cast<word*>(base+so)=scales[r];
                scales[r]=0;
            }
        }
        if(b<7) errors[b]=make_uint4(er[0],er[1],er[2],er[3]);
    }
    if constexpr(Stage) {
        __syncthreads();
        uint8_t *dst=out+size_t(head)*pitch+size_t(blockIdx.x)*BLOCK_BYTES;
#pragma unroll
        for(int i=threadIdx.x;i<BLOCK_BYTES/16;i+=W*32)
            reinterpret_cast<uint4*>(dst)[i]=reinterpret_cast<const uint4*>(records)[i];
    }
}
constexpr unsigned FULL=0xffffffffu;
// Each channel is quantized along the token axis. Tail lanes contribute
// zeros to the pack and the actual population to the unquantized mean.
template<int Order, int Trials, bool Joined=false>
__device__ __forceinline__ void pack_v(
    const BF *__restrict__ x, uint8_t *__restrict__ packed, BF *__restrict__ means,
    int T, int H, int blocks,int extra,float weight,const float* control,
    const BF *prefix=nullptr,int p=0) {
    int blk=blockIdx.x,h=blockIdx.y,t=threadIdx.x;
    __shared__ BF tile[64][128];
#pragma unroll
    for (int j=0;j<4;j++) {
        int index=t+j*256, r=index>>4, g=index&15;
        int pos=position<Order>(blk*64+r,T,h,control);
        const BF *base = Joined && pos<p ? prefix : x;
        size_t row=size_t(Joined && pos>=p ? pos-p : pos)*H+h;
        uint4 val = pos<T ? reinterpret_cast<const uint4*>(base+row*128)[g] : make_uint4(0,0,0,0);
        reinterpret_cast<uint4*>(tile[r])[g^(r&7)]=val;
    }
    __syncthreads();
    int d=t>>1,c=t&1;
    float values[32], sum=0.f;
    float center=__bfloat162float(means[h*128+d]);
#pragma unroll
    for (int i=0;i<32;i++) {
        int r=c*32+i;
        values[i]=blk*64+r<T?__bfloat162float(tile[r][d^((i&7)<<3)])-center:0.f;
        sum+=values[i];
    }
    size_t b=size_t(h)*blocks+blk;
    uint4 q;
    unsigned s=0;
#pragma unroll
    for(int j=0;j<2;j++){
        float* z=values+j*16;
        float peak=0.f;
#pragma unroll
        for(int i=0;i<16;i++) peak=fmaxf(peak,fabsf(z[i]));
        int hi=high_scale(peak);
        float best=INFINITY;
        unsigned unit=0,a=0,b0=0;
#pragma unroll 1
        for(int opt=0;opt<Trials;opt++){
            const int offsets[10]={-1,0,4,5,-2,3,6,1,2,7}; int delta=offsets[opt];
            int scale=min(126,max(1,hi+delta));
            float sf=decode_sf(scale),inv=__frcp_rn(sf);
            unsigned x0=encode8(z,inv),x1=encode8(z+8,inv);
            float y[16],loss=0.f,bias=0.f;
            decode8(x0,y);
            decode8(x1,y+8);
#pragma unroll
            for(int i=0;i<16;i++){
                float d=fmaf(-y[i],sf,z[i]);
                loss=fmaf(d,d,loss);
                bias+=d;
            }
            loss+=weight*bias*bias;
            if(loss<best){unit=scale; best=loss; a=x0; b0=x1;}
        }
        reinterpret_cast<uint32_t*>(&q)[2*j]=a;
        reinterpret_cast<uint32_t*>(&q)[2*j+1]=b0;
        s|=unit<<(j*8);
    }
    uint8_t *dst=packed+b*BLOCK_BYTES;
    reinterpret_cast<uint4*>(dst)[(d>>3)*16+c*8+(d&7)]=q;
    s|=__shfl_xor_sync(FULL,s,1)<<16;
    if (!c) reinterpret_cast<uint32_t*>(dst+4096)[scale_offset(d)]=s;
}


#ifndef SAGE3_LENGTH_PACK
#define QK(name, center, order, mode, blocks) \
extern "C" __global__ void __launch_bounds__(128,blocks) name( \
    const BF* x, const float* mean, const float* signs, const uint4* spread, uint8_t* out, \
    int n,int h,int pitch,float factor,const float* control) { \
    pack<center,4,true,order,mode>(x,mean,signs,spread,out,n,h,pitch,factor,control); \
}
#define V(name,order,trials) \
extern "C" __global__ void __launch_bounds__(256,1) name(const BF* x, uint8_t* packed, BF* means, \
    int n,int h,int blocks,float weight,const float* control) { \
    pack_v<order,trials>(x,packed,means,n,h,blocks,trials,weight,control); \
}
QK(query5, false, Direct, 5, 5)
QK(keyDirect5, true, Direct, 5, 5)
V(valueDirect5, Direct, 5)
QK(keyStripe5, true, Stripe, 5, 5)
V(valueStripe5, Stripe, 5)
QK(keySuffix645, true, Suffix64, 5, 5)
V(valueSuffix645, Suffix64, 5)
QK(keySuffix1285, true, Suffix128, 5, 5)
V(valueSuffix1285, Suffix128, 5)
QK(keyMixed5, true, Mixed, 5, 5)
V(valueMixed5, Mixed, 5)
QK(query6, false, Direct, 6, 5)
QK(keyDirect6, true, Direct, 6, 5)
V(valueDirect6, Direct, 6)
QK(keyStripe6, true, Stripe, 6, 5)
V(valueStripe6, Stripe, 6)
QK(keySuffix646, true, Suffix64, 6, 5)
V(valueSuffix646, Suffix64, 6)
QK(keySuffix1286, true, Suffix128, 6, 5)
V(valueSuffix1286, Suffix128, 6)
QK(keyMixed6, true, Mixed, 6, 5)
V(valueMixed6, Mixed, 6)
QK(keyLong5, true, Mixed, 5, 4)
V(valueDirect8, Direct, 8)
#endif
}
