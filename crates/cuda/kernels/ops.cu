// Header-free NVRTC source. Every input and output except packing/unpacking is FP32,
// with matching intermediate rounding handled by explicit round operations.
#define KERNEL extern "C" __global__ void
#define INDEX int i = blockDim.x * blockIdx.x + threadIdx.x; if(i >= length) return
__device__ __forceinline__ unsigned short to_bf(float v) {
#if __CUDA_ARCH__ >= 800
    unsigned short bits;
    asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(v));
    return bits;
#else
    unsigned u = __float_as_uint(v);
    return isnan(v) ? 0x7fff : (u + 0x7fff + ((u >> 16) & 1)) >> 16;
#endif
}

__device__ __forceinline__ unsigned short pack_value(float x,int fp16) {
    if (!fp16) return to_bf(x);
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(bits) : "f"(x));
    return bits;
}
__device__ __forceinline__ float unpack_value(unsigned short bits,int fp16) {
    if (!fp16) return __uint_as_float((unsigned)bits<<16);
    float y;
    asm("cvt.f32.f16 %0,%1;" : "=f"(y) : "h"(bits));
    return y;
}
KERNEL pack16(unsigned short *y, const float *x, int length,int fp16) {
    INDEX;
    y[i] = pack_value(x[i],fp16);
}

__device__ __forceinline__ float round_mixed(int fp16,float x) {
    return unpack_value(pack_value(x,fp16),fp16);
}
__device__ __forceinline__ unsigned short silu_bits(unsigned short gate) {
    float v=unpack_value(gate,0);
    return to_bf(v/(1.f+expf(-v)));
}
__device__ __forceinline__ unsigned short swiglu_component(unsigned short gate,unsigned short up) {
    return to_bf(unpack_value(silu_bits(gate),0)*unpack_value(up,0));
}
#if __CUDA_ARCH__ >= 800
// Evaluate the same SiLU once per possible BF16 input on this GPU.
KERNEL init_silu(unsigned short *lut) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    lut[i]=silu_bits(i);
}
__device__ __forceinline__ unsigned short silu_product(const unsigned short *lut,
        unsigned short gate,unsigned short up) {
    return to_bf(unpack_value(lut[gate],0)*unpack_value(up,0));
}
#endif
// A thread reads and rewrites exactly one vector of the gate matrix.
// Preserve the independent round after SiLU and after multiplication.
KERNEL packed_swiglu(ushort4 *gate,const ushort4 *up,int length) {
    INDEX;
    ushort4 a=gate[i], b=up[i];
    gate[i]=make_ushort4(swiglu_component(a.x,b.x),swiglu_component(a.y,b.y),
                         swiglu_component(a.z,b.z),swiglu_component(a.w,b.w));
}
// Direct BF16 output already includes the GEMM epilogue rounding.
// The optional bias is applied as a separate BF16 add, as in RF out_proj.
KERNEL expand_bf16(float *y, const unsigned short *x, const float *bias, int length, int d) {
    INDEX;
    float value = unpack_value(x[i],0);
    y[i] = bias ? round_mixed(0,value+bias[i%d]) : value;
}
KERNEL bias_round(float *y, const float *bias, int length, int d,int fp16) {
    INDEX;
    y[i]=round_mixed(fp16,bias ? y[i]+bias[i%d] : y[i]);
}

// Consume the rounded down projection directly from the MLP workspace.
KERNEL packed_residual(float *y, const float *x, const float *gate,
                       const unsigned short *branch, int length) {
    INDEX;
    float t=__fmul_rn(unpack_value(branch[i],0),gate[i%1280]);
    y[i]=round_mixed(0,__fadd_rn(x[i],round_mixed(0,t)));
}

// Keep the visible Wo projection when folding its expansion into the gate.
KERNEL projection_residual(float *y, const float *x, const float *gate,
                       const unsigned short *branch, int length, float *projection) {
    INDEX;
    float value=unpack_value(branch[i],0);
    projection[i]=value;
    float t=__fmul_rn(value,gate[i%1280]);
    y[i]=round_mixed(0,__fadd_rn(x[i],round_mixed(0,t)));
}

// Read a single AdaLN triplet in place, directly from the current time row.
// Keep the multiply and add separate, including the gate's intermediate round.
KERNEL modulate(float *y, const float *x, const float *table, const float *branch,
                int length, int rounding) {
    INDEX;
    int col = i % 1280;
    float v;
    if (branch) {
        float t = __fmul_rn(branch[i], table[2560 + col]);
        v = __fadd_rn(x[i], rounding ? round_mixed(rounding-1,t) : t);
    } else {
        v = __fadd_rn(__fmul_rn(x[i], table[1280 + col]), table[col]);
    }
    y[i] = rounding ? round_mixed(rounding-1,v) : v;
}

__device__ __forceinline__ float snake(float v, float w) {
    float s = sinf(v*w);
    return __fmaf_rn(1.f/(w+1e-9f), s*s, v);
}

// Match the two FP32 polynomial approximations observed when compiling
// erff(x) with CUDA 12.8 for compute_80. CUDA 13.3 changed the coefficients.
// A one-ulp difference can cross a BF16 midpoint after (1 + erf) cancellation.
// For small |x| approximate erf(x)/x-1 in x*x. For larger |x| approximate
// -log2(erfc(|x|))/|x|-1 in |x|. Preserve the single rounding of every FMA.
__device__ __forceinline__ float erf_legacy(float x) {
    float a=fabsf(x);
    if(a>=4.f) return copysignf(1.f,x);
    bool tail=a>=1.00295997f;
    float t=tail?a:x*x;
    float p=tail?0.000112198715f:8.48349446e-05f;
    p=__fmaf_rn(t,p,tail?-0.00132752524f:-0.000821309164f);
    p=__fmaf_rn(t,p,tail?0.00839653518f:0.00521348882f);
    p=__fmaf_rn(t,p,tail?-0.0402465835f:-0.0268687736f);
    p=__fmaf_rn(t,p,tail?0.159504309f:0.112840049f);
    p=__fmaf_rn(t,p,tail?0.912917674f:-0.376126647f);
    p=__fmaf_rn(t,p,tail?0.62906003f:0.128379151f);
    if(!tail) return __fmaf_rn(p,x,x);
    float u=__fmaf_rn(p,-a,-a), complement;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(complement) : "f"(u));
    return copysignf(1.f-complement,x);
}

KERNEL point(float *y, const float *x, const float *b, const float *c,
             int length, int d, int op, float scale,int fp16,int rounding) {
    INDEX;
    float v=x[i];
    switch(op) {
        case 0: v += b[i%d]*scale; break;
        case 1: v *= b[i%d]; break;
        case 2: v /= (1.0f+expf(-v)); break;
        case 3: v = (v/(1.0f+expf(-v)))*b[i%d]; break;
        case 4: v = ((0.5f*v)*(1.f+erff(0.7071067811865475f*v)))*b[i%d]; break;
        case 5: v *= 1.0f/(1.0f+expf(-b[i%d])); break;
        case 6: v = tanhf(v); break;
        case 7: v = snake(v,b[i%d]); break;
        case 8: v = v*b[i%d]+c[i%d]; break;
        case 9: v += scale; break;
        case 10: v *= scale; break;
        case 11: v = round_mixed(fp16,v); break;
        case 12: v = v > 20.f ? v : log1pf(expf(v)); break;
        case 13: v = expf(fmaxf(-3.f,fminf(v,3.f))); break;
        // The reference rounds gated activations before multiplying.
        case 103: v = round_mixed(fp16,v/(1.f+expf(-v)))*b[i%d]; break;
        case 104: v = round_mixed(fp16,(0.5f*v)*(1.f+erff(0.7071067811865475f*v)))*b[i%d]; break;
        case 204: v = round_mixed(0,(0.5f*v)*(1.f+erf_legacy(0.7071067811865475f*v)))*b[i%d]; break;
        case 105: v *= round_mixed(fp16,1.f/(1.f+expf(-b[i%d]))); break;
    }
    y[i]=rounding ? round_mixed(rounding-1,v) : v;
}

KERNEL gather(float *y, const float *x, const unsigned *ids, int length, int d, unsigned limit) {
    INDEX;
    unsigned row=ids[i/d];
    y[i] = row < limit ? x[row*d+i%d] : __uint_as_float(0x7fc00000);
}

KERNEL slice_rows(float *y, const float *x, int length, int d, int stride, int start) {
    INDEX;
    y[i] = x[(i/d)*stride + start + i%d];
}

KERNEL transpose(float *y, const float *x, int length, int d, int rows) {
    INDEX;
    y[i] = x[(i%rows)*d + i/rows];
}

KERNEL mean(float *y, const float *x, int length, int rows, int speaker) {
    INDEX;
    float sum=0.f;
    for(int r=0;r<rows;r++) sum+=x[r*length+i];
    // The masked sum and valid count are BF16 tensors before division.
    y[i]=speaker ? round_mixed(0,__fdiv_rn(round_mixed(0,sum),round_mixed(0,(float)rows)))
                 : sum/rows;
}

__device__ __forceinline__ float warp_sum(float sum) {
    #pragma unroll
    for(int mask=16;mask>0;mask>>=1) sum+=__shfl_down_sync(0xffffffff,sum,mask);
    return __shfl_sync(0xffffffff,sum,0);
}

// One warp per row. Keep four independent sums for aligned wide rows and
// strided pairs for 64-wide Q/K. No contracted square or affine operations.
KERNEL row_norm(float *y, const float *x, const float *w, int rows, int d, int groups, int mode,int rounding) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    int lane=threadIdx.x%32;
    if(row>=rows) return;
    x+=row*d; y+=row*d;
    float mu=0.f;
    if(mode==1) {
        for(int j=lane;j<d;j+=32) mu+=x[j];
        mu=warp_sum(mu)/d;
    }
    float acc[4]={};
    if(d>=256 && d%128==0) {
        for(int j=4*lane;j<d;j+=128) {
            float4 v=((const float4*)x)[j/4];
            acc[0]+=(v.x-mu)*(v.x-mu);
            acc[1]+=(v.y-mu)*(v.y-mu);
            acc[2]+=(v.z-mu)*(v.z-mu);
            acc[3]+=(v.w-mu)*(v.w-mu);
        }
    } else {
        for(int j=lane;j<d;j+=32) {
            float v=x[j]-mu;
            acc[0]+=v*v;
        }
    }
    float sum=warp_sum(acc[0]+acc[1]+acc[2]+acc[3]);
    float inv=(mode==2) ? w[row]/sqrtf(sum) : rsqrtf(sum*(1.f/d)+1e-5f);
    for(int j=lane;j<d;j+=32) {
        float v=(x[j]-mu)*inv;
        if(mode!=2 && w) v*=w[(row%groups)*d+j];
        y[j]=rounding ? round_mixed(rounding-1,v) : v;
    }
}

// Follow ATen WeightNorm.cu first-dimension FP32 order. Each lane of
// warp 0 reduces eight partial rows, combining strides 128, 64 and 32
// before the warp sum. All threads consume one shared reciprocal norm.
KERNEL fp32_weight_norm(float *y,const float *v,const float *g,int d) {
    __shared__ float partial[256];
    int tid=threadIdx.x, row=blockIdx.x;
    v+=row*d;
    y+=row*d;
    float sum=0.f;
    for(int j=tid;j<d;j+=256) sum=__fmaf_rn(v[j],v[j],sum);
    partial[tid]=sum;
    __syncthreads();
    if(tid<32) {
        float u[4];
        #pragma unroll
        for(int j=0;j<4;j++) u[j]=partial[tid+32*j]+partial[tid+32*j+128];
        sum=(u[0]+u[2])+(u[1]+u[3]);
        #pragma unroll
        for(int distance=16;distance>0;distance/=2)
            sum+=__shfl_down_sync(0xffffffff,sum,distance);
        if(tid==0) partial[0]=__fdiv_rn(1.f,__fsqrt_rn(sum));
    }
    __syncthreads();
    float inv=partial[0], gain=g[row];
    for(int j=tid;j<d;j+=256) y[j]=__fmul_rn(gain,v[j])*inv;
}

// [rows,1280], one warp per row. Keep the same ten float4 reductions
// per lane as row_norm. Only the affine result is rounded to BF16.
__device__ __forceinline__ unsigned short affine(float x, float inv, float scale, float shift) {
    return to_bf(__fadd_rn(__fmul_rn(x*inv,scale),shift));
}
KERNEL packed_adaln(float4 *y, const float4 *x, const float4 *table, int rows, ushort4 *packed) {
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    if (row>=rows) return;
    float4 tile[10], sum={};
    #pragma unroll
    for(int j=0;j<10;j++) {
        float4 v=tile[j]=x[320*row+32*j+lane];
        sum.x+=v.x*v.x;
        sum.y+=v.y*v.y;
        sum.z+=v.z*v.z;
        sum.w+=v.w*v.w;
    }
    float inv=rsqrtf(warp_sum(sum.x+sum.y+sum.z+sum.w)*(1.f/1280)+1e-5f);
    #pragma unroll
    for(int j=0;j<10;j++) {
        int col=32*j+lane;
        float4 s=table[320+col], t=table[col], v=tile[j];
        ushort4 b=make_ushort4(
            affine(v.x,inv,s.x,t.x), affine(v.y,inv,s.y,t.y),
            affine(v.z,inv,s.z,t.z), affine(v.w,inv,s.w,t.w));
        if(packed) packed[320*row+col]=b;
        if(y) y[320*row+col]=make_float4(unpack_value(b.x,0),unpack_value(b.y,0),
                                   unpack_value(b.z,0),unpack_value(b.w,0));
    }
}

// ModernBERT's 768-wide LayerNorm. The first two warps each reduce
// 256 values and the next two reduce 128, preserving ATen's row order.
KERNEL layer768(float *y,const float *x,const float *w,int rounding,int ordered) {
    __shared__ float2 partial[4];
    int tid=threadIdx.x, warp=tid/32;
    int base=blockIdx.x*768+4*tid;
    if(warp<4) {
        float mu=0.f, m2=0.f;
        #pragma unroll
        for(int i=0;i<8;i++) {
            if(i>=4 && warp>=2) break;
            float a=x[base+512*(i/4)+i%4], shift=a-mu;
            mu=__fmaf_rn(shift,1.f/(i+1),mu);
            m2=__fmaf_rn(shift,a-mu,m2);
        }
        #pragma unroll
        for(int dist=16;dist;dist/=2) {
            float other=__shfl_down_sync(0xffffffff,mu,dist);
            float sum=m2+__shfl_down_sync(0xffffffff,m2,dist);
            float delta=mu-other;
            m2=__fmaf_rn(delta*delta,(warp<2 ? 64.f : 32.f)/dist,sum);
            mu=(mu+other)*.5f;
        }
        if(!(tid%32)) partial[warp]=make_float2(mu,m2);
    }
    __syncthreads();
    if(tid<2) {
        float2 a=partial[tid], b=partial[tid+2];
        float d=a.x-b.x;
        // Round the local warp's 2/3 term first. The other warp's 1/3
        // multiplication is the one fused with that sum.
        partial[tid]=make_float2(__fmaf_rn(1.f/3.f,b.x,a.x*(2.f/3.f)),
            __fmaf_rn(d*d,256.f/3.f,a.y+b.y));
    }
    __syncthreads();
    if(tid<192) {
        float2 a=partial[0], b=partial[1];
        float mu=(a.x+b.x)*.5f, d=a.x-b.x;
        // ATen on Ada rounds the 384-sample contribution before
        // combining the two equal-size groups. Folding 384 * 0.5
        // into 192 can move a BF16 tie by one FP32 ULP.
        float m2=ordered ? __fmaf_rn(__fmul_rn(d*d,384.f),.5f,a.y+b.y)
                         : __fmaf_rn(d*d,192.f,a.y+b.y);
        float variance=m2/768.f;
        float inv=rsqrtf(variance+1e-5f);
        #pragma unroll
        for(int i=0;i<4;i++) {
            float v=((x[base+i]-mu)*inv)*w[4*tid+i];
            y[base+i]=rounding ? round_mixed(rounding-1,v) : v;
        }
    }
}

KERNEL rope(float *y, const float *x, int length, int heads, int rot, float theta,
            int split, float start, float step,int fp16,int rounding) {
    INDEX;
    int head=i/32%heads, lane=i%32, t=i/32/heads;
    int a=(i/32)*64+(split ? lane : lane*2);
    int b=a+(split ? 32 : 1);
    float u=x[a],v=x[b];
    if(head<rot) {
        // ModernBERT stores inv_freq as a floating module buffer. During
        // mixed-precision loading that buffer becomes low precision; the trigonometric
        // outputs are also rounded before the FP32 complex multiply.
        float f=powf(theta,-lane/32.f);
        if(split==2) f=round_mixed(fp16,f);
        float angle=(start+step*t)*f;
        float c=cosf(angle),s=sinf(angle);
        if(split==2){ c=round_mixed(fp16,c); s=round_mixed(fp16,s); }
        float r=u*c-v*s;
        v=u*s+v*c;
        u=r;
    }
    y[a]=rounding ? round_mixed(rounding-1,u) : u;
    y[b]=rounding ? round_mixed(rounding-1,v) : v;
}

// One CTA per (head,query), overwriting logits in place. Softmax denominator
// is reduced in FP32. Threads attend only valid columns for local ModernBERT.
KERNEL softmax(float *logits,int rows,int keys,int offset,int window) {
    int tx=threadIdx.x;
    float *p=logits+blockIdx.x*keys;
    int query=offset+blockIdx.x%rows;
    __shared__ float partial[8];
    float hi=-__int_as_float(0x7f800000);
    for(int j=tx;j<keys;j+=256) {
        if(window && abs(query-j)>window) p[j]=-__int_as_float(0x7f800000);
        hi=fmaxf(hi,p[j]);
    }
    for(int m=16;m;m>>=1) hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,m));
    if(tx%32==0) partial[tx/32]=hi;
    __syncthreads();
    hi=partial[tx%8];
    for(int m=4;m;m>>=1) hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,m));
    __syncthreads();
    float sum=0.f;
    for(int j=tx;j<keys;j+=256) {
        float v=expf(p[j]-hi); p[j]=v; sum+=v;
    }
    sum=warp_sum(sum);
    if(tx%32==0) partial[tx/32]=sum;
    __syncthreads();
    float inv=1.f/warp_sum(tx%32<8?partial[tx%32]:0.f);
    for(int j=tx;j<keys;j+=256) p[j]*=inv;
}

// Keep logits and exponentials local through both reductions. Use the
// same 256-column stride, warp order and FP32 exp/div as softmax above.
template<int N>
__device__ __forceinline__ void softmax_registers(float *p,int keys) {
    int tx=threadIdx.x;
    __shared__ float maxima[8], sums[8];
    float hi=-__int_as_float(0x7f800000), values[N];
    #pragma unroll
    for(int i=0;i<N;i++) {
        int j=tx+i*256;
        values[i]=j<keys?p[j]:-__int_as_float(0x7f800000);
        hi=fmaxf(hi,values[i]);
    }
    for(int m=16;m;m>>=1) hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,m));
    if(tx%32==0) maxima[tx/32]=hi;
    __syncthreads();
    hi=maxima[tx%8];
    for(int m=4;m;m>>=1) hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,m));
    float sum=0.f;
    #pragma unroll
    for(int i=0;i<N;i++) {
        if(tx+i*256<keys) {
            values[i]=expf(values[i]-hi);
            sum+=values[i];
        }
    }
    sum=warp_sum(sum);
    if(tx%32==0) sums[tx/32]=sum;
    __syncthreads();
    float inv=1.f/warp_sum(tx%32<8?sums[tx%32]:0.f);
    #pragma unroll
    for(int i=0;i<N;i++) {
        int j=tx+i*256;
        if(j<keys) p[j]=values[i]*inv;
    }
}

KERNEL softmax_cached(float *logits,int keys) {
    float *p=logits+blockIdx.x*keys;
    if(keys<=256) softmax_registers<1>(p,keys);
    else if(keys<=512) softmax_registers<2>(p,keys);
    else if(keys<=1024) softmax_registers<4>(p,keys);
    else softmax_registers<8>(p,keys);
}

KERNEL im2col(float *y,const float *x,int length,int input,int channels,
              int k,int stride,int pad,int dilation) {
    INDEX;
    int src=i/k/channels*stride-pad+i%k*dilation;
    y[i]=(unsigned)src < (unsigned)input ? x[src*channels+i/k%channels] : 0.f;
}

// Two samples per warp. A shared pitch of 119 makes bank(t,c) = 23*t+c
// modulo 32, so lanes enumerating i=7*c+t access banks 23*i modulo 32.
KERNEL conv7_mono(float *y,const float *x,const float *w,const float *bias,int rows) {
    __shared__ float X[22][119], W[672];
    int lane=threadIdx.x%16, t=threadIdx.x/16, first=blockIdx.x*16;
    for(int i=threadIdx.x;i<22*96;i+=256) {
        int src=first+i/96-3;
        X[i/96][i%96]=(unsigned)src<(unsigned)rows ? x[src*96+i%96] : 0.f;
    }
    for(int i=threadIdx.x;i<672;i+=256) W[i]=w[i];
    __syncthreads();
    // Match the observed FP32 GEMV reduction for 66048x672 on SM120:
    // separate 512-element main loop and 160-element remainder, then
    // sequentially add the 16 FMA partials before applying the bias.
    float main=0.f, tail=0.f;
    #pragma unroll
    for(int j=0;j<42;j++) {
        int i=16*j+lane;
        float a=X[t+i%7][i/7];
        if(j<32) main=__fmaf_rn(a,W[i],main);
        else tail=__fmaf_rn(a,W[i],tail);
    }
    float sum=0.f;
    #pragma unroll
    for(int j=0;j<16;j++) sum+=__shfl_sync(0xffffffff,main+tail,j,16);
    if(lane==0 && first+t<rows) y[first+t]=sum+bias[0];
}

KERNEL col2im(float *y,const float *x,int length,int input,int channels,int k,int stride,int pad) {
    INDEX;
    int t=i/channels+pad;
    float sum=0.f;
    for(int j=t%stride;j<k;j+=stride) {
        int row=(t-j)/stride;
        if((unsigned)row<(unsigned)input) sum+=x[(row*channels+i%channels)*k+j];
    }
    y[i]=sum;
}

// A dilated 7-tap convolution is a set of ordinary convolutions on its
// interleaved phases. Group each phase into runs of seven so consecutive
// rows of a batched matrix are disjoint 7*C windows. Padding aligns phases
// and makes the first/last sample semantics identical to zero-padded Conv1d.
KERNEL conv7_input(float4 *y, const float4 *x, int length, int rows, int channels,
                   int start, int pitch, int dilation) {
    INDEX;
    int pos=i/channels;
    int src=start+pos/pitch+(pos%pitch-3)*dilation;
    y[i]=(unsigned)src<(unsigned)rows ? x[src*channels+i%channels] : make_float4(0.f,0.f,0.f,0.f);
}

// Pack the operand at its last FP32 use. Padding and Snake follow the same
// phase mapping as conv7_snake_input. Bias and the convolution result stay FP32.
KERNEL conv7_input_half(unsigned short *y,const float *x,const float *alpha,int length,
                        int rows,int channels,int start,int pitch,int dilation) {
    INDEX;
    int pos=i/channels, col=i%channels;
    int src=start+pos/pitch+(pos%pitch-3)*dilation;
    float v=0.f;
    if ((unsigned)src<(unsigned)rows) {
        v=x[src*channels+col];
        if (alpha) v=snake(v,alpha[col]);
    }
    y[i]=pack_value(v,1);
}

KERNEL conv7_weights_half(unsigned short *y,const float *x,int length,int channels) {
    INDEX;
    int oc=i/channels/7;
    y[i]=pack_value(x[(oc*channels+i%channels)*7+i/channels%7],1);
}

KERNEL conv7_weights(float *y,const float *x,int length,int channels) {
    INDEX;
    int oc=i/channels/7;
    y[i]=x[(oc*channels+i%channels)*7+i/channels%7];
}

KERNEL conv7_out(float4 *y,const float4 *x,const float4 *bias,int length,
                 int channels,int pitch,int dilation) {
    INDEX;
    int t=i/channels;
    int row=(t%dilation)*pitch+t/dilation;
    float4 a=x[row*channels+i%channels], b=bias[i%channels];
    y[i]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
}

// Same phase mapping and padding as conv7_input. Apply the nonlinearity
// only to real input positions, before the implicit im2col windows.
KERNEL conv7_snake_input(float *y,const float *x,const float *alpha,int length,
                        int rows,int channels,int start,int pitch,int dilation) {
    INDEX;
    int pos=i/channels, col=i%channels;
    int src=start+pos/pitch+(pos%pitch-3)*dilation;
    y[i]=(unsigned)src<(unsigned)rows ? snake(x[src*channels+col],alpha[col]) : 0.f;
}

KERNEL conv7_snake_out(float *y,const float *x,const float *bias,const float *alpha,
                      int length,int channels,int pitch,int dilation) {
    INDEX;
    int t=i/channels, col=i%channels;
    int row=(t%dilation)*pitch+t/dilation;
    y[i]=snake(x[row*channels+col]+bias[col],alpha[col]);
}

KERNEL conv7_snake_half(unsigned short *y,const float *x,const float *bias,const float *alpha,
                      int length,int channels,int pitch,int dilation) {
    INDEX;
    int t=i/channels, col=i%channels;
    int row=(t%dilation)*pitch+t/dilation;
    y[i]=pack_value(snake(x[row*channels+col]+bias[col],alpha[col]),1);
}

KERNEL conv7_skip(float4 *y,const float4 *projection,const float4 *x,const float4 *bias,
                  int length,int channels) {
    INDEX;
    float4 a=projection[i], b=bias[i%channels], s=x[i];
    y[i]=make_float4(a.x+b.x+s.x,a.y+b.y+s.y,a.z+b.z+s.z,a.w+b.w+s.w);
}

// Philox4x32-10 + Box-Muller. PyTorch maps each CUDA thread to its own
// subsequence, writing the four normal lanes at one grid stride intervals.
KERNEL gaussian(float *y,int length,unsigned long long seed,unsigned span,unsigned offset) {
    INDEX;
    unsigned lane=i/span;
    unsigned a=lane/4+offset,b=(a<offset),c=i%span,d=0;
    unsigned k0=(unsigned)seed,k1=(unsigned)(seed>>32);
    #pragma unroll
    for(int j=0;j<10;j++) {
        unsigned lo0=0xd2511f53u*a,hi0=__umulhi(0xd2511f53u,a);
        unsigned lo1=0xcd9e8d57u*c,hi1=__umulhi(0xcd9e8d57u,c);
        a=hi1^b^k0; b=lo1;
        c=hi0^d^k1; d=lo0;
        k0+=0x9e3779b9u; k1+=0xbb67ae85u;
    }
    const float unit=0x1p-32f, circle=6.2831855f*unit;
    float u=__fmaf_rn((float)((lane&2)?c:a),unit,unit*0.5f);
    float v=__fmaf_rn((float)((lane&2)?d:b),circle,circle*0.5f);
    float s,z;
    __sincosf(v,&s,&z);
    y[i]=sqrtf(-2.f*logf(u))*((lane&1)?z:s);
}

KERNEL time_embedding(float *y,const float *t,int length) {
    INDEX;
    float freq=1000.f*expf(-logf(10000.f)*(i%256)/256.f);
    float arg=t[i/256]*freq;
    int j=(i/256)*512+i%256;
    y[j]=cosf(arg); y[j+256]=sinf(arg);
}
