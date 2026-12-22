#if __CUDA_ARCH__ >= 800
// Seven overlapping windows in the same [phase, time, channel] buffer
// used by both packing kernels. A CTA computes 64 consecutive windows and
// 96 output channels, including the second Snake of the residual block.
struct Conv7Stage {
    uint4 x[64][4], w[96][4];
};

template<int Taps=7, typename T>
__device__ __forceinline__ void conv7_stage(Conv7Stage &stage,
        const T *x,const T *w,int channels,
        int first,int windows,int k) {
    int r=threadIdx.x/4, p=threadIdx.x%4;
    constexpr int Width=16/sizeof(T);
    // Swizzle 16-byte chunks across the eight rows of each ldmatrix.
    int slot=p^((r>>1)&3);
    unsigned a=(unsigned)__cvta_generic_to_shared(&stage.x[r][slot]);
    unsigned b=(unsigned)__cvta_generic_to_shared(&stage.w[r][slot]);
    #pragma unroll
    for(int i=0;i<64;i+=32) {
        // Duplicate window zero for inactive lanes in the last CTA. The
        // last real window may read all six lookahead rows of the pack.
        int row=first+r+i<windows ? first+r+i : 0;
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
            :: "r"(a+i*64),"l"(x+row*channels+k+p*Width) : "memory");
    }
    #pragma unroll
    for(int i=0;i<96;i+=32)
        asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
            :: "r"(b+i*64),"l"(w+(r+i)*Taps*channels+k+p*Width) : "memory");
}

template<int N, bool Paired=false>
__device__ __forceinline__ void conv7_load(unsigned frag[N][4],
        const uint4 tile[][4],int start,int half_k) {
    // In the paired layout the two B operands of one TF32 MMA occupy
    // consecutive registers. Their order along K is unchanged.
    int lane=threadIdx.x%32, row=start+(Paired ? lane%8+8*(lane/16) : lane%16);
    int slot=(half_k*2+(Paired ? (lane/8)%2 : lane/16))^((row>>1)&3);
    #pragma unroll
    for(int i=0;i<N;i++) load_k8_tiles<false>(frag[i],(const unsigned*)&tile[row+16*i][slot]);
}

__device__ __forceinline__ unsigned conv7_tf32(float v) {
    unsigned r;
    asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(r) : "f"(v));
    return r;
}

// Round only the temporary multiplication operands. Weight normalization,
// both Snake functions, biases and the result of every MMA remain FP32.
KERNEL conv7_weights_tf32(unsigned *y,const float *x,int length,int channels) {
    INDEX;
    int oc=i/channels/7;
    y[i]=conv7_tf32(x[(oc*channels+i%channels)*7+i/channels%7]);
}

KERNEL conv7_snake_input_tf32(unsigned *y,const float *x,const float *alpha,int length,
                             int rows,int channels,int start,int pitch,int dilation) {
    INDEX;
    int pos=i/channels, col=i%channels;
    int src=start+pos/pitch+(pos%pitch-3)*dilation;
    y[i]=(unsigned)src<(unsigned)rows ? conv7_tf32(snake(x[src*channels+col],alpha[col])) : 0u;
}

__device__ __forceinline__ void conv7_mma_tf32(float v[4],const unsigned a[4],
                                                unsigned b0,unsigned b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(v[0]),"+f"(v[1]),"+f"(v[2]),"+f"(v[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

template<bool Split=false, typename T>
__device__ __forceinline__ void conv7_fused(
        T *dst,const T *x,const T *w,
        const float *bias,const float *alpha,int rows,int channels,int pitch,int dilation) {
    constexpr int K=64/sizeof(T);
    __shared__ Conv7Stage stages[3];
    int first=blockIdx.x*64, channel=blockIdx.y*96;
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int wm=(warp/2)*32, wn=(warp%2)*48;
    int windows=pitch*dilation;
    w+=channel*7*channels;
    float acc[2][6][4]={}, carry[2][6][4]={};
    #pragma unroll
    for(int s=0;s<2;s++) {
        conv7_stage(stages[s],x,w,channels,first,windows,s*K);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // Keep ascending [tap, channel] order, K8 in TF32 and K16 in the
    // fixed FP16 Lt plan. Empty commits drain the final pipeline stages.
    #pragma unroll 1
    for(int s=0;s<7*channels/K;s++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(s+2<7*channels/K)
            conv7_stage(stages[(s+2)%3],x,w,channels,first,windows,(s+2)*K);
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for(int h=0;h<2;h++) {
            unsigned a[2][4], b[3][4];
            conv7_load<2>(a,stages[s%3].x,wm,h);
            conv7_load<3,Split>(b,stages[s%3].w,wn,h);
            #pragma unroll
            for(int i=0;i<2;i++) {
                #pragma unroll
                for(int j=0;j<6;j++) {
                    if(sizeof(T)==2) mma<true>(acc[i][j],a[i],b[j/2][j%2],b[j/2][j%2+2]);
                    else if(Split) conv7_mma_tf32(acc[i][j],a[i],b[j/2][2*(j%2)],b[j/2][2*(j%2)+1]);
                    else conv7_mma_tf32(acc[i][j],a[i],b[j/2][j%2],b[j/2][j%2+2]);
                }
            }
        }
        // At 14400 x 384, cuBLAS 130501 uses three independent products of
        // 896 elements (56 stages of K16). Sum them in FP32 in partition order.
        if(Split && (s==55 || s==111)) {
            #pragma unroll
            for(int i=0;i<2;i++) {
                #pragma unroll
                for(int j=0;j<6;j++) {
                    #pragma unroll
                    for(int h=0;h<4;h++) {
                        carry[i][j][h]+=acc[i][j][h];
                        acc[i][j][h]=0.f;
                    }
                }
            }
        }
    }
    if(Split) {
        #pragma unroll
        for(int i=0;i<2;i++) {
            #pragma unroll
            for(int j=0;j<6;j++) {
                #pragma unroll
                for(int h=0;h<4;h++) acc[i][j][h]+=carry[i][j][h];
            }
        }
    }
    // Undo the phase layout. Add bias and evaluate Snake in FP32.
    #pragma unroll
    for(int i=0;i<2;i++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            int pos=first+wm+i*16+h*8+lane/4;
            int row=(pos%pitch)*dilation+pos/pitch;
            if(pos<windows && row<rows) {
                #pragma unroll
                for(int j=0;j<6;j++) {
                    int col=channel+wn+j*8+(lane%4)*2;
                    float2 b=*(const float2*)(bias+col), a=*(const float2*)(alpha+col);
                    float *v=acc[i][j]+h*2;
                    float lo=snake(v[0]+b.x,a.x), hi=snake(v[1]+b.y,a.y);
                    if(sizeof(T)==2) *(unsigned*)(dst+row*channels+col)=pair_bits<true>(lo,hi);
                    else *(float2*)(dst+row*channels+col)=make_float2(lo,hi);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) conv7_fused_half(
        unsigned short *dst,const unsigned short *x,const unsigned short *w,
        const float *bias,const float *alpha,int rows,int channels,int pitch,int dilation) {
    conv7_fused(dst,x,w,bias,alpha,rows,channels,pitch,dilation);
}

extern "C" __global__ void __launch_bounds__(128) conv7_fused_tf32(
        float *dst,const float *x,const float *w,
        const float *bias,const float *alpha,int rows,int channels,int pitch,int dilation) {
    conv7_fused(dst,x,w,bias,alpha,rows,channels,pitch,dilation);
}

extern "C" __global__ void __launch_bounds__(128) conv7_split_tf32(
        float *dst,const float *x,const float *w,
        const float *bias,const float *alpha,int rows,int channels,int pitch,int dilation) {
    conv7_fused<true>(dst,x,w,bias,alpha,rows,channels,pitch,dilation);
}

// The 1x1 weight and activation are still FP32. Convert only fragments
// consumed by the tensor cores, keeping the residual path untouched.
template<int N>
__device__ __forceinline__ void tf32_fragments(unsigned frag[N][4]) {
    #pragma unroll
    for(int i=0;i<N;i++) {
        #pragma unroll
        for(int j=0;j<4;j++) frag[i][j]=conv7_tf32(__uint_as_float(frag[i][j]));
    }
}

extern "C" __global__ void __launch_bounds__(128) conv1_skip_tf32(
        float *dst,const float *x,const float *w,const float *bias,
        const float *skip,int rows,int channels) {
    __shared__ Conv7Stage stages[3];
    int first=blockIdx.x*64, channel=blockIdx.y*96;
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int wm=(warp/2)*32, wn=(warp%2)*48;
    w+=channel*channels;
    float acc[2][6][4]={};
    #pragma unroll
    for(int s=0;s<2;s++) {
        conv7_stage<1>(stages[s],x,w,channels,first,rows,s*16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    // The supported channels (96, 192, 384) are all multiples of 48.
    #pragma unroll 1
    for(int k=0;k<channels;k+=48) {
        #pragma unroll
        for(int s=0;s<3;s++) {
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            int next=k+(s+2)*16;
            if(next<channels)
                conv7_stage<1>(stages[(s+2)%3],x,w,channels,first,rows,next);
            asm volatile("cp.async.commit_group;" ::: "memory");
            #pragma unroll
            for(int h=0;h<2;h++) {
                unsigned a[2][4], b[3][4];
                conv7_load<2>(a,stages[s].x,wm,h);
                conv7_load<3,true>(b,stages[s].w,wn,h);
                tf32_fragments<2>(a);
                tf32_fragments<3>(b);
                #pragma unroll
                for(int i=0;i<2;i++) {
                    #pragma unroll
                    for(int j=0;j<6;j++)
                        conv7_mma_tf32(acc[i][j],a[i],b[j/2][2*(j%2)],b[j/2][2*(j%2)+1]);
                }
            }
        }
    }
    // Do not move the bias past the skip addition.
    #pragma unroll
    for(int i=0;i<2;i++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            int row=first+wm+i*16+h*8+lane/4;
            if(row<rows) {
                #pragma unroll
                for(int j=0;j<6;j++) {
                    int col=channel+wn+j*8+(lane%4)*2;
                    int base=row*channels+col;
                    float2 b=*(const float2*)(bias+col), v=*(const float2*)(skip+base);
                    float *a=acc[i][j]+h*2;
                    *(float2*)(dst+base)=make_float2(a[0]+b.x+v.x,a[1]+b.y+v.y);
                }
            }
        }
    }
}

// The first two upsamplers have K=2*S, so at most two neighboring
// projections contribute to each sample. Preserve col2im's FP32 order
// (tap j, then j+S) and transpose four groups of phases in shared memory.
template<int S,int C>
__device__ __forceinline__ void col2im_rows(float *dst,const float *x,int input) {
    __shared__ float tile[4][32][S+1];
    int t=blockIdx.x*4, first=blockIdx.y*32;
    int c=threadIdx.x/S, j=threadIdx.x%S;
    int src=(t*C+first+c)*2*S+j;
    #pragma unroll
    for(int z=0;z<4;z++) {
        float sum=0.f;
        if(t+z<input) sum+=x[src+z*2*C*S];
        if(t+z>0 && t+z<=input) sum+=x[src+z*2*C*S-(2*C-1)*S];
        tile[z][c][j]=sum;
    }
    __syncthreads();
    int phase=threadIdx.x/32, ch=threadIdx.x%32;
    #pragma unroll
    for(int z=0;z<4;z++) {
        int row=(t+z)*S+phase-S/2;
        if((unsigned)row<(unsigned)(input*S))
            dst[row*C+first+ch]=tile[z][ch][phase];
    }
}

// Same argument layout as col2im. Dispatch verifies both full shapes,
// including the half-stride padding and the final partial group.
KERNEL col2im_ada4(float *dst,const float *x,int length,int input,
                   int channels,int k,int stride,int pad) {
    if(stride==10) col2im_rows<10,384>(dst,x,input);
    else col2im_rows<12,768>(dst,x,input);
}
#endif
