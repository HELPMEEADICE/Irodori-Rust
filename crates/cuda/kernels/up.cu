#if __CUDA_ARCH__ >= 800
// Four warps per CTA. X and W extents are in groups of 32 rows.
// Each of the three K32 stages holds X and W in 16-byte chunks.
template<int X,int W=4>
struct UpStage {
    uint4 x[32*X][4], w[32*W][4];
};

// An eight-row ldmatrix group spans all eight bank groups. The same
// permutation also leaves adjacent cp.async writes conflict-free.
__device__ __forceinline__ int up_slot(int row,int chunk_id) {
    return chunk_id ^ ((row >> 1) & 3);
}

template<int Fragments>
struct UpSource {
    const unsigned short *p[Fragments];
    __device__ __forceinline__ void init(const unsigned short *src,int base,int limit,int width) {
        #pragma unroll
        for(int i=0;i<Fragments;i++) {
            int row=base+i*32+threadIdx.x/4;
            p[i]=src+(row<limit ? row : 0)*width+threadIdx.x%4*8;
            // Hoist the 64-bit source address out of the K loop.
            asm("mov.b64 %0, %0;" : "+l"(p[i]));
        }
    }
    // Interleave eight gate and eight up rows. Each ldmatrix now loads
    // both contractions for the same eight output columns.
    __device__ __forceinline__ void init_dual(const unsigned short *w1,const unsigned short *w3,int n) {
        int lane=threadIdx.x%32, warp=threadIdx.x/32;
        const unsigned short *w=warp%2 ? w3 : w1;
        #pragma unroll
        for(int i=0;i<Fragments;i++) {
            int row=n+16*i+8*(warp/2)+lane/4;
            p[i]=w+(row<3680 ? row : 0)*1280+8*(lane%4);
            asm("mov.b64 %0, %0;" : "+l"(p[i]));
        }
    }
    __device__ __forceinline__ void copy(uint4 tile[][4],int k) const {
        int r=threadIdx.x/4;
        unsigned dst=(unsigned)__cvta_generic_to_shared(&tile[r][up_slot(r,threadIdx.x%4)]);
        #pragma unroll
        for(int i=0;i<Fragments;i++)
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                         :: "r"(dst+2048*i),"l"(p[i]+k) : "memory");
    }
};

template<bool Weight=false,int Fragments>
__device__ __forceinline__ void up_load(unsigned (&frag)[Fragments][4],
        const uint4 tile[][4],int first,int half_k) {
    // X and W consume K in the same order but have different register
    // layouts. Make the two K8 fragments of each W row consecutive.
    int lane=threadIdx.x%32;
    int chunk_id=half_k*2+(Weight ? (lane/8)%2 : lane/16);
    int row=Weight ? lane%8+8*(lane/16) : lane%16;
    #pragma unroll
    for(int i=0;i<Fragments;i++) {
        int r=first+i*16+row;
        load_k8_tiles<false>(frag[i],(const unsigned*)&tile[r][up_slot(r,chunk_id)]);
    }
}

// The packed square, gate, up and down projections all use the same K16
// contraction order. Each caller supplies its own epilogue and reuses the
// shared staging space after all asynchronous copies have been consumed.
template<int K,int N,bool Dual=false,int Fragments,int X,int W>
__device__ __forceinline__ void up_product(float (&acc)[Fragments][8][4],UpStage<X,W> *stages,
        const unsigned short *x,const unsigned short *w,int rows,
        int m,int n,int wm,int wn,const unsigned short *w3=nullptr) {
    UpSource<X> xs;
    UpSource<W> ws;
    xs.init(x,m,rows,K);
    if(Dual) ws.init_dual(w,w3,n);
    else ws.init(w,n,N,K);
    #pragma unroll
    for(int s=0;s<2;s++) {
        xs.copy(stages[s].x,s*32);
        ws.copy(stages[s].w,s*32);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    unsigned aa[Fragments][4],bb[4][4],a1[Fragments][4],b1[4][4];
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    up_load(aa,stages[0].x,wm,0);
    up_load<true>(bb,stages[0].w,wn,0);
    int read=0;
    #pragma unroll 1
    for(int s=0;s<K/32;s++) {
        UpStage<X,W> &cur=stages[read], &next=stages[read==0 ? 2 : read-1];
        read=read==2 ? 0 : read+1;
        if(s<K/32-2) {
            xs.copy(next.x,(s+2)*32);
            ws.copy(next.w,(s+2)*32);
        }
        up_load(a1,cur.x,wm,1);
        up_load<true>(b1,cur.w,wn,1);
        #pragma unroll
        for(int i=0;i<Fragments;i++) {
            #pragma unroll
            for(int j=0;j<8;j++) mma<false>(acc[i][j],aa[i],bb[j/2][(j%2)*2],bb[j/2][(j%2)*2+1]);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(s<K/32-1){
            up_load(aa,stages[read].x,wm,0);
            up_load<true>(bb,stages[read].w,wn,0);
        }
        #pragma unroll
        for(int i=0;i<Fragments;i++) {
            #pragma unroll
            for(int j=0;j<8;j++) mma<false>(acc[i][j],a1[i],b1[j/2][(j%2)*2],b1[j/2][(j%2)*2+1]);
        }
    }
}

template<int X,int W>
__device__ __forceinline__ void swiglu_tile(UpStage<X,W> *tmp,unsigned short *out,
        const unsigned short *x,const unsigned short *w1,const unsigned short *w3,
        int rows,const unsigned short *lut,int m,int n) {
    static_assert(W==4 || (X==4 && W==2), "unsupported dual tile");
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    // A single 64-column W panel holds 32 gate and 32 up channels.
    // All four warps then advance along M, each covering 32 rows.
    constexpr int fragments=W==2 ? 2 : X;
    int wm=16*fragments*(W==2 ? warp : warp/2), wn=W==2 ? 0 : 64*(warp%2);
    float acc[fragments][8][4]={};
    up_product<1280,3680,true>(acc,tmp,x,w1,rows,m,n,wm,wn,w3);
    __syncthreads();
    if(n+wn/2>=3680) return;
    unsigned *buf=(unsigned*)tmp+1024*warp;
    #pragma unroll
    for(int i=0;i<fragments;i++) {
        #pragma unroll
        for(int h=0;h<2;h++) {
            int row=16*i+8*h+lane/4;
            #pragma unroll
            for(int j=0;j<4;j++) {
                float *g=acc[i][2*j]+2*h;
                float *u=acc[i][2*j+1]+2*h;
                unsigned lo=silu_product(lut,to_bf(g[0]),to_bf(u[0]));
                unsigned hi=silu_product(lut,to_bf(g[1]),to_bf(u[1]));
                buf[row*16+up_slot(row,j)*4+lane%4]=lo|(hi<<16);
            }
        }
    }
    __syncwarp();
    #pragma unroll
    for(int i=0;i<2*fragments;i++) {
        int r=8*i+lane/4, row=m+wm+r;
        if(row<rows) *(uint4*)(out+row*3680+n+wn/2+lane%4*8)=((uint4*)buf)[4*r+up_slot(r,lane%4)];
    }
}

extern "C" __global__ void __launch_bounds__(128)
dual_swiglu(unsigned short *out,const unsigned short *x,const unsigned short *w1,
            const unsigned short *w3,int rows,const unsigned short *lut) {
    __shared__ UpStage<4> tmp[3];
    // Reuse the same two weight panels across six adjacent row tiles.
    int id=58*(blockIdx.y%6)+blockIdx.x;
    int m=128*((blockIdx.y/6)*6+id%6), n=64*(id/6);
    swiglu_tile(tmp,out,x,w1,w3,rows,lut,m,n);
}

// The last M tile needs 56 or 92 rows. The last N tile needs 32 outputs.
// The corner takes the row path, which guards the unused column warps.
template<int Bottom>
__device__ __forceinline__ void ada_swiglu_tiles(unsigned short *out,const unsigned short *x,
        const unsigned short *w1,const unsigned short *w3,int rows,const unsigned short *lut,int m,int n) {
    __shared__ union {
        UpStage<4> full[3];
        UpStage<Bottom> bottom[3];
        UpStage<4,2> right[3];
    } tmp;
    if(m+128>rows) swiglu_tile(tmp.bottom,out,x,w1,w3,rows,lut,m,n);
    else if(n==3648) swiglu_tile(tmp.right,out,x,w1,w3,rows,lut,m,n);
    else swiglu_tile(tmp.full,out,x,w1,w3,rows,lut,m,n);
}

extern "C" __global__ void __launch_bounds__(128)
ada_dual_swiglu(unsigned short *out,const unsigned short *x,const unsigned short *w1,
                const unsigned short *w3,int rows,const unsigned short *lut) {
    // Visit all 24 row tiles for each pair of weight panels.
    int id=58*blockIdx.y+blockIdx.x;
    ada_swiglu_tiles<2>(out,x,w1,w3,rows,lut,128*(id%24),64*(id/24));
}

extern "C" __global__ void __launch_bounds__(128)
ada_single_swiglu(unsigned short *out,const unsigned short *x,const unsigned short *w1,
                  const unsigned short *w3,int rows,const unsigned short *lut) {
    ada_swiglu_tiles<3>(out,x,w1,w3,rows,lut,128*blockIdx.y,64*blockIdx.x);
}

// The long Q, K, V and gate projections write packed BF16, while Wo and
// the MLP down projection can consume the rounded product in the same CTA.
namespace long_proj {
using bf=unsigned short;
template<bool Residual,int K=1280,int Height=128>
__device__ __forceinline__ void project(bf *packed,float *out,const bf *x,const bf *w,
                                         const float *skip,const float *gate,int rows) {
    static_assert(Height==96 || Height==128, "expected complete 32-row groups");
    constexpr int fragments=Height/32;
    union Temporary {
        UpStage<fragments> stages[3];
        unsigned pairs[Height][64];
    };
    __shared__ Temporary tmp;
    // Exactly ten 128-channel panels. The transposed launch visits all
    // row tiles of one panel before moving to the next weight range.
    bool panel_first=gridDim.x!=10;
    int m=Height*(panel_first?blockIdx.x:blockIdx.y);
    int n=128*(panel_first?blockIdx.y:blockIdx.x);
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int wm=(Height/2)*(warp/2),wn=64*(warp%2);
    float acc[fragments][8][4]={};
    up_product<K,1280>(acc,tmp.stages,x,w,rows,m,n,wm,wn);

    // Both consumers need the same rounded BF16 values. Transpose the
    // lane ownership in shared memory for coalesced epilogue accesses.
    __syncthreads();
    #pragma unroll
    for(int i=0;i<fragments;i++) {
        #pragma unroll
        for(int j=0;j<8;j++) {
            #pragma unroll
            for(int h=0;h<2;h++) {
                int row=wm+16*i+8*h+lane/4;
                int pair=wn/2+4*(j^(lane/4))+lane%4;
                float *p=acc[i][j]+2*h;
                tmp.pairs[row][pair]=pair_bits<false>(p[0],p[1]);
            }
        }
    }
    __syncthreads();
    if(!Residual) {
        int c=threadIdx.x%16;
        #pragma unroll
        for(int i=0;i<Height;i+=8) {
            int r=threadIdx.x/16+i;
            if(m+r<rows)
                *(uint4*)(packed+(m+r)*1280+n+c*8)=*(uint4*)&tmp.pairs[r][4*(c^(r%8))];
        }
    } else {
        // Graph-only Wo or MLP down projection: preserve the separate gate and skip roundings.
        int c=threadIdx.x%32;
        float4 g=*(const float4*)(gate+n+c*4);
        constexpr int Batch=8;
        // Start several independent skip loads before consuming the first
        // one. The scratch tile already holds the rounded matrix product.
        #pragma unroll 1
        for(int i=0;i<Height;i+=4*Batch) {
            float4 cached[Batch];
            int first=threadIdx.x/32+i;
            #pragma unroll
            for(int j=0;j<Batch;j++) {
                int row=m+first+4*j;
                if(row<rows) cached[j]=*(const float4*)(skip+row*1280+n+c*4);
            }
            #pragma unroll
            for(int j=0;j<Batch;j++) {
                int r=first+4*j;
                if(m+r>=rows) break;
                int offset=(m+r)*1280+n+c*4;
                ushort4 v=*(ushort4*)&tmp.pairs[r][2*(c^((r%8)*2))];
                float4 z=cached[j];
                z.x=round_mixed(0,__fadd_rn(z.x,round_mixed(0,__fmul_rn(g.x,unpack_value(v.x,0)))));
                z.y=round_mixed(0,__fadd_rn(z.y,round_mixed(0,__fmul_rn(g.y,unpack_value(v.y,0)))));
                z.z=round_mixed(0,__fadd_rn(z.z,round_mixed(0,__fmul_rn(g.z,unpack_value(v.z,0)))));
                z.w=round_mixed(0,__fadd_rn(z.w,round_mixed(0,__fmul_rn(g.w,unpack_value(v.w,0)))));
                *(float4*)(out+offset)=z;
            }
        }
    }
}
} // namespace long_proj

extern "C" __global__ void __launch_bounds__(128)
long_qkv(unsigned short *out,const unsigned short *x,const unsigned short *wq,
         const unsigned short *wk,const unsigned short *wv,const unsigned short *wg,int rows,int stride) {
    int z=blockIdx.z;
    const unsigned short *w=z==0?wq:z==1?wk:z==2?wv:wg;
    long_proj::project<false>(out+stride*1280*z,nullptr,x,w,nullptr,nullptr,rows);
}

extern "C" __global__ void __launch_bounds__(128)
long_wo(float *out,const unsigned short *x,const unsigned short *w,
        const float *skip,const float *gate,int rows) {
    long_proj::project<true>(nullptr,out,x,w,skip,gate,rows);
}
extern "C" __global__ void __launch_bounds__(128)
long_down(float *out,const unsigned short *x,const unsigned short *w,
          const float *skip,const float *gate,int rows) {
    long_proj::project<true,3680>(nullptr,out,x,w,skip,gate,rows);
}

// 1500 / 3000 rows produce 160 / 320 CTAs on the 80-SM Ada device.
// Each warp computes 48x64 outputs in the original K16 contraction order.
extern "C" __global__ void __launch_bounds__(128)
ada_long_wo96(float *out,const unsigned short *x,const unsigned short *w,
              const float *skip,const float *gate,int rows) {
    long_proj::project<true,1280,96>(nullptr,out,x,w,skip,gate,rows);
}
extern "C" __global__ void __launch_bounds__(128)
ada_long_down96(float *out,const unsigned short *x,const unsigned short *w,
                const float *skip,const float *gate,int rows) {
    long_proj::project<true,3680,96>(nullptr,out,x,w,skip,gate,rows);
}
#endif
