// D=64 Tensor Core SDPA. One CTA owns 64 queries of one head. Reuse
// transposed K and untransposed V in shared memory across four warps.
// Accumulate logits, online softmax denominator and weighted sums in FP32.
// No workspace proportional to the product of query and sequence lengths.
#if __CUDA_ARCH__ >= 800
template<bool Half>
__device__ __forceinline__ unsigned pair_bits(float lo,float hi) {
    unsigned out;
    if(Half) asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(out) : "f"(hi),"f"(lo));
    else asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(out) : "f"(hi),"f"(lo));
    return out;
}
template<bool Half>
__device__ __forceinline__ unsigned load_pair(const float *x) {
    float2 v=*(const float2*)x;
    return pair_bits<Half>(v.x,v.y);
}
template<bool Half>
__device__ __forceinline__ unsigned load_pair(const unsigned short *x) {
    return *(const unsigned*)x;
}

// One CFG branch. Read the projected rows at the branch offset, sharing
// the same FP32 trigonometry for Q and K. Packing is the RoPE BF16 round.
extern "C" __global__ void joint_pack(unsigned *q,unsigned *k,unsigned *v,
        const float2 *src_q,const float2 *src_k,const float2 *src_v,
        int length,float theta,float start) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=length) return;
    float2 a=src_q[i], b=src_k[i], z=src_v[i];
    if(i/32%20<10) {
        float angle=(start+i/640)*powf(theta,-(i%32)/32.f);
        float c=cosf(angle), s=sinf(angle);
        a=make_float2(a.x*c-a.y*s,a.x*s+a.y*c);
        b=make_float2(b.x*c-b.y*s,b.x*s+b.y*c);
    }
    q[i]=pair_bits<false>(a.x,a.y);
    k[i]=pair_bits<false>(b.x,b.y);
    v[i]=pair_bits<false>(z.x,z.y);
}
extern "C" __global__ void joint_context(unsigned *k,unsigned *v,
        const float2 *src_k,const float2 *src_v,int length) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=length) return;
    float2 b=src_k[i], z=src_v[i];
    k[i]=pair_bits<false>(b.x,b.y);
    v[i]=pair_bits<false>(z.x,z.y);
}

// row_norm reduces channels in the order 32,16,8,4,2,1. With adjacent
// pairs in each lane the final addition is between the even and odd sums.
__device__ __forceinline__ float2 qkv_norm(ushort2 a,float2 w) {
    float x=unpack_value(a.x,0), y=unpack_value(a.y,0);
    float sum=warp_sum(x*x)+warp_sum(y*y);
    float inv=rsqrtf(sum*(1.f/64)+1e-5f);
    return make_float2(round_mixed(0,x*inv*w.x),round_mixed(0,y*inv*w.y));
}
// By-value launch data, three branches with up to five condition spans.
struct ContextSpans {
    struct Span { const float2 *key, *value; unsigned long long pairs; };
    Span branch[3][5];
};
// The contiguous layout uses the logical key count of this branch,
// not the maximum capacity of the scratch allocation.
__device__ __forceinline__ int kv_index(int i,int kv_pairs,int head_keys) {
    if(!head_keys) return blockIdx.z*kv_pairs+i;
    return ((i/32%20)*head_keys+i/640)*32+i%32;
}
extern "C" __global__ void qkv_pack(unsigned *q,unsigned *k,unsigned *v,
        const ushort2 *src_q,const ushort2 *src_k,const unsigned *src_v,
        const float2 *qw,const float2 *kw,int length,float theta,float start,int kv_pairs,
        const __grid_constant__ ContextSpans ctx,int head_keys) {
    // length is a whole number of heads (one full warp per 64 channels).
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=length) {
        int j=i-length;
        #pragma unroll
        for(int t=0;t<5;t++) {
            const auto &span=ctx.branch[blockIdx.z][t];
            int n=(int)span.pairs;
            if(j<n) {
                int dst=kv_index(i,kv_pairs,head_keys);
                float2 a=span.key[j], b=span.value[j];
                k[dst]=pair_bits<false>(a.x,a.y);
                v[dst]=pair_bits<false>(b.x,b.y);
                return;
            }
            j-=n;
        }
        return;
    }
    // RoPE restarts at the same position for each CFG branch. Keep i local
    // and offset only the storage, leaving space after K/V for context.
    int src=blockIdx.z*length+i, dst=kv_index(i,kv_pairs,head_keys);
    float2 a=qkv_norm(src_q[src],qw[i%640]), b=qkv_norm(src_k[src],kw[i%640]);
    if(i/32%20<10) {
        float angle=(start+i/640)*powf(theta,-(i%32)/32.f);
        float c=cosf(angle), s=sinf(angle);
        a=make_float2(a.x*c-a.y*s,a.x*s+a.y*c);
        b=make_float2(b.x*c-b.y*s,b.x*s+b.y*c);
    }
    q[src]=pair_bits<false>(a.x,a.y);
    k[dst]=pair_bits<false>(b.x,b.y);
    v[dst]=src_v[src];
}
template<bool Half>
__device__ __forceinline__ void mma(float *d,const unsigned *a,unsigned b0,unsigned b1) {
    if(Half) asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
    else asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b0),"r"(b1));
}

// PyTorch 2.10 Efficient SDPA uses m16n8k8 for both BF16 products. A
// single k16 instruction need not round the accumulator at the same point.
#ifndef mma8
__device__ __forceinline__ void mma8(float *d,const unsigned *a,unsigned b0,unsigned b1) {
    #pragma unroll
    for(int i=0;i<2;i++)
        asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
            : "r"(a[2*i]),"r"(a[2*i+1]),"r"(i ? b1 : b0));
}

#endif

// A 32-word row uses XOR swizzling instead of padding. Each 8-row
// ldmatrix fragment then has its eight chunks in different bank groups.
template<int Width>
__device__ __forceinline__ unsigned *chunk(unsigned tile[][Width], int row, int word) {
    return &tile[row][Width==32 ? word^((row&7)*4) : word];
}

template<int Width>
__device__ __forceinline__ void copy_tile(unsigned tile[64][Width],
        const unsigned short *src,int stride,int start,int keys) {
    // Full head-major 64x64 tiles need neither row checks nor zero fill.
    // The XOR swizzle repeats every eight rows, including each 16-row step.
    if(Width==32 && stride==64 && start+64<=keys) {
        unsigned shared=(unsigned)__cvta_generic_to_shared(chunk(tile,threadIdx.x/8,4*(threadIdx.x%8)));
        const unsigned short *p=src+start*64+threadIdx.x*8;
        #pragma unroll
        for(int t=0;t<64;t+=16)
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
                         :: "r"(shared+t*128),"l"(p+t*64) : "memory");
        return;
    }
    // Eight lanes copy one aligned 128-byte row. Out-of-bounds lanes
    // use a valid pointer and a zero source size to zero-fill the tail.
    #pragma unroll
    for(int t=0;t<64;t+=16) {
        int r=t+threadIdx.x/8, col=threadIdx.x%8;
        bool valid=start+r<keys;
        unsigned shared=(unsigned)__cvta_generic_to_shared(chunk(tile,r,4*col));
        const unsigned short *p=src+(valid ? (start+r)*stride+8*col : 0);
        asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
                     :: "r"(shared),"l"(p),"r"(valid ? 16:0) : "memory");
    }
}

// Each span inserts masked columns immediately before a compact key.
// After removing one span, subsequent comparisons are in the next span's
// coordinate system. Unused entries have zero length.
struct KeyGaps {
    unsigned long long spans[4];
    __device__ __forceinline__ int key(int i) const {
        #pragma unroll
        for(int j=0;j<4;j++) {
            int offset=(int)(unsigned)spans[j], n=(int)(spans[j]>>32);
            if(i>=offset) i=(i-offset<n)?-1:i-n;
        }
        return i;
    }
};

// Each warp supplies four aligned 8x8 tiles, two per consecutive MMA
// output fragment. K is already transposed for QK; V needs a transpose.
template<bool Transposed>
__device__ __forceinline__ void load_k8_tiles(unsigned b[4],const unsigned *ptr) {
    unsigned src=(unsigned)__cvta_generic_to_shared(ptr);
    if(Transposed)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
            :"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(src):"memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
            :"=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]):"r"(src):"memory");
}

// On SM89 the paired BF16 instruction matched both successive K8 FP32
// updates in the accumulator and attention replays. This does not hold
// on SM120. Only the dedicated Ada entry point may request it.
template<bool Paired>
__device__ __forceinline__ void matrix_product(float *d,const unsigned *a,unsigned b0,unsigned b1) {
    if(Paired) mma<false>(d,a,b0,b1);
    else mma8(d,a,b0,b1);
}

template<int Columns,bool Paired,int Width>
__device__ __forceinline__ void matrix_qk(float logits[][4],const unsigned Q[][4],
        unsigned K[][Width],int lane) {
    #pragma unroll
    for(int i=0;i<4;i++) {
        #pragma unroll
        for(int j=0;j<Columns;j+=2) {
            unsigned b[4];
            load_k8_tiles<false>(b,chunk(K,(j+lane/16)*8+lane%8,i*8+(lane/8%2)*4));
            matrix_product<Paired>(logits[j],Q[i],b[0],b[1]);
            matrix_product<Paired>(logits[j+1],Q[i],b[2],b[3]);
        }
    }
}

template<bool HalfQK,bool HalfPV,bool Efficient,bool K8,bool Prefetch=false,bool Masked=false,
         bool Matrix=false,bool Pipeline=false,bool Prefix=false,bool Paired=false,
         typename Input,typename Output>
__device__ __forceinline__ void flash(
    Output *y,const Input *q,const Input *k,const Input *v,
    int rows,int keys,int heads,int window,const unsigned short *gate=nullptr,KeyGaps gaps={},
    float *saved_acc=nullptr,float *saved_stats=nullptr,int resume=0) {
    // Each lane holds row g and g+8 within its 16x8 MMA output tile.
    int lane=threadIdx.x%32, g=lane/4, c=lane%4;
    int first=blockIdx.x*64+(threadIdx.x/32)*16;
    int head=blockIdx.y, stride=heads*64;
    int ks=Pipeline?64:stride;
    int offset=Pipeline?head*keys*64:head*64;
    q+=head*64; k+=offset; v+=offset; y+=head*64;
    unsigned Q[4][4];
    #pragma unroll
    for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++) {
            int r=first+g+(j%2)*8, d=i*16+(j/2)*8+2*c;
            Q[i][j]=r<rows ? load_pair<HalfQK>(q+r*stride+d):0;
        }
    }
    float acc[8][4]={}, den[2]={};
    float hi[2]={-3.402823466e38f,-3.402823466e38f};
    // Ordinary packed head-major attention holds K and V in two fixed
    // slots. Prefix and FP32 output retain three.
    constexpr bool ordinary=Pipeline && !Prefix && sizeof(Output)==2;
    constexpr bool rotate=Pipeline && !ordinary;
    // Other layouts pad each row so an 8x4 fragment loads in one wave.
    constexpr int width=Pipeline?32:36;
    __shared__ __align__(16) unsigned tiles[rotate?3:2][64][width];
    auto spare=tiles[rotate?2:0], V=tiles[1], K=tiles[0];
    __shared__ unsigned valid[64];
    const float log2e=1.4426950408889634f;
    static_assert(!Prefetch || sizeof(Input)==2, "prefetch requires packed inputs");
    static_assert(!(Prefetch && Masked), "prefetch requires contiguous key rows");
    static_assert(!Matrix || K8, "matrix loads require K8 MMA");
    static_assert(!Pipeline || (Matrix && Prefetch), "pipeline requires packed matrix loads");
    static_assert(!Prefix || (Pipeline && Efficient), "prefix requires online K8 attention");
    static_assert(!Paired || (ordinary && Efficient && !HalfQK && !HalfPV), "paired requires packed BF16");
    // The 1500-row first block has 23 complete, context-free tiles.
    // Leave the partial tile intact: its softmax also sees condition keys.
    constexpr int split=23*64;
    int begin=Prefix && resume?split:0;
    if(Prefetch) {
        copy_tile(K,(const unsigned short*)k,ks,begin,keys);
        asm volatile("cp.async.commit_group;" ::: "memory");
        if(rotate) {
            copy_tile(V,(const unsigned short*)v,ks,begin,keys);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }
    if(Prefix && resume) {
        #pragma unroll
        for(int r=0;r<2;r++) {
            int row=first+g+r*8, t=row*heads+head;
            if(row<rows) {
                float2 state=((const float2*)saved_stats)[t*4+c];
                hi[r]=state.x;
                den[r]=state.y;
                #pragma unroll
                for(int j=0;j<8;j++) {
                    float2 v=((const float2*)saved_acc)[t*32+j*4+c];
                    acc[j][2*r]=v.x;
                    acc[j][2*r+1]=v.y;
                }
            }
        }
    }
    for(int start=begin;start<keys;start+=64) {
        if(!Pipeline) __syncthreads();
        if(rotate) {
            // Previous PV finished reading spare. K is now resident,
            // V is in flight. Keep empty groups for the final iteration.
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            if(start+64<keys)
                copy_tile(spare,(const unsigned short*)k,ks,start+64,keys);
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else if(ordinary) {
            // Retire K and finish all previous PV reads before replacing V.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            copy_tile(V,(const unsigned short*)v,ks,start,keys);
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else if(Prefetch) {
            // Retire this tile's K. V can still be arriving during QK.
            copy_tile(V,(const unsigned short*)v,ks,start,keys);
            asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        } else {
            #pragma unroll
            for(int r=threadIdx.x/32;r<64;r+=4){
                int key=Masked?gaps.key(start+r):start+r;
                bool real=start+r<keys && (!Masked || key>=0);
                if(Masked && lane==0) valid[r]=real;
                int i=Masked && !real?0:key*stride+2*lane;
                K[r][lane]=real?load_pair<HalfQK>(k+i):0;
                V[r][lane]=real?load_pair<HalfPV>(v+i):0;
            }
        }
        if(!Pipeline) __syncthreads();
        float logits[8][4]={};
        if(Matrix) {
            // Skip only fully masked QK columns. The denominator still
            // reduces both 32-column fragments in their original order.
            if(ordinary && start+16>=keys) matrix_qk<2,Paired>(logits,Q,K,lane);
            else if(Pipeline && start+32>=keys) matrix_qk<4,Paired>(logits,Q,K,lane);
            else if(ordinary && start+48>=keys) matrix_qk<6,Paired>(logits,Q,K,lane);
            else matrix_qk<8,Paired>(logits,Q,K,lane);
        } else {
            #pragma unroll
            for(int i=0;i<4;i++) {
                #pragma unroll
                for(int j=0;j<8;j++) {
                    unsigned b0=K[j*8+g][i*8+c], b1=K[j*8+g][i*8+c+4];
                    if(K8) mma8(logits[j],Q[i],b0,b1);
                    else mma<HalfQK>(logits[j],Q[i],b0,b1);
                }
            }
        }
        if(Prefetch && !Pipeline) {
            // All four warps must finish reading K before reusing it.
            __syncthreads();
            if(start+64<keys) {
                copy_tile(K,(const unsigned short*)k,ks,start+64,keys);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
        }
        if(Pipeline && start+64>keys) {
            #pragma unroll
            for(int j=0;j<8;j++) {
                #pragma unroll
                for(int u=0;u<2;u++)
                    if(start+j*8+c*2+u>=keys)
                        logits[j][u]=logits[j][u+2]=-__int_as_float(0x7f800000);
            }
        }
        #pragma unroll
        for(int r=0;r<2;r++) {
            int query=first+g+r*8;
            float best=hi[r];
            #pragma unroll
            for(int j=0;j<8;j++) {
                #pragma unroll
                for(int u=0;u<2;u++) {
                    int key=start+j*8+c*2+u;
                    float &value=logits[j][2*r+u];
                    // Masked Efficient SDPA converts each scaled QK to log2
                    // units before taking the row maximum. Rounding here can
                    // change a probability's BF16 encoding at a midpoint.
                    value=((Pipeline || (Masked?valid[key-start]:key<keys)) && (!window || abs(query-key)<=window))
                        ? value*0.125f*(Efficient ? log2e : 1.f) : -__int_as_float(0x7f800000);
                    best=fmaxf(best,value);
                }
            }
            best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,2));
            best=fmaxf(best,__shfl_xor_sync(0xffffffff,best,1));
            float adjust=exp2f((hi[r]-best)*(Efficient ? 1.f : log2e));
            den[r]*=adjust; hi[r]=best;
            float partial[2]={};
            #pragma unroll
            for(int j=0;j<8;j++){
                #pragma unroll
                for(int u=0;u<2;u++){
                    acc[j][2*r+u]*=adjust;
                    float &value=logits[j][2*r+u];
                    value=exp2f((value-best)*(Efficient ? 1.f : log2e));
                    if(Efficient) partial[j/4]+=value;
                    else den[r]+=value;
                }
            }
            if(Efficient) {
                // Match two independent 32-column warp fragments, reducing
                // the two adjacent keys of each lane in column order, then
                // adding both fragments to the rescaled running denominator.
                #pragma unroll
                for(int i=0;i<2;i++) {
                    float s=partial[i];
                    s+=__shfl_xor_sync(0xffffffff,s,1);
                    s+=__shfl_xor_sync(0xffffffff,s,2);
                    den[r]+=s;
                }
            }
        }
        if(rotate) {
            // V is resident. All warps have consumed K, so the next V
            // can reuse its slot while the current PV executes.
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            if(start+64<keys)
                copy_tile(K,(const unsigned short*)v,ks,start+64,keys);
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else if(ordinary) {
            // Retire V and finish all QK reads before staging the next K.
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if(start+64<keys) copy_tile(K,(const unsigned short*)k,ks,start+64,keys);
            asm volatile("cp.async.commit_group;" ::: "memory");
        } else if(Prefetch) {
            // Retire V before PV. Only the next block's K may be pending.
            if(start+64<keys) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
        }
        // Fully masked K8 groups have P=+0 and V=+0. The first zero
        // MMA can change bits. Keep at least one before dropping repeats
        // (see repeated_zero_pv_is_idempotent on SM120).
        #pragma unroll
        for(int depth=0;depth<4;depth++){
            if(ordinary && depth>0 && start+16*depth-8>=keys) continue;
            unsigned P[4];
            #pragma unroll
            for(int i=0;i<4;i++) {
                float *s=&logits[2*depth+i/2][2*(i%2)];
                P[i]=pair_bits<HalfPV>(s[0],s[1]);
            }
            if(Matrix) {
                #pragma unroll
                for(int j=0;j<8;j+=2) {
                    unsigned b[4];
                    load_k8_tiles<true>(b,chunk(V,depth*16+lane%16,(j+lane/16)*4));
                    matrix_product<Paired>(acc[j],P,b[0],b[1]);
                    matrix_product<Paired>(acc[j+1],P,b[2],b[3]);
                }
                continue;
            }
            #pragma unroll
            for(int j=0;j<8;j++){
                // Gather two consecutive V rows from the same channel.
                int row=16*depth+c*2, col=j*4+g/2;
                unsigned perm=(g&1)?0x7632:0x5410;
                unsigned b0=__byte_perm(V[row][col],V[row+1][col],perm);
                unsigned b1=__byte_perm(V[row+8][col],V[row+9][col],perm);
                if(K8) mma8(acc[j],P,b0,b1);
                else mma<HalfPV>(acc[j],P,b0,b1);
            }
        }
        if(Prefix && start+64==split) {
            // Store the unnormalized FP32 accumulators and each lane's
            // running maximum and denominator before the next rescale.
            #pragma unroll
            for(int r=0;r<2;r++) {
                int row=first+g+r*8, t=row*heads+head;
                if(row<rows) {
                    ((float2*)saved_stats)[t*4+c]=make_float2(hi[r],den[r]);
                    #pragma unroll
                    for(int j=0;j<8;j++)
                        ((float2*)saved_acc)[t*32+j*4+c]=make_float2(acc[j][2*r],acc[j][2*r+1]);
                }
            }
        }
        if(rotate) {
            auto old=V;
            V=K;
            K=spare;
            spare=old;
        }
    }
    // Load both rows' gate pairs together, before any sigmoid or store.
    const bool gather_gate=Pipeline || (Matrix && sizeof(Output)==4 && rows<=256);
    ushort2 gates[2][8];
    if(gather_gate && gate) {
        #pragma unroll
        for(int r=0;r<2;r++) {
            int row=first+g+8*r;
            if(row<rows) {
                #pragma unroll
                for(int j=0;j<8;j++)
                    gates[r][j]=*(const ushort2*)(gate+row*stride+head*64+8*j+2*c);
            }
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++) {
        float sum=den[r];
        if(!Efficient) {
            sum+=__shfl_xor_sync(0xffffffff,sum,2);
            sum+=__shfl_xor_sync(0xffffffff,sum,1);
        }
        int row=first+g+8*r;
        if(row<rows) {
            float inv=sum>0.f ? 1.f/sum:0.f;
            #pragma unroll
            for(int j=0;j<8;j++){
                float2 value={acc[j][2*r]*inv,acc[j][2*r+1]*inv};
                if(sizeof(Input)==2) {
                    value.x=round_mixed(0,value.x);
                    value.y=round_mixed(0,value.y);
                    if(gate) {
                        ushort2 z=gather_gate?gates[r][j]:
                            *(const ushort2*)(gate+row*stride+head*64+8*j+2*c);
                        // Mixed point op 105 rounds the sigmoid independently
                        // before multiplying the already rounded SDPA result.
                        float gx=round_mixed(0,1.f/(1.f+expf(-unpack_value(z.x,0))));
                        float gy=round_mixed(0,1.f/(1.f+expf(-unpack_value(z.y,0))));
                        value.x=round_mixed(0,value.x*gx);
                        value.y=round_mixed(0,value.y*gy);
                    }
                }
                Output *dst=y+row*stride+8*j+2*c;
                if(sizeof(Output)==2) *(unsigned*)dst=pair_bits<false>(value.x,value.y);
                else *(float2*)dst=value;
            }
        }
    }
}
#define FLASH64(name,qk_half,pv_half,efficient,k8) \
extern "C" __global__ void __launch_bounds__(128) name( \
    float *y,const float *q,const float *k,const float *v, \
    int rows,int keys,int heads,int window) { \
    flash<qk_half,pv_half,efficient,k8>(y,q,k,v,rows,keys,heads,window); \
}
FLASH64(flash64,false,false,false,false)
FLASH64(flash64_half,true,true,false,false)
FLASH64(flash64_pv16,false,true,false,false)
FLASH64(flash64_efficient,false,false,true,false)
FLASH64(flash64_k8,false,false,true,true)
extern "C" __global__ void __launch_bounds__(128) masked_k8(float *y,
        const float *q,const float *k,const float *v,int rows,int keys,int heads,
        unsigned long long a,unsigned long long b,unsigned long long c,unsigned long long d) {
    KeyGaps gaps={{a,b,c,d}};
    flash<false,false,true,true,false,true>(y,q,k,v,rows,keys,heads,0,nullptr,gaps);
}
extern "C" __global__ void __launch_bounds__(128) joint_k8(float *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys) {
    flash<false,false,true,true>(y,q,k,v,rows,keys,20,0);
}
extern "C" __global__ void __launch_bounds__(128) gated_k8(float *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys,const unsigned short *gate) {
    flash<false,false,true,true>(y,q,k,v,rows,keys,20,0,gate);
}
extern "C" __global__ void __launch_bounds__(128) cfg_gated_k8(float *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int capacity,const unsigned short *gate,int n0,int n1,int n2) {
    int z=blockIdx.z, query=z*rows*1280, kv=z*capacity*1280;
    // Padding belongs to the allocation only. Each CTA sees the original
    // branch length, including its original softmax tail mask.
    int keys=z==0?n0:(z==1?n1:n2);
    flash<false,false,true,true>(y+query,q+query,k+kv,v+kv,rows,keys,20,0,gate+query);
}
extern "C" __global__ void __launch_bounds__(128) prefetch_k8(float *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys,const unsigned short *gate) {
    flash<false,false,true,true,true>(y,q,k,v,rows,keys,20,0,gate);
}
extern "C" __global__ void __launch_bounds__(128) matrix_k8(float *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys,const unsigned short *gate) {
    flash<false,false,true,true,true,false,true>(y,q,k,v,rows,keys,20,0,gate);
}
extern "C" __global__ void __launch_bounds__(128) packed_matrix_k8(unsigned short *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys,const unsigned short *gate) {
    flash<false,false,true,true,true,false,true>(y,q,k,v,rows,keys,20,0,gate);
}
extern "C" __global__ void __launch_bounds__(128) head_matrix_k8(float *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys,const unsigned short *gate) {
    flash<false,false,true,true,true,false,true,true>(y,q,k,v,rows,keys,20,0,gate);
}
extern "C" __global__ void __launch_bounds__(128) head_packed_matrix_k8(unsigned short *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys,const unsigned short *gate) {
    flash<false,false,true,true,true,false,true,true>(y,q,k,v,rows,keys,20,0,gate);
}
extern "C" __global__ void __launch_bounds__(128) ada_head_packed_matrix_k8(unsigned short *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys,const unsigned short *gate) {
    flash<false,false,true,true,true,false,true,true,false,true>(y,q,k,v,rows,keys,20,0,gate);
}
extern "C" __global__ void __launch_bounds__(128) prefix_packed_matrix_k8(unsigned short *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int keys,const unsigned short *gate,float *saved_acc,float *saved_stats,int resume) {
    flash<false,false,true,true,true,false,true,true,true>(
        y,q,k,v,rows,keys,20,0,gate,{},saved_acc,saved_stats,resume);
}
extern "C" __global__ void __launch_bounds__(128) cfg_matrix_k8(float *y,
        const unsigned short *q,const unsigned short *k,const unsigned short *v,
        int rows,int capacity,const unsigned short *gate,int n0,int n1,int n2) {
    int z=blockIdx.z, query=z*rows*1280, kv=z*capacity*1280;
    int keys=z==0?n0:(z==1?n1:n2);
    flash<false,false,true,true,true,false,true>(y+query,q+query,k+kv,v+kv,rows,keys,20,0,gate+query);
}
#endif

