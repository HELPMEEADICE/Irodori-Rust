// Offline cross-architecture audit only. Reconstruct each BF16 dot group
// at the shared exponent and truncate the FP32 accumulator toward zero.
__device__ __noinline__ void aligned_dot(float *d,const unsigned *a,unsigned b0,unsigned b1) {
    int lane=threadIdx.x%32;
    #pragma unroll 1
    for(int i=0;i<2;i++) {
        #pragma unroll 1
        for(int j=0;j<4;j++) {
            float terms[8];
            unsigned e=__float_as_uint(fabsf(d[j]))>>23;
            #pragma unroll
            for(int k=0;k<4;k++) {
                unsigned x=__shfl_sync(0xffffffff,a[2*i+j/2],(lane&28)+k);
                unsigned y=__shfl_sync(0xffffffff,i?b1:b0,((lane&3)*2+(j&1))*4+k);
                terms[2*k]=__uint_as_float(x<<16)*__uint_as_float(y<<16);
                terms[2*k+1]=__uint_as_float(x&0xffff0000u)*__uint_as_float(y&0xffff0000u);
                e=max(e,__float_as_uint(fabsf(terms[2*k]))>>23);
                e=max(e,__float_as_uint(fabsf(terms[2*k+1]))>>23);
            }
            int sum=0;
            #pragma unroll
            for(int k=0;k<9;k++) {
                float value=k==8?d[j]:terms[k];
                unsigned u=__float_as_uint(value);
                unsigned exp=(u>>23)&255u;
                unsigned frac=(u&0x7fffffu)|(exp?0x800000u:0u);
                int part=(frac<<(AUDIT_BITS-24))>>min(e-exp,31u);
                sum+=(u>>31)?-part:part;
            }
            d[j]=ldexpf(__int2float_rz(sum),int(e)-127-(AUDIT_BITS-1));
        }
    }
}
#define mma8 aligned_dot

KERNEL round_output(float *x, int length) {
    INDEX;
    x[i]=__uint_as_float(unsigned(to_bf(x[i]))<<16);
}
