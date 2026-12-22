// DACVAE FP32 encoder. A block of 128 threads owns a 32 x 64 output
// tile. X[m,k] and W[n,k] are contiguous, 16-byte aligned and row-major.
// The caller checks n % 64 == 0 and k % 16 == 0. No split or reassociation
// of the channel-major, tap-minor convolution reduction is permitted.
KERNEL ada_encoder(float *y, const float *x, const float *w, const float *bias,
                   int m, int n, int k) {
    __shared__ float a[32][17], b[64][17];
    int tid = threadIdx.x;
    int row = (blockIdx.x / (n / 64)) * 32;
    int col = (blockIdx.x % (n / 64)) * 64;
    int r = tid >> 2, t = (tid & 3) * 4;
    int i = tid >> 4, j = tid & 15;
    float sums[4][4] = {};
    for (int base = 0; base < k; base += 16) {
        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (row + r < m)
            xv = *(const float4 *)(x + (row + r) * k + base + t);
        a[r][t] = xv.x;
        a[r][t + 1] = xv.y;
        a[r][t + 2] = xv.z;
        a[r][t + 3] = xv.w;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int u = r + 32 * h;
            float4 v = *(const float4 *)(w + (col + u) * k + base + t);
            b[u][t] = v.x;
            b[u][t + 1] = v.y;
            b[u][t + 2] = v.z;
            b[u][t + 3] = v.w;
        }
        __syncthreads();
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    sums[p][q] = __fmaf_rn(a[i + 8 * p][d], b[j + 16 * q][d], sums[p][q]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int dst = row + i + 8 * p;
        if (dst < m) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int c = col + j + 16 * q;
                y[dst * n + c] = __fadd_rn(sums[p][q], bias[c]);
            }
        }
    }
}
