// Matched control for the Blood expert router. Same input order, number
// of warps, parallel ranking, and exceptional-value reduction.
extern "C" __global__ void __launch_bounds__(128)
    cuda_route_dot(const uint4 *x, const uint4 *w, const float *bias, float *sig, float *scores) {
    unsigned t = threadIdx.x, id = (blockIdx.x * blockDim.x + t) >> 5;
    unsigned e = id & 127, lane = t & 31;
    float v = 0;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        auto a = w[e * 288 + lane + 32 * i];
        auto b = x[(id >> 7) * 288 + lane + 32 * i];
        const auto *pa = reinterpret_cast<const __nv_bfloat16 *>(&a);
        const auto *pb = reinterpret_cast<const __nv_bfloat16 *>(&b);
#pragma unroll
        for (int j = 0; j < 8; j++)
            v = fmaf(__bfloat162float(pa[j]), __bfloat162float(pb[j]), v);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, d);
    if (lane == 0) {
        float s = 1.f / (1.f + expf(-v));
        sig[id] = s;
        scores[id] = s + bias[e];
    }
}
extern "C" __global__ void __launch_bounds__(128)
    cuda_route_pick(const float *sig, const float *scores, unsigned *ids, float *weights) {
    unsigned e = threadIdx.x, row = blockIdx.x;
    const float *x = scores + 128 * row;
    const float *s = sig + 128 * row;
    float v = x[e];
    extern __shared__ unsigned tmp[];
    float *sv = reinterpret_cast<float *>(tmp);
    auto flag = unsigned(!(v > -1e38f));
#pragma unroll
    for (int d = 16; d; d >>= 1)
        flag |= __shfl_xor_sync(0xffffffff, flag, d);
    if (!(e & 31))
        tmp[16 + (e >> 5)] = flag;
    __syncthreads();
    if (!(tmp[16] | tmp[17] | tmp[18] | tmp[19])) {
        unsigned rank = 0;
#pragma unroll
        for (unsigned i = 0; i < 128; i++)
            rank += (x[i] > v || (x[i] == v && i < e));
        if (rank < 8) {
            sv[rank] = s[e];
            tmp[8 + rank] = e;
        }
        __syncthreads();
        if (e < 8) {
            float total = 0;
#pragma unroll
            for (int i = 0; i < 8; i++)
                total += sv[i];
            ids[row * 8 + e] = tmp[8 + e];
            weights[row * 8 + e] = sv[e] * (8.f / (total + 1e-20f));
        }
        return;
    }
    unsigned chosen = 0;
    float sel = 0, sum = 0;
    for (unsigned k = 0; k < 8; k++) {
        float a = v;
        unsigned id = e;
#pragma unroll
        for (int d = 16; d; d >>= 1) {
            float b = __shfl_xor_sync(0xffffffff, a, d);
            unsigned j = __shfl_xor_sync(0xffffffff, id, d);
            if (b > a || (a == b && j < id)) {
                a = b;
                id = j;
            }
        }
        if (!(e & 31)) {
            sv[(e >> 5) * 2] = a;
            tmp[(e >> 5) * 2 + 1] = id;
        }
        __syncthreads();
        a = sv[0];
        id = tmp[1];
#pragma unroll
        for (int j = 1; j < 4; j++) {
            float b = sv[2 * j];
            unsigned i = tmp[2 * j + 1];
            if (b > a || (a == b && i < id)) {
                a = b;
                id = i;
            }
        }
        __syncthreads();
        if (id == e)
            v = -1e38f;
        sum += s[id];
        if (k == e) {
            chosen = id;
            sel = s[id];
        }
    }
    if (e < 8) {
        ids[row * 8 + e] = chosen;
        weights[row * 8 + e] = sel * (8.f / (sum + 1e-20f));
    }
}
