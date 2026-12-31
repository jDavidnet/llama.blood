// Experimental single-sequence Qwen4-35B-A3B CUDA operations for llama.blood.
// The model arithmetic follows llama.cpp's qwen4exp graph (MIT). See THIRD_PARTY.md.
// src/qwen4.blood drives the operations. A batch is up to MAX_BATCH tokens in a row, and grid.y is a token of the batch.
#include "gguf.h"
#include <cuda_runtime.h>
#include "../../src/kernels/cuda/common.cuh"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <system_error>
#include <thread>
#ifndef _WIN32
#include <dlfcn.h>
#endif
using U = unsigned;
using std::string;

constexpr int D = 2048, STREAMS = 4, WIDE = D * STREAMS, LAYERS = 40, EXPERTS = 256, USED = 8, FF = 512, MAX_BATCH = 512;
constexpr int RING = 1024;                      // tokens kept for the n-gram convolution and the index keys
constexpr int BLOCK = 4, TOP = 512, IQ = 128;   // sparse attention: cells per block, blocks kept, index width
constexpr int NGRAMS = 16, NGRAM_BYTES = 72;    // rows of the n-gram table per token
constexpr U VOCAB = 248320, PLE_EOS = 248044;
constexpr size_t EXPERT_BYTES = 589824, LAYER_BYTES = 3 * EXPERTS * EXPERT_BYTES;
static_assert(RING >= MAX_BATCH + 9, "the ring must hold a batch and the 9 tokens before it");

static void ck(cudaError_t e) { if (e != cudaSuccess) die(cudaGetErrorString(e)); }
// Runs f(0) to f(n - 1), each on its own thread, or here when the system allows no more threads.
template <class F> static void on_threads(U n, const F &f) {
    std::vector<std::thread> threads;
    threads.reserve(n);
    U i = 0;
    try { for (; i < n; i++) threads.emplace_back(f, i); } catch (const std::system_error &) {}
    for (; i < n; i++) f(i);
    for (auto &t : threads) t.join();
}
static cudaStream_t stream; // all work runs in order on this one
static size_t allocated;
template <class T> static T *alloc(size_t n) { T *p; ck(cudaMalloc(&p, n * sizeof(T))); allocated += n * sizeof(T); return p; }

static void read_back(void *to, const void *from, size_t n) {
    ck(cudaMemcpyAsync(to, from, n, cudaMemcpyDeviceToHost, stream));
    ck(cudaStreamSynchronize(stream));
}

// Free GPU memory. On Windows and WSL, CUDA does not count what other programs use, so this also asks the driver's NVML.
static size_t free_memory() {
    size_t left, total;
    ck(cudaMemGetInfo(&left, &total));
#ifdef _WIN32
    HMODULE lib = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const auto symbol = [&](const char *name) { return (void *)GetProcAddress(lib, name); };
#else
    void *lib = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    const auto symbol = [&](const char *name) { return dlsym(lib, name); };
#endif
    if (!lib) return left;
    const auto init = (int (*)())symbol("nvmlInit_v2"), stop = (int (*)())symbol("nvmlShutdown");
    const auto find = (int (*)(const char *, void **))symbol("nvmlDeviceGetHandleByPciBusId_v2");
    const auto info = (int (*)(void *, void *))symbol("nvmlDeviceGetMemoryInfo");
    if (!init || !stop || !find || !info || init()) return left;
    struct { unsigned long long total, free, used; } m;
    void *device;
    int id;
    char bus[32];
    if (!cudaGetDevice(&id) && !cudaDeviceGetPCIBusId(bus, sizeof bus, id) && !find(bus, &device) && !info(device, &m)) left = std::min(left, (size_t)m.free);
    stop();
    return left;
}

// What a batch needs from the host.
struct Input {
    U pos, token[MAX_BATCH];
    uint8_t ngram[MAX_BATCH][NGRAMS * NGRAM_BYTES];
};

// ---- Kernels ----

__device__ float sig(float v) { return 1.f / (1.f + expf(-v)); }
__device__ float sil(float v) { return v * sig(v); }
__device__ float sum256(float v) {
    __shared__ float part[8];
    const int i = threadIdx.x;
    v = warp_sum(v);
    __syncthreads();
    if (i % 32 == 0) part[i / 32] = v;
    __syncthreads();
    return warp_sum(i % 32 < 8 ? part[i % 32] : 0.f);
}
struct Float32 {
    static __device__ void decode8(const uint8_t *row, U k, U part, float *o) {
        for (int j = 0; j < 8; j++) o[j] = ((const float *)row)[k + 8 * part + j];
    }
};
// The dot product of weight row `row` and src, by one warp.
template <class T> __device__ float dot(const uint8_t *row, const float *src, int n) {
    float s = 0;
    for (int k = threadIdx.x % 32 * 8; k < n; k += 256) {
        float v[8];
        T::decode8(row, k & ~31, k / 8 % 4, v);
#pragma unroll
        for (int j = 0; j < 8; j++) s += src[k + j] * v[j];
    }
    return warp_sum(s);
}
template <class T> __global__ void gemv(const uint8_t *w, const float *src, float *dst, int n, int m, size_t row_bytes) {
    const int r = blockIdx.x * 4 + threadIdx.x / 32;
    if (r >= m) return;
    const float s = dot<T>(w + r * row_bytes, src, n);
    if (threadIdx.x % 32 == 0) dst[r] = s;
}
// The products of TILE_ROWS weight rows and up to TILE_IN inputs, by a block of 256 threads. A warp has 4 rows. For each 256
// inputs the block first brings them close, in the order in which the lanes of a warp read them together. in(p) and to(p)
// give input and result p. The sums run in the order of dot(), so a result has the same bits: a prompt gives the same
// numbers in batches of any size.
constexpr int TILE_ROWS = 32, TILE_IN = 16;
template <class T, class In, class To> __device__ void tile(const uint8_t *w, size_t row_bytes, In in, To to, int count, int n, int m) {
    __shared__ float held[TILE_IN][8][32];
    const int tid = threadIdx.x, lane = tid % 32, first = blockIdx.x * TILE_ROWS + tid / 32 * 4;
    float s[4][TILE_IN] = {};
    for (int c = 0; c < n; c += 256) {
#pragma unroll
        for (int i = 0; i < TILE_IN; i++) held[i][tid / 32][lane] = i < count ? in(i)[c + lane * 8 + tid / 32] : 0.f;
        __syncthreads();
        float v[4][8];
#pragma unroll
        for (int r = 0; r < 4; r++) T::decode8(w + min(first + r, m - 1) * row_bytes, (c + lane * 8) & ~31, lane % 4, v[r]);
#pragma unroll
        for (int i = 0; i < TILE_IN; i++) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float x = held[i][j][lane];
#pragma unroll
                for (int r = 0; r < 4; r++) s[r][i] += x * v[r][j];
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
#pragma unroll
        for (int i = 0; i < TILE_IN; i++) {
            const float v = warp_sum(s[r][i]);
            if (!lane && i < count && first + r < m) to(i)[first + r] = v;
        }
    }
}
template <class T> __global__ void batch_mm(const uint8_t *w, const float *src, float *dst, int n, int m, size_t row_bytes, int rows) {
    const int first = blockIdx.y * TILE_IN;
    tile<T>(w, row_bytes, [&](int i) { return src + (first + i) * n; }, [&](int i) { return dst + (first + i) * m; }, min(TILE_IN, rows - first), n, m);
}
// Up to TILE_IN tokens that use the same expert. pair[i] is token * USED + the place of the expert in the token's list.
struct Task { U expert, n; uint16_t pair[TILE_IN]; };
// For a batch: grid.y is a task. With `own` each pair has its own input, else each token.
__global__ void group_mm(const uint8_t *w, const Task *tasks, const float *src, float *dst, int n, int m, bool own) {
    const Task task = tasks[blockIdx.y];
    tile<Q4_K>(w + task.expert * EXPERT_BYTES, n / 256 * 144, [&](int i) { return src + (own ? task.pair[i] : task.pair[i] / USED) * n; },
               [&](int i) { return dst + task.pair[i] * m; }, task.n, n, m);
}
// For one token: grid.y is one of its experts.
__global__ void expert_mm(const uint8_t *w, const U *ids, const float *src, float *dst, int n, int m, bool own) {
    const int r = blockIdx.x * 4 + threadIdx.x / 32, e = blockIdx.y;
    const float s = dot<Q4_K>(w + ids[e] * EXPERT_BYTES + (size_t)r * n / 256 * 144, src + (own ? e : 0) * n, n);
    if (threadIdx.x % 32 == 0) dst[e * m + r] = s;
}
__global__ void embed(const uint8_t *table, const Input *in, float *dst) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    const uint8_t *q = table + (size_t)in->token[t] * (D / 32 * 34) + 34 * (i % D / 32);
    dst[t * WIDE + i] = load_half(q) * ((const int8_t *)q)[2 + i % 32];
}
// Normalizes grid.x groups of `size` values per token. gamma has `size` values, or WIDE for the 4 streams.
__global__ void norm(const float *src, int stride, const float *gamma, float *dst, int dst_stride, int size, bool l2, const float *gate, int gate_stride) {
    const int off = blockIdx.x * size, t = blockIdx.y;
    src += t * stride + off;
    dst += t * dst_stride + off;
    if (gate) gate += t * gate_stride + off;
    float v = 0;
    for (int i = threadIdx.x; i < size; i += 256) v += src[i] * src[i];
    const float scale = rsqrtf(sum256(v) / (l2 ? 1.f : float(size)) + 1e-6f);
    for (int i = threadIdx.x; i < size; i += 256)
        dst[i] = src[i] * scale * (gamma ? gamma[(size == D ? off : 0) + i] : 1.f) * (gate ? sig(gate[i]) : 1.f);
}
__global__ void hc_low(const float *src, int stride, float *low, float *inject) {
    const int i = threadIdx.x, t = blockIdx.y;
    low[t * 256 + i] = sil(src[t * stride + i] * .25f);
    if (inject && i < STREAMS) inject[t * STREAMS + i] = 2 * sig(src[t * stride + 256 + i] * .25f);
}
__global__ void hc_mix(const float *z, const float *g, float *y) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float s = 0;
    for (int j = t * WIDE + i; j < (t + 1) * WIDE; j += D) s += z[j] * sig(g[j]);
    y[t * D + i] = s * .25f;
}
__device__ void add_streams(float *res, const float *inject, float v, int t, int i) {
    for (int s = 0; s < STREAMS; s++) res[t * WIDE + s * D + i] += v * inject[t * STREAMS + s];
}
__global__ void combine(float *res, const float *out, const float *inject) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    add_streams(res, inject, out[t * D + i], t, i);
}
// A causal convolution over 4 tokens. `past` holds the 3 tokens before the batch, oldest first.
__global__ void conv(const float *v, int stride, float *past, const float *filter, float *dst) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float s = v[t * stride + i] * filter[4 * i + 3];
    for (int j = 0; j < 3; j++) {
        const int from = t - 3 + j;
        s += (from < 0 ? past[(3 + from) * WIDE + i] : v[from * stride + i]) * filter[4 * i + j];
    }
    dst[t * WIDE + i] = sil(s);
}
__global__ void conv_keep(const float *v, int stride, float *past, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    for (int j = 0; j < 3; j++) {
        const int from = n - 3 + j;
        past[j * WIDE + i] = from < 0 ? past[(3 + from) * WIDE + i] : v[from * stride + i];
    }
}
// One warp per value channel updates one row of the recurrent matrix, token by token.
__global__ void delta(const float *v, const float *ba, const float *dt, const float *alpha, float *state, float *y, int n) {
    const int r = blockIdx.x * 4 + threadIdx.x / 32, h = r / 128, lane = threadIdx.x % 32;
    float *s = state + 128 * r, mem[4];
    for (int i = 0; i < 4; i++) mem[i] = s[lane + i * 32];
    for (int t = 0; t < n; t++, v += WIDE, ba += 64) {
        const float decay = expf(alpha[h] * log1pf(expf(fminf(ba[32 + h] + dt[h], 80.f)))), beta = sig(ba[h]);
        const float *q = v + h % 16 * 128, *k = q + 2048;
        float proj = 0, out = 0;
        for (int i = 0; i < 4; i++) { mem[i] *= decay; proj += mem[i] * k[lane + i * 32]; }
        const float diff = (v[4096 + r] - warp_sum(proj)) * beta;
        for (int i = 0; i < 4; i++) { mem[i] += diff * k[lane + i * 32]; out += mem[i] * q[lane + i * 32]; }
        out = warp_sum(out);
        if (!lane) y[t * 4096 + r] = out * 0.08838834764831844f;
    }
    for (int i = 0; i < 4; i++) s[lane + i * 32] = mem[i];
}
// RMS norm over `width` values, then rotary position `pos` on the first 64. at(i) gives an input.
template <class F> __device__ float rms_rope(F at, const float *scale, int width, U pos) {
    const int i = threadIdx.x;
    const float z = i < width ? at(i) : 0.f, inv = rsqrtf(sum256(z * z) / width + 1e-6f);
    if (i >= width) return 0;
    const float u = z * inv * scale[i];
    if (i >= 64) return u;
    const float v = at(i ^ 32) * inv * scale[i ^ 32], theta = pos * powf(1.e7f, -float(i % 32) / 32);
    return u * cosf(theta) + (i < 32 ? -v : v) * sinf(theta);
}
// grid.x is a head. With cap > 0, dst is a cache of cap tokens.
__global__ void rope(const Input *in, const float *src, int stride, const float *scale, float *dst, int width, U cap) {
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const U pos = in->pos + t;
    src += (t * gridDim.x + h) * stride;
    const float v = rms_rope([&](int j) { return src[j]; }, scale, width, pos);
    if (i < width) dst[((size_t)(cap ? pos % cap : t) * gridDim.x + h) * width + i] = v;
}
__global__ void store(const Input *in, const float *src, float *dst, int n, U cap) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    if (i < n) dst[(size_t)((in->pos + t) % cap) * n + i] = src[t * n + i];
}
// The key of a block of 4 tokens, for each block that the batch completes.
__global__ void block_key(const Input *in, const float *raw, const float *scale, float *keys, int n) {
    const U b = in->pos / BLOCK + blockIdx.x;
    if ((b + 1) * BLOCK > in->pos + n) return;
    const float v = rms_rope([&](int i) {
        float s = 0;
        for (U c = b * BLOCK; c < (b + 1) * BLOCK; c++) s += raw[c % RING * IQ + i];
        return s * .25f;
    }, scale, IQ, b * BLOCK);
    if (threadIdx.x < IQ) keys[(size_t)b * IQ + threadIdx.x] = v;
}
// Sparse attention: picks the TOP blocks that score best against the 4 index queries of a token, in order of
// position. Among equal scores the earlier block wins. Does nothing while all blocks fit.
__global__ void select_blocks(const Input *in, const float *query, const float *keys, float *scores, U *picked, U cap) {
    __shared__ U above[256], equal[256];
    const int i = threadIdx.x, t = blockIdx.y, lane = i % 32;
    const U n = (in->pos + t + 1) / BLOCK;
    if (n <= TOP) return;
    query += t * 4 * IQ; scores += (size_t)t * cap; picked += t * TOP;
    for (U b = i / 32; b < n; b += 8) {
        float score = 0;
        for (int h = 0; h < 4; h++) {
            float s = 0;
            for (int j = lane; j < IQ; j += 32) s += query[h * IQ + j] * keys[(size_t)b * IQ + j];
            score += fmaxf(warp_sum(s), 0.f);
        }
        if (!lane) scores[b] = score;
    }
    __syncthreads();
    // Scores are never negative, so they order as integers. Finds the largest limit that TOP scores reach.
    U limit = 0;
    for (U bit = 1u << 30; bit; bit >>= 1) {
        U count = 0;
        for (U b = i; b < n; b += 256) count += __float_as_uint(scores[b]) >= (limit | bit);
        if (sum256((float)count) >= TOP) limit |= bit;
        __syncthreads();
    }
    const U from = (U)((uint64_t)n * i / 256), to = (U)((uint64_t)n * (i + 1) / 256);
    U more = 0, same = 0;
    for (U b = from; b < to; b++) { const U s = __float_as_uint(scores[b]); more += s > limit; same += s == limit; }
    above[i] = more; equal[i] = same;
    __syncthreads();
    if (!i) {
        U a = 0, e = 0;
        for (int k = 0; k < 256; k++) { const U x = above[k], y = equal[k]; above[k] = a; equal[k] = e; a += x; e += y; }
        above[0] = a; // the total, as the first entry is always 0
    }
    __syncthreads();
    const U ties = TOP - above[0];
    U a = i ? above[i] : 0, e = equal[i];
    for (U b = from; b < to; b++) {
        const U s = __float_as_uint(scores[b]);
        if (s > limit) picked[a++ + min(e, ties)] = b;
        else if (s == limit) { if (e < ties) picked[a + e] = b; e++; }
    }
}
__global__ void attend(const Input *in, const float *q, const float *raw, const float *keys, const float *values, const U *picked, float *y) {
    __shared__ float s[TOP * BLOCK + BLOCK];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const U cells = in->pos + t + 1, blocks = cells / BLOCK, all = blocks <= TOP;
    const int n = all ? cells : TOP * BLOCK + cells % BLOCK;
    picked += t * TOP;
    const auto cell = [&](int e) -> size_t {
        return all ? e : e < TOP * BLOCK ? picked[e / BLOCK] * BLOCK + e % BLOCK : blocks * BLOCK + (e - TOP * BLOCK);
    };
    q += (t * 16 + h) * 256; keys += 256 * (h / 8); values += 256 * (h / 8);
    for (int e = i / 32; e < n; e += 8) {
        const float *k = keys + cell(e) * 512;
        float acc = 0;
        for (int j = i % 32; j < 256; j += 32) acc += q[j] * k[j];
        acc = warp_sum(acc);
        if (i % 32 == 0) s[e] = acc * .0625f;
    }
    __syncthreads();
    float top = -FLT_MAX;
    for (int e = i % 32; e < n; e += 32) top = fmaxf(top, s[e]);
    top = warp_max(top);
    __syncthreads();
    float total = 0;
    for (int e = i; e < n; e += 256) total += s[e] = expf(s[e] - top);
    total = sum256(total);
    float v = 0;
    for (int e = 0; e < n; e++) v += values[cell(e) * 512 + i] * s[e];
    y[(t * 16 + h) * 256 + i] = v / total * sig(raw[(t * 16 + h) * 512 + 256 + i]);
}
__global__ void ngram_values(const Input *in, float *v) {
    static const __device__ int8_t vals[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    const uint8_t *q = in->ngram[t] + 18 * (i / 32);
    v[t * D + i] = load_half(q) * vals[q[2 + i % 16] >> (i % 32 >= 16 ? 4 : 0) & 15];
}
__global__ void ngram_gate(const float *key, const float *query, const float *value, float *y) {
    const int base = blockIdx.y * WIDE + blockIdx.x * D;
    float s = 0;
    for (int i = threadIdx.x; i < D; i += 256) s += key[base + i] * query[base + i];
    const float z = sum256(s) * .0220970869f, gate = sig(copysignf(sqrtf(fmaxf(fabsf(z), 1e-6f)), z));
    for (int i = threadIdx.x; i < D; i += 256) y[base + i] = value[blockIdx.y * D + i] * gate;
}
// A causal convolution over the tokens 9, 6, 3 and 0 before this one.
__global__ void ngram_conv(const Input *in, float *res, const float *v, const float *ring, const uint16_t *filter) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float s = 0;
    for (int k = 0; k < 4; k++) s += ring[(in->pos + t + RING - 9 + 3 * k) % RING * WIDE + i] * __uint_as_float((U)filter[4 * i + k] << 16);
    res[t * WIDE + i] += v[t * WIDE + i] + sil(s);
}
// The 8 best experts of a token and their weights. p[8] is the weight of the shared expert.
__global__ void route(const float *scores, const float *shared, U *ids, float *p) {
    const int lane = threadIdx.x, t = blockIdx.x;
    float v[8], total = 0, top = 0, e[USED];
    for (int j = 0; j < 8; j++) v[j] = scores[t * EXPERTS + lane * 8 + j];
    for (int k = 0; k < USED; k++) {
        int j = 0;
        for (int i = 1; i < 8; i++) if (v[i] > v[j]) j = i;
        const float best = warp_max(v[j]);
        const int first = __ffs(__ballot_sync(0xffffffffu, v[j] == best)) - 1;
        if (lane == first) { ids[t * USED + k] = lane * 8 + j; v[j] = -FLT_MAX; }
        if (!k) top = best;
        total += e[k] = expf(best - top);
    }
    if (lane < USED) p[t * (USED + 1) + lane] = e[lane] / total;
    if (lane == USED) p[t * (USED + 1) + USED] = sig(shared[t]);
}
__global__ void swiglu(const float *g, float *u, const float *shared_g, float *shared_u) {
    const int b = blockIdx.x, t = blockIdx.y, own = USED * FF / 256;
    if (b >= own) { g = shared_g + t * FF + (b - own) * 256; u = shared_u + t * FF + (b - own) * 256; }
    else { g += t * USED * FF + b * 256; u += t * USED * FF + b * 256; }
    u[threadIdx.x] *= sil(g[threadIdx.x]);
}
__global__ void add_experts(const float *own, const float *shared, const float *p, float *res, const float *inject) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float z = 0;
    p += t * (USED + 1);
    for (int k = 0; k < USED; k++) z += own[(t * USED + k) * D + i] * p[k];
    add_streams(res, inject, z + shared[t * D + i] * p[USED], t, i);
}
__global__ void best_token(const float *v, U *id) {
    __shared__ U picks[256];
    const int i = threadIdx.x;
    U j = i;
    for (U k = i + 256; k < VOCAB; k += 256) if (v[k] > v[j]) j = k;
    picks[i] = j;
    __syncthreads();
    if (i) return;
    for (int k = 1; k < 256; k++) if (v[picks[k]] > v[j] || (v[picks[k]] == v[j] && picks[k] < j)) j = picks[k];
    *id = isfinite(v[j]) ? j : 0xffffffffu;
}

// ---- Copies from the model file ----

static size_t free_ram() {
#ifdef _WIN32
    MEMORYSTATUSEX m = {sizeof m};
    return GlobalMemoryStatusEx(&m) ? m.ullAvailPhys : 0;
#else
    size_t kib = 0;
    if (FILE *f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f)) if (sscanf(line, "MemAvailable: %zu", &kib) == 1) break;
        fclose(f);
    }
    return kib << 10;
#endif
}

struct Piece { uint8_t *to; const uint8_t *from; }; // EXPERT_BYTES each
// Copies pieces of the mapped file to the GPU. A few threads read them into page-locked memory, because one thread
// alone is slower than the bus, and each starts the transfer of what it has read.
class Uploader {
    static constexpr size_t HALF = 48; // pieces; two halves take 54 MiB
    std::vector<std::thread> threads;
    std::mutex m;
    std::condition_variable wake, idle;
    std::atomic<size_t> next{0};
    const Piece *list = nullptr;
    size_t n = 0, busy = 0, round = 0;
    cudaError_t error = cudaSuccess;
    uint8_t *pinned = nullptr;
    cudaEvent_t done[2];
    int half = 0, device = 0;

    void work() {
        for (size_t i; (i = next++) < n;) {
            uint8_t *p = pinned + (half * HALF + i) * EXPERT_BYTES;
            memcpy(p, list[i].from, EXPERT_BYTES);
            const cudaError_t e = cudaMemcpyAsync(list[i].to, p, EXPERT_BYTES, cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) { std::lock_guard<std::mutex> l(m); error = e; }
        }
    }
    void loop() {
        cudaSetDevice(device);
        for (size_t seen = 0;;) {
            {
                std::unique_lock<std::mutex> l(m);
                wake.wait(l, [&] { return round != seen; });
                seen = round;
            }
            work();
            std::lock_guard<std::mutex> l(m);
            if (!--busy) idle.notify_one();
        }
    }
public:
    void open() {
        ck(cudaGetDevice(&device));
        ck(cudaMallocHost(&pinned, 2 * HALF * EXPERT_BYTES));
        for (auto &e : done) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        const unsigned cores = std::thread::hardware_concurrency();
        for (unsigned i = 1; i < std::min(8u, std::max(1u, cores / 2)); i++) threads.emplace_back(&Uploader::loop, this);
    }
    // The copies run before any kernel that is launched after this call.
    void copy(const std::vector<Piece> &pieces) {
        for (size_t at = 0; at < pieces.size(); at += HALF) {
            ck(cudaEventSynchronize(done[half])); // the transfers that last used this half
            {
                std::lock_guard<std::mutex> l(m);
                list = pieces.data() + at; n = std::min(HALF, pieces.size() - at);
                next = 0; busy = threads.size(); round++;
            }
            wake.notify_all();
            work();
            std::unique_lock<std::mutex> l(m);
            idle.wait(l, [&] { return !busy; });
            ck(error);
            ck(cudaEventRecord(done[half], stream));
            half ^= 1;
        }
    }
};
static Uploader &uploader() { static Uploader *u = new Uploader; return *u; } // its threads live as long as the process

// ---- Model ----

struct Matrix { uint8_t *p; int type, n, m; };
struct Mixer { float *norm; Matrix down, up; };
struct Layer {
    Mixer attn, ffn;
    // Recurrent layers
    Matrix qkv_gate, beta_alpha, ssm_out;
    float *conv, *dt, *alpha, *ssm_norm;
    // Attention layers
    Matrix q, k, v, out, index_q, index_k;
    float *q_norm, *k_norm, *index_q_norm, *index_k_norm;
    // Experts: gate, up, down, each with all 256 experts in a row
    Matrix router, shared_router, shared_gate, shared_up, shared_down;
    const uint8_t *host[3];
    uint8_t *experts; // on the GPU, or null
};
static struct {
    bool ready;
    U context, resident;
    Layer layer[LAYERS];
    Mixer out_mix;
    Matrix embed, output, ngram_key, ngram_value;
    float *ngram_norm_key, *ngram_norm_query, *ngram_norm_conv;
    uint16_t *ngram_conv;
    const uint8_t *ngram_table;
    uint64_t mult[3], head_off[NGRAMS], head_size[NGRAMS];
    uint8_t *staging; // room for the experts of one layer, for those that are not resident
    // State of the sequence
    float *conv_past, *memory, *ngram_ring, *index_ring, *keys, *values, *index_keys;
    U prev1, prev2;
    // Scratch, for one batch
    Input *in, host_in;
    float *res, *xn, *down, *low, *inject, *gates, *x, *a, *b, *c, *d, *e, *f, *logits, *scores, *shared, *weights, *index_scores;
    U *ids, *picked, *best, host_ids[MAX_BATCH * USED];
    Task *tasks, host_tasks[MAX_BATCH * USED];
    std::vector<cudaGraphExec_t> graphs; // of one token
} g;

static Matrix gpu_matrix(const Gguf &f, const string &name, int type, size_t n, size_t m) {
    const auto it = f.tensors.find(name);
    if (it == f.tensors.end()) die("missing tensor " + name);
    const Tensor &t = it->second;
    if (t.type != type || t.n != n || t.m != m) die("unsupported type or shape of " + name);
    uint8_t *p = alloc<uint8_t>(t.bytes);
    ck(cudaMemcpy(p, t.p, t.bytes, cudaMemcpyHostToDevice));
    return {p, type, (int)n, (int)m};
}
static const uint8_t *host_tensor(const Gguf &f, const string &name, int type, size_t n, size_t m) {
    const auto it = f.tensors.find(name);
    if (it == f.tensors.end() || it->second.type != type || it->second.n != n || it->second.m != m) die("missing tensor, or unsupported type or shape of " + name);
    return it->second.p;
}
static void load(const char *path, U context, U max_resident, U *info) {
    if (g.ready) die("a model is already loaded");
    const Gguf f(path);
    enum { F32 = 0, Q8 = 8, Q4K = 12, IQ4 = 20, BF = 30 };
    const auto arch = f.strings.find("general.architecture");
    ck(cudaStreamCreate(&stream));
    if (arch == f.strings.end() || arch->second != "qwen4exp") die("not a Qwen4 model");
    const struct { const char *key; double want; } fixed[] = {
        {"block_count", LAYERS}, {"embedding_length", D}, {"expert_count", EXPERTS}, {"expert_used_count", USED},
        {"expert_feed_forward_length", FF}, {"expert_shared_feed_forward_length", FF}, {"attention.head_count", 16}, {"attention.head_count_kv", 2},
        {"attention.key_length", 256}, {"attention.value_length", 256}, {"rope.freq_base", 1e7}, {"rope.dimension_count", 64},
        {"attention.layer_norm_rms_epsilon", 1e-6f}, {"full_attention_interval", 4}, {"hyper_connection.count", STREAMS}, {"hyper_connection.low_rank", 256},
        {"ssm.conv_kernel", 4}, {"ssm.state_size", 128}, {"ssm.group_count", 16}, {"ssm.time_step_rank", 32}, {"ssm.inner_size", 4096},
        {"attention.indexer.head_count", 4}, {"attention.indexer.key_length", IQ}, {"attention.indexer.top_k", TOP * BLOCK},
        {"ple.ngram_size", 3}, {"ple.heads_per_ngram", 8}, {"ple.conv_kernel", 4}, {"ple.eos_token_id", PLE_EOS}};
    for (const auto &k : fixed) if (f.number(string("qwen4exp.") + k.key) != k.want) die(string("unsupported value of qwen4exp.") + k.key);
    const auto list = [&](const char *key, size_t n) -> const std::vector<int64_t> & {
        const auto it = f.lists.find(string("qwen4exp.") + key);
        if (it == f.lists.end() || it->second.size() != n) die(string("missing or unsupported qwen4exp.") + key);
        return it->second;
    };
    const auto &ratios = list("attention.compress_ratios", LAYERS);
    for (int l = 0; l < LAYERS; l++) if (ratios[l] != (l % 4 == 3 ? BLOCK : 0)) die("unsupported attention.compress_ratios");
    if (list("ple.layers", 1)[0] != 1) die("unsupported ple.layers");
    if (!context || context > f.number("qwen4exp.context_length")) die("the text is longer than the context of the model");
    g.context = (context + BLOCK - 1) / BLOCK * BLOCK;

    const size_t table_rows = f.tensors.count("per_layer_token_embd.weight") ? f.tensors.at("per_layer_token_embd.weight").m : 0;
    g.ngram_table = host_tensor(f, "per_layer_token_embd.weight", IQ4, 128, table_rows);
    const auto &mult = list("ple.layer_multipliers", 3), &off = list("ple.head_offsets", NGRAMS), &size = list("ple.head_vocab_sizes", NGRAMS);
    for (int i = 0; i < 3; i++) g.mult[i] = mult[i];
    for (int i = 0; i < NGRAMS; i++) {
        if (size[i] <= 0 || off[i] < 0 || (uint64_t)off[i] + size[i] > table_rows) die("bad n-gram table");
        g.head_off[i] = off[i]; g.head_size[i] = size[i];
    }

    const auto mat = [&](const string &name, int type, size_t n, size_t m) { return gpu_matrix(f, name, type, n, m); };
    const auto vec = [&](const string &name, size_t n, size_t m = 1) { return (float *)gpu_matrix(f, name, F32, n, m).p; };
    const auto mixer = [&](const string &name, int type, bool inject) {
        return Mixer{vec(name + "_norm.weight", WIDE), mat(name + (inject ? "_down_inject.weight" : "_down.weight"), type, WIDE, inject ? 256 + STREAMS : 256), mat(name + "_up.weight", type, 256, WIDE)};
    };
    g.embed = mat("token_embd.weight", Q8, D, VOCAB);
    g.output = mat("output.weight", Q8, D, VOCAB);
    g.out_mix = mixer("output_hc", BF, false);
    for (int l = 0; l < LAYERS; l++) {
        const string p = "blk." + std::to_string(l) + ".";
        Layer &y = g.layer[l];
        y.attn = mixer(p + "hc_attn", Q8, true);
        y.ffn = mixer(p + "hc_ffn", BF, true);
        if (l % 4 == 3) {
            y.q = mat(p + "attn_q.weight", Q8, D, 8192);
            y.k = mat(p + "attn_k.weight", Q8, D, 512);
            y.v = mat(p + "attn_v.weight", Q8, D, 512);
            y.out = mat(p + "attn_output.weight", Q8, 4096, D);
            y.q_norm = vec(p + "attn_q_norm.weight", 256);
            y.k_norm = vec(p + "attn_k_norm.weight", 256);
            y.index_q = mat(p + "indexer.q_proj.weight", BF, D, 4 * IQ);
            y.index_k = mat(p + "indexer.k_proj.weight", BF, D, IQ);
            y.index_q_norm = vec(p + "indexer.q_norm.weight", IQ);
            y.index_k_norm = vec(p + "indexer.k_norm.weight", IQ);
        } else {
            y.qkv_gate = mat(p + "attn_qkv_gate.weight", Q8, D, 12288);
            y.beta_alpha = mat(p + "ssm_beta_alpha.weight", BF, D, 64);
            y.ssm_out = mat(p + "ssm_out.weight", Q8, 4096, D);
            y.conv = vec(p + "ssm_conv1d.weight", 4, WIDE);
            y.dt = vec(p + "ssm_dt.bias", 32);
            y.alpha = vec(p + "ssm_a", 32);
            y.ssm_norm = vec(p + "ssm_norm.weight", 128);
        }
        y.router = mat(p + "ffn_gate_inp.weight", F32, D, EXPERTS);
        y.shared_router = mat(p + "ffn_gate_inp_shexp.weight", F32, D, 1);
        y.shared_gate = mat(p + "ffn_gate_shexp.weight", Q8, D, FF);
        y.shared_up = mat(p + "ffn_up_shexp.weight", Q8, D, FF);
        y.shared_down = mat(p + "ffn_down_shexp.weight", Q8, FF, D);
        y.host[0] = host_tensor(f, p + "ffn_gate_exps.weight", Q4K, D, FF * EXPERTS);
        y.host[1] = host_tensor(f, p + "ffn_up_exps.weight", Q4K, D, FF * EXPERTS);
        y.host[2] = host_tensor(f, p + "ffn_down_exps.weight", Q4K, FF, D * EXPERTS);
    }
    g.ngram_key = mat("blk.1.ple_key.weight", Q8, D, WIDE);
    g.ngram_value = mat("blk.1.ple_value.weight", Q8, D, D);
    g.ngram_norm_key = vec("blk.1.ple_norm_key.weight", WIDE);
    g.ngram_norm_query = vec("blk.1.ple_norm_query.weight", WIDE);
    g.ngram_norm_conv = vec("blk.1.ple_norm_conv.weight", WIDE);
    g.ngram_conv = (uint16_t *)mat("blk.1.ple_conv1d.weight", BF, 4, WIDE).p;

    constexpr size_t N = MAX_BATCH;
    const size_t cells = g.context, text = cells * (LAYERS / 4 * (1024 + IQ / BLOCK) + N / BLOCK) * sizeof(float);
    if (text > free_memory()) die("not enough free GPU memory: " + std::to_string(cells) + " tokens of prompt and output take " + std::to_string(text >> 20) + " MiB");
    g.conv_past = alloc<float>((size_t)LAYERS * 3 * WIDE);
    g.memory = alloc<float>((size_t)LAYERS * 4096 * 128);
    g.ngram_ring = alloc<float>((size_t)RING * WIDE);
    g.index_ring = alloc<float>((size_t)LAYERS / 4 * RING * IQ);
    g.keys = alloc<float>(LAYERS / 4 * cells * 512);
    g.values = alloc<float>(LAYERS / 4 * cells * 512);
    g.index_keys = alloc<float>(LAYERS / 4 * (cells / BLOCK) * IQ);
    g.index_scores = alloc<float>(N * (cells / BLOCK));
    g.in = alloc<Input>(1);
    for (float **p : {&g.res, &g.xn, &g.gates, &g.c, &g.d}) *p = alloc<float>(N * WIDE);
    g.a = alloc<float>(N * 12288);
    g.b = alloc<float>(N * WIDE);
    g.e = alloc<float>(N * WIDE);
    g.f = alloc<float>(N * USED * D);
    g.down = alloc<float>(N * (256 + STREAMS)); g.low = alloc<float>(N * 256); g.inject = alloc<float>(N * STREAMS);
    g.x = alloc<float>(N * D);
    g.scores = alloc<float>(N * EXPERTS); g.shared = alloc<float>(N); g.weights = alloc<float>(N * (USED + 1));
    g.ids = alloc<U>(N * USED); g.picked = alloc<U>(N * TOP);
    g.logits = alloc<float>(VOCAB); g.best = alloc<U>(1);
    g.tasks = alloc<Task>(N * USED);

    // The experts of as many whole layers as fit stay on the GPU. The rest is copied when it is used. Some memory stays
    // free, because Windows and WSL move GPU memory to system memory without an error when it runs short.
    const size_t keep = (size_t)1 << 30, free_bytes = free_memory(), room = free_bytes > keep ? free_bytes - keep : 0;
    size_t fit = room / LAYER_BYTES;
    if (fit < LAYERS || max_resident < LAYERS) {
        if (!fit) die("not enough free GPU memory: even without experts this needs " + std::to_string((allocated + LAYER_BYTES + keep) >> 20) + " MiB");
        g.staging = alloc<uint8_t>(LAYER_BYTES);
        fit--;
    }
    uploader().open();
    g.resident = (U)std::min({fit, (size_t)LAYERS, (size_t)max_resident});
    for (U l = 0; l < g.resident; l++) {
        g.layer[l].experts = alloc<uint8_t>(LAYER_BYTES);
        std::vector<Piece> list;
        for (int e = 0; e < 3 * EXPERTS; e++) list.push_back({g.layer[l].experts + e * EXPERT_BYTES, g.layer[l].host[e / EXPERTS] + e % EXPERTS * EXPERT_BYTES});
        uploader().copy(list);
    }
    // Touches the other experts, so that they are in memory before the first token needs them. Not when memory is short,
    // because the system would then drop them again.
    const size_t rest = (LAYERS - g.resident) * LAYER_BYTES;
    if (rest && free_ram() > rest + ((size_t)4 << 30)) {
        on_threads(8, [](size_t i) {
            for (U l = g.resident; l < LAYERS; l++)
                for (const uint8_t *p : g.layer[l].host)
                    for (size_t at = i * EXPERT_BYTES; at < EXPERTS * EXPERT_BYTES; at += 8 * EXPERT_BYTES)
                        for (size_t b = 0; b < EXPERT_BYTES; b += 4096) (void)*(const volatile uint8_t *)(p + at + b);
        });
    }
    info[0] = g.resident; info[1] = (U)(allocated >> 20);
    g.ready = true;
}

template <class T> static void mm_as(const Matrix &w, const float *src, float *dst, int n, size_t row_bytes) {
    if (n > 1) batch_mm<T><<<dim3((w.m + TILE_ROWS - 1) / TILE_ROWS, (n + TILE_IN - 1) / TILE_IN), 256, 0, stream>>>(w.p, src, dst, w.n, w.m, row_bytes, n);
    else gemv<T><<<(w.m + 3) / 4, 128, 0, stream>>>(w.p, src, dst, w.n, w.m, row_bytes);
}
// dst [n, w.m] = src [n, w.n] times the transpose of w.
static void mm(const Matrix &w, const float *src, float *dst, int n) {
    if (w.type == 8) mm_as<Q8_0>(w, src, dst, n, w.n / 32 * 34);
    else if (w.type == 30) mm_as<BF16>(w, src, dst, n, w.n * 2);
    else mm_as<Float32>(w, src, dst, n, w.n * 4);
}
static dim3 per_token(int blocks, int n) { return dim3(blocks, n); }

// Mixes the 4 streams into g.x, and sets how much of the block's result each stream gets.
static void mix(const Mixer &m, const float *res, int n, bool inject = true) {
    norm<<<per_token(STREAMS, n), 256, 0, stream>>>(res, WIDE, m.norm, g.xn, WIDE, D, false, nullptr, 0);
    mm(m.down, g.xn, g.down, n);
    hc_low<<<per_token(1, n), 256, 0, stream>>>(g.down, m.down.m, g.low, inject ? g.inject : nullptr);
    mm(m.up, g.low, g.gates, n);
    hc_mix<<<per_token(D / 256, n), 256, 0, stream>>>(g.xn, g.gates, g.x);
}
static void recurrent(const Layer &y, int l, int n) {
    float *past = g.conv_past + (size_t)l * 3 * WIDE;
    mm(y.qkv_gate, g.x, g.a, n);
    mm(y.beta_alpha, g.x, g.b, n);
    conv<<<per_token(WIDE / 256, n), 256, 0, stream>>>(g.a, 12288, past, y.conv, g.c);
    conv_keep<<<WIDE / 256, 256, 0, stream>>>(g.a, 12288, past, n);
    // Queries and keys, 16 heads of 128 values each. The values after them stay as they are.
    norm<<<per_token(32, n), 256, 0, stream>>>(g.c, WIDE, nullptr, g.c, WIDE, 128, true, nullptr, 0);
    delta<<<1024, 128, 0, stream>>>(g.c, g.b, y.dt, y.alpha, g.memory + (size_t)l * 4096 * 128, g.e, n);
    norm<<<per_token(32, n), 256, 0, stream>>>(g.e, 4096, y.ssm_norm, g.d, 4096, 128, false, g.a + 8192, 12288);
    mm(y.ssm_out, g.d, g.e, n);
}
static void attention(const Layer &y, int l, int n) {
    const size_t at = l / 4;
    float *keys = g.keys + at * g.context * 512, *values = g.values + at * g.context * 512;
    float *ring = g.index_ring + at * RING * IQ, *index = g.index_keys + at * (g.context / BLOCK) * IQ;
    mm(y.k, g.x, g.b, n);
    rope<<<per_token(2, n), 256, 0, stream>>>(g.in, g.b, 256, y.k_norm, keys, 256, g.context);
    mm(y.v, g.x, g.b, n);
    store<<<per_token(2, n), 256, 0, stream>>>(g.in, g.b, values, 512, g.context);
    mm(y.index_k, g.x, g.b, n);
    store<<<per_token(1, n), 256, 0, stream>>>(g.in, g.b, ring, IQ, RING);
    block_key<<<n / BLOCK + 1, 256, 0, stream>>>(g.in, ring, y.index_k_norm, index, n);
    if (g.context > TOP * BLOCK + BLOCK - 1) {
        mm(y.index_q, g.x, g.b, n);
        rope<<<per_token(4, n), 256, 0, stream>>>(g.in, g.b, IQ, y.index_q_norm, g.c, IQ, 0);
        select_blocks<<<per_token(1, n), 256, 0, stream>>>(g.in, g.c, index, g.index_scores, g.picked, g.context / BLOCK);
    }
    mm(y.q, g.x, g.a, n);
    rope<<<per_token(16, n), 256, 0, stream>>>(g.in, g.a, 512, y.q_norm, g.c, 256, 0);
    attend<<<per_token(16, n), 256, 0, stream>>>(g.in, g.c, g.a, keys, values, g.picked, g.d);
    mm(y.out, g.d, g.e, n);
}
static void ngrams(int n) {
    ngram_values<<<per_token(D / 256, n), 256, 0, stream>>>(g.in, g.x);
    mm(g.ngram_key, g.x, g.a, n);
    mm(g.ngram_value, g.x, g.b, n);
    norm<<<per_token(STREAMS, n), 256, 0, stream>>>(g.a, WIDE, g.ngram_norm_key, g.e, WIDE, D, false, nullptr, 0);
    norm<<<per_token(STREAMS, n), 256, 0, stream>>>(g.res, WIDE, g.ngram_norm_query, g.c, WIDE, D, false, nullptr, 0);
    ngram_gate<<<per_token(STREAMS, n), 256, 0, stream>>>(g.e, g.c, g.b, g.d);
    norm<<<per_token(STREAMS, n), 256, 0, stream>>>(g.d, WIDE, g.ngram_norm_conv, g.xn, WIDE, D, false, nullptr, 0);
    store<<<per_token(WIDE / 256, n), 256, 0, stream>>>(g.in, g.xn, g.ngram_ring, WIDE, RING);
    ngram_conv<<<per_token(WIDE / 256, n), 256, 0, stream>>>(g.in, g.res, g.d, g.ngram_ring, g.ngram_conv);
}
// Copies the experts that the batch uses to the staging buffer, each to its own place.
static const uint8_t *upload(const Layer &y, const U *ids, int n) {
    bool seen[EXPERTS] = {};
    std::vector<Piece> list;
    for (int i = 0; i < n * USED; i++) {
        const U e = ids[i];
        if (e >= EXPERTS) die("bad expert");
        if (seen[e]) continue;
        seen[e] = true;
        for (int k = 0; k < 3; k++) list.push_back({g.staging + (k * EXPERTS + e) * EXPERT_BYTES, y.host[k] + e * EXPERT_BYTES});
    }
    uploader().copy(list);
    return g.staging;
}
// Groups the pairs of token and expert by expert, and gives the number of tasks.
static int group(const U *ids, int n) {
    int open[EXPERTS], count = 0;
    for (int &o : open) o = -1;
    for (int i = 0; i < n * USED; i++) {
        const U e = ids[i];
        if (e >= EXPERTS) die("bad expert");
        if (open[e] < 0 || g.host_tasks[open[e]].n == TILE_IN) { open[e] = count; g.host_tasks[count++] = {e, 0, {}}; }
        Task &t = g.host_tasks[open[e]];
        t.pair[t.n++] = (uint16_t)i;
    }
    return count;
}
static void router(const Layer &y, int n) {
    mm(y.router, g.x, g.scores, n);
    mm(y.shared_router, g.x, g.shared, n);
    route<<<n, 32, 0, stream>>>(g.scores, g.shared, g.ids, g.weights);
}
static void experts(const Layer &y, int n) {
    constexpr size_t PART = EXPERTS * EXPERT_BYTES;
    float *gate = g.a, *up = g.c, *shared_gate = g.b, *shared_up = g.e, *shared_out = g.d;
    const uint8_t *w = y.experts ? y.experts : g.staging;
    int tasks = 0;
    if (n > 1) {
        read_back(g.host_ids, g.ids, n * USED * sizeof(U));
        if (!y.experts) upload(y, g.host_ids, n);
        tasks = group(g.host_ids, n);
        ck(cudaMemcpyAsync(g.tasks, g.host_tasks, tasks * sizeof(Task), cudaMemcpyHostToDevice, stream));
        group_mm<<<dim3(FF / TILE_ROWS, tasks), 256, 0, stream>>>(w, g.tasks, g.x, gate, D, FF, false);
        group_mm<<<dim3(FF / TILE_ROWS, tasks), 256, 0, stream>>>(w + PART, g.tasks, g.x, up, D, FF, false);
    } else {
        expert_mm<<<dim3(FF / 4, USED), 128, 0, stream>>>(w, g.ids, g.x, gate, D, FF, false);
        expert_mm<<<dim3(FF / 4, USED), 128, 0, stream>>>(w + PART, g.ids, g.x, up, D, FF, false);
    }
    mm(y.shared_gate, g.x, shared_gate, n);
    mm(y.shared_up, g.x, shared_up, n);
    swiglu<<<per_token((USED + 1) * FF / 256, n), 256, 0, stream>>>(gate, up, shared_gate, shared_up);
    if (n > 1) group_mm<<<dim3(D / TILE_ROWS, tasks), 256, 0, stream>>>(w + 2 * PART, g.tasks, up, g.f, FF, D, true);
    else expert_mm<<<dim3(D / 4, USED), 128, 0, stream>>>(w + 2 * PART, g.ids, up, g.f, FF, D, true);
    mm(y.shared_down, shared_up, shared_out, n);
    add_experts<<<per_token(D / 256, n), 256, 0, stream>>>(g.f, shared_out, g.weights, g.res, g.inject);
}

// One token runs the same kernels on the same buffers every time, and only g.in changes. So they are recorded once into
// CUDA graphs, which start much faster than the kernels one by one. A graph ends where the host has to upload experts.
static void begin() { ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed)); }
static void end() {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    ck(cudaStreamEndCapture(stream, &graph));
    ck(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    ck(cudaGraphDestroy(graph));
    g.graphs.push_back(exec);
}
static void fetch_routed(const Layer &y) {
    read_back(g.host_ids, g.ids, USED * sizeof(U));
    upload(y, g.host_ids, 1);
}
static void forward(int n, bool record) {
    embed<<<per_token(WIDE / 256, n), 256, 0, stream>>>(g.embed.p, g.in, g.res);
    for (int l = 0; l < LAYERS; l++) {
        const Layer &y = g.layer[l];
        if (l == 1) ngrams(n);
        mix(y.attn, g.res, n);
        if (l % 4 == 3) attention(y, l, n); else recurrent(y, l, n);
        combine<<<per_token(D / 256, n), 256, 0, stream>>>(g.res, g.e, g.inject);
        mix(y.ffn, g.res, n);
        router(y, n);
        if (record && !y.experts) { end(); begin(); }
        experts(y, n);
    }
    mix(g.out_mix, g.res + (size_t)(n - 1) * WIDE, 1, false);
    mm(g.output, g.x, g.logits, 1);
    best_token<<<1, 256, 0, stream>>>(g.logits, g.best);
}
static void forward_one() {
    if (g.graphs.empty()) {
        begin();
        forward(1, true);
        end();
    }
    size_t i = 0;
    for (const Layer &y : g.layer) {
        if (y.experts) continue;
        ck(cudaGraphLaunch(g.graphs[i++], stream));
        fetch_routed(y);
    }
    ck(cudaGraphLaunch(g.graphs[i], stream));
}

static void reset() {
    if (!g.ready) die("no model is loaded");
    g.prev1 = g.prev2 = PLE_EOS;
    ck(cudaMemsetAsync(g.conv_past, 0, (size_t)LAYERS * 3 * WIDE * 4, stream));
    ck(cudaMemsetAsync(g.memory, 0, (size_t)LAYERS * 4096 * 128 * 4, stream));
    ck(cudaMemsetAsync(g.ngram_ring, 0, (size_t)RING * WIDE * 4, stream));
}
// Puts n tokens from position pos into g.in, with their rows of the n-gram table.
static void prepare(const U *tokens, U n, U pos) {
    if (!g.ready || !n || n > MAX_BATCH || pos > g.context || n > g.context - pos) die("batch or position out of range");
    g.host_in.pos = pos;
    uint64_t rows[MAX_BATCH][NGRAMS];
    for (U t = 0; t < n; t++) {
        const U token = tokens[t];
        if (token >= VOCAB) die("token out of range");
        g.host_in.token[t] = token;
        uint64_t hash = token * g.mult[0] ^ g.prev1 * g.mult[1];
        for (int h = 0; h < NGRAMS; h++) {
            if (h == NGRAMS / 2) hash ^= g.prev2 * g.mult[2];
            rows[t][h] = hash % g.head_size[h] + g.head_off[h];
        }
        g.prev2 = token == PLE_EOS ? PLE_EOS : g.prev1;
        g.prev1 = token;
    }
    // The table is on disk, so a long prompt waits for many small reads. 16 threads wait at the same time.
    const U step = n < 8 ? 1 : 16;
    const auto fetch = [&](U from) {
        for (U i = from; i < n * NGRAMS; i += step) memcpy(g.host_in.ngram[i / NGRAMS] + i % NGRAMS * NGRAM_BYTES, g.ngram_table + rows[i / NGRAMS][i % NGRAMS] * NGRAM_BYTES, NGRAM_BYTES);
    };
    if (step == 1) fetch(0); else on_threads(step, fetch);
    ck(cudaMemcpyAsync(g.in, &g.host_in, offsetof(Input, ngram) + n * sizeof g.host_in.ngram[0], cudaMemcpyHostToDevice, stream));
}
static void pick(U *data) {
    read_back(data, g.best, sizeof(U));
    if (*data >= VOCAB) die("the logits are not finite");
}

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
// 0 load `path` for x tokens, with the experts of at most y layers on the GPU; gives their number and the MiB in use
// 1 start a new sequence   2 run the x tokens of data from position y   3 the best next token
// 4 ban token x, then as 3   5 the logits, as float bits
extern "C" EXPORT int qwen4_run(U op, U x, U y, const char *path, U *data, size_t count, char *err, size_t err_size) {
    try {
        if (count < (op == 2 ? x : op == 5 ? VOCAB : 2)) die("buffer too small");
        switch (op) {
            case 0: load(path, x, y, data); break;
            case 1: reset(); break;
            case 2:
                prepare(data, x, y);
                if (x > 1) forward(x, false); else forward_one();
                break;
            case 3: pick(data); break;
            case 4: {
                const float banned = -FLT_MAX;
                if (x >= VOCAB) die("token out of range");
                ck(cudaMemcpyAsync(g.logits + x, &banned, sizeof banned, cudaMemcpyHostToDevice, stream));
                best_token<<<1, 256, 0, stream>>>(g.logits, g.best);
                pick(data);
                break;
            }
            case 5: read_back(data, g.logits, VOCAB * sizeof(float)); break;
            default: die("invalid operation");
        }
        ck(cudaGetLastError());
        return 0;
    } catch (const std::exception &e) {
        snprintf(err, err_size, "Qwen4: %s", e.what());
        return -1;
    }
}
