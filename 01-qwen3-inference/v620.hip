// Radeon PRO V620, Qwen3 dense Q8_0 decode. The assembly CLI validates and
// maps the model, tokenizes the prompt, samples the logits and streams text.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <vector>

namespace {
constexpr int wave = 32, threads = 128, heads_width = 128;

[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "V620: %s\n", reason);
    std::exit(1);
}
void check(hipError_t status) {
    if (status != hipSuccess) fail(hipGetErrorString(status));
}
template<class T> T *allocate(size_t n) {
    T *p;
    check(hipMalloc(&p, n * sizeof(T)));
    return p;
}

// Fields in the v2 header defined by shared/constants.inc, already validated
// by model_init before the HIP backend is entered.
struct Model {
    uint32_t magic, version, dim, hidden, layers, heads, kv_heads, head_width;
    uint32_t vocab, trained_context;
    float eps, theta;
    uint32_t eos[2], hash_mask, flags;
    uint64_t tokenizer, embed, layer_base, layer_stride, final_norm, file_size, lm_head;
};
static_assert(offsetof(Model, lm_head) == 112);
extern "C" void v620_layer_ptrs(size_t layer, const char **out);
struct Layer {
    const float *input_norm, *q_norm, *k_norm, *post_norm;
    const char *qkv, *out, *gate_up, *down;
};
Model m;
std::vector<Layer> layers;
char *weights;
float *x, *normed, *qkv, *att, *gate_up, *delta, *logits, *cpu_logits;
float *keys, *values, *scores, *scales;
int8_t *codes;
double *inv_freq;
int context;

__device__ float wave_sum(float value) {
    for (int offset = wave / 2; offset; offset /= 2)
        value += __shfl_xor(value, offset, wave);
    return value;
}
__device__ float block_sum(float value) {
    __shared__ float parts[threads / wave];
    const int lane = threadIdx.x % wave;
    value = wave_sum(value);
    if (!lane) parts[threadIdx.x / wave] = value;
    __syncthreads();
    value = lane < threads / wave ? parts[lane] : 0.f;
    float sum = wave_sum(value);
    __syncthreads();
    return sum;
}

__global__ void embedding(const char *row, float *dst, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) dst[i] = static_cast<int8_t>(row[i]) *
        __half2float(reinterpret_cast<const __half *>(row + width)[i / 32]);
}

// Apply the residual, when present, before normalizing the next projection.
__global__ void rms(float *input, const float *residual, const float *weight,
                    float *output, int width, float eps) {
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += threads) {
        float val = input[i];
        if (residual) input[i] = val = val + residual[i];
        sum = fmaf(val, val, sum);
    }
    float scale = rsqrtf(block_sum(sum) / width + eps);
    for (int i = threadIdx.x; i < width; i += threads)
        output[i] = input[i] * scale * weight[i];
}

__global__ void quantize(const float *input, int8_t *q, float *scale, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Model widths are always multiples of 32, so all lanes of a wave agree.
    if (i >= width) return;
    float val = input[i], peak = fabsf(val);
    for (int s = wave / 2; s; s /= 2)
        peak = fmaxf(peak, __shfl_xor(peak, s, wave));
    if (i % wave == 0) scale[i / wave] = peak * (1.f / 127.f);
    q[i] = static_cast<int8_t>(rintf(val * (peak ? 127.f / peak : 0.f)));
}

// Four lanes' worth of signed bytes per instruction. Eight neighboring lanes
// cover one complete Q8 block and share its scale. One wave produces one row.
__global__ void gemv(const char *matrix, const int8_t *input, const float *scale,
                     float *output, int rows, int width) {
    int row = blockIdx.x * (threads / wave) + threadIdx.x / wave;
    if (row >= rows) return;
    int lane = threadIdx.x % wave;
    const char *w = matrix + size_t(row) * (width + width / 16);
    auto weight_scale = reinterpret_cast<const __half *>(w + width);
    float total = 0.f;
    for (int b = lane / 8; b < width / 32; b += wave / 8) {
        int j = b * 8 + lane % 8;
        int dot = __builtin_amdgcn_sdot4(reinterpret_cast<const int *>(w)[j],
                                          reinterpret_cast<const int *>(input)[j], 0, false);
        for (int s = 4; s; s /= 2)
            dot += __shfl_xor(dot, s, 8);
        if (lane % 8 == 0) total = fmaf(float(dot), __half2float(weight_scale[b]) * scale[b], total);
    }
    total = wave_sum(total);
    if (!lane) output[row] = total;
}

// Per-head Q/K normalization and split-half RoPE. Store K and V at this
// position in the device cache, leaving Q in its projection buffer.
__global__ void prepare_qkv(float *vec, float *kcache, float *vcache, const float *qw,
                            const float *kw, const double *freq, int heads, int kv_heads,
                            int pos, float eps) {
    int h = blockIdx.x, i = threadIdx.x;
    bool key = h >= heads;
    float *src = vec + h * heads_width;
    float value = src[i];
    float norm = rsqrtf(block_sum(value * value) / heads_width + eps);
    __shared__ float v[heads_width];
    v[i] = value * norm * (key ? kw : qw)[i];
    __syncthreads();
    float si, co;
    sincosf(float(freq[i % (heads_width/2)] * pos), &si, &co);
    float other = v[i ^ (heads_width / 2)];
    float rotated = v[i] * co + (i < heads_width/2 ? -other : other) * si;
    if (key) {
        int channel = (h - heads) * heads_width + i;
        kcache[channel] = rotated;
        vcache[channel] = src[kv_heads * heads_width + i];
    } else src[i] = rotated;
}

__global__ void score_keys(const float *q, const float *k, float *score, int length,
                           int capacity, int kv_heads, int group) {
    int h = blockIdx.y, t = blockIdx.x * (threads / wave) + threadIdx.x / wave;
    if (t >= length) return;
    int lane = threadIdx.x % wave;
    const float *kh = k + (size_t(t) * kv_heads + h / group) * heads_width;
    float sum = 0.f;
    for (int i = lane; i < heads_width; i += wave)
        sum = fmaf(q[h * heads_width + i], kh[i], sum);
    sum = wave_sum(sum);
    if (!lane) score[size_t(h) * capacity + t] = sum * rsqrtf(float(heads_width));
}

__global__ void attend(float *scores, const float *v, float *output, int length,
                       int capacity, int kv_heads, int group) {
    int h = blockIdx.x, i = threadIdx.x;
    float *s = scores + size_t(h) * capacity;
    __shared__ float peaks[threads];
    float peak = -INFINITY;
    for (int t = i; t < length; t += threads) peak = fmaxf(peak, s[t]);
    peaks[i] = peak;
    __syncthreads();
    for (int step = threads / 2; step; step /= 2) {
        if (i < step) peaks[i] = fmaxf(peaks[i], peaks[i + step]);
        __syncthreads();
    }
    float sum = 0.f;
    for (int t = i; t < length; t += threads) {
        s[t] = expf(s[t] - peaks[0]);
        sum += s[t];
    }
    float inv = 1.f / block_sum(sum);
    float result = 0.f;
    for (int t = 0; t < length; ++t) {
        size_t address = (size_t(t) * kv_heads + h / group) * heads_width + i;
        result = fmaf(s[t] * inv, v[address], result);
    }
    output[h * heads_width + i] = result;
}

__global__ void swiglu(float *v, int hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) v[i] = (v[i] / (1.f + expf(-v[i]))) * v[i + hidden];
}

int blocks(int count, int items) { return (count - 1) / items + 1; }
void project(const char *matrix, const float *input, float *output, int rows, int width) {
    quantize<<<blocks(width, threads), threads>>>(input, codes, scales, width);
    gemv<<<blocks(rows, threads / wave), threads>>>(matrix, codes, scales, output, rows, width);
}
} // namespace

extern "C" void v620_init(const char *mapping, size_t bytes, size_t max_seq,
                          float *host_logits, const double *host_freq) {
    std::memcpy(&m, mapping, sizeof(m));
    if (m.version != 2 || !(m.flags & 4) || m.head_width != heads_width)
        fail("use a dense Qwen3 v2 Q8_0 model with 128-wide heads");
    if (max_seq > INT32_MAX) fail("context exceeds this backend's index range");
    hipDeviceProp_t dev{};
    check(hipGetDeviceProperties(&dev, 0));
    if (std::strncmp(dev.gcnArchName, "gfx1030", 7) || dev.warpSize != wave)
        fail("select a gfx1030 card with 32-lane wavefronts using HIP_VISIBLE_DEVICES");
    char pci[32];
    check(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    const char *expected = std::getenv("V620_EXPECT_PCI");
    if (expected && strcasecmp(expected, pci)) fail("selected card differs from V620_EXPECT_PCI");
    std::fprintf(stderr, "V620 device %s (%s), PCI %s\n", dev.name, dev.gcnArchName, pci);

    context = int(max_seq);
    cpu_logits = host_logits;
    weights = allocate<char>(bytes);
    check(hipMemcpy(weights, mapping, bytes, hipMemcpyHostToDevice));
    for (uint32_t l = 0; l < m.layers; ++l) {
        const char *ptr[11];
        v620_layer_ptrs(l, ptr);
        auto on_device = [&](int i) { return weights + (ptr[i] - mapping); };
        auto norm_at = [&](int i) { return reinterpret_cast<const float *>(on_device(i)); };
        layers.push_back({norm_at(0), norm_at(1), norm_at(2), norm_at(3),
                          on_device(4), on_device(7), on_device(8), on_device(10)});
    }
    uint32_t q = m.heads * heads_width, kv = m.kv_heads * heads_width;
    uint32_t max_k = std::max({m.dim, m.hidden, q});
    x = allocate<float>(m.dim);
    normed = allocate<float>(m.dim);
    qkv = allocate<float>(q + 2 * kv);
    att = allocate<float>(q);
    gate_up = allocate<float>(2 * m.hidden);
    delta = allocate<float>(m.dim);
    logits = allocate<float>(m.vocab);
    codes = allocate<int8_t>(max_k);
    scales = allocate<float>(max_k / 32);
    size_t cache = size_t(kv) * context * m.layers;
    keys = allocate<float>(cache);
    values = allocate<float>(cache);
    scores = allocate<float>(size_t(m.heads) * context);
    inv_freq = allocate<double>(heads_width / 2);
    check(hipMemcpy(inv_freq, host_freq, sizeof(double) * heads_width / 2, hipMemcpyHostToDevice));
}

extern "C" void v620_forward(uint32_t token, size_t pos, int want_logits) {
    if (token >= m.vocab || pos >= size_t(context)) fail("token or position outside model bounds");
    int q = m.heads * heads_width, kv = m.kv_heads * heads_width;
    int group = m.heads / m.kv_heads;
    const char *row = weights + m.embed + size_t(token) * (m.dim + m.dim / 16);
    embedding<<<blocks(m.dim, threads), threads>>>(row, x, m.dim);
    const float *residual = nullptr;
    for (size_t l = 0; l < layers.size(); ++l) {
        const Layer &w = layers[l];
        rms<<<1, threads>>>(x, residual, w.input_norm, normed, m.dim, m.eps);
        project(w.qkv, normed, qkv, q + 2 * kv, m.dim);
        size_t base = l * context * kv;
        prepare_qkv<<<m.heads + m.kv_heads, threads>>>(qkv, keys + base + pos * kv,
            values + base + pos * kv, w.q_norm, w.k_norm, inv_freq, m.heads, m.kv_heads, pos, m.eps);
        int length = int(pos) + 1;
        score_keys<<<dim3(blocks(length, threads / wave), m.heads), threads>>>(
            qkv, keys + base, scores, length, context, m.kv_heads, group);
        attend<<<m.heads, threads>>>(scores, values + base, att, length, context, m.kv_heads, group);
        project(w.out, att, delta, m.dim, q);
        rms<<<1, threads>>>(x, delta, w.post_norm, normed, m.dim, m.eps);
        project(w.gate_up, normed, gate_up, 2 * m.hidden, m.dim);
        swiglu<<<blocks(m.hidden, threads), threads>>>(gate_up, m.hidden);
        project(w.down, gate_up, delta, m.dim, m.hidden);
        residual = delta;
    }
    if (want_logits) {
        auto final_norm = reinterpret_cast<const float *>(weights + m.final_norm);
        rms<<<1, threads>>>(x, residual, final_norm, normed, m.dim, m.eps);
        project(weights + (m.lm_head ? m.lm_head : m.embed), normed, logits, m.vocab, m.dim);
        check(hipMemcpy(cpu_logits, logits, size_t(m.vocab) * sizeof(float), hipMemcpyDeviceToHost));
    }
    check(hipGetLastError());
}

extern "C" void v620_prefill(const uint32_t *tokens, size_t count, size_t start) {
    for (size_t i = 0; i < count; ++i)
        v620_forward(tokens[i], start + i, i + 1 == count);
}
