// Included by ggml-cuda/norm.cu in a HIP build.
#pragma once

#include <cstdlib>

// Keep two float4 slices per lane and publish the wave sums in the order
// used by the reference 512-thread float4 kernel.
template <bool weighted>
static __global__ void qwen4_gfx1030_rms_norm(const float4 * x, const float4 * gamma,
                                              float4 * dst, float eps) {
    constexpr int threads = 256;
    constexpr int row_vectors = 512;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int wave = tid / 32;
    __shared__ float wave_sums[16];
    float4 values[2];
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const float4 v = x[row * row_vectors + part * threads + tid];
        values[part] = v;
        const float sum = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
        const float wave_sum = warp_reduce_sum<32>(sum);
        if (lane == 0) {
            wave_sums[part * 8 + wave] = wave_sum;
        }
    }
    __syncthreads();
    const float sum = warp_reduce_sum<32>(lane < 16 ? wave_sums[lane] : 0.0f);
    const float scale = rsqrtf(sum / 2048.0f + eps);
#pragma unroll
    for (int part = 0; part < 2; ++part) {
        const int i = row * row_vectors + part * threads + tid;
        const float4 v = values[part];
        float4 r = make_float4(scale*v.x, scale*v.y, scale*v.z, scale*v.w);
        if constexpr (weighted) {
            const float4 g = gamma[i];
            r.x *= g.x;
            r.y *= g.y;
            r.z *= g.z;
            r.w *= g.w;
        }
        dst[i] = r;
    }
}

static bool qwen4_gfx1030_try_rms_norm(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor * x, const ggml_tensor * gamma,
                                       ggml_tensor * dst, float eps, cudaStream_t stream) {
    if (x->ne[0] != 2048 || x->ne[1] != 4 || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    const auto & gpu = ggml_cuda_info().devices[ctx.device];
    // The pinned backend encodes gfx1030 as the first RDNA2 device.
    static_assert(GGML_CUDA_CC_RDNA2 == GGML_CUDA_CC_OFFSET_AMD + 0x1030);
    if (gpu.cc != GGML_CUDA_CC_RDNA2 || gpu.warp_size != 32) {
        return false;
    }
    static const bool enabled = std::getenv("LLM_ASM_DISABLE_QWEN4_RMS") == nullptr;
    if (!enabled) {
        return false;
    }
    const auto supported = [x](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_are_same_shape(x, t) &&
               ggml_is_contiguous(t) && reinterpret_cast<uintptr_t>(t->data) % alignof(float4) == 0;
    };
    if (!supported(x) || !supported(dst) || (gamma && !supported(gamma))) {
        return false;
    }
    const auto * in = static_cast<const float4 *>(x->data);
    auto * out = static_cast<float4 *>(dst->data);
    if (gamma) {
        qwen4_gfx1030_rms_norm<true><<<4, 256, 0, stream>>>(
            in, static_cast<const float4 *>(gamma->data), out, eps);
    } else {
        qwen4_gfx1030_rms_norm<false><<<4, 256, 0, stream>>>(in, nullptr, out, eps);
    }
    [[maybe_unused]] static const bool traced = [gamma]() {
        if (std::getenv("LLM_ASM_TRACE_QWEN4_RMS")) {
            GGML_LOG_INFO("llm.asm gfx1030 Qwen4 RMS dispatched (2048 x 4, %s)\n",
                          gamma ? "weighted" : "unweighted");
        }
        return true;
    }();
    return true;
}
