#ifndef GUFO_MODELS_MEDGEMMA_KERNELS_ROCM_ATTENTION_WMMA_HPP_
#define GUFO_MODELS_MEDGEMMA_KERNELS_ROCM_ATTENTION_WMMA_HPP_

#include <hip/hip_runtime.h>

#include "hip/kernels.hpp"

namespace gufo::models::medgemma::rocm {

/// Prefill attention on the WMMA matrix cores (binary16 operands, FP32
/// accumulation) for head_dim 256 and 512 with an even number of query heads
/// per KV head. Returns false without launching for other geometries.
[[nodiscard]] bool LaunchWmmaPrefillAttention(const AttentionArgs& args,
                                              hipStream_t stream);

}  // namespace gufo::models::medgemma::rocm

#endif  // GUFO_MODELS_MEDGEMMA_KERNELS_ROCM_ATTENTION_WMMA_HPP_
