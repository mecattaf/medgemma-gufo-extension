// Antialiased bicubic RGB8 resize, copied from the Gufo fork's feat/gemma
// src/core/image.cpp (83b764b4), where Gemma 4 had moved it from
// src/models/qwen/vision/prompt.cpp.
#ifndef MEDGEMMA_VISION_RESIZE_HPP_
#define MEDGEMMA_VISION_RESIZE_HPP_

#include <cstdint>
#include <gufo/ext/image.hpp>

namespace gufo::models::medgemma::vision {

/// Antialiased bicubic RGB8 resize, bit-exact with PyTorch/torchvision uint8
/// `resize(..., BICUBIC, antialias=True)` (separable, horizontal first).
[[nodiscard]] core::Image ResizeBicubic(const core::Image& image,
                                        std::uint32_t width,
                                        std::uint32_t height);

}  // namespace gufo::models::medgemma::vision

#endif  // MEDGEMMA_VISION_RESIZE_HPP_
