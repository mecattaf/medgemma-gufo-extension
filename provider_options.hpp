#ifndef GUFO_MODELS_MEDGEMMA_PROVIDER_OPTIONS_HPP_
#define GUFO_MODELS_MEDGEMMA_PROVIDER_OPTIONS_HPP_

#include <cstdint>
#include <gufo/ext/options.hpp>
#include <stdexcept>
#include <string>

#include "draft_policy.hpp"
#include "engine.hpp"
#include "prefill_weights.hpp"
#include "vision/prompt.hpp"

namespace gufo::models::medgemma {

/// Applies the provider options given on the command line to `options`; an
/// option that was not given keeps Gemma's default. MedGemma 2 0.1.0
/// declares no options in `extension.json`, so the host passes none and
/// every default holds (prefill weights off, no draft calibration or trace).
/// Throws std::invalid_argument for invalid values.
inline void ApplyProviderOptions(const ext::ParsedOptions& given,
                                 ModelOptions& options) {
  using ext::FindOption;
  if (const auto* scope =
          FindOption<std::string>(given, "--draft-calibration")) {
    options.draft_calibration = ParseDraftCalibrationScope(*scope);
  }
  if (const auto* path = FindOption<std::string>(given, "--draft-trace")) {
    options.draft_trace_path = *path;
  }
  if (const auto* layout =
          FindOption<std::string>(given, "--prefill-weights")) {
    options.prefill_weights = ParsePrefillWeightsOption(*layout);
  }
}

/// MedGemma 2's soft-token budget per image: 1120, the default of Google's
/// `processor_config.json` for the model.
inline constexpr std::uint32_t kMedGemmaSoftTokens = 1120;
static_assert(vision::IsSoftTokenBudget(kMedGemmaSoftTokens));

/// The soft-token budget per image (`--image-tokens` when given, otherwise
/// kMedGemmaSoftTokens). Throws std::invalid_argument for a budget the
/// checkpoint does not support.
[[nodiscard]] inline std::uint32_t ImageTokens(const ext::ParsedOptions& given) {
  const auto* tokens = ext::FindOption<std::int64_t>(given, "--image-tokens");
  if (tokens == nullptr) {
    return kMedGemmaSoftTokens;
  }
  if (*tokens <= 0 || *tokens > vision::kSoftTokenBudgets.back() ||
      !vision::IsSoftTokenBudget(static_cast<std::uint32_t>(*tokens))) {
    throw std::invalid_argument(
        "--image-tokens must be 70, 140, 280, 560 or 1120");
  }
  return static_cast<std::uint32_t>(*tokens);
}

}  // namespace gufo::models::medgemma

#endif  // GUFO_MODELS_MEDGEMMA_PROVIDER_OPTIONS_HPP_
