#ifndef GUFO_MODELS_MEDGEMMA_MODEL_DIR_HPP_
#define GUFO_MODELS_MEDGEMMA_MODEL_DIR_HPP_

#include <cstddef>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <string>
#include <string_view>

namespace gufo::models::medgemma {

/// The files of a MedGemma 2 model directory.
struct ModelDirectory {
  /// The one GGUF whose name does not start with `mmproj-`.
  std::filesystem::path text;
  /// The one `mmproj-*.gguf`; empty when the directory has none or several.
  std::filesystem::path sidecar;
  /// How many `mmproj-*.gguf` files the directory holds.
  std::size_t sidecar_count = 0;
};

/// The vision sidecar this release runs with both text forms.
inline constexpr std::string_view kBf16SidecarName =
    "mmproj-medgemma-2-26B-A4B-it-BF16.gguf";

/// A MedGemma 2 26B-A4B text GGUF in BF16 or Q8_0: `general.architecture` is
/// `gemma4`, `general.name` lower-cased with only its letters and digits
/// kept contains `medgemma226ba4b`, and `general.file_type` is 32 (BF16) or
/// 7 (Q8_0). Other quantizations (Q6_K 18, Q4_K_M 15, ...) are not claimed.
[[nodiscard]] bool IsMedGemmaText(const core::GgufReader& reader);

/// The model id a loaded text GGUF reports (runner descriptor, `/v1/models`):
/// `general.name` for the BF16 file (file type 32) and for any file type
/// other than Q8_0, and `general.name` followed by `-Q8_0` for the Q8_0
/// file (file type 7), so the two forms never share an id. Empty when the
/// file has no `general.name`.
[[nodiscard]] std::string ServedModelId(const core::GgufReader& reader);

/// `TextProvider::probe`: true only when `model_root` is a directory holding
/// exactly one `*.gguf` that does not start with `mmproj-`, and that file is
/// a MedGemma 2 text GGUF (`IsMedGemmaText`). A GGUF path is never claimed,
/// so a Gemma 4 install keeps every file it probes. Never throws.
[[nodiscard]] bool ProbeMedGemmaDir(std::string_view model_root);

/// The text GGUF and the vision sidecar of a model directory. False with
/// `*error` set when the directory cannot be listed or does not hold exactly
/// one text GGUF. Does not read the files.
[[nodiscard]] bool ResolveModelDirectory(const std::filesystem::path& root,
                                         ModelDirectory* files,
                                         std::string* error);

/// The runner options the vendored Gemma 4 runner factory expects. When
/// `given.reader` is null and `given.model_path` is a directory, `*resolved`
/// is `given` with `reader` and `model_path` set to the directory's text GGUF
/// and, when the caller named no sidecar, `vision_model_path` set to the
/// directory's `mmproj-*.gguf` (if any). Any other options are copied
/// unchanged. False with `*error` set when the directory cannot be resolved,
/// holds several sidecars and the caller named none, its text GGUF is not a
/// MedGemma 2 BF16 or Q8_0 file, or the sidecar found in the directory is
/// rejected by the vision loader (`vision::Weights::Resolve`, checked here so
/// the error comes before the text model loads; the error then names the BF16
/// sidecar as the remedy). A sidecar the caller named is left to the runner.
[[nodiscard]] bool ResolveRunnerOptions(const ext::TextRunnerOptions& given,
                                        ext::TextRunnerOptions* resolved,
                                        std::string* error);

}  // namespace gufo::models::medgemma

#endif  // GUFO_MODELS_MEDGEMMA_MODEL_DIR_HPP_
