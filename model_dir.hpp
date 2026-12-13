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

/// A MedGemma 2 26B-A4B text GGUF in BF16: `general.architecture` is
/// `gemma4`, `general.name` lower-cased with only its letters and digits
/// kept contains `medgemma226ba4b`, and `general.file_type` is 32 (BF16).
[[nodiscard]] bool IsMedGemmaText(const core::GgufReader& reader);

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
/// holds several sidecars and the caller named none, or its text GGUF is not
/// a MedGemma 2 BF16 file.
[[nodiscard]] bool ResolveRunnerOptions(const ext::TextRunnerOptions& given,
                                        ext::TextRunnerOptions* resolved,
                                        std::string* error);

}  // namespace gufo::models::medgemma

#endif  // GUFO_MODELS_MEDGEMMA_MODEL_DIR_HPP_
