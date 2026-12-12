#include "model_dir.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace gufo::models::medgemma {
namespace {

/// `general.name` of ggml-org's conversion is `medgemma-2-26B-A4B-it`; a
/// conversion of Google's files names the model from its directory or
/// configuration, with other separators and case.
constexpr std::string_view kNameKey = "medgemma226ba4b";
/// llama.cpp's LLAMA_FTYPE_MOSTLY_BF16.
constexpr std::uint32_t kBf16FileType = 32;
constexpr std::string_view kTargetArchitecture = "gemma4";
constexpr std::string_view kSidecarPrefix = "mmproj-";

struct Listing {
  std::vector<std::filesystem::path> texts;
  std::vector<std::filesystem::path> sidecars;
};

// The regular `*.gguf` files directly in `root` (a symbolic link counts as
// the file it names), sorted by name. False when `root` is not a directory
// or cannot be read.
bool List(const std::filesystem::path& root, Listing* listing) {
  std::error_code ec;
  if (!std::filesystem::is_directory(root, ec)) {
    return false;
  }
  std::filesystem::directory_iterator it(root, ec);
  for (const std::filesystem::directory_iterator end; !ec && it != end;
       it.increment(ec)) {
    const auto& path = it->path();
    std::error_code file_ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, file_ec)) {
      continue;
    }
    const auto name = path.filename().string();
    (name.starts_with(kSidecarPrefix) ? listing->sidecars : listing->texts)
        .push_back(path);
  }
  if (ec) {
    return false;
  }
  std::ranges::sort(listing->texts);
  std::ranges::sort(listing->sidecars);
  return true;
}

// Lower-case ASCII letters and digits of `text`, in order.
std::string Normalized(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (const char c : text) {
    if (c >= 'A' && c <= 'Z') {
      out.push_back(static_cast<char>(c - 'A' + 'a'));
    } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
      out.push_back(c);
    }
  }
  return out;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

}  // namespace

bool IsMedGemmaText(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      kTargetArchitecture) {
    return false;
  }
  const auto name = reader.GetMetadataString("general.name");
  if (!name.has_value() ||
      Normalized(*name).find(kNameKey) == std::string::npos) {
    return false;
  }
  return reader.GetMetadataUint32("general.file_type") == kBf16FileType;
}

bool ProbeMedGemmaDir(std::string_view model_root) {
  try {
    Listing listing;
    if (!List(std::filesystem::path(model_root), &listing) ||
        listing.texts.size() != 1) {
      return false;
    }
    std::string error;
    const auto reader =
        core::GgufReader::OpenFile(listing.texts.front(), &error);
    return reader != nullptr && IsMedGemmaText(*reader);
  } catch (...) {
    return false;
  }
}

bool ResolveModelDirectory(const std::filesystem::path& root,
                           ModelDirectory* files, std::string* error) {
  Listing listing;
  if (!List(root, &listing)) {
    SetError(error, "MedGemma model directory '" + root.string() +
                        "' is not a readable directory");
    return false;
  }
  if (listing.texts.size() != 1) {
    SetError(error, "MedGemma model directory '" + root.string() +
                        "' must hold exactly one text GGUF (found " +
                        std::to_string(listing.texts.size()) + ")");
    return false;
  }
  files->text = listing.texts.front();
  files->sidecar.clear();
  files->sidecar_count = listing.sidecars.size();
  if (listing.sidecars.size() == 1) {
    files->sidecar = listing.sidecars.front();
  }
  return true;
}

bool ResolveRunnerOptions(const ext::TextRunnerOptions& given,
                          ext::TextRunnerOptions* resolved,
                          std::string* error) {
  try {
    *resolved = given;
    std::error_code ec;
    if (given.reader != nullptr ||
        !std::filesystem::is_directory(given.model_path, ec)) {
      return true;
    }
    ModelDirectory files;
    if (!ResolveModelDirectory(given.model_path, &files, error)) {
      return false;
    }
    if (given.vision_model_path.empty() && files.sidecar_count > 1) {
      SetError(error, "MedGemma model directory '" + given.model_path +
                          "' holds " + std::to_string(files.sidecar_count) +
                          " mmproj-*.gguf vision sidecars; name one with "
                          "--mmproj");
      return false;
    }
    std::string open_error;
    std::shared_ptr<const core::GgufReader> reader =
        core::GgufReader::OpenFile(files.text, &open_error);
    if (reader == nullptr) {
      SetError(error, "Failed to open MedGemma GGUF '" + files.text.string() +
                          "': " + open_error);
      return false;
    }
    if (!IsMedGemmaText(*reader)) {
      SetError(error, "'" + files.text.string() +
                          "' is not a MedGemma 2 26B-A4B BF16 GGUF");
      return false;
    }
    resolved->model_path = files.text.string();
    resolved->reader = std::move(reader);
    if (given.vision_model_path.empty()) {
      resolved->vision_model_path = files.sidecar.string();
    }
    return true;
  } catch (const std::exception& e) {
    SetError(error, std::string("MedGemma model directory: ") + e.what());
    return false;
  }
}

}  // namespace gufo::models::medgemma
