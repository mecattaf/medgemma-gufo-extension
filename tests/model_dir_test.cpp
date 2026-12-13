// The medgemma2 provider claims only a directory holding one MedGemma 2
// 26B-A4B BF16 text GGUF (mmproj-*.gguf sidecars are not counted), and
// resolves it to the text GGUF and its sidecar for the vendored runner.
// Header-only GGUFs built in memory; no weights. With GUFO_MEDGEMMA_MODEL
// naming the BF16 GGUF of a real model directory, that directory is checked
// too (headers only).

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <random>
#include <string>
#include <system_error>

#include "model_dir.hpp"
#include "tests/check.hpp"
#include "tests/gguf_builder.hpp"

namespace fs = std::filesystem;
namespace mg = gufo::models::medgemma;
using medgemma_test::GgufImage;
using medgemma_test::Metadata;
using medgemma_test::Require;

namespace {

constexpr std::uint32_t kBf16 = 32;
constexpr std::uint32_t kQ8_0 = 7;
constexpr const char* kText = "medgemma-2-26B-A4B-it-BF16.gguf";
constexpr const char* kSidecar = "mmproj-medgemma-2-26B-A4B-it-BF16.gguf";

Metadata TextHeader(std::string name = "medgemma-2-26B-A4B-it",
                    std::uint32_t file_type = kBf16,
                    std::string architecture = "gemma4") {
  return {{"general.architecture", std::move(architecture)},
          {"general.name", std::move(name)},
          {"general.file_type", file_type}};
}

Metadata SidecarHeader() {
  return {{"general.architecture", std::string("clip")},
          {"general.name", std::string("medgemma-2-26B-A4B-it")},
          {"general.file_type", kBf16}};
}

void Write(const fs::path& path, const Metadata& metadata) {
  const GgufImage image(metadata);
  Require(image.reader() != nullptr, "builder: " + image.error());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(image.bytes().data()),
            static_cast<std::streamsize>(image.bytes().size()));
  Require(static_cast<bool>(out), "write " + path.string());
}

void WriteText(const fs::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
  Require(static_cast<bool>(out), "write " + path.string());
}

// A fresh directory under the temporary directory (TMPDIR), removed on
// destruction.
class Scratch {
public:
  Scratch() {
    std::random_device random;
    root_ = fs::temp_directory_path() /
            ("medgemma_model_dir_" + std::to_string(random()) + "_" +
             std::to_string(random()));
    fs::create_directories(root_);
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(root_, ec);
  }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;

  // A new empty directory inside the scratch root.
  fs::path Dir(const std::string& name) const {
    const auto path = root_ / name;
    fs::create_directories(path);
    return path;
  }

private:
  fs::path root_;
};

gufo::ext::TextRunnerOptions Options(const std::string& model_path) {
  gufo::ext::TextRunnerOptions options;
  options.model_path = model_path;
  return options;
}

bool Probe(const fs::path& path) {
  return mg::ProbeMedGemmaDir(path.string());
}

void CheckAccepts(const Scratch& scratch) {
  // ggml-org's layout: the text GGUF, its sidecar and non-GGUF files.
  const auto dir = scratch.Dir("accept");
  Write(dir / kText, TextHeader());
  Write(dir / kSidecar, SidecarHeader());
  WriteText(dir / "README.md", "notes\n");
  WriteText(dir / "convert.log", "log\n");
  Require(Probe(dir), "accepts a MedGemma 2 BF16 directory");

  mg::ModelDirectory files;
  std::string error;
  Require(mg::ResolveModelDirectory(dir, &files, &error), "resolves: " + error);
  Require(files.text == dir / kText, "resolved text GGUF");
  Require(files.sidecar == dir / kSidecar && files.sidecar_count == 1,
          "resolved sidecar");

  // Without its sidecar the directory is still a text model.
  const auto bare = scratch.Dir("no-sidecar");
  Write(bare / kText, TextHeader());
  Require(Probe(bare), "accepts a directory without a sidecar");
  Require(mg::ResolveModelDirectory(bare, &files, &error) &&
              files.sidecar.empty() && files.sidecar_count == 0,
          "no sidecar resolved");

  // A conversion of Google's files names the model with other separators.
  const auto converted = scratch.Dir("converted");
  Write(converted / "model-bf16.gguf", TextHeader("Medgemma 2 26B A4B It"));
  Require(Probe(converted), "accepts general.name 'Medgemma 2 26B A4B It'");

  // A symbolic link to the text GGUF counts as the file (snapshot layouts).
  const auto linked = scratch.Dir("linked");
  fs::create_symlink(dir / kText, linked / kText);
  Require(Probe(linked), "accepts a symbolic link to the text GGUF");
}

void CheckRejects(const Scratch& scratch) {
  const auto good = scratch.Dir("good");
  Write(good / kText, TextHeader());
  Require(!Probe(good / kText), "rejects a bare GGUF path");
  Require(!Probe(scratch.Dir("missing") / "absent"), "rejects a missing path");
  Require(!Probe(scratch.Dir("empty")), "rejects an empty directory");

  const auto gemma = scratch.Dir("gemma4");
  Write(gemma / "gemma-4-26B-A4B-it-BF16.gguf",
        TextHeader("Gemma-4-26B-A4B-It"));
  Require(!Probe(gemma), "rejects a Gemma 4 general.name");

  const auto q8 = scratch.Dir("q8_0");
  Write(q8 / "medgemma-2-26B-A4B-it-Q8_0.gguf",
        TextHeader("medgemma-2-26B-A4B-it", kQ8_0));
  Require(!Probe(q8), "rejects a non-BF16 file type");

  const auto other_size = scratch.Dir("other-size");
  Write(other_size / "medgemma-1.5-4b-it-BF16.gguf",
        TextHeader("medgemma-1.5-4b-it"));
  Require(!Probe(other_size), "rejects another MedGemma model");

  const auto arch = scratch.Dir("arch");
  Write(arch / kText, TextHeader("medgemma-2-26B-A4B-it", kBf16, "gemma3"));
  Require(!Probe(arch), "rejects another architecture");

  const auto two = scratch.Dir("two-text");
  Write(two / kText, TextHeader());
  Write(two / "medgemma-2-26B-A4B-it-BF16-copy.gguf", TextHeader());
  Require(!Probe(two), "rejects two text GGUFs");
  mg::ModelDirectory files;
  std::string error;
  Require(!mg::ResolveModelDirectory(two, &files, &error) && !error.empty(),
          "two text GGUFs do not resolve");

  const auto only_sidecar = scratch.Dir("only-sidecar");
  Write(only_sidecar / kSidecar, SidecarHeader());
  Require(!Probe(only_sidecar), "rejects a directory with only a sidecar");

  const auto garbage = scratch.Dir("garbage");
  WriteText(garbage / kText, "not a GGUF");
  Require(!Probe(garbage), "rejects a file that is not a GGUF");
}

void CheckSidecarsAreNotCounted(const Scratch& scratch) {
  const auto dir = scratch.Dir("two-sidecars");
  Write(dir / kText, TextHeader());
  Write(dir / kSidecar, SidecarHeader());
  Write(dir / "mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf", SidecarHeader());
  Require(Probe(dir), "mmproj-*.gguf files are not counted");

  mg::ModelDirectory files;
  std::string error;
  Require(mg::ResolveModelDirectory(dir, &files, &error), "resolves: " + error);
  Require(files.sidecar.empty() && files.sidecar_count == 2,
          "two sidecars leave the choice to the caller");

  gufo::ext::TextRunnerOptions given = Options(dir.string());
  gufo::ext::TextRunnerOptions resolved;
  error.clear();
  Require(!mg::ResolveRunnerOptions(given, &resolved, &error) &&
              error.find("--mmproj") != std::string::npos,
          "an unnamed sidecar among two is an error");
  given.vision_model_path = (dir / kSidecar).string();
  Require(mg::ResolveRunnerOptions(given, &resolved, &error),
          "a named sidecar resolves: " + error);
  Require(resolved.vision_model_path == given.vision_model_path &&
              resolved.model_path == (dir / kText).string(),
          "the caller's sidecar is kept");
}

void CheckRunnerOptions(const Scratch& scratch) {
  const auto dir = scratch.Dir("runner");
  Write(dir / kText, TextHeader());
  Write(dir / kSidecar, SidecarHeader());

  gufo::ext::TextRunnerOptions given = Options(dir.string());
  given.max_context = 4096;
  given.session_count = 2;
  gufo::ext::TextRunnerOptions resolved;
  std::string error;
  Require(mg::ResolveRunnerOptions(given, &resolved, &error),
          "directory resolves: " + error);
  Require(resolved.model_path == (dir / kText).string(),
          "model_path is the text GGUF");
  Require(resolved.reader != nullptr &&
              mg::IsMedGemmaText(*resolved.reader),
          "reader is the opened text GGUF");
  Require(resolved.vision_model_path == (dir / kSidecar).string(),
          "vision_model_path is the directory's sidecar");
  Require(resolved.max_context == 4096 && resolved.session_count == 2,
          "other options are copied");

  // An explicit sidecar wins.
  given.vision_model_path = "/elsewhere/mmproj-BF16.gguf";
  Require(mg::ResolveRunnerOptions(given, &resolved, &error) &&
              resolved.vision_model_path == given.vision_model_path,
          "explicit sidecar kept");

  // A file path (or a caller that already opened a reader) passes unchanged.
  const gufo::ext::TextRunnerOptions file = Options((dir / kText).string());
  Require(mg::ResolveRunnerOptions(file, &resolved, &error) &&
              resolved.model_path == file.model_path &&
              resolved.reader == nullptr && resolved.vision_model_path.empty(),
          "a file path passes unchanged");

  // The directory glue checks the header again before the runner loads it.
  const auto gemma = scratch.Dir("runner-gemma4");
  Write(gemma / "gemma-4-26B-A4B-it-BF16.gguf",
        TextHeader("Gemma-4-26B-A4B-It"));
  const gufo::ext::TextRunnerOptions wrong = Options(gemma.string());
  error.clear();
  Require(!mg::ResolveRunnerOptions(wrong, &resolved, &error) &&
              error.find("not a MedGemma") != std::string::npos,
          "a Gemma 4 directory does not resolve");

  const gufo::ext::TextRunnerOptions empty =
      Options(scratch.Dir("runner-empty").string());
  error.clear();
  Require(!mg::ResolveRunnerOptions(empty, &resolved, &error) &&
              !error.empty(),
          "an empty directory does not resolve");
}

// The directory holding a real MedGemma 2 BF16 GGUF (and, in ggml-org's
// layout, its sidecar and non-GGUF files) is claimed and resolves to it.
void CheckModelDirectory(const fs::path& model) {
  const auto dir = model.parent_path();
  Require(Probe(dir), "claims " + dir.string());
  Require(!Probe(model), "does not claim the GGUF path itself");
  mg::ModelDirectory files;
  std::string error;
  Require(mg::ResolveModelDirectory(dir, &files, &error), "resolves: " + error);
  Require(fs::equivalent(files.text, model), "resolves to the model file");
  const auto given = Options(dir.string());
  gufo::ext::TextRunnerOptions resolved;
  Require(files.sidecar_count > 1 ||
              mg::ResolveRunnerOptions(given, &resolved, &error),
          "runner options resolve: " + error);
  std::cout << "model directory " << dir.string() << ": text "
            << files.text.filename().string() << ", sidecar "
            << (files.sidecar.empty() ? std::string("none")
                                      : files.sidecar.filename().string())
            << '\n';
}

}  // namespace

int main() {
  return medgemma_test::Run([] {
    const Scratch scratch;
    CheckAccepts(scratch);
    CheckRejects(scratch);
    CheckSidecarsAreNotCounted(scratch);
    CheckRunnerOptions(scratch);
    if (const char* model = std::getenv("GUFO_MEDGEMMA_MODEL");
        model != nullptr && *model != '\0') {
      CheckModelDirectory(model);
    }
  });
}
