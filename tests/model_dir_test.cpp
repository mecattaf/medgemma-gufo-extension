// The medgemma2 provider claims only a directory holding one MedGemma 2
// 26B-A4B BF16 or Q8_0 text GGUF (mmproj-*.gguf sidecars are not counted),
// and resolves it to the text GGUF and its sidecar for the vendored runner.
// The Q8_0 file reports its own model id. A sidecar found in the directory
// that the vision loader rejects fails resolution with the remedy (the BF16
// sidecar). Header-only GGUFs built in memory; no weights. With
// GUFO_MEDGEMMA_MODEL naming the BF16 or Q8_0 GGUF of a real model
// directory, that directory is checked too (headers only), and so is each
// vision sidecar beside the file the GGUF resolves to.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <random>
#include <string>
#include <system_error>
#include <utility>

#include "model_dir.hpp"
#include "tests/check.hpp"
#include "tests/gguf_builder.hpp"

namespace fs = std::filesystem;
namespace mg = gufo::models::medgemma;
using medgemma_test::GgufImage;
using medgemma_test::Metadata;
using medgemma_test::Require;

namespace {

// llama.cpp's LLAMA_FTYPE_MOSTLY_* values.
constexpr std::uint32_t kBf16 = 32;
constexpr std::uint32_t kQ8_0 = 7;
constexpr std::uint32_t kQ4_K_M = 15;
constexpr std::uint32_t kQ6_K = 18;
constexpr const char* kName = "medgemma-2-26B-A4B-it";
constexpr const char* kText = "medgemma-2-26B-A4B-it-BF16.gguf";
constexpr const char* kTextQ8_0 = "medgemma-2-26B-A4B-it-Q8_0.gguf";
constexpr const char* kSidecar = "mmproj-medgemma-2-26B-A4B-it-BF16.gguf";
constexpr const char* kSidecarQ8_0 = "mmproj-medgemma-2-26B-A4B-it-Q8_0.gguf";
/// The text width of the 26B-A4B (`gemma4.embedding_length`).
constexpr std::uint32_t kWidth = 2816;

Metadata TextHeader(std::string name = "medgemma-2-26B-A4B-it",
                    std::uint32_t file_type = kBf16,
                    std::string architecture = "gemma4") {
  return {{"general.architecture", std::move(architecture)},
          {"general.name", std::move(name)},
          {"general.file_type", file_type}};
}

// A text header that also carries the model width, so a sidecar found in
// its directory is checked by the vision loader.
Metadata WideTextHeader(std::uint32_t file_type = kQ8_0) {
  auto metadata = TextHeader(kName, file_type);
  metadata["gemma4.embedding_length"] = kWidth;
  return metadata;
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

  // ggml-org's Q8_0 text file (general.file_type 7) with the BF16 sidecar.
  const auto q8 = scratch.Dir("accept-q8_0");
  Write(q8 / kTextQ8_0, TextHeader(kName, kQ8_0));
  Write(q8 / kSidecar, SidecarHeader());
  Require(Probe(q8), "accepts a MedGemma 2 Q8_0 directory");
  Require(mg::ResolveModelDirectory(q8, &files, &error), "resolves: " + error);
  Require(files.text == q8 / kTextQ8_0 && files.sidecar == q8 / kSidecar,
          "resolved Q8_0 text GGUF and sidecar");
  gufo::ext::TextRunnerOptions resolved;
  Require(mg::ResolveRunnerOptions(Options(q8.string()), &resolved, &error),
          "Q8_0 directory resolves: " + error);
  Require(resolved.model_path == (q8 / kTextQ8_0).string() &&
              resolved.reader != nullptr &&
              mg::IsMedGemmaText(*resolved.reader) &&
              resolved.vision_model_path == (q8 / kSidecar).string(),
          "Q8_0 runner options");
  Require(mg::ServedModelId(*resolved.reader) ==
              std::string(kName) + "-Q8_0",
          "the resolved Q8_0 file reports the Q8_0 id");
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

  // Quantizations other than Q8_0 are not claimed (not measured).
  for (const auto& [file_type, file] :
       {std::pair{kQ4_K_M, "medgemma-2-26B-A4B-it-Q4_K_M.gguf"},
        std::pair{kQ6_K, "medgemma-2-26B-A4B-it-Q6_K.gguf"}}) {
    const auto quant = scratch.Dir("file-type-" + std::to_string(file_type));
    Write(quant / file, TextHeader(kName, file_type));
    Write(quant / kSidecar, SidecarHeader());
    Require(!Probe(quant),
            "rejects general.file_type " + std::to_string(file_type));
    gufo::ext::TextRunnerOptions resolved;
    std::string error;
    const std::string expected =
        "is not a MedGemma 2 26B-A4B BF16 or Q8_0 GGUF (general.file_type " +
        std::to_string(file_type) + ")";
    Require(!mg::ResolveRunnerOptions(Options(quant.string()), &resolved,
                                      &error) &&
                error.find(expected) != std::string::npos,
            "file type " + std::to_string(file_type) +
                " does not resolve: " + error);
  }

  const auto no_type = scratch.Dir("no-file-type");
  Write(no_type / kText,
        Metadata{{"general.architecture", std::string("gemma4")},
                 {"general.name", std::string(kName)}});
  Require(!Probe(no_type), "rejects a header without general.file_type");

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

// The id a loaded file reports: general.name for BF16 (as in 0.1.0) and for
// files this provider does not claim, general.name + "-Q8_0" for Q8_0.
void CheckServedModelId() {
  const auto id = [](const Metadata& metadata) {
    const GgufImage image(metadata);
    Require(image.reader() != nullptr, "builder: " + image.error());
    return mg::ServedModelId(*image.reader());
  };
  Require(id(TextHeader(kName, kBf16)) == kName, "BF16 id is general.name");
  Require(id(TextHeader(kName, kQ8_0)) == std::string(kName) + "-Q8_0",
          "Q8_0 id is general.name-Q8_0");
  Require(id(TextHeader("Medgemma 2 26B A4B It", kQ8_0)) ==
              "Medgemma 2 26B A4B It-Q8_0",
          "the Q8_0 suffix follows any general.name");
  Require(id(TextHeader(kName, kQ6_K)) == kName,
          "other file types keep general.name");
  Require(id(Metadata{{"general.architecture", std::string("gemma4")},
                      {"general.file_type", kQ8_0}})
              .empty(),
          "no general.name, no id");
}

// A sidecar found in the directory is checked by the vision loader before
// the text model loads; when rejected, the error names the BF16 sidecar.
void CheckSidecarRemedy(const Scratch& scratch) {
  const auto remedy = [](const std::string& error, const std::string& file) {
    return error.find(mg::kBf16SidecarName) != std::string::npos &&
           error.find("both text files") != std::string::npos &&
           error.find(file) != std::string::npos;
  };
  gufo::ext::TextRunnerOptions resolved;
  std::string error;

  // Not a gemma4v projector (the stand-in for ggml-org's Q8_0 sidecar,
  // whose quantized projections the loader rejects; medgemma.medgemma_header
  // checks that rejection on the recorded header).
  const auto dir = scratch.Dir("remedy");
  Write(dir / kTextQ8_0, WideTextHeader());
  Write(dir / kSidecarQ8_0, SidecarHeader());
  Require(Probe(dir), "the directory is still claimed");
  Require(!mg::ResolveRunnerOptions(Options(dir.string()), &resolved,
                                    &error) &&
              remedy(error, kSidecarQ8_0) &&
              error.find("Gemma 4 vision sidecar: not a gemma4v projector") !=
                  std::string::npos,
          "a rejected sidecar names the remedy and the loader's reason: " +
              error);

  // The BF16 text file gets the same message.
  const auto bf16 = scratch.Dir("remedy-bf16");
  Write(bf16 / kText, WideTextHeader(kBf16));
  Write(bf16 / kSidecarQ8_0, SidecarHeader());
  error.clear();
  Require(!mg::ResolveRunnerOptions(Options(bf16.string()), &resolved,
                                    &error) &&
              remedy(error, kSidecarQ8_0),
          "BF16 text with a rejected sidecar: " + error);

  // A sidecar that is not a GGUF at all.
  const auto garbage = scratch.Dir("remedy-garbage");
  Write(garbage / kTextQ8_0, WideTextHeader());
  WriteText(garbage / kSidecar, "not a GGUF");
  error.clear();
  Require(!mg::ResolveRunnerOptions(Options(garbage.string()), &resolved,
                                    &error) &&
              remedy(error, kSidecar),
          "an unreadable sidecar names the remedy: " + error);

  // A sidecar the caller names is left to the runner, as in 0.1.0.
  auto named = Options(dir.string());
  named.vision_model_path = (dir / kSidecarQ8_0).string();
  error.clear();
  Require(mg::ResolveRunnerOptions(named, &resolved, &error) &&
              resolved.vision_model_path == named.vision_model_path,
          "a named sidecar is not checked here: " + error);

  // Without a sidecar there is nothing to check.
  const auto bare = scratch.Dir("remedy-bare");
  Write(bare / kTextQ8_0, WideTextHeader());
  Require(mg::ResolveRunnerOptions(Options(bare.string()), &resolved, &error) &&
              resolved.vision_model_path.empty(),
          "no sidecar resolves: " + error);
}

// Each vision sidecar beside the file `text` resolves to (ggml-org's layout
// holds the BF16 or the Q8_0 one) is paired with it in a scratch directory:
// the BF16 sidecar is accepted, the Q8_0 one rejected with the remedy.
void CheckRealSidecars(const Scratch& scratch, const fs::path& text) {
  const auto source = fs::canonical(text).parent_path();
  std::error_code ec;
  for (const auto& entry : fs::directory_iterator(source, ec)) {
    const auto name = entry.path().filename().string();
    if (!name.starts_with("mmproj-") || entry.path().extension() != ".gguf") {
      continue;
    }
    const auto pair = scratch.Dir("real-" + name);
    fs::create_symlink(fs::canonical(text), pair / text.filename());
    fs::create_symlink(fs::canonical(entry.path()), pair / name);
    gufo::ext::TextRunnerOptions resolved;
    std::string error;
    const bool accepted =
        mg::ResolveRunnerOptions(Options(pair.string()), &resolved, &error);
    std::cout << "sidecar " << name << ": "
              << (accepted ? std::string("accepted") : "rejected: " + error)
              << '\n';
    if (name.find("Q8_0") != std::string::npos) {
      Require(!accepted && error.find(mg::kBf16SidecarName) !=
                               std::string::npos,
              "the Q8_0 sidecar is rejected with the remedy");
    }
    if (name == mg::kBf16SidecarName) {
      Require(accepted, "the BF16 sidecar is accepted: " + error);
    }
  }
  Require(!ec, "list " + source.string());
}

// The directory holding a real MedGemma 2 BF16 or Q8_0 GGUF (and, in
// ggml-org's layout, its sidecar and non-GGUF files) is claimed and resolves
// to it.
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
  std::string id;
  if (resolved.reader != nullptr) {
    id = mg::ServedModelId(*resolved.reader);
    const bool q8 =
        resolved.reader->GetMetadataUint32("general.file_type") == kQ8_0;
    Require(!id.empty() && id.ends_with("-Q8_0") == q8,
            "served model id " + id);
  }
  std::cout << "model directory " << dir.string() << ": text "
            << files.text.filename().string() << ", sidecar "
            << (files.sidecar.empty() ? std::string("none")
                                      : files.sidecar.filename().string())
            << ", served id " << (id.empty() ? std::string("n/a") : id)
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
    CheckServedModelId();
    CheckSidecarRemedy(scratch);
    if (const char* model = std::getenv("GUFO_MEDGEMMA_MODEL");
        model != nullptr && *model != '\0') {
      CheckModelDirectory(model);
      CheckRealSidecars(scratch, model);
    }
  });
}
