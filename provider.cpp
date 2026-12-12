#include <gufo/ext/generated/medgemma_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

#include "model_dir.hpp"
#include "runner.hpp"

namespace gufo::models::medgemma {
namespace {

// A MedGemma model directory resolves to its text GGUF and vision sidecar;
// the vendored Gemma 4 runner then loads them unchanged.
std::shared_ptr<ext::TextModelRunner> CreateMedGemmaRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  ext::TextRunnerOptions resolved;
  if (!ResolveRunnerOptions(options, &resolved, error)) {
    return nullptr;
  }
  return CreateGemma4TextRunner(resolved, error);
}

}  // namespace
}  // namespace gufo::models::medgemma

// The provider claims model directories only (`probe`), never a GGUF path
// (`probe_gguf`), so it does not compete with Gemma 4 for any file. A
// directory always runs through the runner, so the prompt, chat and bench
// drivers are not registered. Sampling defaults come from the runner.
void medgemma_provider_register(gufo::ext::Registry& registry) {
  namespace mg = gufo::models::medgemma;
  registry.AddProvider(
      gufo::ext::generated::extension_medgemma::kProvider_medgemma2);
  registry.AddTextProvider({
      .id = "medgemma2",
      .probe = &mg::ProbeMedGemmaDir,
      .probe_gguf = nullptr,
      .create = &mg::CreateMedGemmaRunner,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = nullptr,
  });
}
