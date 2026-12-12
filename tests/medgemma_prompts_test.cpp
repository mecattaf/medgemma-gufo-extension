// MedGemma 2 26B-A4B's frozen evaluation prompts
// (docs/models/medgemma-2-26b-a4b/eval/prompts.json: E1, E2, E3) rendered by
// this engine's ChatTemplate must equal their rendering by Google's official
// chat_template.jinja at 7b3cfd24 (SHA-256 ae53464b, the template the GGUF
// files embed). tools/medgemma_prompt_cases.py wrote the cases and the
// digests of the official renderings; the template text is not stored here.
#include <cstdint>
#include <gufo/ext/sha256.hpp>
#include <span>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "tests/check.hpp"
#include "tests/template_cases.hpp"

namespace g4 = gufo::models::medgemma;
using medgemma_test::Require;

namespace {

const std::string kDir = std::string(GUFO_MEDGEMMA_FIXTURES) + "/medgemma-2-26b-a4b";

std::string Sha256(const std::string& text) {
  return gufo::crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
}

void CheckRenders() {
  const auto renders = medgemma_test::ReadJson(kDir + "/eval_prompt_renders.json");
  Require(renders.member_str("template_sha256") ==
              g4::ChatTemplate::GoogleTemplateSha256(),
          "renders were made with another template");
  const auto* expected = renders.find("cases");
  const auto cases =
      medgemma_test::LoadTemplateCases(kDir + "/eval_prompt_cases.json");
  Require(cases.size() == expected->size() && cases.size() >= 20,
          "case/render count");
  for (const auto& c : cases) {
    std::string error;
    std::vector<std::size_t> images;
    const auto rendered = g4::ChatTemplate::Render(c.messages, c.tools,
                                                   c.options, &error, &images);
    Require(rendered.has_value(), c.name + ": " + error);
    std::size_t expected_images = 0;
    for (const auto& message : c.messages) {
      expected_images += message.images.size();
    }
    Require(images.size() == expected_images, c.name + ": image count");
    const auto* want = expected->find(c.name);
    Require(want != nullptr, c.name + ": no official rendering");
    Require(rendered->text.size() == want->member_size("rendered_bytes") &&
                Sha256(rendered->text) == want->member_str("rendered_sha256"),
            c.name + ": rendering differs from the official template");
  }
}

}  // namespace

int main() { return medgemma_test::Run(CheckRenders); }
