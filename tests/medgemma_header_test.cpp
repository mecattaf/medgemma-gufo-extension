// MedGemma 2 26B-A4B (google/medgemma-2-26B-A4B-it), a post-trained Gemma 4
// 26B-A4B, through this engine's loader without its weights.
//
// tests/fixtures/medgemma-2-26b-a4b holds the GGUF headers of ggml-org's
// conversions (BF16, Q8_0, Q6_K, Q4_K_M and both vision sidecars), recorded
// with tools/gguf_header_table.py, and Unsloth's Gemma 4 26B-A4B UD-Q4_K_XL
// header as the control this engine is known to run. Each header is rebuilt
// with its recorded metadata (the tokenizer tables and the chat template are
// recorded by digest and left out) and its tensor table at the recorded
// offsets, in front of an unbacked, zero-filled data section of the
// published file size. Config, ModelWeights::Bind and the vision sidecar
// check therefore see the real dimensions, formats and file extents. Bind
// reads only rope_freqs and the layer output scales from the payload; those
// carry synthetic values.
//
// Linux only (an unbacked anonymous mapping of the file size, up to 47 GiB of
// address space and a few pages of memory); elsewhere the test skips (77). It
// also skips where the host refuses that reservation (vm.overcommit_memory=2,
// an address-space limit, some containers): a limit of the environment, not
// a finding about the engine.
#include <cstdint>
#include <cstring>
#include <fstream>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "config.hpp"
#include "probe.hpp"
#include "tests/check.hpp"
#include "text_contract.hpp"
#include "vision/weights.hpp"
#include "weights.hpp"

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace g4 = gufo::models::medgemma;
using medgemma_test::Require;
using gufo::core::GgmlType;
using gufo::json::Value;

namespace {

const std::string kFixtures =
    std::string(GUFO_MEDGEMMA_FIXTURES) + "/medgemma-2-26b-a4b/";

/// Google's canonical Gemma 4 chat template (2026-07-09), which ggml-org's
/// conversion embeds; Gemma 4 26B-A4B-it ships the same bytes.
constexpr std::string_view kGoogleTemplateSha256 =
    g4::ChatTemplate::GoogleTemplateSha256();

Value ReadJson(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  Require(input.good(), "cannot open " + path);
  std::stringstream buffer;
  buffer << input.rdbuf();
  return gufo::json::parse(buffer.str());
}

GgmlType TypeOf(const std::string& name) {
  static const std::map<std::string, GgmlType> kTypes = {
      {"F32", GgmlType::kF32},   {"F16", GgmlType::kF16},
      {"BF16", GgmlType::kBF16}, {"Q8_0", GgmlType::kQ8_0},
      {"Q4_0", GgmlType::kQ4_0}, {"Q4_1", GgmlType::kQ4_1},
      {"Q5_0", GgmlType::kQ5_0}, {"Q5_1", GgmlType::kQ5_1},
      {"Q4_K", GgmlType::kQ4_K}, {"Q5_K", GgmlType::kQ5_K},
      {"Q6_K", GgmlType::kQ6_K}};
  const auto it = kTypes.find(name);
  Require(it != kTypes.end(), "fixture tensor type " + name);
  return it->second;
}

/// A recorded GGUF header in front of an unbacked data section.
class HeaderImage {
public:
  explicit HeaderImage(const Value& table) {
    Build(table);
#if defined(__linux__)
    const std::uint64_t data_start = table.member_size("data_start");
    const std::uint64_t file_bytes =
        table.find("source")->member_size("file_bytes");
    Require(file_bytes > data_start, "fixture file size");
    size_ = header_.size() + (file_bytes - data_start);
    void* base = mmap(nullptr, size_, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (base == MAP_FAILED) {
      throw std::runtime_error("cannot reserve " + std::to_string(size_) +
                               " bytes of address space");
    }
    base_ = static_cast<std::uint8_t*>(base);
    std::memcpy(base_, header_.data(), header_.size());
    FillPayloads(table);
    std::string error;
    reader_ = gufo::core::GgufReader::OpenMemory(base_, size_, &error);
    Require(reader_ != nullptr, "rebuilt header rejected: " + error);
#endif
  }
  ~HeaderImage() {
#if defined(__linux__)
    reader_.reset();
    if (base_ != nullptr) {
      munmap(base_, size_);
    }
#endif
  }
  HeaderImage(const HeaderImage&) = delete;
  HeaderImage& operator=(const HeaderImage&) = delete;

  [[nodiscard]] const gufo::core::GgufReader& reader() const {
    return *reader_;
  }

private:
  template<class T>
  void Pod(T value) {
    const auto at = header_.size();
    header_.resize(at + sizeof(value));
    std::memcpy(header_.data() + at, &value, sizeof(value));
  }
  void Text(const std::string& text) {
    Pod(std::uint64_t{text.size()});
    header_.insert(header_.end(), text.begin(), text.end());
  }

  static std::uint32_t TagOf(const std::string& type) {
    static const std::map<std::string, std::uint32_t> kTags = {
        {"u8", 0},   {"i8", 1},   {"u16", 2},  {"i16", 3}, {"u32", 4},
        {"i32", 5},  {"f32", 6},  {"bool", 7}, {"str", 8}, {"array", 9},
        {"u64", 10}, {"i64", 11}, {"f64", 12}};
    const auto it = kTags.find(type);
    Require(it != kTags.end(), "fixture metadata type " + type);
    return it->second;
  }

  void Scalar(std::uint32_t tag, const Value& v) {
    switch (tag) {
      case 0:
        Pod(static_cast<std::uint8_t>(v.as_double()));
        break;
      case 1:
        Pod(static_cast<std::int8_t>(v.as_double()));
        break;
      case 2:
        Pod(static_cast<std::uint16_t>(v.as_double()));
        break;
      case 3:
        Pod(static_cast<std::int16_t>(v.as_double()));
        break;
      case 4:
        Pod(static_cast<std::uint32_t>(v.as_double()));
        break;
      case 5:
        Pod(static_cast<std::int32_t>(v.as_double()));
        break;
      case 6:
        Pod(static_cast<float>(v.as_double()));
        break;
      case 7:
        Pod(static_cast<std::uint8_t>(v.as_bool() ? 1 : 0));
        break;
      case 8:
        Text(v.str());
        break;
      case 10:
        Pod(static_cast<std::uint64_t>(v.as_double()));
        break;
      case 11:
        Pod(static_cast<std::int64_t>(v.as_double()));
        break;
      case 12:
        Pod(v.as_double());
        break;
      default:
        throw std::runtime_error("unsupported fixture value");
    }
  }

  void Build(const Value& table) {
    // Entries recorded by digest only (tokenizer tables, chat template)
    // have no "value" and are left out.
    std::vector<const Value::Member*> kept;
    for (const auto& member : table.find("metadata")->members()) {
      if (member.second.contains("value")) {
        kept.push_back(&member);
      }
    }
    const auto& tensors = table.find("tensors")->items();
    Pod(std::uint32_t{0x46554747});
    Pod(std::uint32_t{3});
    Pod(std::uint64_t{tensors.size()});
    Pod(std::uint64_t{kept.size()});
    for (const auto* member : kept) {
      Text(member->first);
      const Value& entry = member->second;
      const std::uint32_t tag = TagOf(entry.member_str("type"));
      Pod(tag);
      if (tag == 9) {
        const std::uint32_t element = TagOf(entry.member_str("element"));
        const auto& items = entry.find("value")->items();
        Pod(element);
        Pod(std::uint64_t{items.size()});
        for (const auto& item : items) {
          Scalar(element, item);
        }
      } else {
        Scalar(tag, *entry.find("value"));
      }
    }
    for (const auto& tensor : tensors) {
      const auto& t = tensor.items();
      Text(t[0].str());
      Pod(static_cast<std::uint32_t>(t[1].size()));
      for (const auto& d : t[1].items()) {
        Pod(static_cast<std::uint64_t>(d.as_size()));
      }
      Pod(static_cast<std::uint32_t>(TypeOf(t[2].str())));
      Pod(static_cast<std::uint64_t>(t[3].as_size()));
    }
    const std::size_t alignment = table.member_size("alignment", 32);
    header_.resize((header_.size() + alignment - 1) / alignment * alignment);
  }

  /// The F32 payloads Bind reads: the rope divisors (the converter's
  /// proportional-rope pattern: 64 rotating pairs, the rest marked 1e30)
  /// and the layer output scales (synthetic 0.5).
  void FillPayloads(const Value& table) {
    for (const auto& tensor : table.find("tensors")->items()) {
      const auto& t = tensor.items();
      const std::string& name = t[0].str();
      if (t[2].str() != "F32") {
        continue;
      }
      float* data =
          reinterpret_cast<float*>(base_ + header_.size() + t[3].as_size());
      if (name == "rope_freqs.weight") {
        const std::size_t n = t[1].items()[0].as_size();
        for (std::size_t i = 0; i < n; ++i) {
          data[i] = i < 64 ? 1.0F : 1e30F;
        }
      } else if (name.ends_with(".layer_output_scale.weight")) {
        data[0] = 0.5F;
      }
    }
  }

  std::vector<std::uint8_t> header_;
  std::uint8_t* base_{nullptr};
  std::size_t size_{0};
  std::unique_ptr<gufo::core::GgufReader> reader_;
};

/// MedGemma 2 26B-A4B as Gemma 4 26B-A4B: Google's card says the base
/// architecture is unmodified.
void CheckConfig(const g4::Config& c, const std::string& what) {
  Require(c.num_layers == 30 && c.hidden_size == 2816 && c.ffn_size == 2112 &&
              c.num_heads == 16 && c.context_length == 262144,
          what + ": dimensions");
  Require(c.head_dim_global == 512 && c.head_dim_sliding == 256 &&
              c.rope_dim_global == 512 && c.rope_dim_sliding == 256,
          what + ": head dimensions");
  Require(c.rope_theta_global == 1000000.0F &&
              c.rope_theta_sliding == 10000.0F && c.rms_eps == 1e-6F,
          what + ": rope bases and norm epsilon");
  Require(c.sliding_window == 1024 && c.final_logit_softcap == 30.0F,
          what + ": window and softcap");
  Require(c.HasExperts() && c.num_experts == 128 && c.experts_used == 8 &&
              c.expert_ffn_size == 704,
          what + ": routed experts");
  Require(c.GlobalLayerCount() == 5, what + ": global layers");
  for (std::uint32_t l = 0; l < c.num_layers; ++l) {
    const bool global = (l + 1) % 6 == 0;
    Require(c.IsSliding(l) != global && c.kv_heads[l] == (global ? 2U : 8U) &&
                c.HeadDim(l) == (global ? 512U : 256U),
            what + ": layer " + std::to_string(l));
  }
}

struct Formats {
  const char* fixture;
  GgmlType dense;                  ///< attention and the dense MLP
  GgmlType gate_up;                ///< fused routed gate/up experts
  GgmlType down;                   ///< routed down experts
  GgmlType embd;                   ///< tied embedding and vocabulary head
  GgmlType last_gate_up{gate_up};  ///< layer 29, where Unsloth's UD mixes
  GgmlType last_down{down};        ///< keep more bits
};

/// Binds a text GGUF header and checks every tensor of the file is bound.
void CheckText(const Formats& f) {
  const Value table = ReadJson(kFixtures + f.fixture);
  const std::string what = f.fixture;
  HeaderImage image(table);
  const auto& reader = image.reader();
  Require(g4::ProbeGemma4Gguf(reader), what + ": probe");
  std::string error;
  const auto config = g4::Config::FromGguf(reader, &error);
  Require(config.has_value(), what + ": config rejected: " + error);
  CheckConfig(*config, what);
  const auto w = g4::ModelWeights::Bind(reader, &error);
  Require(w.has_value(), what + ": weights rejected: " + error);
  Require(w->vocab_size == 262144 && w->TiedOutput(),
          what + ": tied 262144-token head");
  Require(w->token_embd.type == f.embd, what + ": embedding format");

  std::set<std::string> bound = {"token_embd.weight", "rope_freqs.weight"};
  const auto add = [&](const g4::TensorRef& t) {
    if (!t.empty()) {
      bound.emplace(t.name);
    }
  };
  add(w->output_norm);
  for (std::uint32_t l = 0; l < w->layers.size(); ++l) {
    const auto& L = w->layers[l];
    const bool global = (l + 1) % 6 == 0;
    Require(L.attn_v.empty() == global, what + ": K as V on global layers");
    for (const auto* t : {&L.attn_q, &L.attn_k, &L.attn_v, &L.attn_output,
                          &L.ffn_gate, &L.ffn_up, &L.ffn_down}) {
      Require(t->empty() || t->type == f.dense,
              what + ": format of " + std::string(t->name));
    }
    const bool last = l + 1 == w->layers.size();
    Require(L.gate_up_exps.type == (last ? f.last_gate_up : f.gate_up) &&
                L.down_exps.type == (last ? f.last_down : f.down) &&
                L.gate_up_exps.experts == 128 && L.gate_up_exps.rows == 1408 &&
                L.down_exps.cols == 704,
            what + ": expert formats in layer " + std::to_string(l));
    Require(L.router.type == GgmlType::kF32 && L.output_scale == 0.5F,
            what + ": router and output scale in layer " + std::to_string(l));
    for (const auto* t :
         {&L.attn_norm,      &L.attn_q,          &L.attn_k,
          &L.attn_v,         &L.attn_q_norm,     &L.attn_k_norm,
          &L.attn_output,    &L.post_attn_norm,  &L.ffn_norm,
          &L.ffn_gate,       &L.ffn_up,          &L.ffn_down,
          &L.post_ffn_norm,  &L.router,          &L.router_scale,
          &L.pre_ffn_norm_2, &L.post_ffn_norm_1, &L.post_ffn_norm_2,
          &L.gate_up_exps,   &L.down_exps,       &L.down_exps_scale}) {
      add(*t);
    }
    bound.emplace("blk." + std::to_string(l) + ".layer_output_scale.weight");
  }
  Require(bound.size() == reader.GetTensorCount(),
          what + ": " + std::to_string(reader.GetTensorCount() - bound.size()) +
              " tensors of the file are not bound");

  // The extension's fixed sampling defaults equal the file's.
  const auto& meta = *table.find("metadata");
  const auto defaults = g4::ProbeSamplingDefaults(reader);
  Require(defaults.has_value(), what + ": sampling defaults");
  const auto& v = defaults->thinking_unspecified;
  Require(
      v.temperature ==
              static_cast<float>(
                  meta.find("general.sampling.temp")->member_double("value")) &&
          v.top_p == static_cast<float>(meta.find("general.sampling.top_p")
                                            ->member_double("value")) &&
          v.top_k ==
              static_cast<std::int32_t>(
                  meta.find("general.sampling.top_k")->member_double("value")),
      what + ": sampling defaults differ from general.sampling.*");
}

/// Same tokenizer, template and tensor table in every quant, and the same
/// tokens, merges and tensor names and shapes as Gemma 4 26B-A4B.
void CheckAcrossFiles() {
  const Value control =
      ReadJson(kFixtures + "reference/gemma-4-26B-A4B-it-UD-Q4_K_XL.json");
  const auto digest = [](const Value& table, const std::string& key) {
    const auto* entry = table.find("metadata")->find(key);
    Require(entry != nullptr, "fixture lacks " + key);
    return entry->member_str("sha256");
  };
  const auto shapes = [](const Value& table) {
    std::map<std::string, std::string> out;
    for (const auto& tensor : table.find("tensors")->items()) {
      out[tensor.items()[0].str()] = tensor.items()[1].dump();
    }
    return out;
  };
  const auto gemma4_shapes = shapes(control);
  Require(gemma4_shapes.size() == 658, "Gemma 4 26B-A4B tensor count");
  for (const char* fixture :
       {"BF16.json", "Q8_0.json", "Q6_K.json", "Q4_K_M.json"}) {
    const Value table = ReadJson(kFixtures + fixture);
    const std::string what = fixture;
    for (const char* key : {"tokenizer.ggml.tokens", "tokenizer.ggml.merges",
                            "tokenizer.ggml.scores"}) {
      Require(digest(table, key) == digest(control, key),
              what + ": " + key + " differs from Gemma 4 26B-A4B");
    }
    Require(digest(table, "tokenizer.chat_template") == kGoogleTemplateSha256,
            what + ": chat template is not Google's canonical revision");
    Require(shapes(table) == gemma4_shapes,
            what + ": tensor names or shapes differ from Gemma 4 26B-A4B");
    Require(table.find("metadata")
                    ->find("general.architecture")
                    ->member_str("value") == "gemma4",
            what + ": architecture");
  }
}

void CheckVision() {
  {
    const Value table = ReadJson(kFixtures + "mmproj-BF16.json");
    HeaderImage image(table);
    Require(!g4::ProbeGemma4Gguf(image.reader()),
            "a vision sidecar must not probe as a target");
    const auto w = g4::vision::Weights::Resolve(image.reader(), 2816);
    Require(w.output_width == 2816 && w.projection != nullptr,
            "BF16 sidecar resolved");
  }
  {
    // ggml-org's Q8_0 sidecar quantizes the projections; the encoder takes
    // BF16 matrices only.
    const Value table = ReadJson(kFixtures + "mmproj-Q8_0.json");
    HeaderImage image(table);
    bool rejected = false;
    try {
      (void)g4::vision::Weights::Resolve(image.reader(), 2816);
    } catch (const std::invalid_argument& e) {
      rejected =
          std::string(e.what()).find("invalid tensor") != std::string::npos;
    }
    Require(rejected, "Q8_0 sidecar must be rejected for its formats");
  }
}

#if defined(__linux__)
/// Whether the host grants an unbacked reservation of the BF16 file's size,
/// about what the largest HeaderImage maps.
bool CanReserveLargestImage(std::string* reason) {
  std::uint64_t bytes = 0;
  try {
    bytes = ReadJson(kFixtures + "BF16.json")
                .find("source")
                ->member_size("file_bytes");
  } catch (const std::exception&) {
    return true;  // a missing or broken fixture fails in the checks below
  }
  void* base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (base == MAP_FAILED) {
    *reason = "the host refuses an unbacked reservation of " +
              std::to_string(bytes) +
              " bytes of address space (vm.overcommit_memory=2, an "
              "address-space limit or a container)";
    return false;
  }
  munmap(base, bytes);
  return true;
}
#endif

}  // namespace

int main() {
#if !defined(__linux__)
  return 77;
#else
  if (std::string reason; !CanReserveLargestImage(&reason)) {
    std::cout << "SKIP: " << reason << '\n';
    return 77;
  }
  return medgemma_test::Run([] {
    // The control: the Gemma 4 file this engine is documented to run.
    CheckText({"reference/gemma-4-26B-A4B-it-UD-Q4_K_XL.json", GgmlType::kQ8_0,
               GgmlType::kQ4_K, GgmlType::kQ5_1, GgmlType::kQ8_0,
               GgmlType::kQ5_K, GgmlType::kQ8_0});
    CheckText({"BF16.json", GgmlType::kBF16, GgmlType::kBF16, GgmlType::kBF16,
               GgmlType::kBF16});
    CheckText({"Q8_0.json", GgmlType::kQ8_0, GgmlType::kQ8_0, GgmlType::kQ8_0,
               GgmlType::kQ8_0});
    CheckText({"Q6_K.json", GgmlType::kQ8_0, GgmlType::kQ6_K, GgmlType::kQ8_0,
               GgmlType::kQ8_0});
    CheckText({"Q4_K_M.json", GgmlType::kQ8_0, GgmlType::kQ4_K, GgmlType::kQ5_0,
               GgmlType::kQ8_0});
    CheckAcrossFiles();
    CheckVision();
  });
#endif
}
