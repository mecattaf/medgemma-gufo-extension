// Diagnostic twin of the scalar reference (reference.cpp), for the G4
// one-call prefill check. Not part of the extension: extension.cmake does not
// build it; it is compiled by hand against the extension's static libraries.
//
//   g4diag --model GGUF --tokens-in T.i32 --out-dir DIR [--act-half]
//          [--replay TAPS] [--swap L:R:E[,L:R:E...]]
//
// The arithmetic is reference.cpp's with stored K/V rounded through binary16
// (R1's --half-kv). --act-half also rounds the input of every binary16
// projection (Q/K/V, attention output, dense gate/up and down, expert gate/up
// and down) through binary16, as the device's one-call prefill does above 16
// rows; the FP32 router and the BF16 vocabulary head keep FP32 inputs, as on
// the device.
//
// Full forward (no --replay): DIR/logits.g4lg and DIR/trace.bin (the residual
// after every layer, R1's --trace-out format).
// --replay TAPS (medgemma_gpu_probe taps, [row][layer][hidden], layers
// 0..L-1): every layer l runs once on the device's input to it (the token
// embeddings for l = 0, the device's tap of layer l-1 otherwise), with its own
// K/V from those rows; DIR/trace.bin holds those one-layer outputs.
// Both modes write DIR/router.tsv (per layer and row the ten largest router
// logits: layer row rank expert logit) and DIR/maxabs.tsv (per layer, row and
// projection input: the largest magnitude and the count above 65504).
// --swap L:R:E: in layer L, row R takes expert E as its last routed expert
// (in place of the expert ranked experts_used) when E is not already chosen;
// used to test which routing a device run took.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "tests/logit_file.hpp"
#include "weights.hpp"

namespace gufo::models::medgemma::diag {
namespace {

float RoundHalf(float x) {
  return static_cast<float>(static_cast<_Float16>(x));
}

void RmsNorm(const float* x, const float* w, std::size_t n, float eps,
             float* y) {
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum += static_cast<double>(x[i]) * x[i];
  }
  const double scale = 1.0 / std::sqrt(sum / static_cast<double>(n) + eps);
  for (std::size_t i = 0; i < n; ++i) {
    const double v = x[i] * scale;
    y[i] = static_cast<float>(w != nullptr ? v * w[i] : v);
  }
}

const float* Vec(const TensorRef& t) {
  return static_cast<const float*>(t.data);
}

void Rope(float* head, std::uint32_t dim, std::uint32_t position, float theta,
          const float* factors) {
  const std::uint32_t half = dim / 2;
  for (std::uint32_t i = 0; i < half; ++i) {
    double angle = static_cast<double>(position) *
                   std::pow(static_cast<double>(theta),
                            -2.0 * static_cast<double>(i) / dim);
    if (factors != nullptr) {
      angle /= factors[i];
    }
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double a = head[i];
    const double b = head[i + half];
    head[i] = static_cast<float>(a * c - b * s);
    head[i + half] = static_cast<float>(a * s + b * c);
  }
}

double GeluTanh(double x) {
  constexpr double kSqrt2OverPi = 0.79788456080286535587989211986876;
  return 0.5 * x * (1.0 + std::tanh(kSqrt2OverPi * (x + 0.044715 * x * x * x)));
}

class Diag {
public:
  Diag(const ModelWeights& weights, bool act_half, std::ostream& router,
       std::ostream& maxabs)
      : w_(weights), act_half_(act_half), router_(router), maxabs_(maxabs) {
    keys_.assign(w_.config.num_layers, {});
    values_.assign(w_.config.num_layers, {});
  }

  std::set<std::tuple<std::uint32_t, std::size_t, std::size_t>> swaps;

  void Embed(const std::vector<std::int32_t>& tokens, std::vector<float>& x) {
    const std::size_t d = w_.config.hidden_size;
    x.assign(tokens.size() * d, 0.0F);
    const float scale = std::sqrt(static_cast<float>(d));
    const std::size_t row = w_.token_embd.RowBytes();
    for (std::size_t r = 0; r < tokens.size(); ++r) {
      if (!quant::DequantizeRow(
              w_.token_embd.type,
              static_cast<const std::uint8_t*>(w_.token_embd.data) +
                  static_cast<std::size_t>(tokens[r]) * row,
              x.data() + r * d, d))
        throw std::invalid_argument("unsupported token embedding type");
      for (std::size_t i = 0; i < d; ++i) {
        x[r * d + i] *= scale;
      }
    }
  }

  /// Layer l over rows at positions 0..n-1 of x (in place), its K/V made
  /// from these rows only.
  void Layer(std::uint32_t l, std::vector<float>& x, std::size_t n) {
    const Config& c = w_.config;
    const LayerWeights& w = w_.layers[l];
    const std::size_t d = c.hidden_size;
    const float eps = c.rms_eps;
    const std::uint32_t dim = c.HeadDim(l);
    const std::uint32_t heads = c.num_heads;
    const std::uint32_t kv_heads = c.kv_heads[l];
    const std::size_t q_dim = c.QDim(l);
    const std::size_t kv_dim = c.KvDim(l);
    const float* factors =
        c.IsSliding(l) ? nullptr : w_.rope_factors.values.data();
    std::vector<float> h(n * d);
    for (std::size_t r = 0; r < n; ++r) {
      RmsNorm(&x[r * d], Vec(w.attn_norm), d, eps, &h[r * d]);
    }
    Record(l, "qkv_in", h.data(), n, d);
    std::vector<float> q(n * q_dim);
    std::vector<float> k(n * kv_dim);
    std::vector<float> v(n * kv_dim);
    MatMul(w.attn_q, h.data(), n, q.data(), true);
    MatMul(w.attn_k, h.data(), n, k.data(), true);
    if (w.attn_v.empty()) {
      v = k;
    } else {
      MatMul(w.attn_v, h.data(), n, v.data(), true);
    }
    for (std::size_t r = 0; r < n; ++r) {
      const auto pos = static_cast<std::uint32_t>(r);
      for (std::uint32_t hh = 0; hh < heads; ++hh) {
        float* head = &q[(r * heads + hh) * dim];
        RmsNorm(head, Vec(w.attn_q_norm), dim, eps, head);
        Rope(head, dim, pos, c.RopeTheta(l), factors);
      }
      for (std::uint32_t hh = 0; hh < kv_heads; ++hh) {
        float* kh = &k[(r * kv_heads + hh) * dim];
        float* vh = &v[(r * kv_heads + hh) * dim];
        RmsNorm(kh, Vec(w.attn_k_norm), dim, eps, kh);
        Rope(kh, dim, pos, c.RopeTheta(l), factors);
        RmsNorm(vh, nullptr, dim, eps, vh);
      }
    }
    for (auto& value : k)
      value = RoundHalf(value);
    for (auto& value : v)
      value = RoundHalf(value);
    keys_[l] = k;
    values_[l] = v;
    std::vector<float> attn(n * q_dim);
    Attention(l, q.data(), n, attn.data());
    Record(l, "attn_out_in", attn.data(), n, q_dim);
    std::vector<float> o(n * d);
    MatMul(w.attn_output, attn.data(), n, o.data(), true);
    for (std::size_t r = 0; r < n; ++r) {
      RmsNorm(&o[r * d], Vec(w.post_attn_norm), d, eps, &o[r * d]);
      for (std::size_t i = 0; i < d; ++i) {
        x[r * d + i] += o[r * d + i];
      }
      RmsNorm(&x[r * d], Vec(w.ffn_norm), d, eps, &h[r * d]);
    }
    Record(l, "ffn_in", h.data(), n, d);
    const std::size_t ff = c.ffn_size;
    std::vector<float> gate(n * ff);
    std::vector<float> up(n * ff);
    MatMul(w.ffn_gate, h.data(), n, gate.data(), true);
    MatMul(w.ffn_up, h.data(), n, up.data(), true);
    for (std::size_t i = 0; i < n * ff; ++i) {
      gate[i] = static_cast<float>(GeluTanh(gate[i]) * up[i]);
    }
    Record(l, "ffn_down_in", gate.data(), n, ff);
    std::vector<float> f(n * d);
    MatMul(w.ffn_down, gate.data(), n, f.data(), true);
    if (c.HasExperts()) {
      std::vector<float> moe(n * d);
      Experts(l, w, x.data(), n, moe.data());
      for (std::size_t r = 0; r < n; ++r) {
        RmsNorm(&f[r * d], Vec(w.post_ffn_norm_1), d, eps, &f[r * d]);
        RmsNorm(&moe[r * d], Vec(w.post_ffn_norm_2), d, eps, &moe[r * d]);
        for (std::size_t i = 0; i < d; ++i) {
          f[r * d + i] += moe[r * d + i];
        }
      }
    }
    for (std::size_t r = 0; r < n; ++r) {
      RmsNorm(&f[r * d], Vec(w.post_ffn_norm), d, eps, &f[r * d]);
      for (std::size_t i = 0; i < d; ++i) {
        x[r * d + i] = (x[r * d + i] + f[r * d + i]) * w.output_scale;
      }
    }
  }

  void Head(const std::vector<float>& x, std::size_t n,
            std::vector<float>& logits) {
    const Config& c = w_.config;
    const std::size_t d = c.hidden_size;
    std::vector<float> h(n * d);
    for (std::size_t r = 0; r < n; ++r) {
      RmsNorm(&x[r * d], Vec(w_.output_norm), d, c.rms_eps, &h[r * d]);
    }
    logits.assign(n * w_.vocab_size, 0.0F);
    MatMul(w_.output, h.data(), n, logits.data(), false);
    const double cap = c.final_logit_softcap;
    if (cap > 0.0) {
      for (float& value : logits) {
        value = static_cast<float>(cap * std::tanh(value / cap));
      }
    }
  }

private:
  void Record(std::uint32_t l, const char* group, const float* x,
              std::size_t rows, std::size_t cols, int expert = -1,
              std::size_t row0 = 0) {
    for (std::size_t r = 0; r < rows; ++r) {
      float m = 0.0F;
      std::size_t over = 0;
      for (std::size_t i = 0; i < cols; ++i) {
        const float a = std::fabs(x[r * cols + i]);
        m = std::max(m, a);
        over += a > 65504.0F ? 1 : 0;
      }
      maxabs_ << l << '\t' << row0 + r << '\t' << group << '\t' << expert
              << '\t' << std::setprecision(9) << m << '\t' << over << '\n';
    }
  }

  void MatMul(const TensorRef& weight, const float* x_in, std::size_t rows,
              float* out, bool binary16_input) const {
    const std::size_t cols = weight.cols;
    std::vector<float> rounded;
    const float* x = x_in;
    if (act_half_ && binary16_input) {
      rounded.assign(x_in, x_in + rows * cols);
      for (float& value : rounded)
        value = RoundHalf(value);
      x = rounded.data();
    }
    const std::size_t outputs = weight.rows;
    const std::size_t row_bytes = weight.RowBytes();
    std::atomic<bool> undecodable{false};
#pragma omp parallel
    {
      std::vector<float> w(cols);
#pragma omp for schedule(static)
      for (std::size_t o = 0; o < outputs; ++o) {
        if (!quant::DequantizeRow(
                weight.type,
                static_cast<const std::uint8_t*>(weight.data) + o * row_bytes,
                w.data(), cols)) {
          undecodable.store(true, std::memory_order_relaxed);
          continue;
        }
        for (std::size_t r = 0; r < rows; ++r) {
          const float* xr = x + r * cols;
          double acc = 0.0;
          for (std::size_t c = 0; c < cols; ++c) {
            acc += static_cast<double>(w[c]) * xr[c];
          }
          out[r * outputs + o] = static_cast<float>(acc);
        }
      }
    }
    if (undecodable.load(std::memory_order_relaxed))
      throw std::invalid_argument("unsupported projection weight type");
  }

  void Attention(std::uint32_t layer, const float* q, std::size_t rows,
                 float* out) const {
    const Config& c = w_.config;
    const std::uint32_t dim = c.HeadDim(layer);
    const std::uint32_t heads = c.num_heads;
    const std::uint32_t kv_heads = c.kv_heads[layer];
    const std::uint32_t group = heads / kv_heads;
    const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * dim;
    const auto& keys = keys_[layer];
    const auto& values = values_[layer];
#pragma omp parallel for collapse(2) schedule(static)
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::uint32_t h = 0; h < heads; ++h) {
        const auto pos = static_cast<std::uint32_t>(r);
        const std::uint32_t lo =
            c.IsSliding(layer) && pos + 1 > c.sliding_window
                ? pos + 1 - c.sliding_window
                : 0;
        const std::uint32_t hi = pos + 1;
        const float* qh = q + (r * heads + h) * dim;
        const std::uint32_t kvh = h / group;
        std::vector<double> scores(hi - lo);
        double max_score = -INFINITY;
        for (std::uint32_t p = lo; p < hi; ++p) {
          const float* kk = keys.data() + p * kv_stride + kvh * dim;
          double s = 0.0;
          for (std::uint32_t dd = 0; dd < dim; ++dd) {
            s += static_cast<double>(qh[dd]) * kk[dd];
          }
          scores[p - lo] = s;
          max_score = std::max(max_score, s);
        }
        double total = 0.0;
        for (double& s : scores) {
          s = std::exp(s - max_score);
          total += s;
        }
        std::vector<double> acc(dim, 0.0);
        for (std::uint32_t p = lo; p < hi; ++p) {
          const float* vv = values.data() + p * kv_stride + kvh * dim;
          const double weight = scores[p - lo] / total;
          for (std::uint32_t dd = 0; dd < dim; ++dd) {
            acc[dd] += weight * vv[dd];
          }
        }
        float* o = out + (r * heads + h) * dim;
        for (std::uint32_t dd = 0; dd < dim; ++dd) {
          o[dd] = static_cast<float>(acc[dd]);
        }
      }
    }
  }

  void Experts(std::uint32_t l, const LayerWeights& w, const float* x,
               std::size_t rows, float* out) {
    const Config& c = w_.config;
    const std::size_t d = c.hidden_size;
    const std::size_t experts = c.num_experts;
    const std::size_t width = c.expert_ffn_size;
    const float eps = c.rms_eps;
    std::vector<float> routed(rows * d);
    const float* scale = Vec(w.router_scale);
    const float inv_root = 1.0F / std::sqrt(static_cast<float>(d));
    for (std::size_t r = 0; r < rows; ++r) {
      RmsNorm(x + r * d, nullptr, d, eps, &routed[r * d]);
      for (std::size_t i = 0; i < d; ++i) {
        routed[r * d + i] = routed[r * d + i] * inv_root * scale[i];
      }
    }
    std::vector<float> logits(rows * experts);
    MatMul(w.router, routed.data(), rows, logits.data(), false);
    std::vector<float> h(rows * d);
    for (std::size_t r = 0; r < rows; ++r) {
      RmsNorm(x + r * d, Vec(w.pre_ffn_norm_2), d, eps, &h[r * d]);
    }
    Record(l, "exp_in", h.data(), rows, d);
    const float* expert_scale = Vec(w.down_exps_scale);
    const auto slice = [](const TensorRef& t, std::size_t e) {
      TensorRef s = t;
      s.experts = 1;
      s.data =
          static_cast<const std::uint8_t*>(t.data) + e * t.RowBytes() * t.rows;
      return s;
    };
    std::fill(out, out + rows * d, 0.0F);
    std::vector<float> gate_up(2 * width);
    std::vector<float> act(width);
    std::vector<float> down(d);
    for (std::size_t r = 0; r < rows; ++r) {
      const float* lg = &logits[r * experts];
      std::vector<std::size_t> order(experts);
      for (std::size_t e = 0; e < experts; ++e) {
        order[e] = e;
      }
      std::stable_sort(order.begin(), order.end(), [&](std::size_t a,
                                                       std::size_t b) {
        return lg[a] > lg[b];
      });
      for (std::size_t j = 0; j < std::min<std::size_t>(10, experts); ++j) {
        router_ << l << '\t' << r << '\t' << j << '\t' << order[j] << '\t'
                << std::setprecision(9) << lg[order[j]] << '\n';
      }
      for (const auto& [sl, sr, se] : swaps) {
        if (sl != l || sr != r) {
          continue;
        }
        const auto at = std::find(order.begin(), order.end(), se);
        if (at - order.begin() >= static_cast<std::ptrdiff_t>(c.experts_used)) {
          std::iter_swap(order.begin() + (c.experts_used - 1), at);
        }
      }
      const double top = lg[order[0]];
      double total = 0.0;
      for (std::size_t j = 0; j < c.experts_used; ++j) {
        total += std::exp(static_cast<double>(lg[order[j]]) - top);
      }
      for (std::size_t j = 0; j < c.experts_used; ++j) {
        const std::size_t e = order[j];
        const double weight =
            std::exp(static_cast<double>(lg[e]) - top) / total *
            expert_scale[e];
        MatMul(slice(w.gate_up_exps, e), &h[r * d], 1, gate_up.data(), true);
        for (std::size_t i = 0; i < width; ++i) {
          act[i] =
              static_cast<float>(GeluTanh(gate_up[i]) * gate_up[width + i]);
        }
        Record(l, "exp_act_in", act.data(), 1, width, static_cast<int>(e), r);
        MatMul(slice(w.down_exps, e), act.data(), 1, down.data(), true);
        for (std::size_t i = 0; i < d; ++i) {
          out[r * d + i] = static_cast<float>(out[r * d + i] + weight * down[i]);
        }
      }
    }
  }

  const ModelWeights& w_;
  bool act_half_;
  std::ostream& router_;
  std::ostream& maxabs_;
  std::vector<std::vector<float>> keys_;
  std::vector<std::vector<float>> values_;
};

}  // namespace
}  // namespace gufo::models::medgemma::diag

int main(int argc, char** argv) {
  namespace g4 = gufo::models::medgemma;
  std::string model, tokens_in, out_dir, replay, swap_arg;
  bool act_half = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc)
        std::exit(2);
      return argv[++i];
    };
    if (arg == "--model")
      model = value();
    else if (arg == "--tokens-in")
      tokens_in = value();
    else if (arg == "--out-dir")
      out_dir = value();
    else if (arg == "--act-half")
      act_half = true;
    else if (arg == "--replay")
      replay = value();
    else if (arg == "--swap")
      swap_arg = value();
    else {
      std::cerr << "unknown argument " << arg << '\n';
      return 2;
    }
  }
  try {
    if (model.empty() || tokens_in.empty() || out_dir.empty()) {
      std::cerr << "usage: --model GGUF --tokens-in T.i32 --out-dir DIR "
                   "[--act-half] [--replay TAPS]\n";
      return 2;
    }
    std::filesystem::create_directories(out_dir);
    std::string error;
    const auto reader = gufo::core::GgufReader::OpenFile(model, &error);
    if (reader == nullptr)
      throw std::runtime_error(error);
    const auto weights = g4::ModelWeights::Bind(*reader, &error);
    if (!weights.has_value())
      throw std::runtime_error(error);
    std::vector<std::int32_t> tokens;
    {
      std::ifstream in(tokens_in, std::ios::binary);
      for (std::int32_t t; in.read(reinterpret_cast<char*>(&t), 4);) {
        tokens.push_back(t);
      }
    }
    const std::size_t n = tokens.size();
    const std::uint32_t layers = weights->config.num_layers;
    const std::size_t d = weights->config.hidden_size;
    std::ofstream router(out_dir + "/router.tsv");
    std::ofstream maxabs(out_dir + "/maxabs.tsv");
    router << "layer\trow\trank\texpert\tlogit\n";
    maxabs << "layer\trow\tgroup\texpert\tmaxabs\tover65504\n";
    g4::diag::Diag diag(*weights, act_half, router, maxabs);
    for (std::stringstream list(swap_arg); list.good();) {
      std::string item;
      std::getline(list, item, ',');
      if (item.empty())
        continue;
      unsigned l = 0, r = 0, e = 0;
      if (std::sscanf(item.c_str(), "%u:%u:%u", &l, &r, &e) != 3)
        throw std::runtime_error("--swap takes L:R:E[,L:R:E...]");
      diag.swaps.insert({l, r, e});
    }
    std::vector<float> trace(std::size_t{layers} * n * d);
    const auto start = std::chrono::steady_clock::now();
    std::vector<float> x;
    diag.Embed(tokens, x);
    if (replay.empty()) {
      for (std::uint32_t l = 0; l < layers; ++l) {
        diag.Layer(l, x, n);
        std::copy(x.begin(), x.end(), trace.begin() + std::size_t{l} * n * d);
      }
      std::vector<float> logits;
      diag.Head(x, n, logits);
      medgemma_test::LogitFile file;
      file.vocab = weights->vocab_size;
      file.logits = std::move(logits);
      for (std::size_t p = 0; p < n; ++p) {
        file.positions.push_back(static_cast<std::uint32_t>(p));
      }
      medgemma_test::WriteLogits(out_dir + "/logits.g4lg", file);
    } else {
      std::ifstream in(replay, std::ios::binary);
      std::vector<float> taps(n * layers * d);
      in.read(reinterpret_cast<char*>(taps.data()),
              static_cast<std::streamsize>(taps.size() * 4));
      if (!in.good() || in.peek() != std::ifstream::traits_type::eof())
        throw std::runtime_error("--replay is not [rows][layers][hidden]");
      for (std::uint32_t l = 0; l < layers; ++l) {
        std::vector<float> in_rows = x;
        if (l > 0) {
          for (std::size_t r = 0; r < n; ++r) {
            std::copy_n(taps.begin() + (r * layers + (l - 1)) * d, d,
                        in_rows.begin() + r * d);
          }
        }
        diag.Layer(l, in_rows, n);
        std::copy(in_rows.begin(), in_rows.end(),
                  trace.begin() + std::size_t{l} * n * d);
      }
    }
    std::ofstream t(out_dir + "/trace.bin", std::ios::binary);
    const std::uint32_t th[3] = {layers, static_cast<std::uint32_t>(n),
                                 static_cast<std::uint32_t>(d)};
    t.write(reinterpret_cast<const char*>(th), sizeof(th));
    t.write(reinterpret_cast<const char*>(trace.data()),
            static_cast<std::streamsize>(trace.size() * 4));
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::cout << n << " tokens in " << seconds << " s"
              << (act_half ? " (binary16 projection inputs)" : "")
              << (replay.empty() ? "" : " (replay)")
              << (swap_arg.empty() ? "" : " swaps " + swap_arg) << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "g4diag: " << e.what() << '\n';
    return 1;
  }
}
