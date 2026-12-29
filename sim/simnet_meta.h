// Model metadata sidecar guard for the SimNet simulator.
// Mirrors schema/meta.py validation using the generated schema header.
#ifndef SIMNET_META_H
#define SIMNET_META_H

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "simnet_schema.h"

namespace simnet_meta {

// ---------------------------------------------------------------------------
// Minimal SHA-256 (public domain style implementation) for verifying the model
// file referenced by the sidecar matches the recorded `model_sha256`.
// ---------------------------------------------------------------------------
class Sha256 {
 public:
  Sha256() { reset(); }
  void update(const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
      buffer_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        transform(buffer_);
        bit_len_ += 512;
        buf_len_ = 0;
      }
    }
  }
  std::string hex() {
    uint8_t hash[32];
    finalize(hash);
    static const char *digits = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 32; i++) {
      out.push_back(digits[hash[i] >> 4]);
      out.push_back(digits[hash[i] & 0xf]);
    }
    return out;
  }

 private:
  uint8_t buffer_[64]{};
  size_t buf_len_ = 0;
  uint64_t bit_len_ = 0;
  uint32_t state_[8]{};

  static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

  void reset() {
    state_[0] = 0x6a09e667;
    state_[1] = 0xbb67ae85;
    state_[2] = 0x3c6ef372;
    state_[3] = 0xa54ff53a;
    state_[4] = 0x510e527f;
    state_[5] = 0x9b05688c;
    state_[6] = 0x1f83d9ab;
    state_[7] = 0x5be0cd19;
    buf_len_ = 0;
    bit_len_ = 0;
  }

  void transform(const uint8_t *block) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; i++) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  void finalize(uint8_t *hash) {
    uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8;
    buffer_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buffer_[buf_len_++] = 0;
      transform(buffer_);
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buffer_[buf_len_++] = 0;
    for (int i = 7; i >= 0; i--)
      buffer_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xff);
    transform(buffer_);
    for (int i = 0; i < 8; i++) {
      hash[i * 4] = static_cast<uint8_t>((state_[i] >> 24) & 0xff);
      hash[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xff);
      hash[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xff);
      hash[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xff);
    }
  }
};

// ---------------------------------------------------------------------------
// Minimal JSON value/parser (subset sufficient for metadata sidecars).
// ---------------------------------------------------------------------------
struct Json {
  enum Type { NUL, BOOL, NUMBER, STRING, ARRAY, OBJECT } type = NUL;
  bool boolean = false;
  double number = 0.0;
  std::string str;
  std::vector<Json> arr;
  std::map<std::string, Json> obj;

  const Json *get(const std::string &key) const {
    if (type != OBJECT) return nullptr;
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }
  bool is_number() const { return type == NUMBER; }
  bool is_string() const { return type == STRING; }
  bool is_array() const { return type == ARRAY; }
  bool is_object() const { return type == OBJECT; }
};

class JsonParser {
 public:
  explicit JsonParser(std::string text) : s_(std::move(text)) {}
  bool parse(Json &out) {
    skip_ws();
    if (!parse_value(out)) return false;
    skip_ws();
    return pos_ == s_.size();
  }

 private:
  std::string s_;
  size_t pos_ = 0;

  void skip_ws() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' || s_[pos_] == '\t'))
      pos_++;
  }
  bool consume(char c) {
    skip_ws();
    if (pos_ < s_.size() && s_[pos_] == c) {
      pos_++;
      return true;
    }
    return false;
  }
  bool parse_value(Json &out) {
    skip_ws();
    if (pos_ >= s_.size()) return false;
    char c = s_[pos_];
    if (c == '{') return parse_object(out);
    if (c == '[') return parse_array(out);
    if (c == '"') {
      out.type = Json::STRING;
      return parse_string(out.str);
    }
    if (s_.compare(pos_, 4, "true") == 0) {
      out.type = Json::BOOL;
      out.boolean = true;
      pos_ += 4;
      return true;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      out.type = Json::BOOL;
      out.boolean = false;
      pos_ += 5;
      return true;
    }
    if (s_.compare(pos_, 4, "null") == 0) {
      out.type = Json::NUL;
      pos_ += 4;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      const char *start = s_.c_str() + pos_;
      char *end = nullptr;
      double v = std::strtod(start, &end);
      if (end == start) return false;
      out.type = Json::NUMBER;
      out.number = v;
      pos_ = static_cast<size_t>(end - s_.c_str());
      return true;
    }
    return false;
  }
  bool parse_string(std::string &out) {
    skip_ws();
    if (pos_ >= s_.size() || s_[pos_] != '"') return false;
    pos_++;
    out.clear();
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= s_.size()) return false;
        char esc = s_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            // Skip 4 hex digits; metadata strings are ASCII.
            if (pos_ + 4 > s_.size()) return false;
            pos_ += 4;
            out.push_back('?');
            break;
          }
          default: return false;
        }
      } else {
        out.push_back(c);
      }
    }
    return false;
  }
  bool parse_object(Json &out) {
    if (!consume('{')) return false;
    out.type = Json::OBJECT;
    if (consume('}')) return true;
    while (true) {
      std::string key;
      if (!parse_string(key)) return false;
      if (!consume(':')) return false;
      Json value;
      if (!parse_value(value)) return false;
      out.obj[key] = value;
      if (consume('}')) return true;
      if (!consume(',')) return false;
    }
  }
  bool parse_array(Json &out) {
    if (!consume('[')) return false;
    out.type = Json::ARRAY;
    if (consume(']')) return true;
    while (true) {
      Json value;
      if (!parse_value(value)) return false;
      out.arr.push_back(value);
      if (consume(']')) return true;
      if (!consume(',')) return false;
    }
  }
};

struct ValidationResult {
  bool ok = false;
  bool legacy_allowed = false;
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
};

inline std::string sidecar_path_for(const std::string &model_path) {
  return model_path + ".meta.json";
}

inline std::string file_sha256(const std::string &path, bool &ok) {
  std::ifstream f(path, std::ios::binary);
  if (!f.is_open()) {
    ok = false;
    return "";
  }
  Sha256 sha;
  char buf[1 << 16];
  while (f) {
    f.read(buf, sizeof(buf));
    std::streamsize n = f.gcount();
    if (n > 0) sha.update(reinterpret_cast<const uint8_t *>(buf), static_cast<size_t>(n));
  }
  ok = true;
  return sha.hex();
}

inline ValidationResult validate_model_metadata(const std::string &model_path) {
  ValidationResult res;
  const std::string sc = sidecar_path_for(model_path);
  std::ifstream f(sc);
  if (!f.is_open()) {
    const char *legacy = std::getenv("SIMNET_ALLOW_LEGACY_MODELS");
    if (legacy && std::string(legacy) == "1") {
      res.ok = true;
      res.legacy_allowed = true;
      res.warnings.push_back("missing metadata sidecar allowed by SIMNET_ALLOW_LEGACY_MODELS=1");
      return res;
    }
    res.errors.push_back("missing sidecar metadata: " + sc +
                         " (run `python ml/simnet_meta.py write " + model_path +
                         "`; or set SIMNET_ALLOW_LEGACY_MODELS=1 to bypass)");
    return res;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  Json root;
  JsonParser parser(ss.str());
  if (!parser.parse(root) || !root.is_object()) {
    res.errors.push_back("cannot parse metadata sidecar: " + sc);
    return res;
  }

  auto expect_string = [&](const char *key, const std::string &expected) {
    const Json *v = root.get(key);
    if (!v) {
      res.errors.push_back(std::string("missing metadata field: ") + key);
    } else if (!v->is_string() || v->str != expected) {
      res.errors.push_back(std::string(key) + " mismatch: expected \"" + expected + "\"");
    }
  };
  auto expect_number = [&](const char *key, double expected) {
    const Json *v = root.get(key);
    if (!v) {
      res.errors.push_back(std::string("missing metadata field: ") + key);
    } else if (!v->is_number() || v->number != expected) {
      std::ostringstream exp;
      exp << expected;
      res.errors.push_back(std::string(key) + " mismatch: expected " + exp.str());
    }
  };

  expect_string("meta_schema", "simnet.model_metadata");
  expect_number("meta_schema_version", 1);
  expect_number("feature_schema_version", simnet_schema::kSchemaVersion);
  expect_string("feature_spec_hash", simnet_schema::kSpecHash);
  expect_number("record_size", simnet_schema::kTdSize);
  expect_number("context_size", simnet_schema::kContextSize);
  expect_number("input_length", simnet_schema::kMlSize);
  expect_number("num_classes", simnet_schema::kNumClasses);
  expect_number("min_complete_lat", simnet_schema::kMinCompleteLat);
  expect_number("min_store_lat", simnet_schema::kMinStoreLat);

  const Json *shape = root.get("input_shape");
  if (!shape) {
    res.errors.push_back("missing metadata field: input_shape");
  } else if (!shape->is_array() || shape->arr.size() != 2 ||
             !shape->arr[0].is_number() || !shape->arr[1].is_number() ||
             shape->arr[0].number != 1 || shape->arr[1].number != simnet_schema::kMlSize) {
    res.errors.push_back("input_shape mismatch: expected [1, " +
                         std::to_string(simnet_schema::kMlSize) + "]");
  }

  const Json *sha = root.get("model_sha256");
  if (!sha || !sha->is_string() || sha->str.size() != 64) {
    res.errors.push_back("missing or invalid model_sha256");
  } else {
    bool ok = false;
    std::string actual = file_sha256(model_path, ok);
    if (!ok) {
      res.errors.push_back("model file missing: " + model_path);
    } else if (actual != sha->str) {
      res.errors.push_back("model_sha256 mismatch: sidecar=" + sha->str + " actual=" + actual);
    }
  }

  const Json *task = root.get("task");
  if (!task || !task->is_string()) {
    res.errors.push_back("missing metadata field: task");
  } else if (task->str != "regression" && task->str != "classify" && task->str != "combined") {
    res.errors.push_back("unknown task: " + task->str);
  }

  res.ok = res.errors.empty();
  return res;
}

// Convenience wrapper used by simulator mains. Prints errors and returns false
// when the artifact must be refused.
inline bool enforce_model_metadata(const std::string &model_path,
                                   const std::string &role = "model") {
  ValidationResult res = validate_model_metadata(model_path);
  for (const auto &w : res.warnings)
    std::cerr << "[simnet-meta] warning (" << role << "): " << w << "\n";
  if (res.ok) {
    if (!res.legacy_allowed)
      std::cerr << "[simnet-meta] " << role << " metadata OK: " << model_path
                << " (schema v" << simnet_schema::kSchemaVersion << ")\n";
    return true;
  }
  std::cerr << "[simnet-meta] refusing " << role << " artifact: " << model_path << "\n";
  for (const auto &e : res.errors)
    std::cerr << "[simnet-meta]   - " << e << "\n";
  return false;
}

}  // namespace simnet_meta

#endif  // SIMNET_META_H
