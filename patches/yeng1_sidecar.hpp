#pragma once
// Clean-room YENG1 Layer-1 Distilled Neural Engram Sidecar (zero external dependencies).
// mmaps yuri_ds41_l1_*.yeng1 (24 Layer-1 N-gram heads, SVD-compressed + Q4_0 packed),
// runs exact 64-bit XOR-multiply-prime-mod lookup + binary search over sorted hot row IDs,
// and computes a sparse-sentinel gated delta vector for optional Layer-1 residual injection.
//
// Strictly opt-in via --ds41-engram / YENG1_PATH. When alpha == 0.0f or disabled, zero effect
// on host hidden states (bit-exact 0.000000 parity).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace yuri::engram {

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            out = sign | (uint32_t(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

class Yeng1Table {
  public:
    static constexpr const char kMagic[8] = {'Y', 'E', 'N', 'G', '1', '\0', '\0', '\0'};

    struct Config {
        int n_cols = 24;
        int n_rows = 0;
        int token_map_len = 0;
        int orig_dim = 256;
        int dist_dim = 128;
        int ngram_size = 4;
        int heads_per_ngram = 8;
        int pad_mapped = 2;
        uint64_t mult[4] = {};
        std::vector<uint32_t> head_offsets;
        std::vector<uint32_t> head_primes;
    };

    Yeng1Table() = default;
    ~Yeng1Table() noexcept { close(); }
    Yeng1Table(const Yeng1Table&) = delete;
    Yeng1Table& operator=(const Yeng1Table&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Yeng1Table: cannot open " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 16) {
            close();
            throw std::runtime_error("Yeng1Table: invalid file size " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        base_ = static_cast<const uint8_t*>(::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0));
        if (base_ == MAP_FAILED) {
            base_ = nullptr;
            close();
            throw std::runtime_error("Yeng1Table: mmap failed " + path);
        }
        if (std::memcmp(base_, kMagic, 8) != 0) {
            close();
            throw std::runtime_error("Yeng1Table: invalid magic in " + path);
        }
        uint64_t hlen = 0;
        std::memcpy(&hlen, base_ + 8, 8);
        if (16 + hlen > size_) {
            close();
            throw std::runtime_error("Yeng1Table: truncated header");
        }
        const std::string hdr(reinterpret_cast<const char*>(base_ + 16), hlen);
        cfg_.n_cols = parse_int(hdr, "n_cols", 24);
        cfg_.n_rows = parse_int(hdr, "n_rows", 0);
        cfg_.token_map_len = parse_int(hdr, "token_map_len", 0);
        cfg_.orig_dim = parse_int(hdr, "orig_dim", 256);
        cfg_.dist_dim = parse_int(hdr, "dist_dim", 128);
        cfg_.pad_mapped = parse_int(hdr, "pad_mapped", 2);
        parse_u64_arr(hdr, "multipliers", cfg_.mult, 4);
        cfg_.head_offsets = parse_u32_vec(hdr, "head_offsets");
        cfg_.head_primes = parse_u32_vec(hdr, "head_primes");
        if (cfg_.n_cols != 24 || cfg_.dist_dim <= 0 || (cfg_.dist_dim % 32) != 0 ||
            cfg_.token_map_len < 0 || cfg_.head_offsets.size() != 24 || cfg_.head_primes.size() != 24) {
            close();
            throw std::runtime_error("Yeng1Table: invalid metadata schema");
        }
        size_t off = 16 + hlen;
        const size_t nb = static_cast<size_t>(cfg_.dist_dim / 32);
        col_ptr_ = reinterpret_cast<const uint32_t*>(base_ + off); off += static_cast<size_t>(cfg_.n_cols + 1) * 4;
        if (cfg_.token_map_len > 0) {
            token_map_ = reinterpret_cast<const int32_t*>(base_ + off);
            off += static_cast<size_t>(cfg_.token_map_len) * 4;
        } else {
            token_map_ = nullptr;
        }
        row_ids_ = reinterpret_cast<const uint32_t*>(base_ + off); off += static_cast<size_t>(cfg_.n_rows) * 4;
        svd_u_ = reinterpret_cast<const uint16_t*>(base_ + off); off += static_cast<size_t>(cfg_.n_cols) * cfg_.orig_dim * cfg_.dist_dim * 2;
        scales_ = reinterpret_cast<const uint16_t*>(base_ + off); off += static_cast<size_t>(cfg_.n_rows) * nb * 2;
        packed_ = base_ + off; off += static_cast<size_t>(cfg_.n_rows) * static_cast<size_t>(cfg_.dist_dim / 2);
        if (off > size_) {
            close();
            throw std::runtime_error("Yeng1Table: truncated payload");
        }
        loaded_ = true;
    }

    void close() noexcept {
        if (base_ != nullptr) {
            ::munmap(const_cast<uint8_t*>(base_), size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
        loaded_ = false;
    }

    bool is_loaded() const noexcept { return loaded_; }
    const Config& config() const noexcept { return cfg_; }
    int total_dist_dim() const noexcept { return cfg_.n_cols * cfg_.dist_dim; }

    int32_t map_token(int32_t raw_tok) const noexcept {
        if (!token_map_ || raw_tok < 0 || raw_tok >= cfg_.token_map_len) return cfg_.pad_mapped;
        const int32_t m = token_map_[raw_tok];
        return m >= 0 ? m : cfg_.pad_mapped;
    }

    // Lookup all 24 Layer-1 columns for a single position given last 4 mapped donor token IDs
    // (toks[0] = current, toks[1..3] = left context padded with pad_mapped).
    // Guards every negative ID to pad_mapped so UINT64_MAX wrap never occurs.
    // Returns hit count in [0, 24]. Writes dequantized Q4_0 vectors into out[24 * dist_dim].
    int lookup_concat(const int32_t toks[4], float* out, bool shuffled = false, uint64_t seed = 0) const noexcept {
        if (!loaded_) return 0;
        const int d = cfg_.dist_dim;
        const int nb = d / 32;
        std::memset(out, 0, static_cast<size_t>(cfg_.n_cols * d) * sizeof(float));
        int32_t safe[4];
        for (int i = 0; i < 4; ++i) safe[i] = (toks[i] >= 0) ? toks[i] : cfg_.pad_mapped;
        uint64_t rolling = uint64_t(safe[0]) * cfg_.mult[0];
        int hits = 0;
        for (int order = 1; order < cfg_.ngram_size; ++order) {
            rolling ^= uint64_t(safe[order]) * cfg_.mult[order];
            const int base_col = (order - 1) * cfg_.heads_per_ngram;
            for (int h = 0; h < cfg_.heads_per_ngram; ++h) {
                const int col = base_col + h;
                const uint32_t prime = cfg_.head_primes[static_cast<size_t>(col)];
                const uint32_t offset = cfg_.head_offsets[static_cast<size_t>(col)];
                uint32_t local = static_cast<uint32_t>(rolling % uint64_t(prime));
                if (shuffled) {
                    uint64_t x = (uint64_t(local) + seed + uint64_t(col) * 0x9E3779B97F4A7C15ULL) * 0xBF58476D1CE4E5B9ULL;
                    x = (x ^ (x >> 30)) * 0x94D049BB133111EBULL;
                    x ^= (x >> 31);
                    local = static_cast<uint32_t>(x % uint64_t(prime));
                }
                const uint32_t gid = offset + local;
                const uint32_t lo = col_ptr_[col];
                const uint32_t hi = col_ptr_[col + 1];
                const uint32_t* it = std::lower_bound(row_ids_ + lo, row_ids_ + hi, gid);
                if (it != row_ids_ + hi && *it == gid) {
                    const size_t ridx = static_cast<size_t>(it - row_ids_);
                    const uint16_t* sc = scales_ + ridx * static_cast<size_t>(nb);
                    const uint8_t* pk = packed_ + ridx * static_cast<size_t>(d / 2);
                    float* dst = out + static_cast<size_t>(col * d);
                    for (int b = 0; b < nb; ++b) {
                        const float s = fp16_to_f32(sc[b]);
                        const uint8_t* pb = pk + b * 16;
                        for (int j = 0; j < 16; ++j) {
                            const int q0 = int(pb[j] & 0x0Fu) - 8;
                            const int q1 = int(pb[j] >> 4) - 8;
                            dst[b * 32 + j * 2] = float(q0) * s;
                            dst[b * 32 + j * 2 + 1] = float(q1) * s;
                        }
                    }
                    ++hits;
                }
            }
        }
        return hits;
    }

    // Causal sequence lookup with dead-token latch: raw negative/out-of-range/pad tokens
    // emit 0 hits at their own position and do not corrupt the latched history for subsequent tokens.
    int lookup_sequence_causal(const int32_t* raw_toks, int n, float* out_all, int* hits_out = nullptr,
                               bool shuffled = false, uint64_t seed = 0) const noexcept {
        if (!loaded_ || !raw_toks || n <= 0) return 0;
        int32_t hist[4] = {cfg_.pad_mapped, cfg_.pad_mapped, cfg_.pad_mapped, cfg_.pad_mapped};
        const size_t stride = static_cast<size_t>(total_dist_dim());
        int total_hits = 0;
        for (int i = 0; i < n; ++i) {
            const int32_t raw = raw_toks[i];
            const bool valid = (raw >= 0) && (token_map_ == nullptr || raw < cfg_.token_map_len);
            const int32_t mapped = valid ? (token_map_ ? token_map_[raw] : raw) : cfg_.pad_mapped;
            float* dst = out_all + static_cast<size_t>(i) * stride;
            if (!valid || mapped < 0 || mapped == cfg_.pad_mapped) {
                std::memset(dst, 0, stride * sizeof(float));
                if (hits_out) hits_out[i] = 0;
                continue;
            }
            hist[3] = hist[2];
            hist[2] = hist[1];
            hist[1] = hist[0];
            hist[0] = mapped;
            const int h = lookup_concat(hist, dst, shuffled, seed);
            if (hits_out) hits_out[i] = h;
            total_hits += h;
        }
        return total_hits;
    }

    // Sparse sentinel gate with explicit bias: g_hat = max(0, sigmoid(sign*sqrt(|dot + gate_bias|)) - tau).
    // IMPORTANT: at dot == 0 and gate_bias == 0, sigmoid(0) - 0.05 = +0.45 (fires on noise!).
    // Production gating requires contrastive InfoNCE pushing negatives to dot <= -11.5 (or gate_bias <= -9.0f).
    static inline float sparse_sentinel_gate(float dot, float tau = 0.05f, float gate_bias = 0.0f) noexcept {
        const float z = dot + gate_bias;
        const float mag = std::sqrt(std::fabs(z) + 1e-6f);
        const float s = (z >= 0.0f) ? mag : -mag;
        const float sig = 1.0f / (1.0f + std::exp(-s));
        return sig > tau ? (sig - tau) : 0.0f;
    }

  private:
    static int parse_int(const std::string& s, const char* key, int fallback) {
        const std::string pat = std::string("\"") + key + "\"";
        const size_t p = s.find(pat);
        if (p == std::string::npos) return fallback;
        const size_t c = s.find(':', p + pat.size());
        if (c == std::string::npos) return fallback;
        return std::atoi(s.c_str() + c + 1);
    }

    static std::vector<uint32_t> parse_u32_vec(const std::string& s, const char* key) {
        std::vector<uint32_t> out;
        const std::string pat = std::string("\"") + key + "\"";
        const size_t p = s.find(pat);
        if (p == std::string::npos) return out;
        const size_t b0 = s.find('[', p);
        const size_t b1 = s.find(']', b0);
        if (b0 == std::string::npos || b1 == std::string::npos) return out;
        size_t i = b0 + 1;
        while (i < b1) {
            while (i < b1 && (s[i] == ' ' || s[i] == ',' || s[i] == '\n' || s[i] == '\r')) ++i;
            if (i >= b1) break;
            char* end = nullptr;
            out.push_back(static_cast<uint32_t>(std::strtoul(s.c_str() + i, &end, 10)));
            i = static_cast<size_t>(end - s.c_str());
        }
        return out;
    }

    static void parse_u64_arr(const std::string& s, const char* key, uint64_t* dst, size_t n) {
        const std::string pat = std::string("\"") + key + "\"";
        const size_t p = s.find(pat);
        if (p == std::string::npos) return;
        const size_t b0 = s.find('[', p);
        const size_t b1 = s.find(']', b0);
        if (b0 == std::string::npos || b1 == std::string::npos) return;
        size_t i = b0 + 1, k = 0;
        while (i < b1 && k < n) {
            while (i < b1 && (s[i] == ' ' || s[i] == ',' || s[i] == '\n' || s[i] == '\r')) ++i;
            if (i >= b1) break;
            char* end = nullptr;
            dst[k++] = std::strtoull(s.c_str() + i, &end, 10);
            i = static_cast<size_t>(end - s.c_str());
        }
    }

    int fd_ = -1;
    size_t size_ = 0;
    const uint8_t* base_ = nullptr;
    const uint32_t* col_ptr_ = nullptr;
    const int32_t* token_map_ = nullptr;
    const uint32_t* row_ids_ = nullptr;
    const uint16_t* svd_u_ = nullptr;
    const uint16_t* scales_ = nullptr;
    const uint8_t* packed_ = nullptr;
    Config cfg_{};
    bool loaded_ = false;
};

}  // namespace yuri::engram
