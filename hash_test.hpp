#pragma once

#include <algorithm>
#include <bit> // std::popcount (C++20)
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// Fallback for compilers not supporting C++20 <bit> (optional)
#if __cplusplus < 202002L
static inline int std_popcount8(uint8_t x) { return __builtin_popcount(x); }
#else
static inline int std_popcount8(uint8_t x) { return std::popcount(x); }
#endif

namespace hash_test {

// Tipo da função de hash
using hash_func = void (*)(void *data, size_t len, uint64_t seed,
                           void *out);

struct hash_test_ctx {
    const char *name;
    size_t hash_size;
    hash_func func;
};

// Gerador de números aleatórios (thread-safe com static)
namespace {
std::mt19937_64 &get_rng() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng;
}
} // namespace

inline void rand_bytes(uint8_t *b, size_t n) {
    auto &rng = get_rng();
    std::uniform_int_distribution<uint8_t> dist(0, 255);
    for (size_t i = 0; i < n; ++i)
        b[i] = dist(rng);
}

inline size_t popcount_buf(const uint8_t *a, const uint8_t *b, size_t len) {
    size_t d = 0;
    for (size_t i = 0; i < len; ++i)
        d += std_popcount8(a[i] ^ b[i]);
    return d;
}

inline double entropy(const uint8_t *buf, size_t len) {
    int f[256] = {0};
    for (size_t i = 0; i < len; ++i)
        f[buf[i]]++;

    double H = 0.0;
    for (int i = 0; i < 256; ++i) {
        if (!f[i])
            continue;
        double p = static_cast<double>(f[i]) / len;
        H -= p * std::log2(p);
    }
    return H;
}

// Teste de entropia
inline void test_entropy(const hash_test_ctx *ctx) {
    printf("\n[entropy] - [ideal: >7.875]\n");
    const size_t samples = 10000;

    std::vector<uint8_t> data(samples * ctx->hash_size);
    uint8_t input[64];

    for (size_t i = 0; i < samples; ++i) {
        rand_bytes(input, 64);
        ctx->func(input, 64, i, data.data() + i * ctx->hash_size);
    }

    double e = entropy(data.data(), samples * ctx->hash_size);
    printf("entropy: %.6f / 8\n", e);
}

// Teste de colisões
inline void test_collisions(const hash_test_ctx *ctx) {
    printf("\n[collision] - [ideal: 0]\n");
    const size_t n = 100000;

    std::vector<uint8_t> table(n * ctx->hash_size);
    uint8_t in[32];

    for (size_t i = 0; i < n; ++i) {
        rand_bytes(in, 32);
        ctx->func(in, 32, i, table.data() + i * ctx->hash_size);
    }

    size_t col = 0;
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            if (std::memcmp(table.data() + i * ctx->hash_size,
                            table.data() + j * ctx->hash_size,
                            ctx->hash_size) == 0)
                ++col;
        }
    }

    printf("collisions: %zu / %zu\n", col, n);
}

// Teste de avalancha básico
inline void test_avalanche(const hash_test_ctx *ctx) {
    printf("\n[avalanche] - [ideal: ≃50%%]\n");
    uint8_t in[64];
    rand_bytes(in, 64);

    std::vector<uint8_t> a(ctx->hash_size);
    std::vector<uint8_t> b(ctx->hash_size);

    ctx->func(in, 64, 0, a.data());

    size_t flips = 0;
    for (int bit = 0; bit < 512; ++bit) {
        uint8_t tmp[64];
        std::memcpy(tmp, in, 64);
        tmp[bit / 8] ^= 1 << (bit % 8);
        ctx->func(tmp, 64, 0, b.data());
        flips += popcount_buf(a.data(), b.data(), ctx->hash_size);
    }

    size_t bits = ctx->hash_size * 8;
    double avg = static_cast<double>(flips) / 512;
    printf("avg flipped bits: %.2f / %zu (%.2f%%)\n", avg, bits,
           100.0 * avg / bits);
}

// Teste de viés de bits
inline void test_bit_bias(const hash_test_ctx *ctx) {
    printf("\n[bit bias] - [ideal: <0.01]\n");
    const size_t samples = 20000;
    const size_t bits = ctx->hash_size * 8;

    std::vector<uint64_t> count(bits, 0);
    uint8_t in[64];
    std::vector<uint8_t> out(ctx->hash_size);

    for (size_t i = 0; i < samples; ++i) {
        rand_bytes(in, 64);
        ctx->func(in, 64, i, out.data());

        for (size_t b = 0; b < bits; ++b)
            if (out[b / 8] & (1 << (b % 8)))
                ++count[b];
    }

    double worst = 0.0;
    for (size_t b = 0; b < bits; ++b) {
        double p = static_cast<double>(count[b]) / samples;
        double bias = std::fabs(p - 0.5);
        if (bias > worst)
            worst = bias;
    }

    printf("max bias: %.6f\n", worst);
}

// Teste de chi-quadrado (primeiro byte)
inline void test_chi2(const hash_test_ctx *ctx) {
    printf("\n[chi2 distribution] - [ideal: ≃255 for 256 buckets]\n");
    const size_t samples = 50000;
    constexpr int BUCKETS = 256;
    uint64_t bucket[BUCKETS] = {0};

    uint8_t in[64];
    std::vector<uint8_t> out(ctx->hash_size);

    for (size_t i = 0; i < samples; ++i) {
        rand_bytes(in, 64);
        ctx->func(in, 64, i, out.data());
        ++bucket[out[0]];
    }

    double expected = static_cast<double>(samples) / BUCKETS;
    double chi2 = 0.0;
    for (int i = 0; i < BUCKETS; ++i) {
        double d = bucket[i] - expected;
        chi2 += (d * d) / expected;
    }

    printf("chi2: %.2f for %d buckets\n", chi2, BUCKETS);
}

// Teste de velocidade (single)
inline void test_speed(const hash_test_ctx *ctx) {
    printf("\n[speed single]\n");
    uint8_t in[64];
    rand_bytes(in, 64);

    std::vector<uint8_t> out(ctx->hash_size);
    size_t rounds = 200000;

    clock_t start = clock();
    for (size_t i = 0; i < rounds; ++i)
        ctx->func(in, 64, i, out.data());
    clock_t end = clock();

    double sec = static_cast<double>(end - start) / CLOCKS_PER_SEC;
    printf("hashes/sec: %.2f M\n", (rounds / sec) / 1e6);
}

// Teste de velocidade (bulk)
inline void test_speed_bulk(const hash_test_ctx *ctx) {
    printf("\n[speed bulk]\n");
    size_t n = 200000;

    std::vector<uint8_t> buf(n * 32);
    std::vector<uint8_t> out(ctx->hash_size);

    rand_bytes(buf.data(), n * 32);

    clock_t start = clock();
    for (size_t i = 0; i < n; ++i)
        ctx->func(buf.data() + i * 32, 32, i, out.data());
    clock_t end = clock();

    double sec = static_cast<double>(end - start) / CLOCKS_PER_SEC;
    printf("bulk hashes/sec: %.2f M\n", (n / sec) / 1e6);
}

// --- Geração de imagens ---
inline void hsv_to_rgb(double h, double s, double v, uint8_t *r, uint8_t *g,
                       uint8_t *b) {
    double c = v * s;
    double x = c * (1 - std::fabs(std::fmod(h / 60.0, 2) - 1));
    double m = v - c;

    double rr, gg, bb;
    if (h < 60) {
        rr = c;
        gg = x;
        bb = 0;
    } else if (h < 120) {
        rr = x;
        gg = c;
        bb = 0;
    } else if (h < 180) {
        rr = 0;
        gg = c;
        bb = x;
    } else if (h < 240) {
        rr = 0;
        gg = x;
        bb = c;
    } else if (h < 300) {
        rr = x;
        gg = 0;
        bb = c;
    } else {
        rr = c;
        gg = 0;
        bb = x;
    }

    *r = static_cast<uint8_t>((rr + m) * 255);
    *g = static_cast<uint8_t>((gg + m) * 255);
    *b = static_cast<uint8_t>((bb + m) * 255);
}

inline void generate_images(const hash_test_ctx *ctx) {
    printf("\n[randomness image 512x512] - [ideal: like tv noise]\n");
    std::filesystem::create_directories("/tmp/hashTest");

    const int W = 512, H = 512;
    std::vector<uint8_t> img(W * H);
    std::vector<uint8_t> hash(ctx->hash_size);

    uint64_t counter = 0;
    size_t pixel = 0;

    while (pixel < W * H) {
        ctx->func(&counter, sizeof(counter), counter, hash.data());

        for (size_t i = 0; i < ctx->hash_size && pixel < W * H; ++i)
            img[pixel++] = hash[i];

        ++counter;
    }

    FILE *f = std::fopen("/tmp/hashTest/randomness.ppm", "wb");
    std::fprintf(f, "P5\n%d %d\n255\n", W, H);
    std::fwrite(img.data(), 1, W * H, f);
    std::fclose(f);
    printf("image -> /tmp/hashTest/randomness.ppm\n");
}

inline void test_avalanche_matrix(const hash_test_ctx *ctx) {
    printf("\n[avalanche matrix] - [ideal: avg 0.5, min ≃ max ≃ 0.5]\n");
    const int in_bits = 256;
    const int out_bits = static_cast<int>(ctx->hash_size * 8);

    std::vector<int> matrix(in_bits * out_bits, 0);
    uint8_t base[32];
    std::vector<uint8_t> a(ctx->hash_size);
    std::vector<uint8_t> b(ctx->hash_size);

    const int samples = 2000;
    for (int s = 0; s < samples; ++s) {
        for (int i = 0; i < 32; ++i)
            base[i] = rand();
        ctx->func(base, 32, 0, a.data());

        for (int ib = 0; ib < in_bits; ++ib) {
            uint8_t tmp[32];
            std::memcpy(tmp, base, 32);
            tmp[ib / 8] ^= 1 << (ib % 8);
            ctx->func(tmp, 32, 0, b.data());

            for (int ob = 0; ob < out_bits; ++ob) {
                bool a_bit = (a[ob / 8] >> (ob % 8)) & 1;
                bool b_bit = (b[ob / 8] >> (ob % 8)) & 1;
                if (a_bit != b_bit)
                    ++matrix[ib * out_bits + ob];
            }
        }
    }

    double min = 1.0, max = 0.0, avg = 0.0;
    for (int i = 0; i < in_bits; ++i) {
        for (int j = 0; j < out_bits; ++j) {
            double p = static_cast<double>(matrix[i * out_bits + j]) / samples;
            if (p < min)
                min = p;
            if (p > max)
                max = p;
            avg += p;
        }
    }
    avg /= (in_bits * out_bits);
    printf("flip probability avg: %.4f (ideal 0.5)\n", avg);
    printf("min: %.4f max: %.4f\n", min, max);
}

inline void test_bit_independence(const hash_test_ctx *ctx) {
    printf("\n[bit independence] - [ideal: ≃0.5]\n");
    const size_t samples = 20000;
    const size_t bits = ctx->hash_size * 8;

    uint8_t input[64];
    std::vector<uint8_t> out(ctx->hash_size);

    uint64_t correlated = 0;
    uint64_t total = 0;

    for (size_t i = 0; i < samples; ++i) {
        rand_bytes(input, 64);
        ctx->func(input, 64, i, out.data());

        for (size_t a = 0; a < bits; ++a) {
            for (size_t b = a + 1; b < bits; ++b) {
                int A = (out[a / 8] >> (a % 8)) & 1;
                int B = (out[b / 8] >> (b % 8)) & 1;
                if (A == B)
                    ++correlated;
                ++total;
            }
        }
    }

    double ratio = static_cast<double>(correlated) / total;
    printf("correlation ratio: %.6f\n", ratio);
}

inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

inline void test_rotational(const hash_test_ctx *ctx) {
    printf("\n[rotational symmetry] - [ideal: ≃512]\n");
    uint64_t input = (static_cast<uint64_t>(rand()) << 32) | rand();
    std::vector<uint8_t> out1(ctx->hash_size), out2(ctx->hash_size);

    ctx->func(&input, 8, 0, out1.data());
    uint64_t rot = rotl64(input, 13);
    ctx->func(&rot, 8, 0, out2.data());

    size_t diff = popcount_buf(out1.data(), out2.data(), ctx->hash_size);
    printf("diff bits: %zu / %zu\n", diff, ctx->hash_size * 8);
}

inline void test_differential(const hash_test_ctx *ctx) {
    printf("\n[differential test] - [ideal: ≃512]\n");
    uint8_t base[64];
    rand_bytes(base, 64);

    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);
    ctx->func(base, 64, 0, a.data());

    size_t total = 0;
    for (int i = 0; i < 1000; ++i) {
        uint8_t tmp[64];
        std::memcpy(tmp, base, 64);
        int pos = rand() % 64;
        tmp[pos] ^= rand();
        ctx->func(tmp, 64, i, b.data());
        total += popcount_buf(a.data(), b.data(), ctx->hash_size);
    }

    double avg = static_cast<double>(total) / 1000;
    printf("avg diff bits: %.2f / %zu\n", avg, ctx->hash_size * 8);
}

inline void test_seed_diffusion(const hash_test_ctx *ctx) {
    printf("\n[seed diffusion] - [ideal: ≃512]\n");
    uint8_t input[64];
    rand_bytes(input, 64);

    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);
    ctx->func(input, 64, 1, a.data());
    ctx->func(input, 64, 2, b.data());

    size_t diff = popcount_buf(a.data(), b.data(), ctx->hash_size);
    printf("seed diff bits: %zu / %zu\n", diff, ctx->hash_size * 8);
}

inline void test_chi2_multibyte(const hash_test_ctx *ctx) {
    printf("\n[chi2 multi-byte] - [ideal: ≃255]\n");
    const size_t samples = 50000;
    uint64_t bucket[256] = {0};

    uint8_t in[64];
    std::vector<uint8_t> out(ctx->hash_size);

    for (size_t i = 0; i < samples; ++i) {
        rand_bytes(in, 64);
        ctx->func(in, 64, i, out.data());
        for (size_t j = 0; j < ctx->hash_size; ++j)
            ++bucket[out[j]];
    }

    double expected = static_cast<double>(samples * ctx->hash_size) / 256;
    double chi2 = 0.0;
    for (int i = 0; i < 256; ++i) {
        double d = bucket[i] - expected;
        chi2 += (d * d) / expected;
    }
    printf("chi2 total: %.2f\n", chi2);
}

inline void test_hamming_weight(const hash_test_ctx *ctx) {
    double ideal = ctx->hash_size * 4;
    printf("\n[hamming weight] - [ideal: ≃%.2f]\n", ideal);
    std::vector<uint8_t> out(ctx->hash_size);
    double total = 0.0;

    for (int i = 0; i < 10000; ++i) {
        uint64_t in = rand();
        ctx->func(&in, sizeof(in), 0, out.data());

        int weight = 0;
        for (size_t j = 0; j < ctx->hash_size; ++j)
            weight += std_popcount8(out[j]);
        total += weight;
    }

    double avg = total / 10000;
    printf("avg weight %.2f / %.2f\n", avg, ideal);
}

inline void test_sequential_correlation(const hash_test_ctx *ctx) {
    printf("\n[sequential correlation] - [ideal: ≃%.2f]\n",
           static_cast<double>(ctx->hash_size) * 4);
    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);
    double total = 0.0;

    for (uint64_t i = 0; i < 50000; ++i) {
        ctx->func(&i, sizeof(i), 0, a.data());
        uint64_t j = i + 1;
        ctx->func(&j, sizeof(j), 0, b.data());
        total += popcount_buf(a.data(), b.data(), ctx->hash_size);
    }

    double avg = total / 50000;
    printf("avg diff %.2f / %.2f\n", avg,
           static_cast<double>(ctx->hash_size) * 4);
}

inline void test_long_range_avalanche(const hash_test_ctx *ctx) {
    printf("\n[long range avalanche] - [ideal: ≃%.2f]\n",
           static_cast<double>(ctx->hash_size) * 4);
    uint8_t input[64] = {0};
    uint8_t mask[64];
    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);

    double total = 0.0;
    for (int i = 0; i < 20000; ++i) {
        for (int j = 0; j < 64; ++j)
            mask[j] = rand();
        ctx->func(input, 64, 0, a.data());

        uint8_t tmp[64];
        for (int j = 0; j < 64; ++j)
            tmp[j] = input[j] ^ mask[j];
        ctx->func(tmp, 64, 0, b.data());

        total += popcount_buf(a.data(), b.data(), ctx->hash_size);
    }

    double avg = total / 20000;
    printf("avg diff %.2f / %.2f\n", avg,
           static_cast<double>(ctx->hash_size) * 4);
}

inline void test_low_entropy(const hash_test_ctx *ctx) {
    printf("\n[low entropy] - [ideal: ≃%d]\n",
           static_cast<int>(ctx->hash_size) * 4);
    uint8_t patterns[4] = {0x00, 0xFF, 0xAA, 0x55};
    uint8_t buf[64];
    std::vector<uint8_t> out(ctx->hash_size);

    for (int p = 0; p < 4; ++p) {
        std::memset(buf, patterns[p], 64);
        ctx->func(buf, 64, 0, out.data());

        int ones = 0;
        for (size_t i = 0; i < ctx->hash_size; ++i)
            ones += std_popcount8(out[i]);
        printf("pattern %02x weight %d\n", patterns[p], ones);
    }
}

inline void test_fixed_points(const hash_test_ctx *ctx) {
    printf("\n[fixed point] - [ideal: 0]\n");
    std::vector<uint8_t> out(ctx->hash_size);
    int found = 0;

    for (uint64_t i = 0; i < 100000; ++i) {
        ctx->func(&i, sizeof(i), 0, out.data());
        if (std::memcmp(out.data(), &i, sizeof(i)) == 0)
            ++found;
    }
    printf("fixed points %d\n", found);
}

inline void test_cycle(const hash_test_ctx *ctx) {
    printf("\n[cycle test] - [ideal: 0]\n");
    uint8_t tortoise[64] = {0};
    uint8_t hare[64] = {0};
    std::vector<uint8_t> out1(ctx->hash_size), out2(ctx->hash_size);

    std::memcpy(hare, tortoise, 64);
    for (int i = 0; i < 1000000; ++i) {
        ctx->func(tortoise, 64, 0, out1.data());
        std::memcpy(tortoise, out1.data(), 64);

        ctx->func(hare, 64, 0, out1.data());
        ctx->func(out1.data(), 64, 0, out2.data());
        std::memcpy(hare, out2.data(), 64);

        if (std::memcmp(tortoise, hare, 64) == 0) {
            printf("cycle detected around iteration %d\n", i);
            return;
        }
    }
    printf("no cycle detected\n");
}

inline double entropy_window(const uint8_t *data, int len) {
    int freq[256] = {0};
    for (int i = 0; i < len; ++i)
        freq[data[i]]++;

    double h = 0.0;
    for (int i = 0; i < 256; ++i) {
        if (!freq[i])
            continue;
        double p = static_cast<double>(freq[i]) / len;
        h -= p * std::log2(p);
    }
    return h;
}

inline void test_sliding_entropy(const hash_test_ctx *ctx) {
    printf("\n[sliding entropy] - [ideal: >4.875 per window (cap is 5 per "
           "window)]\n");
    std::vector<uint8_t> out(ctx->hash_size);
    uint64_t in = rand();
    ctx->func(&in, sizeof(in), 0, out.data());

    int window = 32;
    for (size_t i = 0; i + window <= ctx->hash_size; i += window) {
        double e = entropy_window(out.data() + i, window);
        printf("window %zu entropy %.4f\n", i, e);
    }
}

inline void test_byte_pair(const hash_test_ctx *ctx) {
    printf("\n[byte pair distribution] - [ideal: ≃%d]\n", 256 * 256);
    int bucket[256][256] = {{0}};
    std::vector<uint8_t> out(ctx->hash_size);

    int samples = 20000;
    for (int i = 0; i < samples; ++i) {
        uint64_t in = rand();
        ctx->func(&in, sizeof(in), 0, out.data());
        for (size_t j = 0; j + 1 < ctx->hash_size; ++j)
            ++bucket[out[j]][out[j + 1]];
    }

    double expected = static_cast<double>(samples) *
                      (static_cast<int>(ctx->hash_size) - 1) / (256 * 256);
    double chi2 = 0.0;
    for (int i = 0; i < 256; ++i) {
        for (int j = 0; j < 256; ++j) {
            double diff = bucket[i][j] - expected;
            chi2 += diff * diff / expected;
        }
    }
    printf("chi2 pair %.2f\n", chi2);
}

inline void test_differential_cluster(const hash_test_ctx *ctx) {
    int ideal_min = 1;
    int ideal_max = static_cast<int>(ctx->hash_size * 8 / 6);
    printf("\n[differential cluster] - [ideal: min ≃%d max ≃%d]\n", ideal_min,
           ideal_max);

    std::vector<int> cluster(ctx->hash_size * 8, 0);
    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);
    uint8_t input[32] = {0};

    for (int bit = 0; bit < 256; ++bit) {
        std::memset(input, 0, 32);
        ctx->func(input, 32, 0, a.data());
        input[bit / 8] ^= 1 << (bit % 8);
        ctx->func(input, 32, 0, b.data());

        for (size_t i = 0; i < ctx->hash_size; ++i) {
            uint8_t d = a[i] ^ b[i];
            for (int k = 0; k < 8; ++k)
                if (d & (1 << k))
                    ++cluster[i * 8 + k];
        }
    }

    int min = INT_MAX, max = 0;
    for (size_t i = 0; i < ctx->hash_size * 8; ++i) {
        if (cluster[i] < min)
            min = cluster[i];
        if (cluster[i] > max)
            max = cluster[i];
    }
    printf("cluster min %d max %d\n", min, max);
}

inline void generate_bit_influence_heatmap(const hash_test_ctx *ctx) {
    printf("\n[bit influence heatmap] - [ideal: homogeneous monochromatic "
           "color]\n");
    const int in_bits = 256;
    const int out_bits = static_cast<int>(ctx->hash_size * 8);

    std::vector<int> matrix(in_bits * out_bits, 0);
    uint8_t base[32];
    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);

    const int samples = 2000;
    for (int s = 0; s < samples; ++s) {
        for (int i = 0; i < 32; ++i)
            base[i] = rand();
        ctx->func(base, 32, 0, a.data());

        for (int ib = 0; ib < in_bits; ++ib) {
            uint8_t tmp[32];
            std::memcpy(tmp, base, 32);
            tmp[ib / 8] ^= 1 << (ib % 8);
            ctx->func(tmp, 32, 0, b.data());

            for (int ob = 0; ob < out_bits; ++ob) {
                if ((a[ob / 8] ^ b[ob / 8]) & (1 << (ob % 8)))
                    ++matrix[ib * out_bits + ob];
            }
        }
    }

    std::filesystem::create_directories("/tmp/hashTest");
    FILE *f = std::fopen("/tmp/hashTest/bit_influence.ppm", "wb");
    std::fprintf(f, "P5\n%d %d\n255\n", out_bits, in_bits);

    for (int y = 0; y < in_bits; ++y) {
        for (int x = 0; x < out_bits; ++x) {
            double p = static_cast<double>(matrix[y * out_bits + x]) / samples;
            uint8_t v = static_cast<uint8_t>(p * 255);
            std::fwrite(&v, 1, 1, f);
        }
    }
    std::fclose(f);
    printf("heatmap -> /tmp/hashTest/bit_influence.ppm\n");
}

inline void test_state_symmetry(const hash_test_ctx *ctx) {
    printf("\n[state symmetry] - [ideal: ≃%d]\n",
           static_cast<int>(ctx->hash_size) * 4);
    uint8_t input[64];
    uint8_t rot[64];
    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);

    double total = 0.0;
    int tests = 0;
    const int samples = 20000;

    auto rotl8 = [](uint8_t x, int r) { return (x << r) | (x >> (8 - r)); };

    for (int s = 0; s < samples; ++s) {
        for (int i = 0; i < 64; ++i)
            input[i] = rand();
        ctx->func(input, 64, 0, a.data());

        for (int r = 1; r < 8; ++r) {
            for (int i = 0; i < 64; ++i)
                rot[i] = rotl8(input[i], r);
            ctx->func(rot, 64, 0, b.data());
            total += popcount_buf(a.data(), b.data(), ctx->hash_size);
            ++tests;
        }
    }

    double avg = total / tests;
    printf("rotational diff bits: %.2f / %.2f\n", avg,
           static_cast<double>(ctx->hash_size) * 4);
}

inline void test_state_symmetry_permutation(const hash_test_ctx *ctx) {
    printf("\n[state symmetry permutation] - [ideal: ~=%d]\n",
           static_cast<int>(ctx->hash_size) * 4);
    uint8_t input[64];
    uint8_t perm[64];
    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);

    double total = 0.0;
    const int samples = 20000;

    for (int s = 0; s < samples; ++s) {
        for (int i = 0; i < 64; ++i)
            input[i] = rand();
        ctx->func(input, 64, 0, a.data());

        for (int i = 0; i < 64; ++i)
            perm[i] = input[63 - i];
        ctx->func(perm, 64, 0, b.data());
        total += popcount_buf(a.data(), b.data(), ctx->hash_size);
    }

    double avg = total / samples;
    printf("permutation diff bits %.2f / %.2f\n", avg,
           static_cast<double>(ctx->hash_size) * 4);
}

inline void test_bit_influence_variance(const hash_test_ctx *ctx) {
    printf("\n[bit influence variance] - [ideal: mean ≃0.5; lower variance is "
           "better]\n");
    const int in_bits = 256;
    const int out_bits = static_cast<int>(ctx->hash_size * 8);

    std::vector<int> matrix(in_bits * out_bits, 0);
    uint8_t base[32];
    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);

    const int samples = 2000;
    for (int s = 0; s < samples; ++s) {
        for (int i = 0; i < 32; ++i)
            base[i] = rand();
        ctx->func(base, 32, 0, a.data());

        for (int ib = 0; ib < in_bits; ++ib) {
            uint8_t tmp[32];
            std::memcpy(tmp, base, 32);
            tmp[ib / 8] ^= 1 << (ib % 8);
            ctx->func(tmp, 32, 0, b.data());

            for (int ob = 0; ob < out_bits; ++ob) {
                if ((a[ob / 8] ^ b[ob / 8]) & (1 << (ob % 8)))
                    ++matrix[ib * out_bits + ob];
            }
        }
    }

    double mean = 0.0, var = 0.0;
    const int total = in_bits * out_bits;

    for (int i = 0; i < total; ++i) {
        double p = static_cast<double>(matrix[i]) / samples;
        mean += p;
    }
    mean /= total;

    for (int i = 0; i < total; ++i) {
        double p = static_cast<double>(matrix[i]) / samples;
        double d = p - mean;
        var += d * d;
    }
    var /= total;

    printf("mean influence: %.6f\n", mean);
    printf("variance: %.8f\n", var);
}

inline void generate_color_image(const hash_test_ctx *ctx) {
    printf("\n[randomness color image 512x512] - [ideal: colorful tv noise]\n");
    std::filesystem::create_directories("/tmp/hashTest");

    const int W = 512, H = 512;
    std::vector<uint8_t> img(W * H * 3);
    std::vector<uint8_t> hash(ctx->hash_size);

    uint64_t counter = 0;
    size_t pixel = 0;

    while (pixel < W * H) {
        ctx->func(&counter, sizeof(counter), counter, hash.data());

        for (size_t i = 0; i + 2 < ctx->hash_size && pixel < W * H; i += 3) {
            img[pixel * 3 + 0] = hash[i];
            img[pixel * 3 + 1] = hash[i + 1];
            img[pixel * 3 + 2] = hash[i + 2];
            ++pixel;
        }
        ++counter;
    }

    FILE *f = std::fopen("/tmp/hashTest/randomness_color.ppm", "wb");
    std::fprintf(f, "P6\n%d %d\n255\n", W, H);
    std::fwrite(img.data(), 1, W * H * 3, f);
    std::fclose(f);
    printf("image -> /tmp/hashTest/randomness_color.ppm\n");
}

inline void generate_bitplane_image(const hash_test_ctx *ctx) {
    printf("\n[bitplane image] - [ideal: random pattern without lines or "
           "geometrical shapes]\n");
    std::filesystem::create_directories("/tmp/hashTest");

    int W = static_cast<int>(ctx->hash_size * 8);
    int H = 512;
    std::vector<uint8_t> img(W * H);
    std::vector<uint8_t> hash(ctx->hash_size);

    uint64_t counter = 0;
    for (int y = 0; y < H; ++y) {
        ctx->func(&counter, sizeof(counter), counter, hash.data());

        for (int x = 0; x < W; ++x) {
            int byte = x / 8;
            int bit = x % 8;
            img[y * W + x] = (hash[byte] & (1 << bit)) ? 255 : 0;
        }
        ++counter;
    }

    FILE *f = std::fopen("/tmp/hashTest/bitplane.ppm", "wb");
    std::fprintf(f, "P5\n%d %d\n255\n", W, H);
    std::fwrite(img.data(), 1, W * H, f);
    std::fclose(f);
    printf("image -> /tmp/hashTest/bitplane.ppm\n");
}

inline void test_permutation(const hash_test_ctx *ctx) {
    printf("\n[permutation test] - [ideal: %d]\n",
           static_cast<int>(ctx->hash_size) * 4);
    uint8_t input[64];
    uint8_t perm[64];
    std::vector<uint8_t> a(ctx->hash_size), b(ctx->hash_size);

    double total = 0.0;
    const int samples = 20000;

    for (int s = 0; s < samples; ++s) {
        for (int i = 0; i < 64; ++i)
            input[i] = rand();
        ctx->func(input, 64, 0, a.data());

        for (int i = 0; i < 64; ++i)
            perm[i] = input[63 - i];
        ctx->func(perm, 64, 0, b.data());

        total += popcount_buf(a.data(), b.data(), ctx->hash_size);
    }

    double avg = total / samples;
    printf("diff bits: %.2f / %.2f\n", avg,
           static_cast<double>(ctx->hash_size) * 4);
}

// Executa todos os testes
inline void ht_run_all(hash_test_ctx *ctx) {
    // Inicializa o gerador com semente (time + random_device)
    auto &rng = get_rng();
    rng.seed(static_cast<uint64_t>(std::time(nullptr)) ^
             std::random_device{}());

    printf("\n============================\n");
    printf("HASH TEST: %s\n", ctx->name);
    printf("============================\n");

    test_entropy(ctx);
    test_collisions(ctx);
    test_avalanche(ctx);
    test_bit_bias(ctx);
    test_chi2(ctx);
    test_speed(ctx);
    test_speed_bulk(ctx);
    test_avalanche_matrix(ctx);
    test_bit_independence(ctx);
    test_rotational(ctx);
    test_differential(ctx);
    test_seed_diffusion(ctx);
    test_chi2_multibyte(ctx);
    test_hamming_weight(ctx);
    test_sequential_correlation(ctx);
    test_long_range_avalanche(ctx);
    test_low_entropy(ctx);
    test_fixed_points(ctx);
    test_cycle(ctx);
    test_sliding_entropy(ctx);
    test_byte_pair(ctx);
    test_differential_cluster(ctx);
    generate_images(ctx);
    generate_bit_influence_heatmap(ctx);
    test_state_symmetry(ctx);
    test_state_symmetry_permutation(ctx);
    test_bit_influence_variance(ctx);
    generate_bitplane_image(ctx);
    generate_color_image(ctx);
    test_permutation(ctx);
}

} // namespace hash_test
