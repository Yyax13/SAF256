#include "hash_test.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

using std::array;
using bytes_t = struct {
    unsigned char *b;
    size_t len;
};

class Helper {
  public:
    static size_t wrap_idx(size_t x, size_t l) {
        while (x >= l)
            x -= l;

        return x;
    }

    static uint64_t join64(const array<uint8_t, 8> b) {
        return (static_cast<uint64_t>(b[0]) << 56) |
               (static_cast<uint64_t>(b[1]) << 48) |
               (static_cast<uint64_t>(b[2]) << 40) |
               (static_cast<uint64_t>(b[3]) << 32) |
               (static_cast<uint64_t>(b[4]) << 24) |
               (static_cast<uint64_t>(b[5]) << 16) |
               (static_cast<uint64_t>(b[6]) << 8) |
               (static_cast<uint64_t>(b[7]));
    }

    static void split(const uint64_t x, uint8_t b[8]) {
        b[0] = x >> 56;
        b[1] = x >> 48;
        b[2] = x >> 40;
        b[3] = x >> 32;
        b[4] = x >> 24;
        b[5] = x >> 16;
        b[6] = x >> 8;
        b[7] = x;
    }
};

class Mixers {
  private:
    static inline uint64_t rotl64(uint64_t x, uint8_t n) {
        return std::rotl(x, n);
    }

    static inline uint64_t rotr64(uint64_t x, uint8_t n) {
        return std::rotr(x, n);
    }

  public:
    static uint64_t fmix64(uint64_t w) {
        w ^= w >> 31;
        w *= 0x85ebca6bdeadbeef;
        w ^= w >> 27;
        w *= 0x1f4dbfc7125e4b59;
        w ^= w >> 11;

        return w;
    }

    static uint64_t xorshift64(uint64_t w) {
        w ^= w << 13;
        w ^= w >> 7;
        w ^= w << 17;
        w ^= w >> 38;
        w ^= w << 24;
        w ^= w >> 54;

        return w;
    }

    static uint8_t xorshift8(uint8_t w) {
        w ^= w << 3;
        w ^= w >> 7;
        w ^= w << 4;

        return w;
    }

    static uint64_t quickmix64(uint64_t w) {
        auto a = w;
        auto b = w ^ 0x13df12fadc3459ab;

        a = a + b;
        b = b ^ a;
        a ^= rotr64(w, 59);
        b = rotl64(a, 26);

        return w;
    };

    static uint64_t flavourmix64(uint64_t w, uint64_t s) {
        w ^= s;
        s *= w >> 17;
        w ^= s << 31;
        w ^= quickmix64(s);

        return w;
    }

    static uint64_t selfmix64(uint64_t w) {
        uint8_t mw[8];
        Helper::split(xorshift64(w), mw);

        for (size_t i = 0; i < 8; i++) {
            auto o = mw[i];
            mw[i] ^= xorshift8(mw[(i + 2) & 7] >> 3);
            mw[(i + 1) & 7] ^= o;
        }

        array<uint8_t, 8> nw;
        std::copy(std::begin(mw), std::end(mw), nw.begin());
        return Helper::join64(nw);
    }
};

class SAF256 {
  public:
    using stateLike = array<uint64_t, 4>;

  private:
    const uint64_t pseed;
    const stateLike stateBase = {
        0xc49c1e3d634b3bd9,
        0xa35e57e3d9945bfd,
        0x4a0394796079e4c9,
        0xbaf8e851f5a05507,
    };

    stateLike seed(const uint64_t seed) {
        stateLike out;
        for (int i = 0; i < stateBase.size(); i++)
            out[i] = Mixers::flavourmix64(stateBase[i], seed);

        return out;
    };

    stateLike absorb(stateLike state, const bytes_t data) {
        constexpr size_t mask = 4 - 1;
        for (int i = 0; i < data.len; i++) {
            array<uint8_t, 8> b = {
                data.b[i],
                data.b[Helper::wrap_idx(i + 1, data.len)],
                data.b[Helper::wrap_idx(i + 2, data.len)],
                data.b[Helper::wrap_idx(i + 3, data.len)],
                data.b[Helper::wrap_idx(i + 4, data.len)],
                data.b[Helper::wrap_idx(i + 5, data.len)],
                data.b[Helper::wrap_idx(i + 6, data.len)],
                data.b[Helper::wrap_idx(i + 7, data.len)],
            };

            state[i & mask] =
                Mixers::flavourmix64(state[i & mask], Helper::join64(b));
        }

        return state;
    };

    stateLike finalize(stateLike state) {
        constexpr size_t mask = 4 - 1;
        for (int i = 0; i < state.size(); i++) {
            state[i] = Mixers::flavourmix64(state[i], state[(i + 2) & mask]);
            state[i] = Mixers::selfmix64(state[(i + 2) & mask]);
            state[(i + 1) & mask] ^= Mixers::xorshift64(state[i]);
            state[(i + 3) & mask] ^= Mixers::quickmix64(state[i]);
        }

        return state;
    };

  public:
    SAF256(uint64_t s) : pseed(s) {}

    stateLike hash(const bytes_t input) {
        stateLike state = seed(pseed);
        state = absorb(state, input);

        return finalize(state);
    }

    void bench(uint64_t rounds) {
        volatile uint64_t sink = 1;
        unsigned char rawSrc[64] = {
            0x7A, 0x3F, 0x91, 0xD4, 0x28, 0xE6, 0x5B, 0xC0, 0x14, 0xAF, 0x62,
            0x39, 0xF8, 0x05, 0xCD, 0x77, 0xB2, 0x4E, 0x18, 0x93, 0x6D, 0xA1,
            0x0F, 0x56, 0xE3, 0x29, 0x84, 0xDA, 0x70, 0x1C, 0xB7, 0x45, 0x9F,
            0x02, 0x68, 0xD9, 0x31, 0xFC, 0x87, 0x12, 0x5E, 0xA8, 0xC4, 0x76,
            0x0B, 0xED, 0x53, 0x99, 0x24, 0xF1, 0x3A, 0x60, 0xB5, 0x8C, 0x16,
            0xCE, 0x47, 0xAA, 0x35, 0xF7, 0x69, 0x13, 0xDB, 0x80};

        bytes_t src = {.b = static_cast<unsigned char *>(rawSrc), .len = 64};

        auto start = std::chrono::high_resolution_clock::now();

        for (uint64_t i = 0; i < rounds; i++) {
            auto x = hash(src);
            sink += x[0];
        }

        auto end = std::chrono::high_resolution_clock::now();

        double seconds = std::chrono::duration<double>(end - start).count();
        double bytes = rounds * 64;

        printf("\nSAF256 Benchmark\n\n");
        printf("checksum: %lu\n", sink);
        printf("rounds: %" PRIu64 "\n", rounds);
        printf("time: %.5f s\n", seconds);
        printf("throughput: %.5f GB/s\n", bytes / seconds / 1e9);
        printf("avg time/hash: %.5f ns/hash\n\n", (seconds * 1e9) / rounds);
    }
};

void SAF256_wrapper(void *data, size_t len, uint64_t seed, void *out) {
    SAF256 h(seed);

    SAF256::stateLike result =
        h.hash({.b = static_cast<unsigned char *>(data), .len = len});

    memcpy(out, &result, sizeof(result));
}

int usage(char *argv0) {
    printf("Usage: %s <bench | quality>\n", argv0);
    return 0;
}

int main(int argc, char *argv[]) {
    hash_test::hash_test_ctx ctx = {
        .name = "SAF256",
        .hash_size = 32,
        .func = SAF256_wrapper,
    };

    if (argc < 2)
        return usage(argv[0]);

    std::string mode(argv[1]);

    if (mode != "bench" && mode != "quality")
        return usage(argv[0]);

    if (mode == "bench") {
        SAF256 *h = new SAF256(0xdeadbeef13371337);
        h->bench(1 << 24);
    } else
        hash_test::ht_run_all(&ctx);

    return 0;
}
