/**
 * kccl_test_half.h - binary16 / bfloat16 <-> float conversion for tests.
 * Rounds to nearest even, as IEEE 754 does; header-only so the test plugin
 * and the tests that check it agree bit for bit.
 */
#pragma once

#include <stdint.h>
#include <string.h>

static inline float kccl_test_h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, f;
    if (e == 0) {
        if (m == 0) {
            f = s;
        } else {                      /* subnormal: normalise */
            e = 127 - 15 + 1;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            f = s | (e << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        f = s | 0x7f800000u | (m << 13);
    } else {
        f = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t kccl_test_f2h(float x) {
    uint32_t f;
    memcpy(&f, &x, sizeof(f));
    const uint16_t s = (uint16_t)((f >> 16) & 0x8000u);
    const uint32_t fe = (f >> 23) & 0xffu;
    uint32_t m = f & 0x7fffffu;
    if (fe == 0xffu) return (uint16_t)(s | 0x7c00u | (m ? 0x200u : 0));
    const int32_t e = (int32_t)fe - 127 + 15;
    if (e >= 31) return (uint16_t)(s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return s;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e);
        uint32_t hm = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u))) hm++;
        return (uint16_t)(s | hm);
    }
    uint16_t h = (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++;
    return h;
}

static inline float kccl_test_bf2f(uint16_t b) {
    const uint32_t f = (uint32_t)b << 16;
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static inline uint16_t kccl_test_f2bf(float x) {
    uint32_t f;
    memcpy(&f, &x, sizeof(f));
    if ((f & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((f >> 16) | 0x40u);
    return (uint16_t)((f + 0x7fffu + ((f >> 16) & 1u)) >> 16);
}
