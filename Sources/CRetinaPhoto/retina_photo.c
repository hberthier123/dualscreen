#include "retina_photo.h"
#include "bitshuffle_internals.h"
#include <string.h>
#if defined(__SSE2__) || defined(__SSSE3__) || defined(__BMI2__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

typedef uint32_t __attribute__((aligned(1), may_alias)) px;
enum { BLOCK = RETINA_PHOTO_BLOCK, BLOCK_BYTES = BLOCK * 4, MAX_CODED = 8 + BLOCK_BYTES };

// Field-wise arithmetic on packed words: H marks the top bit of every field, L the bottom bit of every zigzagged
// field. Clearing/setting the top bits keeps carries and borrows inside their field; the xor restores the top bit.
#define H10 0xA0080200u  // 10-bit fields end at bits 9, 19, 29; the 2-bit alpha field at bit 31
#define L10 0x00100401u
#define H8 0x80808080u
#define L8 0x01010101u
static inline uint32_t sub10(uint32_t a, uint32_t b) { return ((a | H10) - (b & ~H10)) ^ ((a ^ ~b) & H10); }
static inline uint32_t add10(uint32_t a, uint32_t b) { return ((a & ~H10) + (b & ~H10)) ^ ((a ^ b) & H10); }
static inline uint32_t sub8(uint32_t a, uint32_t b) { return ((a | H8) - (b & ~H8)) ^ ((a ^ ~b) & H8); }
static inline uint32_t add8(uint32_t a, uint32_t b) { return ((a & ~H8) + (b & ~H8)) ^ ((a ^ b) & H8); }
// Zigzag of the three colour fields; the alpha difference (bits 30-31, zero for opaque pictures) passes through.
static inline uint32_t zig10(uint32_t v) { return (((v << 1) & 0x3FEFFBFEu) ^ (((v >> 9) & L10) * 0x3FFu)) | (v & 0xC0000000u); }
static inline uint32_t unzig10(uint32_t z) { return (((z >> 1) & 0x1FF7FDFFu) ^ ((z & L10) * 0x3FFu)) | (z & 0xC0000000u); }
// Layout 2, for 10-bit pictures that came from 8-bit sources (codes about 4 apart): the colour difference d is
// stored as zigzag(q) in the field's top 8 bits and zigzag(e) in its low 2, with d = 4q + e and e in -2...1. A step
// of one source code then sets one bit instead of two or three spread over four planes.
#define TWO10 0x00200802u  // 2 in every colour field
#define LOW2 0x00300C03u   // the low 2 bits of every colour field
// Green folding (bits 4 and 5 of the layout): the blue / red q is stored minus the green q. `m` covers the q of the
// fields that take it (0xFF blue, 0xFF << 20 red); with m = 0 nothing changes. The q fields sit 10 bits apart with
// 2 spare bits above each, which absorb the borrow or carry. (Shifts and masks only: a 32-bit vector multiply
// costs a fifth of the decode on the display Mac's CPU.)
static inline uint32_t split10(uint32_t d, uint32_t m) {
    uint32_t t = add10(d, TWO10);
    uint32_t x = (t ^ TWO10) & LOW2;  // e, 2-bit two's complement
    uint32_t ez = ((x & L10) << 1) ^ (((x >> 1) & L10) * 3u);
    uint32_t q = (t >> 2) & 0x0FF3FCFFu;  // q, 8-bit two's complement in the low 8 bits of each field
    uint32_t g = (q >> 10) & 0xFFu;
    q = ((q | 0x10040100u) - ((g | g << 20) & m)) & 0x0FF3FCFFu;
    uint32_t zq = ((q << 1) & 0x0FE3F8FEu) ^ (((q >> 7) & L10) * 0xFFu);
    return (zq << 2) | ez | (d & 0xC0000000u);
}
static inline uint32_t join10(uint32_t z, uint32_t m) {
    uint32_t ez = z & LOW2;
    uint32_t x = ((ez >> 1) & L10) ^ ((ez & L10) * 3u);
    uint32_t zq = (z >> 2) & 0x0FF3FCFFu;
    uint32_t q = ((zq >> 1) & 0x07F1FC7Fu) ^ ((zq & L10) * 0xFFu);
    uint32_t g = (q >> 10) & 0xFFu;
    q = (q + ((g | g << 20) & m)) & 0x0FF3FCFFu;
    return sub10((q << 2) | (x ^ TWO10), TWO10) | (z & 0xC0000000u);
}
static inline uint32_t zig8(uint32_t v) { return ((v << 1) & 0xFEFEFEFEu) ^ (((v >> 7) & L8) * 0xFFu); }
static inline uint32_t unzig8(uint32_t z) { return ((z >> 1) & 0x7F7F7F7Fu) ^ ((z & L8) * 0xFFu); }
// 8-bit fields: bits 4 and 5 of the layout say that the blue (byte 0) / red (byte 2) difference is stored minus the
// green one (byte 1). The mask covers the bytes that take it; with mask 0 both functions return d.
static inline uint32_t green_mask(int layout) { return ((layout >> 4) & 1 ? 0xFFu : 0) | ((layout >> 5) & 1 ? 0x00FF0000u : 0); }
static inline uint32_t green_mask10(int layout) { return ((layout >> 4) & 1 ? 0xFFu : 0) | ((layout >> 5) & 1 ? 0x0FF00000u : 0); }
static inline uint32_t fold8(uint32_t d, uint32_t m) { uint32_t g = (d >> 8) & 0xFFu; return sub8(d, (g | g << 16) & m); }
static inline uint32_t unfold8(uint32_t d, uint32_t m) { uint32_t g = (d >> 8) & 0xFFu; return add8(d, (g | g << 16) & m); }

// Residual of words [k, k + n) of the strip into r (n <= BLOCK).
static void residual(const px *s, uint32_t *r, size_t k, size_t n, size_t width, int mode) {
    int layout = mode & 15;
    uint32_t m = green_mask(mode), m10 = green_mask10(mode);
    size_t i = 0;
    for (; i < n && k + i < width; i++) {  // row 0: left neighbour
        uint32_t cur = s[k + i], left = k + i ? s[k + i - 1] : 0;
        r[i] = layout == 1 ? zig8(fold8(sub8(cur, left), m)) : layout == 2 ? split10(sub10(cur, left), m10) : zig10(sub10(cur, left));
    }
    if (i == n) return;
    k += i;
    r += i;
    n -= i;
    i = 0;
    const px *cur = s + k, *up = s + (k - width);
    if (layout == 1 && m) { for (; i < n; i++) r[i] = zig8(fold8(sub8(cur[i], up[i]), m)); }
    else if (layout == 1) { for (; i < n; i++) r[i] = zig8(sub8(cur[i], up[i])); }
    else if (layout == 2 && m10) { for (; i < n; i++) r[i] = split10(sub10(cur[i], up[i]), m10); }
    else if (layout == 2) { for (; i < n; i++) r[i] = split10(sub10(cur[i], up[i]), 0); }
    else { for (; i < n; i++) r[i] = zig10(sub10(cur[i], up[i])); }
}

// Pixels [k, k + n) of the strip from their residual r; `left` carries the row-0 predictor between blocks.
static void restore(const uint32_t *r, px *d, size_t k, size_t n, size_t width, int mode, uint32_t *left) {
    int layout = mode & 15;
    uint32_t m = green_mask(mode), m10 = green_mask10(mode);
    size_t i = 0;
    for (; i < n && k + i < width; i++) {  // row 0: left neighbour
        *left = layout == 1 ? add8(*left, unfold8(unzig8(r[i]), m)) : add10(*left, layout == 2 ? join10(r[i], m10) : unzig10(r[i]));
        d[k + i] = *left;
    }
    if (i == n) return;
    k += i;
    r += i;
    n -= i;
    i = 0;
    if (width >= BLOCK) {
        // The row above lies at least a block behind: the words being written never feed this block's own sums.
        px *restrict cur = d + k;
        const px *restrict up = d + k - width;
        if (layout == 1 && m) { for (; i < n; i++) cur[i] = add8(unfold8(unzig8(r[i]), m), up[i]); }
        else if (layout == 1) { for (; i < n; i++) cur[i] = add8(unzig8(r[i]), up[i]); }
        else if (layout == 2 && m10) { for (; i < n; i++) cur[i] = add10(join10(r[i], m10), up[i]); }
        else if (layout == 2) { for (; i < n; i++) cur[i] = add10(join10(r[i], 0), up[i]); }
        else { for (; i < n; i++) cur[i] = add10(unzig10(r[i]), up[i]); }
    } else {
        for (; i < n; i++) {
            uint32_t above = d[k + i - width];
            d[k + i] = layout == 1 ? add8(unfold8(unzig8(r[i]), m), above) : add10(layout == 2 ? join10(r[i], m10) : unzig10(r[i]), above);
        }
    }
}

// Stream aligned, write-only rows on x86. The packed source can start at any byte in a record.
static inline void emit(px *dst, const void *src, size_t n, int stream) {
#if defined(__AVX2__)
    if (stream && ((uintptr_t)dst & 31) == 0 && (n & 7) == 0) {
        const uint8_t *bytes = src;
        for (size_t j = 0; j < n; j += 8)
            _mm256_stream_si256((__m256i *)(dst + j), _mm256_loadu_si256((const __m256i_u *)(bytes + 4 * j)));
        return;
    }
#elif defined(__SSE2__)
    if (stream && ((uintptr_t)dst & 15) == 0 && (n & 3) == 0) {
        const uint8_t *bytes = src;
        for (size_t j = 0; j < n; j += 4)
            _mm_stream_si128((__m128i *)(dst + j), _mm_loadu_si128((const __m128i_u *)(bytes + 4 * j)));
        return;
    }
#endif
    memcpy(dst, src, 4 * n);
}
static inline void emitted(void) {
#if defined(__AVX2__) || defined(__SSE2__)
    _mm_sfence();
#endif
}

// The same as `restore`, for a write-only strip: `above` (width words, kept by the caller across the pieces of one
// strip) holds the latest finished pixel of every column, so the row above is read from it and never from the strip.
static void restore_via(const uint32_t *r, px *d, size_t k, size_t n, size_t width, int mode, uint32_t *left,
                        uint32_t *above) {
    int layout = mode & 15;
    uint32_t m = green_mask(mode), m10 = green_mask10(mode);
    for (size_t i = 0; i < n;) {
        size_t p = k + i, x = p % width;
        size_t len = n - i < width - x ? n - i : width - x;
        uint32_t *restrict a = above + x;
        const uint32_t *restrict q = r + i;
        if (p < width) {  // row 0: left neighbour
            uint32_t l = *left;
            for (size_t j = 0; j < len; j++) {
                l = layout == 1 ? add8(l, unfold8(unzig8(q[j]), m)) : add10(l, layout == 2 ? join10(q[j], m10) : unzig10(q[j]));
                a[j] = l;
            }
            *left = l;
        } else if (layout == 1 && m) { for (size_t j = 0; j < len; j++) a[j] = add8(unfold8(unzig8(q[j]), m), a[j]); }
        else if (layout == 1) { for (size_t j = 0; j < len; j++) a[j] = add8(unzig8(q[j]), a[j]); }
        else if (layout == 2 && m10) { for (size_t j = 0; j < len; j++) a[j] = add10(join10(q[j], m10), a[j]); }
        else if (layout == 2) { for (size_t j = 0; j < len; j++) a[j] = add10(join10(q[j], 0), a[j]); }
        else { for (size_t j = 0; j < len; j++) a[j] = add10(unzig10(q[j]), a[j]); }
        emit(d + p, a, len, 1);
        i += len;
    }
}

// Rank words (see the header): the sums run on `above`, which holds the latest finished rank word of every column,
// and each finished word goes through the table of codes on its way to the strip.
static void restore_ranked(const uint32_t *r, px *d, size_t k, size_t n, size_t width, uint32_t m, uint32_t *left,
                           uint32_t *above, const uint32_t *lut, int stream) {
    uint32_t out[BLOCK];
    for (size_t i = 0; i < n;) {
        size_t p = k + i, x = p % width;
        size_t len = n - i < width - x ? n - i : width - x;
        uint32_t *restrict a = above + x;
        const uint32_t *restrict q = r + i;
        if (p < width) {  // row 0: left neighbour
            uint32_t l = *left;
            for (size_t j = 0; j < len; j++) {
                l = add8(l, unfold8(unzig8(q[j]), m));
                a[j] = l;
            }
            *left = l;
        } else if (m) { for (size_t j = 0; j < len; j++) a[j] = add8(unfold8(unzig8(q[j]), m), a[j]); }
        else { for (size_t j = 0; j < len; j++) a[j] = add8(unzig8(q[j]), a[j]); }
        for (size_t j = 0; j < len; j++) {
            uint32_t v = a[j];
            out[j] = lut[v & 0xFF] | lut[256 + ((v >> 8) & 0xFF)] | lut[512 + ((v >> 16) & 0xFF)] | (v >> 24) << 30;
        }
        emit(d + p, out, len, stream);
        i += len;
    }
}

// ---- plane coder
static uint64_t expand_mask[256];    // byte i = 0xFF when bit i of the byte mask is set
static uint8_t compact_index[256][8]; // entry j: position of the j-th set bit (0xFF past the last)
static uint8_t expand_index[256][8];  // entry i: index in the compacted bytes of byte i (0xFF when clear)
__attribute__((constructor)) static void build_tables(void) {
    for (int m = 0; m < 256; m++) {
        uint64_t e = 0;
        int k = 0;
        for (int i = 0; i < 8; i++) {
            if (m >> i & 1) { e |= 0xFFull << (8 * i); compact_index[m][k] = (uint8_t)i; expand_index[m][i] = (uint8_t)k; k++; }
            else expand_index[m][i] = 0xFF;
        }
        for (int j = k; j < 8; j++) compact_index[m][j] = 0xFF;
        expand_mask[m] = e;
    }
}
// Bit i set when byte i of v is nonzero.
static inline unsigned nonzero_bytes(uint64_t v) {
    uint64_t t = (v & 0x7F7F7F7F7F7F7F7Full) + 0x7F7F7F7F7F7F7F7Full;
    t = (t | v) & 0x8080808080808080ull;
    return (unsigned)(((t >> 7) * 0x0102040810204080ull) >> 56);
}
// 32 planes of `plane` bytes (a multiple of 8, at most 256) at t -> out, which has room for 8 + 32 * plane + 8
// bytes (a sparse group may write up to 7 bytes past its own end). Returns the bytes used.
static size_t code_planes(const uint8_t *t, size_t plane, uint8_t *out) {
    uint32_t present = 0, raw = 0;
    uint8_t *o = out + 8;
    size_t groups = plane / 8;
    for (int p = 0; p < 32; p++) {
        uint64_t w[32];
        unsigned masks[32];
        memcpy(w, t + p * plane, plane);
        uint32_t g = 0;
        size_t size = 4;
        for (size_t i = 0; i < groups; i++) {
            unsigned m = nonzero_bytes(w[i]);
            masks[i] = m;
            g |= (uint32_t)(m != 0) << i;
            size += m ? 1 + (size_t)__builtin_popcount(m) : 0;
        }
        if (!g) continue;
        present |= 1u << p;
        if (size >= plane) {
            raw |= 1u << p;
            memcpy(o, w, plane);
            o += plane;
            continue;
        }
        memcpy(o, &g, 4);
        o += 4;
        for (uint32_t rest = g; rest; rest &= rest - 1) {
            int i = __builtin_ctz(rest);
            unsigned m = masks[i];
            *o++ = (uint8_t)m;
#if defined(__ARM_NEON)
            vst1_u8(o, vqtbl1_u8(vcombine_u8(vcreate_u8(w[i]), vdup_n_u8(0)), vld1_u8(compact_index[m])));
#elif defined(__BMI2__)
            uint64_t c = _pext_u64(w[i], expand_mask[m]);
            memcpy(o, &c, 8);
#else
            uint8_t *q = o;
            for (unsigned mm = m; mm; mm &= mm - 1) *q++ = (uint8_t)(w[i] >> (8 * __builtin_ctz(mm)));
#endif
            o += __builtin_popcount(m);
        }
    }
    memcpy(out, &present, 4);
    memcpy(out + 4, &raw, 4);
    return (size_t)(o - out);
}
// A wire group stores a byte mask followed by its selected bytes. SIMD loads may read
// eight bytes only when the remaining input includes them, including at a piece boundary.
static inline const uint8_t *expand_group(const uint8_t *src, const uint8_t *end, uint64_t *word) {
    if (src == end) return NULL;
    unsigned mask = *src++;
    unsigned count = __builtin_popcount(mask);
#if defined(__BMI2__) || (defined(__SSSE3__) && defined(__x86_64__)) || defined(__ARM_NEON)
    if ((size_t)(end - src) >= 8) {
#if defined(__BMI2__)
        uint64_t packed;
        memcpy(&packed, src, 8);
        *word = _pdep_u64(packed, expand_mask[mask]);
#elif defined(__SSSE3__) && defined(__x86_64__)
        const __m128i packed = _mm_loadl_epi64((const __m128i *)src);
        const __m128i indices = _mm_loadl_epi64((const __m128i *)expand_index[mask]);
        *word = (uint64_t)_mm_cvtsi128_si64(_mm_shuffle_epi8(packed, indices));
#else
        const uint8x16_t packed = vcombine_u8(vld1_u8(src), vdup_n_u8(0));
        *word = vget_lane_u64(vreinterpret_u64_u8(vqtbl1_u8(packed, vld1_u8(expand_index[mask]))), 0);
#endif
        return src + count;
    }
#endif
    if ((size_t)(end - src) < count) return NULL;
    uint64_t value = 0;
    for (unsigned bits = mask; bits; bits &= bits - 1) value |= (uint64_t)*src++ << (8 * __builtin_ctz(bits));
    *word = value;
    return src;
}

// Inverse: fills 32 planes at t. Returns the bytes consumed, or 0 when the input is short or malformed.
// `*present` receives the mask of planes that are not absent (0: t is all zero).
// `compact`: only the present planes are written, one after the other in plane order (`*present` says which), with
// cache-bypassing stores where the CPU has them; t then needs room for popcount(present) planes.
static inline size_t unpack_planes(const uint8_t *in, const uint8_t *end, size_t plane, uint8_t *t, uint32_t *present_out,
                                   int compact) {
    if (end - in < 8) return 0;
    uint32_t present, raw;
    memcpy(&present, in, 4);
    memcpy(&raw, in + 4, 4);
    *present_out = present;
    if (raw & ~present) return 0;
    const uint8_t *s = in + 8;
    size_t groups = plane / 8;
    uint8_t *next = t;
    for (int p = 0; p < 32; p++) {
        uint8_t *pl = compact ? next : t + p * plane;
        if (!(present >> p & 1)) {
            if (!compact) memset(pl, 0, plane);
            continue;
        }
        next += plane;
        if (raw >> p & 1) {
            if ((size_t)(end - s) < plane) return 0;
            if (compact) emit((px *)pl, s, plane / 4, 1);
            else memcpy(pl, s, plane);
            s += plane;
            continue;
        }
        if (end - s < 4) return 0;
        uint32_t g;
        memcpy(&g, s, 4);
        s += 4;
        if (groups < 32 && g >> groups) return 0;
        uint64_t w[32] = {0};
        for (uint32_t rest = g; rest; rest &= rest - 1) {
            int i = __builtin_ctz(rest);
            s = expand_group(s, end, &w[i]);
            if (!s) return 0;
        }
        if (compact) emit((px *)pl, w, plane / 4, 1);
        else memcpy(pl, w, plane);
    }
    return (size_t)(s - in);
}
static size_t decode_planes(const uint8_t *in, const uint8_t *end, size_t plane, uint8_t *t, int *empty) {
    uint32_t present = 0;
    size_t used = unpack_planes(in, end, plane, t, &present, 0);
    *empty = present == 0;
    return used;
}

long retina_photo_encode(const void *strip, void *out, size_t capacity, size_t width, size_t first, size_t count, int layout) {
    if (count % BLOCK) return -2;
    uint32_t r[BLOCK];
    uint8_t t[BLOCK_BYTES], coded[MAX_CODED + 8];
    size_t at = 0;
    for (size_t k = first; k < first + count; k += BLOCK) {
        residual(strip, r, k, BLOCK, width, layout);
        int64_t e = bshuf_trans_bit_elem(r, t, BLOCK, 4);
        if (e < 0) return (long)e;
        if (capacity - at >= sizeof coded) at += code_planes(t, BLOCK / 8, (uint8_t *)out + at);
        else {  // near the end of the room: code aside, copy what fits
            size_t n = code_planes(t, BLOCK / 8, coded);
            if (n > capacity - at) return 0;
            memcpy((uint8_t *)out + at, coded, n);
            at += n;
        }
    }
    return (long)at;
}

int retina_photo_decode(const void *in, size_t size, void *strip, size_t width, size_t first, size_t count, int layout,
                        uint32_t *above) {
    if (count % BLOCK) return -2;
    uint32_t r[BLOCK];
    uint8_t t[BLOCK_BYTES];
    px *d = strip;
    uint32_t left = !first ? 0 : above ? above[(first - 1) % width] : d[first - 1];
    const uint8_t *s = in, *end = s + size;
    for (size_t k = first; k < first + count; k += BLOCK) {
        int empty;
        size_t used = decode_planes(s, end, BLOCK / 8, t, &empty);
        if (!used) {
            if (above) emitted();
            return -3;
        }
        s += used;
        if (empty) memset(r, 0, sizeof r);
        else {
            int64_t e = bshuf_untrans_bit_elem(t, r, BLOCK, 4);
            if (e < 0) {
                if (above) emitted();
                return (int)e;
            }
        }
        if (above) restore_via(r, d, k, BLOCK, width, layout, &left, above);
        else restore(r, d, k, BLOCK, width, layout, &left);
    }
    if (above) emitted();
    return s == end ? 0 : -3;
}

long retina_motion_planes_encode(const uint32_t *zig_words, void *out, size_t capacity, size_t blocks) {
    if ((!zig_words && blocks > 0) || (!out && blocks > 0)) return -1;
    uint8_t *dst = (uint8_t *)out;
    size_t at = 0;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t t[BLOCK_BYTES];
        int64_t e = bshuf_trans_bit_elem(zig_words + b * BLOCK, t, BLOCK, 4);
        if (e < 0) return (long)e;
        uint8_t coded[8 + BLOCK_BYTES + 8];
        uint8_t *target = (at <= capacity && capacity - at >= sizeof(coded)) ? dst + at : coded;
        size_t n = code_planes(t, BLOCK / 8, target);
        if (at > capacity || n > capacity - at) return 0;
        if (target == coded) memcpy(dst + at, coded, n);
        at += n;
    }
    return (long)at;
}

long retina_motion_planes_decode(const void *in, size_t size, uint32_t *zig_words, size_t blocks) {
    if ((!in && size > 0) || (!zig_words && blocks > 0)) return -1;
    const uint8_t *s = (const uint8_t *)in;
    const uint8_t *end = s + size;
    for (size_t b = 0; b < blocks; b++) {
        uint8_t t[BLOCK_BYTES];
        int empty = 0;
        size_t used = decode_planes(s, end, BLOCK / 8, t, &empty);
        if (!used) return -3;
        s += used;
        if (empty) {
            memset(zig_words + b * BLOCK, 0, BLOCK_BYTES);
        } else {
            int64_t e = bshuf_untrans_bit_elem(t, zig_words + b * BLOCK, BLOCK, 4);
            if (e < 0) return (long)e;
        }
    }
    return s == end ? 0 : -3;
}

int retina_photo_forward(const void *strip, void *out, size_t width, size_t first, size_t count, int layout) {
    if (count % BLOCK) return -2;
    uint32_t r[BLOCK];
    for (size_t k = first; k < first + count; k += BLOCK) {
        residual(strip, r, k, BLOCK, width, layout);
        int64_t e = bshuf_trans_bit_elem(r, (uint8_t *)out + 4 * (k - first), BLOCK, 4);
        if (e < 0) return (int)e;
    }
    return 0;
}

int retina_photo_inverse(const void *in, void *strip, size_t width, size_t first, size_t count, int layout, uint32_t *above) {
    if (count % BLOCK) return -2;
    uint32_t r[BLOCK];
    px *d = strip;
    uint32_t left = !first ? 0 : above ? above[(first - 1) % width] : d[first - 1];
    for (size_t k = first; k < first + count; k += BLOCK) {
        int64_t e = bshuf_untrans_bit_elem((const uint8_t *)in + 4 * (k - first), r, BLOCK, 4);
        if (e < 0) {
            if (above) emitted();
            return (int)e;
        }
        if (above) restore_via(r, d, k, BLOCK, width, layout, &left, above);
        else restore(r, d, k, BLOCK, width, layout, &left);
    }
    if (above) emitted();
    return 0;
}

long retina_photo_sample(const void *row, const void *above, size_t count, int mode) {
    if (count > BLOCK || count % 64 || !count) return -2;
    uint32_t r[BLOCK];
    uint8_t t[BLOCK_BYTES], coded[MAX_CODED + 8];
    const px *cur = row, *up = above;
    int layout = mode & 15;
    uint32_t m = green_mask(mode), m10 = green_mask10(mode);
    if (layout == 1) { for (size_t i = 0; i < count; i++) r[i] = zig8(fold8(sub8(cur[i], up[i]), m)); }
    else if (layout == 2) { for (size_t i = 0; i < count; i++) r[i] = split10(sub10(cur[i], up[i]), m10); }
    else { for (size_t i = 0; i < count; i++) r[i] = zig10(sub10(cur[i], up[i])); }
    int64_t e = bshuf_trans_bit_elem(r, t, count, 4);
    if (e < 0) return (long)e;
    return (long)code_planes(t, count / 8, coded);
}

// Coded size of every plane, as `code_planes` would store it (0 = absent).
static void plane_sizes(const uint8_t *t, size_t plane, size_t sizes[32]) {
    size_t groups = plane / 8;
    for (int p = 0; p < 32; p++) {
        uint64_t w[32];
        memcpy(w, t + p * plane, plane);
        size_t size = 4;
        int any = 0;
        for (size_t i = 0; i < groups; i++) {
            unsigned m = nonzero_bytes(w[i]);
            if (m) { any = 1; size += 1 + (size_t)__builtin_popcount(m); }
        }
        sizes[p] = !any ? 0 : size >= plane ? plane : size;
    }
}

int retina_photo_sample_fields(const void *row, const void *above, size_t count, int layout, long sizes[6]) {
    if (count > BLOCK || count % 64 || !count || (layout != 1 && layout != 2)) return -2;
    uint32_t r[BLOCK];
    uint8_t t[BLOCK_BYTES];
    size_t plain[32], folded[32];
    const px *cur = row, *up = above;
    if (layout == 1) { for (size_t i = 0; i < count; i++) r[i] = zig8(sub8(cur[i], up[i])); }
    else { for (size_t i = 0; i < count; i++) r[i] = split10(sub10(cur[i], up[i]), 0); }
    int64_t e = bshuf_trans_bit_elem(r, t, count, 4);
    if (e < 0) return (int)e;
    plane_sizes(t, count / 8, plain);
    if (layout == 1) { for (size_t i = 0; i < count; i++) r[i] = zig8(fold8(sub8(cur[i], up[i]), 0x00FF00FFu)); }
    else { for (size_t i = 0; i < count; i++) r[i] = split10(sub10(cur[i], up[i]), 0x0FF000FFu); }
    e = bshuf_trans_bit_elem(r, t, count, 4);
    if (e < 0) return (int)e;
    plane_sizes(t, count / 8, folded);
    int bits = layout == 1 ? 8 : 10;
    for (int k = 0; k < 6; k++) sizes[k] = 0;
    sizes[5] = 8;
    for (int p = 0; p < 32; p++) {
        int field = p / bits;
        if (field > 2) { sizes[5] += (long)plain[p]; continue; }
        sizes[field] += (long)plain[p];
        if (field == 0) sizes[3] += (long)folded[p];
        if (field == 2) sizes[4] += (long)folded[p];
    }
    return 0;
}

int retina_photo_rank(const void *strip, size_t count, uint8_t *table, void *ranks) {
    uint8_t seen[3][1024], rank[3][1024];
    memset(seen, 0, sizeof seen);
    const px *s = strip;
    for (size_t i = 0; i < count; i++) {
        uint32_t w = s[i];
        seen[0][w & 1023] = 1;
        seen[1][(w >> 10) & 1023] = 1;
        seen[2][(w >> 20) & 1023] = 1;
    }
    memset(table, 0, RETINA_PHOTO_TABLE);
    for (int k = 0; k < 3; k++) {
        int n = 0;
        for (int c = 0; c < 1024; c++) {
            if (!seen[k][c]) continue;
            if (n == 256) return -1;
            rank[k][c] = (uint8_t)n++;
            table[k * 128 + c / 8] |= (uint8_t)(1 << (c & 7));
        }
    }
    px *o = ranks;
    for (size_t i = 0; i < count; i++) {
        uint32_t w = s[i];
        o[i] = (uint32_t)rank[0][w & 1023] | (uint32_t)rank[1][(w >> 10) & 1023] << 8
            | (uint32_t)rank[2][(w >> 20) & 1023] << 16 | (w >> 30) << 24;
    }
    return 0;
}

int retina_photo_palette(const uint8_t *table, uint32_t *lut) {
    memset(lut, 0, RETINA_PHOTO_LUT * sizeof *lut);
    for (int k = 0; k < 3; k++) {
        int n = 0;
        for (uint32_t c = 0; c < 1024; c++) {
            if (!(table[k * 128 + c / 8] >> (c & 7) & 1)) continue;
            if (n == 256) return -1;
            lut[k * 256 + n++] = c << (10 * k);
        }
    }
    return 0;
}

int retina_photo_decode_ranked(const void *in, size_t size, void *strip, size_t width, size_t first, size_t count,
                               int layout, uint32_t *above, const uint32_t *lut, int stream) {
    if (count % BLOCK || !above || !lut) return -2;
    uint32_t r[BLOCK];
    uint8_t t[BLOCK_BYTES];
    uint32_t m = green_mask(layout);
    uint32_t left = first ? above[(first - 1) % width] : 0;
    const uint8_t *s = in, *end = s + size;
    for (size_t k = first; k < first + count; k += BLOCK) {
        int empty;
        size_t used = decode_planes(s, end, BLOCK / 8, t, &empty);
        if (!used) {
            if (stream) emitted();
            return -3;
        }
        s += used;
        if (empty) memset(r, 0, sizeof r);
        else {
            int64_t e = bshuf_untrans_bit_elem(t, r, BLOCK, 4);
            if (e < 0) {
                if (stream) emitted();
                return (int)e;
            }
        }
        restore_ranked(r, strip, k, BLOCK, width, m, &left, above, lut, stream);
    }
    if (stream) emitted();
    return s == end ? 0 : -3;
}

int retina_photo_inverse_ranked(const void *in, void *strip, size_t width, size_t first, size_t count, int layout,
                                uint32_t *above, const uint32_t *lut, int stream) {
    if (count % BLOCK || !above || !lut) return -2;
    uint32_t r[BLOCK];
    uint32_t m = green_mask(layout);
    uint32_t left = first ? above[(first - 1) % width] : 0;
    for (size_t k = first; k < first + count; k += BLOCK) {
        int64_t e = bshuf_untrans_bit_elem((const uint8_t *)in + 4 * (k - first), r, BLOCK, 4);
        if (e < 0) {
            if (stream) emitted();
            return (int)e;
        }
        restore_ranked(r, strip, k, BLOCK, width, m, &left, above, lut, stream);
    }
    if (stream) emitted();
    return 0;
}

long retina_photo_planes(const void *in, size_t size, size_t count, int coded, void *planes, uint32_t base, uint32_t *table) {
    if (count % BLOCK) return -2;
    const uint8_t *s = in, *end = s + size;
    uint8_t *o = planes;
    for (size_t b = 0; b < count / BLOCK; b++) {
        table[2 * b] = base + (uint32_t)((size_t)(o - (uint8_t *)planes) / 4);
        if (!coded) {
            if ((size_t)(end - s) < BLOCK_BYTES) {
                emitted();
                return -3;
            }
            emit((px *)o, s, BLOCK, 1);
            s += BLOCK_BYTES;
            o += BLOCK_BYTES;
            table[2 * b + 1] = 0xFFFFFFFFu;
            continue;
        }
        uint32_t present = 0;
        size_t used = unpack_planes(s, end, BLOCK / 8, o, &present, 1);
        if (!used) {
            emitted();
            return -3;
        }
        s += used;
        o += (size_t)__builtin_popcount(present) * (BLOCK / 8);
        table[2 * b + 1] = present;
    }
    emitted();
    return s == end ? (long)((size_t)(o - (uint8_t *)planes) / 4) : -3;
}

enum { PHOTO_GROUPS = BLOCK / RETINA_PHOTO_GROUP_PIXELS, PHOTO_GROUP_BYTES = RETINA_PHOTO_GROUP_PIXELS / 8 };
_Static_assert(PHOTO_GROUP_BYTES == 2 * sizeof(uint64_t), "a local group holds two wire groups");

// Write planes in ascending bit order within each group. Only one 8 KiB block of
// scratch is needed, and shared Metal staging receives a single contiguous write per group.
typedef struct {
    uint64_t planes[PHOTO_GROUPS][32][2];
    uint32_t masks[PHOTO_GROUPS];
    unsigned lengths[PHOTO_GROUPS];
} PhotoPlaneGroups;

static inline void append_group(PhotoPlaneGroups *dest, unsigned group, uint32_t bit, uint64_t low, uint64_t high) {
    if (!(low | high)) return;
    uint64_t *pair = dest->planes[group][dest->lengths[group]++];
    pair[0] = low;
    pair[1] = high;
    dest->masks[group] |= bit;
}

long retina_photo_grouped_planes(const void *input, size_t size, size_t count, int coded,
                                uint32_t *planes, uint32_t base, uint32_t *blocks, uint32_t *groups) {
    if (count % BLOCK || count > UINT32_MAX - base) return -2;
    const uint8_t *src = input, *end = src + size;
    uint32_t used = 0;
    PhotoPlaneGroups scratch;
    for (size_t block = 0; block < count / BLOCK; block++) {
        uint32_t present = UINT32_MAX, raw = UINT32_MAX;
        if (coded) {
            if (end - src < 8) return -3;
            memcpy(&present, src, 4);
            memcpy(&raw, src + 4, 4);
            src += 8;
            if (raw & ~present) return -3;
        }
        blocks[2 * block] = base + used;
        blocks[2 * block + 1] = present;
        memset(scratch.masks, 0, sizeof scratch.masks);
        memset(scratch.lengths, 0, sizeof scratch.lengths);
        for (uint32_t bits = present; bits; bits &= bits - 1) {
            uint32_t bit = 1u << __builtin_ctz(bits);
            if (raw & bit) {
                if (end - src < BLOCK / 8) return -3;
                for (unsigned group = 0; group < PHOTO_GROUPS; group++) {
                    uint64_t pair[2];
                    memcpy(pair, src + group * PHOTO_GROUP_BYTES, sizeof pair);
                    append_group(&scratch, group, bit, pair[0], pair[1]);
                }
                src += BLOCK / 8;
                continue;
            }
            if (end - src < 4) return -3;
            uint32_t wireGroups;
            memcpy(&wireGroups, src, 4);
            src += 4;
            while (wireGroups) {
                unsigned group = (unsigned)__builtin_ctz(wireGroups) / 2;
                unsigned pairMask = (wireGroups >> (2 * group)) & 3u;
                uint64_t low = 0, high = 0;
                if (pairMask & 1u) {
                    src = expand_group(src, end, &low);
                    if (!src) return -3;
                }
                if (pairMask & 2u) {
                    src = expand_group(src, end, &high);
                    if (!src) return -3;
                }
                append_group(&scratch, group, bit, low, high);
                wireGroups ^= pairMask << (2 * group);
            }
        }
        for (unsigned group = 0; group < PHOTO_GROUPS; group++) {
            uint32_t *entry = groups + 2 * (block * PHOTO_GROUPS + group);
            entry[0] = base + used;
            entry[1] = scratch.masks[group];
            size_t bytes = PHOTO_GROUP_BYTES * scratch.lengths[group];
            memcpy(planes + used, scratch.planes[group], bytes);
            used += (uint32_t)(bytes / sizeof *planes);
        }
    }
    return src == end ? (long)used : -3;
}

// 1 when `n` bytes (a multiple of 64) differ anywhere.
static inline int tile_row_differs(const uint8_t *a, const uint8_t *b, size_t n) {
#if defined(__ARM_NEON)
    uint8x16_t acc = vdupq_n_u8(0);
    for (size_t i = 0; i < n; i += 64) {
        uint8x16_t x0 = veorq_u8(vld1q_u8(a + i), vld1q_u8(b + i));
        uint8x16_t x1 = veorq_u8(vld1q_u8(a + i + 16), vld1q_u8(b + i + 16));
        uint8x16_t x2 = veorq_u8(vld1q_u8(a + i + 32), vld1q_u8(b + i + 32));
        uint8x16_t x3 = veorq_u8(vld1q_u8(a + i + 48), vld1q_u8(b + i + 48));
        acc = vorrq_u8(acc, vorrq_u8(vorrq_u8(x0, x1), vorrq_u8(x2, x3)));
    }
    uint64x2_t wide = vreinterpretq_u64_u8(acc);
    return (vgetq_lane_u64(wide, 0) | vgetq_lane_u64(wide, 1)) != 0;
#elif defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i < n; i += 64) {
        __m256i x0 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + i)), _mm256_loadu_si256((const __m256i *)(b + i)));
        __m256i x1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(a + i + 32)), _mm256_loadu_si256((const __m256i *)(b + i + 32)));
        acc = _mm256_or_si256(acc, _mm256_or_si256(x0, x1));
    }
    return !_mm256_testz_si256(acc, acc);
#else
    return memcmp(a, b, n) != 0;
#endif
}

uint64_t retina_tiles_equal(const void *a, size_t pitch, const void *const *b_rows, ptrdiff_t b_offset, size_t rows,
                            size_t tile, uint64_t candidates) {
    uint64_t live = candidates;
    const int blocks = tile >= 64 && tile % 64 == 0;
    for (size_t y = 0; y < rows && live; y++) {
        const uint8_t *ra = (const uint8_t *)a + y * pitch, *rb = (const uint8_t *)b_rows[y];
        for (uint64_t rest = live; rest; rest &= rest - 1) {
            const int c = __builtin_ctzll(rest);
            // The offset is added per tile: with a negative one, row + offset alone would point before the row.
            const uint8_t *ta = ra + (size_t)c * tile, *tb = rb + ((ptrdiff_t)((size_t)c * tile) + b_offset);
            if (blocks ? tile_row_differs(ta, tb, tile) : memcmp(ta, tb, tile) != 0) live &= ~((uint64_t)1 << c);
        }
    }
    return live;
}
