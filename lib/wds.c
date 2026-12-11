/* nt_wds: surface-supervised 3D training data (include/nt_wds.h). Floats here are IEEE as numpy computes them (no fast math,
   no contraction): the targets are compared bit for bit with villa's Python. */
#pragma GCC optimize("no-fast-math", "fp-contract=off")
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include "nt_wds.h"
#include "surfcomp.h"

static _Thread_local char err_[512];
const char *nt_wds_error(void) { return err_; }
static int fail(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err_, sizeof err_, fmt, ap);
    va_end(ap);
    return -1;
}
static char *dupstr(const char *s) { const size_t n = strlen(s) + 1; return memcpy(malloc(n), s, n); }

/* ---- a small JSON reader (lib/data.c's) ---- */
typedef struct jv { char t; double num; char *s; int n; struct jv *kid; char **key; } jv;   /* t: n(ull) b(ool) d(ouble) s o a */
static void jskip(const char **p) { while (isspace((unsigned char)**p)) (*p)++; }
static void jfree(jv *v)
{
    for (int i = 0; i < v->n; i++) jfree(&v->kid[i]), free(v->key ? v->key[i] : 0);
    free(v->kid), free(v->key), free(v->s);
}
static int jparse(const char **p, jv *v, int depth)
{
    memset(v, 0, sizeof *v);
    jskip(p);
    const char c = **p;
    if (depth > 32) return -1;
    if (c == '"') {
        const char *q = ++*p, *e = q;
        while (*e && *e != '"') e += e[0] == '\\' && e[1] ? 2 : 1;   /* (the string's end: no strlen of the rest of the document) */
        char *s = malloc((size_t)(e - q) + 1);
        size_t n = 0;
        for (; *q && *q != '"'; q++) {
            if (*q == '\\' && q[1]) q++, s[n++] = *q == 'n' ? '\n' : *q == 't' ? '\t' : *q;
            else s[n++] = *q;
        }
        s[n] = 0, v->t = 's', v->s = s, *p = *q ? q + 1 : q;
        return *q ? 0 : -1;
    }
    if (c == '{' || c == '[') {
        v->t = c == '{' ? 'o' : 'a';
        int cap = 0;
        for (++*p, jskip(p); **p != (c == '{' ? '}' : ']'); jskip(p)) {
            if (v->n == cap) {
                cap = cap ? 2 * cap : 8;
                v->kid = realloc(v->kid, cap * sizeof *v->kid);
                if (c == '{') v->key = realloc(v->key, cap * sizeof *v->key);
            }
            if (c == '{') {
                jv k;
                if (**p != '"' || jparse(p, &k, depth + 1)) return -1;
                v->key[v->n] = k.s, jskip(p);
                if (*(*p)++ != ':') return -1;
            }
            const int i = v->n++;
            if (jparse(p, &v->kid[i], depth + 1)) return -1;
            jskip(p);
            if (**p == ',') (*p)++;
            else if (**p != (c == '{' ? '}' : ']')) return -1;
        }
        (*p)++;
        return 0;
    }
    if (!strncmp(*p, "null", 4)) return *p += 4, v->t = 'n', 0;
    if (!strncmp(*p, "true", 4)) return *p += 4, v->t = 'b', v->num = 1, 0;
    if (!strncmp(*p, "false", 5)) return *p += 5, v->t = 'b', 0;
    if (!strncmp(*p, "NaN", 3)) return *p += 3, v->t = 'd', v->num = NAN, 0;
    if (!strncmp(*p, "Infinity", 8)) return *p += 8, v->t = 'd', v->num = INFINITY, 0;
    if (!strncmp(*p, "-Infinity", 9)) return *p += 9, v->t = 'd', v->num = -INFINITY, 0;
    char *e;
    v->num = strtod(*p, &e);
    if (e == *p) return -1;
    v->t = 'd', *p = e;
    return 0;
}
static const jv *jget(const jv *o, const char *k)
{
    if (o && o->t == 'o')
        for (int i = 0; i < o->n; i++)
            if (o->key[i] && !strcmp(o->key[i], k)) return &o->kid[i];
    return 0;
}
static const char *jstr(const jv *v) { return v && v->t == 's' ? v->s : 0; }
static char *slurp(const char *path, size_t *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)sz + 1);
    const size_t got = fread(b, 1, (size_t)sz, f);
    fclose(f);
    b[got] = 0;
    if (n) *n = got;
    return b;
}
static int jload(const char *text, jv *v) { const char *p = text; return jparse(&p, v, 0); }

/* ---- JSON writing as Python's json.dumps: ", " and ": ", floats by repr (the shortest round trip) ---- */
static void pyfloat(FILE *f, double x)
{
    if (isnan(x)) { fputs("NaN", f); return; }
    if (isinf(x)) { fputs(x > 0 ? "Infinity" : "-Infinity", f); return; }
    char b[40];
    int p = 1;
    for (; p < 17; p++) {
        snprintf(b, sizeof b, "%.*e", p - 1, x);
        if (strtod(b, nullptr) == x) break;
    }
    snprintf(b, sizeof b, "%.*e", p - 1, x);
    char dg[24];
    int nd = 0, neg = b[0] == '-';
    const char *q = b + neg;
    for (; *q && *q != 'e'; q++)
        if (isdigit((unsigned char)*q)) dg[nd++] = *q;
    const int e = atoi(q + 1);
    while (nd > 1 && dg[nd - 1] == '0') nd--;
    dg[nd] = 0;
    if (neg) fputc('-', f);
    if (e >= -4 && e < 16) {
        if (e >= nd - 1) fprintf(f, "%s%.*s.0", dg, e - (nd - 1), "0000000000000000");
        else if (e >= 0) fprintf(f, "%.*s.%s", e + 1, dg, dg + e + 1);
        else fprintf(f, "0.%.*s%s", -e - 1, "0000", dg);
    } else {
        fprintf(f, "%c", dg[0]);
        if (nd > 1) fprintf(f, ".%s", dg + 1);
        fprintf(f, "e%c%02d", e < 0 ? '-' : '+', abs(e));
    }
}
static void pystr(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        const unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') fprintf(f, "\\%c", c);
        else if (c == '\n') fputs("\\n", f);
        else if (c < 0x20 || c >= 0x7f) fprintf(f, "\\u%04x", c);   /* (ASCII paths: the rest is not expected) */
        else fputc(c, f);
    }
    fputc('"', f);
}

/* ---- surfaces ---- */
void nt_surf_free(nt_surf *s)
{
    free(s->xyz), free(s->valid), free(s->meta);
    memset(s, 0, sizeof *s);
}
static void parse_meta(nt_surf *s)
{
    for (int a = 0; a < 6; a++) s->bbox[a] = NAN;
    s->scale[0] = s->scale[1] = 0, s->area = 0;
    jv m;
    if (!s->meta || jload(s->meta, &m)) return;
    const jv *bb = jget(&m, "bbox"), *sc = jget(&m, "scale"), *ar = jget(&m, "area_vx2");
    if (bb && bb->t == 'a' && bb->n == 2)
        for (int k = 0; k < 2; k++)
            if (bb->kid[k].t == 'a' && bb->kid[k].n == 3)
                for (int a = 0; a < 3; a++) s->bbox[3 * k + a] = bb->kid[k].kid[a].t == 'd' ? bb->kid[k].kid[a].num : NAN;
    if (sc && sc->t == 'a' && sc->n == 2) s->scale[0] = sc->kid[0].num, s->scale[1] = sc->kid[1].num;
    if (ar && ar->t == 'd') s->area = ar->num;
    jfree(&m);
}
static int open_meta(const char *path, sfc_reader **r, nt_surf *s)
{
    memset(s, 0, sizeof *s);
    if (sfc_open_file(path, r)) return fail("%s: not a surface-compressor file", path);
    const uint64_t ms = sfc_metadata_size(*r);
    s->meta = calloc(ms + 1, 1);
    if (ms && sfc_read_metadata(*r, s->meta, ms)) return sfc_close(*r), fail("%s: unreadable metadata", path);
    parse_meta(s);
    return 0;
}
int nt_surf_meta(const char *path, nt_surf *s)
{
    sfc_reader *r;
    if (open_meta(path, &r, s)) return -1;
    sfc_close(r);
    return 0;
}
int nt_surf_read(const char *path, nt_surf *s)
{
    sfc_reader *r;
    if (open_meta(path, &r, s)) return -1;
    int ch = sfc_find_channel(r, "x");
    ch = ch < 0 ? 0 : ch;
    const sfc_channel *ci = sfc_channel_info(r, (uint32_t)ch);
    s->cols = (int64_t)ci->width, s->rows = (int64_t)ci->height;
    s->xyz = malloc(sizeof(float) * 3 * (size_t)(s->rows * s->cols));
    s->valid = malloc((size_t)(s->rows * s->cols));
    float *blk = malloc(sizeof(float) * 3 * 64 * 64);
    uint8_t vb[64 * 64];
    for (int64_t by = 0; by * 64 < s->rows; by++)
        for (int64_t bx = 0; bx * 64 < s->cols; bx++) {
            if (sfc_read_xyz(r, (uint32_t)ch, (uint64_t)bx, (uint64_t)by, blk, 12, 12 * 64, vb)) {
                free(blk), sfc_close(r), nt_surf_free(s);
                return fail("%s: block (%lld, %lld) does not decode", path, (long long)by, (long long)bx);
            }
            for (int y = 0; y < 64 && by * 64 + y < s->rows; y++)
                for (int x = 0; x < 64 && bx * 64 + x < s->cols; x++) {
                    const int64_t i = (by * 64 + y) * s->cols + bx * 64 + x;
                    const float *p = blk + 3 * (y * 64 + x);
                    const int ok = vb[y * 64 + x] && isfinite(p[0]) && isfinite(p[1]) && isfinite(p[2]);
                    s->valid[i] = (uint8_t)ok;
                    for (int a = 0; a < 3; a++) s->xyz[3 * i + a] = ok ? p[a] : -1.0f;
                }
        }
    free(blk);
    sfc_close(r);
    return 0;
}
int nt_surf_upsample_for(double scale)
{
    if (!(scale > 0) || scale >= 1.0 / 3) return 1;
    return (int)ceil(1.0 / (3.0 * scale));
}
/* rows r0..r1, columns c0..c1 (inclusive, of in's grid) to a grid k times as fine: vertex (I, J) at the quad's bilinear
   point a (1 - u)(1 - v) + b u (1 - v) + c (1 - u) v + d u v (a = (R, C), b = (R + 1, C), c = (R, C + 1); u = i / k in float),
   valid when every corner weighted in it is */
void nt_surf_upsample(const nt_surf *in, int k, int64_t r0, int64_t r1, int64_t c0, int64_t c1, nt_surf *out)
{
    memset(out, 0, sizeof *out);
    r0 = r0 < 0 ? 0 : r0, c0 = c0 < 0 ? 0 : c0, r1 = r1 >= in->rows ? in->rows - 1 : r1, c1 = c1 >= in->cols ? in->cols - 1 : c1;
    if (r1 < r0 || c1 < c0) return;
    out->rows = (r1 - r0) * k + 1, out->cols = (c1 - c0) * k + 1;
    memcpy(out->scale, in->scale, sizeof out->scale), memcpy(out->bbox, in->bbox, sizeof out->bbox), out->area = in->area;
    out->scale[0] *= k, out->scale[1] *= k;
    out->xyz = malloc(sizeof(float) * 3 * (size_t)(out->rows * out->cols));
    out->valid = malloc((size_t)(out->rows * out->cols));
    for (int64_t I = 0; I < out->rows; I++)
        for (int64_t J = 0; J < out->cols; J++) {
            int64_t R = r0 + I / k, C = c0 + J / k;
            int i = (int)(I % k), j = (int)(J % k);
            if (R == r1 && R > r0) R--, i = k;
            if (C == c1 && C > c0) C--, j = k;
            const int64_t W = in->cols;
            const int64_t ia = R * W + C, ib = R < in->rows - 1 ? ia + W : ia, ic = C < in->cols - 1 ? ia + 1 : ia, id = ib + (ic - ia);
            const float u = (float)i / (float)k, v = (float)j / (float)k;
            const int ok = (u < 1 && v < 1 ? in->valid[ia] : 1) && (u > 0 && v < 1 ? in->valid[ib] : 1) && (u < 1 && v > 0 ? in->valid[ic] : 1) &&
                           (u > 0 && v > 0 ? in->valid[id] : 1);
            float *o = out->xyz + 3 * (I * out->cols + J);
            for (int a = 0; a < 3; a++) {
                const float pa = in->xyz[3 * ia + a], pb = in->xyz[3 * ib + a], pc = in->xyz[3 * ic + a], pd = in->xyz[3 * id + a];
                const float t = pa * (1.0f - u) * (1.0f - v) + pb * u * (1.0f - v) + pc * (1.0f - u) * v + pd * u * v;
                o[a] = ok ? t : -1.0f;
            }
            out->valid[I * out->cols + J] = (uint8_t)ok;
        }
}

/* ---- BLAKE2s (RFC 7693) ---- */
static const uint32_t B2IV[8] = {0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19};
static const uint8_t B2S[10][16] = {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
                                    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4}, {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
                                    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13}, {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
                                    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11}, {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
                                    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5}, {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0}};
static uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static void b2compress(uint32_t h[8], const uint8_t blk[64], uint32_t t, int last)
{
    uint32_t v[16], m[16];
    for (int i = 0; i < 16; i++) m[i] = (uint32_t)blk[4 * i] | (uint32_t)blk[4 * i + 1] << 8 | (uint32_t)blk[4 * i + 2] << 16 | (uint32_t)blk[4 * i + 3] << 24;
    for (int i = 0; i < 8; i++) v[i] = h[i], v[i + 8] = B2IV[i];
    v[12] ^= t, v[14] ^= last ? 0xFFFFFFFFu : 0;
#define G(a, b, c, d, x, y)                                                                                              \
    (v[a] += v[b] + (x), v[d] = ror32(v[d] ^ v[a], 16), v[c] += v[d], v[b] = ror32(v[b] ^ v[c], 12), v[a] += v[b] + (y), \
     v[d] = ror32(v[d] ^ v[a], 8), v[c] += v[d], v[b] = ror32(v[b] ^ v[c], 7))
    for (int r = 0; r < 10; r++) {
        const uint8_t *s = B2S[r];
        G(0, 4, 8, 12, m[s[0]], m[s[1]]), G(1, 5, 9, 13, m[s[2]], m[s[3]]), G(2, 6, 10, 14, m[s[4]], m[s[5]]), G(3, 7, 11, 15, m[s[6]], m[s[7]]);
        G(0, 5, 10, 15, m[s[8]], m[s[9]]), G(1, 6, 11, 12, m[s[10]], m[s[11]]), G(2, 7, 8, 13, m[s[12]], m[s[13]]), G(3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
#undef G
    for (int i = 0; i < 8; i++) h[i] ^= v[i] ^ v[i + 8];
}
void nt_blake2s(const void *in, size_t n, uint8_t *out, int outlen)
{
    uint32_t h[8];
    memcpy(h, B2IV, sizeof h);
    h[0] ^= 0x01010000u ^ (uint32_t)outlen;
    const uint8_t *p = in;
    uint8_t blk[64];
    size_t done = 0;
    while (n - done > 64) b2compress(h, p + done, (uint32_t)(done + 64), 0), done += 64;
    memset(blk, 0, 64);
    memcpy(blk, p + done, n - done);
    b2compress(h, blk, (uint32_t)n, 1);
    for (int i = 0; i < outlen; i++) out[i] = (uint8_t)(h[i / 4] >> (8 * (i % 4)));
}

/* ---- Python's random.Random(seed): MT19937 seeded by init_by_array, shuffle by getrandbits ---- */
typedef struct { uint32_t mt[624]; int i; } pyrand;
static void mt_init(pyrand *r, uint32_t s)
{
    r->mt[0] = s;
    for (int i = 1; i < 624; i++) r->mt[i] = 1812433253u * (r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) + (uint32_t)i;
    r->i = 624;
}
static void pyrand_seed(pyrand *r, uint32_t seed)   /* random.Random(seed) for 0 <= seed < 2^32: the key [seed] */
{
    mt_init(r, 19650218u);
    int i = 1, j = 0;
    for (int k = 624; k; k--) {
        r->mt[i] = (r->mt[i] ^ ((r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) * 1664525u)) + seed + (uint32_t)j;
        i++, j = 0;
        if (i >= 624) r->mt[0] = r->mt[623], i = 1;
    }
    for (int k = 623; k; k--) {
        r->mt[i] = (r->mt[i] ^ ((r->mt[i - 1] ^ (r->mt[i - 1] >> 30)) * 1566083941u)) - (uint32_t)i;
        i++;
        if (i >= 624) r->mt[0] = r->mt[623], i = 1;
    }
    r->mt[0] = 0x80000000u;
}
static uint32_t pyrand_u32(pyrand *r)
{
    if (r->i >= 624) {
        for (int k = 0; k < 624; k++) {
            const uint32_t y = (r->mt[k] & 0x80000000u) | (r->mt[(k + 1) % 624] & 0x7fffffffu);
            r->mt[k] = r->mt[(k + 397) % 624] ^ (y >> 1) ^ (y & 1 ? 0x9908b0dfu : 0);
        }
        r->i = 0;
    }
    uint32_t y = r->mt[r->i++];
    y ^= y >> 11, y ^= (y << 7) & 0x9d2c5680u, y ^= (y << 15) & 0xefc60000u, y ^= y >> 18;
    return y;
}
static uint32_t pyrand_below(pyrand *r, uint32_t n)   /* _randbelow_with_getrandbits (n < 2^32) */
{
    int k = 0;
    while (k < 32 && (n >> k)) k++;
    uint32_t v;
    do v = pyrand_u32(r) >> (32 - k);
    while (v >= n);
    return v;
}
static void pyshuffle(pyrand *r, nt_wds_window *w, int n)
{
    for (int i = n - 1; i >= 1; i--) {
        const uint32_t j = pyrand_below(r, (uint32_t)i + 1);
        const nt_wds_window t = w[i];
        w[i] = w[j], w[j] = t;
    }
}

void nt_wds_pyshuffle(uint32_t seed, int *v, int n)
{
    pyrand r;
    pyrand_seed(&r, seed);
    for (int i = n - 1; i >= 1; i--) {
        const uint32_t j = pyrand_below(&r, (uint32_t)i + 1);
        const int t = v[i];
        v[i] = v[j], v[j] = t;
    }
}
int nt_wds_pyfloat(char *buf, size_t n, double x)
{
    FILE *f = fmemopen(buf, n, "w");
    if (!f) return -1;
    pyfloat(f, x);
    return fclose(f);
}

/* ---- the window index ---- */
static int64_t floordiv64(int64_t a, int64_t b) { const int64_t q = a / b; return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q; }
static double pyfloordiv(double a, double b)   /* Python's float // */
{
    double mod = fmod(a, b);
    double div = (a - mod) / b;
    if (mod != 0 && ((b < 0) != (mod < 0))) div -= 1.0;
    if (div == 0) return copysign(0.0, a / b);
    double fl = floor(div);
    if (div - fl > 0.5) fl += 1.0;
    return fl;
}
int nt_wds_tile_held(const char *scroll, int64_t tx, int64_t ty, int64_t tz)
{
    char tag[512];
    const int n = snprintf(tag, sizeof tag, "%s/%lld/%lld/%lld", scroll, (long long)tx, (long long)ty, (long long)tz);
    uint8_t d[4];
    nt_blake2s(tag, (size_t)n, d, 4);
    const uint32_t v = (uint32_t)d[0] | (uint32_t)d[1] << 8 | (uint32_t)d[2] << 16 | (uint32_t)d[3] << 24;
    return v % 11 == 0;
}
enum { TILE = 1024, GUARD = 256 };
static const char *split_window(const char *scroll, const int64_t low[3], int side)   /* "val", "train" or null */
{
    if (nt_wds_tile_held(scroll, floordiv64(low[0], TILE), floordiv64(low[1], TILE), floordiv64(low[2], TILE))) return "val";
    int64_t lo[3], hi[3];
    for (int a = 0; a < 3; a++) lo[a] = floordiv64(low[a] - GUARD, TILE), hi[a] = floordiv64(low[a] + side + GUARD - 1, TILE);
    for (int64_t x = lo[0]; x <= hi[0]; x++)
        for (int64_t y = lo[1]; y <= hi[1]; y++)
            for (int64_t z = lo[2]; z <= hi[2]; z++)
                if (nt_wds_tile_held(scroll, x, y, z)) return nullptr;
    return "train";
}
static int cmpstr(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static int scan_dir(const char *dir, nt_wds_scroll *s)   /* _scan_scroll_dir: the .sfc files, sorted, with a finite bbox */
{
    DIR *d = opendir(dir);
    if (!d) return fail("%s: %s", dir, strerror(errno));
    char **names = nullptr;
    int n = 0, cap = 0;
    for (struct dirent *e; (e = readdir(d));) {
        const size_t l = strlen(e->d_name);
        if (l < 5 || strcmp(e->d_name + l - 4, ".sfc")) continue;
        if (n == cap) names = realloc(names, sizeof *names * (size_t)(cap = cap ? 2 * cap : 64));
        names[n++] = dupstr(e->d_name);
    }
    closedir(d);
    qsort(names, (size_t)n, sizeof *names, cmpstr);
    s->patch = calloc((size_t)(n ? n : 1), sizeof *s->patch);
    for (int i = 0; i < n; i++) {
        char p[4096];
        snprintf(p, sizeof p, "%s/%s", dir, names[i]);
        nt_surf m;
        if (!nt_surf_meta(p, &m)) {
            int ok = 1;
            for (int a = 0; a < 6; a++) ok &= isfinite(m.bbox[a]);
            if (ok) {
                nt_wds_patch *q = &s->patch[s->npatch++];
                q->path = dupstr(p), q->area = m.area;
                for (int a = 0; a < 3; a++) q->lo[a] = m.bbox[a], q->hi[a] = m.bbox[3 + a];
            }
        }
        nt_surf_free(&m), free(names[i]);
    }
    free(names);
    return 0;
}
static void push_win(nt_wds_window **w, int *n, int *cap, nt_wds_window v)
{
    if (*n == *cap) *w = realloc(*w, sizeof **w * (size_t)(*cap = *cap ? 2 * *cap : 256));
    (*w)[(*n)++] = v;
}
int nt_wds_index_save(const char *path, const nt_wds_index *ix)
{
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return fail("%s: %s", tmp, strerror(errno));
    fprintf(f, "{\"side\": %d, \"scrolls\": [", ix->side);
    for (int s = 0; s < ix->nscroll; s++) {
        const nt_wds_scroll *sc = &ix->scroll[s];
        fputs(s ? ", {\"scroll\": " : "{\"scroll\": ", f), pystr(f, sc->scroll), fputs(", \"volume\": ", f), pystr(f, sc->volume);
        fputs(", \"patches\": [", f);
        for (int i = 0; i < sc->npatch; i++) {
            const nt_wds_patch *p = &sc->patch[i];
            fputs(i ? ", {\"path\": " : "{\"path\": ", f), pystr(f, p->path);
            for (int k = 0; k < 2; k++) {
                fputs(k ? "], \"bbox_max\": [" : ", \"bbox_min\": [", f);
                for (int a = 0; a < 3; a++) fputs(a ? ", " : "", f), pyfloat(f, k ? p->hi[a] : p->lo[a]);
            }
            fputs("], \"area\": ", f), pyfloat(f, p->area), fputc('}', f);
        }
        fputs("]}", f);
    }
    for (int k = 0; k < 2; k++) {
        const nt_wds_window *w = k ? ix->val : ix->train;
        const int n = k ? ix->nval : ix->ntrain;
        fputs(k ? "], \"val_windows\": [" : "], \"train_windows\": [", f);
        for (int i = 0; i < n; i++)
            fprintf(f, "%s{\"scroll_idx\": %d, \"low_xyz\": [%lld, %lld, %lld], \"n_patches\": %d}", i ? ", " : "", w[i].scroll, (long long)w[i].low[0],
                    (long long)w[i].low[1], (long long)w[i].low[2], w[i].n);
    }
    fputs("]}", f);
    if (fclose(f)) return fail("%s: write failed", tmp);
    if (rename(tmp, path)) return fail("%s: %s", path, strerror(errno));
    return 0;
}
int nt_wds_index_build(const char *sheets_config, const char *index_path, int side, int max_val, int flags, nt_wds_index *ix)
{
    memset(ix, 0, sizeof *ix);
    struct stat st;
    if (index_path && !stat(index_path, &st)) return nt_wds_index_load(index_path, ix);
    char *txt = slurp(sheets_config, nullptr);
    jv cfg;
    if (!txt || jload(txt, &cfg)) return free(txt), fail("%s: not JSON", sheets_config);
    free(txt);
    const jv *data = jget(&cfg, "data"), *dirs = jget(data, "patches_dir"), *vols = jget(data, "patch_volumes");
    if (!dirs || !vols || dirs->t != 'a' || vols->t != 'a' || dirs->n != vols->n) return jfree(&cfg), fail("%s: data.patches_dir / patch_volumes", sheets_config);
    ix->side = side, ix->nscroll = dirs->n;
    ix->scroll = calloc((size_t)(dirs->n ? dirs->n : 1), sizeof *ix->scroll);
    int tcap = 0, vcap = 0, nv = 0;
    nt_wds_window *val = nullptr;
    for (int s = 0; s < dirs->n; s++) {
        nt_wds_scroll *sc = &ix->scroll[s];
        const char *dir = jstr(&dirs->kid[s]);
        if (!dir || scan_dir(dir, sc)) return jfree(&cfg), nt_wds_index_free(ix), -1;
        char *pd = dupstr(dir);   /* the scroll: the dir's parent's name */
        size_t l = strlen(pd);
        while (l > 1 && pd[l - 1] == '/') pd[--l] = 0;
        char *sl = strrchr(pd, '/');
        if (sl) *sl = 0;
        sl = strrchr(pd, '/');
        sc->scroll = dupstr(sl ? sl + 1 : pd), sc->volume = dupstr(jstr(&vols->kid[s]) ? jstr(&vols->kid[s]) : "");
        free(pd);
        /* cells in first-seen order (a dict): an open-addressed table of cell -> window; a window counts a patch once */
        int cap = 1024, nw = 0;
        int64_t (*key)[3] = malloc(sizeof *key * (size_t)cap);
        int *slot = malloc(sizeof(int) * (size_t)cap), *cnt = malloc(sizeof(int) * (size_t)cap), *lastp = malloc(sizeof(int) * (size_t)cap);
        memset(slot, -1, sizeof(int) * (size_t)cap);
        for (int p = 0; p < sc->npatch; p++) {
            const nt_wds_patch *q = &sc->patch[p];
            int64_t c0[3], c1[3];
            for (int a = 0; a < 3; a++) c0[a] = (int64_t)pyfloordiv(q->lo[a], side), c1[a] = (int64_t)pyfloordiv(q->hi[a], side);
            nt_surf g = {0};
            int64_t nvx = 0;
            if ((c1[0] - c0[0] + 1) * (c1[1] - c0[1] + 1) * (c1[2] - c0[2] + 1) > 512) {   /* villa leaves big patches out */
                if (!(flags & NT_WDS_BIG_PATCHES) || nt_surf_read(q->path, &g)) continue;
                nvx = g.rows * g.cols;   /* NT_WDS_BIG_PATCHES: the cells its valid vertices are in, in grid order */
            }
            const int64_t ncell = nvx ? nvx : (c1[0] - c0[0] + 1) * (c1[1] - c0[1] + 1) * (c1[2] - c0[2] + 1);
            for (int64_t ci = 0; ci < ncell; ci++) {
                int64_t k3[3];
                if (nvx) {
                    if (!g.valid[ci]) continue;
                    for (int a = 0; a < 3; a++) k3[a] = (int64_t)floor(g.xyz[3 * ci + a] / side) * side;
                } else {   /* the bbox's cells, x outermost, z innermost */
                    const int64_t nz = c1[2] - c0[2] + 1, ny = c1[1] - c0[1] + 1;
                    k3[0] = (c0[0] + ci / (ny * nz)) * side, k3[1] = (c0[1] + ci / nz % ny) * side, k3[2] = (c0[2] + ci % nz) * side;
                }
                const uint64_t h = (uint64_t)k3[0] * 0x9E3779B97F4A7C15ull ^ (uint64_t)k3[1] * 0xC2B2AE3D27D4EB4Full ^ (uint64_t)k3[2] * 0x165667B19E3779F9ull;
                int at = (int)(h % (uint64_t)cap);
                while (slot[at] >= 0 && memcmp(key[slot[at]], k3, sizeof k3)) at = (at + 1) % cap;
                if (slot[at] >= 0) {
                    if (lastp[slot[at]] != p) cnt[slot[at]]++, lastp[slot[at]] = p;
                    continue;
                }
                slot[at] = nw, memcpy(key[nw], k3, sizeof k3), cnt[nw] = 1, lastp[nw] = p, nw++;
                if (2 * nw > cap) {   /* grow and rehash */
                    cap *= 2;
                    key = realloc(key, sizeof *key * (size_t)cap), cnt = realloc(cnt, sizeof(int) * (size_t)cap), lastp = realloc(lastp, sizeof(int) * (size_t)cap);
                    free(slot), slot = malloc(sizeof(int) * (size_t)cap), memset(slot, -1, sizeof(int) * (size_t)cap);
                    for (int w = 0; w < nw; w++) {
                        const uint64_t hh = (uint64_t)key[w][0] * 0x9E3779B97F4A7C15ull ^ (uint64_t)key[w][1] * 0xC2B2AE3D27D4EB4Full ^ (uint64_t)key[w][2] * 0x165667B19E3779F9ull;
                        int b2 = (int)(hh % (uint64_t)cap);
                        while (slot[b2] >= 0) b2 = (b2 + 1) % cap;
                        slot[b2] = w;
                    }
                }
            }
            nt_surf_free(&g);
        }
        for (int w = 0; w < nw; w++) {
            const char *part = split_window(sc->scroll, key[w], side);
            if (!part) continue;
            const nt_wds_window win = {s, {key[w][0], key[w][1], key[w][2]}, cnt[w]};
            if (*part == 'v') push_win(&val, &nv, &vcap, win);
            else push_win(&ix->train, &ix->ntrain, &tcap, win);
        }
        free(key), free(slot), free(cnt), free(lastp);
    }
    jfree(&cfg);
    pyrand r;
    pyrand_seed(&r, 42);
    pyshuffle(&r, ix->train, ix->ntrain);
    nt_wds_window *multi = malloc(sizeof *multi * (size_t)(nv + 1)), *single = malloc(sizeof *single * (size_t)(nv + 1));
    int nm = 0, ns = 0;
    for (int i = 0; i < nv; i++)
        if (val[i].n >= 2) multi[nm++] = val[i];
        else if (val[i].n == 1) single[ns++] = val[i];
    pyshuffle(&r, multi, nm), pyshuffle(&r, single, ns);
    const int km = (int)(0.85 * max_val) < nm ? (int)(0.85 * max_val) : nm, ks = (int)(0.15 * max_val) < ns ? (int)(0.15 * max_val) : ns;
    ix->val = malloc(sizeof *ix->val * (size_t)(km + ks + 1));
    for (int i = 0; i < km; i++) ix->val[ix->nval++] = multi[i];
    for (int i = 0; i < ks && ix->nval < max_val; i++) ix->val[ix->nval++] = single[i];
    free(multi), free(single), free(val);
    return index_path ? nt_wds_index_save(index_path, ix) : 0;
}
int nt_wds_index_load(const char *index_path, nt_wds_index *ix)
{
    memset(ix, 0, sizeof *ix);
    char *txt = slurp(index_path, nullptr);
    jv j;
    if (!txt || jload(txt, &j)) return free(txt), fail("%s: not JSON", index_path);
    free(txt);
    const jv *side = jget(&j, "side"), *sc = jget(&j, "scrolls");
    if (!sc || sc->t != 'a') return jfree(&j), fail("%s: no scrolls", index_path);
    ix->side = side ? (int)side->num : 128, ix->nscroll = sc->n;
    ix->scroll = calloc((size_t)(sc->n ? sc->n : 1), sizeof *ix->scroll);
    for (int s = 0; s < sc->n; s++) {
        const jv *o = &sc->kid[s], *ps = jget(o, "patches");
        nt_wds_scroll *d = &ix->scroll[s];
        d->scroll = dupstr(jstr(jget(o, "scroll")) ? jstr(jget(o, "scroll")) : ""), d->volume = dupstr(jstr(jget(o, "volume")) ? jstr(jget(o, "volume")) : "");
        d->npatch = ps && ps->t == 'a' ? ps->n : 0;
        d->patch = calloc((size_t)(d->npatch ? d->npatch : 1), sizeof *d->patch);
        for (int i = 0; i < d->npatch; i++) {
            const jv *p = &ps->kid[i], *lo = jget(p, "bbox_min"), *hi = jget(p, "bbox_max"), *ar = jget(p, "area");
            d->patch[i].path = dupstr(jstr(jget(p, "path")) ? jstr(jget(p, "path")) : "");
            for (int a = 0; a < 3; a++) d->patch[i].lo[a] = lo && lo->n == 3 ? lo->kid[a].num : NAN, d->patch[i].hi[a] = hi && hi->n == 3 ? hi->kid[a].num : NAN;
            d->patch[i].area = ar ? ar->num : 0;
        }
    }
    for (int k = 0; k < 2; k++) {
        const jv *w = jget(&j, k ? "val_windows" : "train_windows");
        const int n = w && w->t == 'a' ? w->n : 0;
        nt_wds_window *o = calloc((size_t)(n ? n : 1), sizeof *o);
        for (int i = 0; i < n; i++) {
            const jv *e = &w->kid[i], *lo = jget(e, "low_xyz"), *np = jget(e, "n_patches");
            o[i].scroll = (int)jget(e, "scroll_idx")->num, o[i].n = np ? (int)np->num : 1;
            for (int a = 0; a < 3; a++) o[i].low[a] = lo && lo->n == 3 ? (int64_t)lo->kid[a].num : 0;
        }
        if (k) ix->val = o, ix->nval = n;
        else ix->train = o, ix->ntrain = n;
    }
    jfree(&j);
    return 0;
}
void nt_wds_index_free(nt_wds_index *ix)
{
    for (int s = 0; s < ix->nscroll; s++) {
        for (int i = 0; i < ix->scroll[s].npatch; i++) free(ix->scroll[s].patch[i].path);
        free(ix->scroll[s].patch), free(ix->scroll[s].scroll), free(ix->scroll[s].volume);
    }
    free(ix->scroll), free(ix->train), free(ix->val);
    memset(ix, 0, sizeof *ix);
}

/* a villa crop manifest's items ({"items": [{k1: path, k2: path}]}) whose files exist: n pairs, path[2 i], path[2 i + 1] */
char **nt_wds_manifest(const char *path, const char *k1, const char *k2, int *n)
{
    *n = 0;
    char *txt = slurp(path, nullptr);
    jv j;
    if (!txt || jload(txt, &j)) return free(txt), nullptr;
    free(txt);
    const jv *it = jget(&j, "items");
    char **o = calloc(2 * (size_t)(it && it->t == 'a' ? it->n : 0) + 2, sizeof *o);
    for (int i = 0; it && it->t == 'a' && i < it->n; i++) {
        const char *a = jstr(jget(&it->kid[i], k1)), *b = k2 ? jstr(jget(&it->kid[i], k2)) : nullptr;
        struct stat st;
        if (!a || stat(a, &st) || (k2 && (!b || stat(b, &st)))) continue;
        o[2 * *n] = dupstr(a), o[2 * *n + 1] = b ? dupstr(b) : nullptr, (*n)++;
    }
    jfree(&j);
    return o;
}
