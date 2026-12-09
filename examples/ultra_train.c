/* ultra_train: ultra's ink training (~/trex-deps/ultra: NETSPEC.md 2-6, src/train.c, src/data.c, src/opt.c kind 1) in nwc, on
   ultra's own sample groups, to compare the two trainers step for step (docs/ultra-compare.md).

     build/examples/ultra_train --win N --steps S [--seed 1] [--loaders 8] [--log FILE] [--lr 1e-3] [--sync] SAMPLE.zarr ...

   --sync: every step waited for (default: nt_step_end_async, the next step built while the GPU runs this one; a step's loss
   row is written once its loss is in).
   Data: the same windows as `ultra train` with the same cfg seed, window for window. The sample groups (ct, ink, dep and the
   attributes ultra label / target / audit wrote) are read through nt_arr (lib/data.c); the per-block kind counts come from the
   sampler cache ultra's streaming pass leaves beside each group (X.sampler), so the class weights and the block draw are ultra's.
   Ported from ultra's src/data.c: the window draw (block by class-weight mass, placed uniformly around it, one of 48 symmetries),
   the target kinds (T_void, R_void by a truncated distance transform, the label band), the class sets and dithered u8 weights, and
   the intensity augmentation (radial and z level ramps, normalised blur, noise). Ultra's own augmentation is not in nt_aug's
   repertoire (its ramps are per-scan measured levels, its blur ignores the mask), so it runs here on the host, in the loader threads,
   as it does in ultra.
   Net (NETSPEC 2): fixed u8 -> 32 channel expansion, 6 levels 32..192 wide, fold / unfold, 8 residual blocks (s = 1/sqrt 8), scaled
   weight standardisation with learned gains, bias, ReLU on read, the data mask (ct 0) zeroed at every level, head rows 0..2.
   Loss (NETSPEC 4): sum w (-log sum_{k in S} p_k) / max(sum w, 1). Optimiser: NT_NORMUON (ultra's kind 1), lr 1e-3.
   Not reproduced: ultra's MX4 storage and stochastic rounding (NWC_ACT=mx4 NWC_ACT_SR=1 is the nearest), the inference EMA.
   Log: one line per step "step loss step_ms wait_ms". --dump N DIR writes windows 0 .. N - 1 (ct, set, wt; raw) and exits. */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nt.h"
#include "nt_data.h"

enum { T_IGN, T_VOID, T_PAP, T_INK, T_MAT, T_OUT, T_N };
enum { BS = 32, SOFT_U = 254, LABEL_INK = 255, LABEL_UNK = 128, LABEL_DEP0 = 128, MAXS = 8 };
static const uint8_t SETS[T_N] = {7, 1, 2, 4, 6, 7};
static const double AUG[6][2] = {{-15.46, 5.899}, {-16.41, 21.81}, {-25.98, 42.26}, {-19.11, 9.882}, {0.351, 1.021}, {0.578, 1.332}};
static const int perms[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

typedef struct {
    nt_arr *ct, *ink, *dep;
    int64_t S[3], bn[3], b0;
    int tvoid, rvoid, band[2];
    double air, pap, noise, blur, cnt[T_N];
    int32_t (*bc)[T_N];
} sample;
static sample SM[MAXS];
static int NS, WN[3];
static double CW[T_N], *CUM;
static int64_t NB;
static uint64_t SEED = 1;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double unif(uint64_t *s) { return (rng(s) >> 11) * 0x1p-53; }
static void die(const char *m, const char *a)
{
    fprintf(stderr, "ultra_train: %s %s\n", m, a ? a : "");
    exit(1);
}

/* ---- the sample groups ---- */
static char *slurp(const char *path, long *n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    *n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc((size_t)*n + 1);
    if (fread(b, 1, (size_t)*n, f) != (size_t)*n) *n = -1;
    fclose(f);
    b[*n < 0 ? 0 : *n] = 0;
    return b;
}
static const char *jkey(const char *js, const char *key)   /* the value after "key": */
{
    char k[64];
    snprintf(k, sizeof k, "\"%s\":", key);
    const char *p = strstr(js, k);
    if (!p) die("attribute missing:", key);
    p += strlen(k);
    while (*p == ' ' || *p == '[') p++;
    return p;
}
static void sample_open(sample *s, const char *path)
{
    char p[1200];
    const char *names[3] = {"ct", "ink", "dep"};
    nt_arr **a[3] = {&s->ct, &s->ink, &s->dep};
    for (int i = 0; i < 3; i++) {
        snprintf(p, sizeof p, "%s/%s", path, names[i]);
        if (!(*a[i] = nt_arr_open(p))) die(nt_data_error(), p);
    }
    nt_arr_shape(s->ct, s->S);
    snprintf(p, sizeof p, "%s/.zattrs", path);
    long n;
    char *js = slurp(p, &n);
    if (!js) die("cannot read", p);
    s->tvoid = (int)strtol(jkey(js, "void_below"), nullptr, 10), s->rvoid = (int)strtol(jkey(js, "void_radius"), nullptr, 10);
    char *e;
    s->band[0] = (int)strtol(jkey(js, "band"), &e, 10);
    while (*e == ',' || *e == ' ') e++;
    s->band[1] = (int)strtol(e, nullptr, 10);
    s->air = strtod(jkey(js, "scan_air"), nullptr), s->pap = strtod(jkey(js, "scan_papyrus"), nullptr);
    s->noise = strtod(jkey(js, "scan_noise"), nullptr), s->blur = strtod(jkey(js, "scan_blur"), nullptr);
    if (strstr(js, "\"band_deep\"")) die("band_deep samples are not supported:", path);
    free(js);
    /* ultra's sampler cache (data.c cache_save): "ULTRASMP", key, 13 int64 (h[11] = blocks), cnt[T_N], bc[blocks][T_N], tiles, crc */
    snprintf(p, sizeof p, "%s", path);
    size_t l = strlen(p);
    while (l > 1 && p[l - 1] == '/') p[--l] = 0;
    if (l > 5 && !strcmp(p + l - 5, ".zarr")) p[l - 5] = 0;
    strcat(p, ".sampler");
    char *raw = slurp(p, &n);
    if (!raw || n < 8 + 8 + 13 * 8 + T_N * 8 || memcmp(raw, "ULTRASMP", 8)) die("no ultra sampler cache (run ultra train on the sample once):", p);
    int64_t h[13];
    memcpy(h, raw + 16, sizeof h);
    for (int a = 0; a < 3; a++) s->bn[a] = (s->S[a] + BS - 1) / BS;
    const int64_t nb = s->bn[0] * s->bn[1] * s->bn[2];
    if (h[11] != nb || n < 16 + (long)sizeof h + (long)sizeof s->cnt + nb * (long)sizeof *s->bc) die("sampler cache of another shape:", p);
    memcpy(s->cnt, raw + 16 + sizeof h, sizeof s->cnt);
    s->bc = malloc((size_t)nb * sizeof *s->bc);
    memcpy(s->bc, raw + 16 + sizeof h + sizeof s->cnt, (size_t)nb * sizeof *s->bc);
    free(raw);
}
static void data_open(void)   /* data.c data_open: class weights (rarest kind 255) and the block mass prefix */
{
    double cnt[T_N] = {0}, mn = 1e300;
    for (int i = 0; i < NS; i++)
        for (int k = 0; k < T_N; k++) cnt[k] += SM[i].cnt[k];
    for (int k = T_VOID; k <= T_MAT; k++) if (cnt[k] > 0 && cnt[k] < mn) mn = cnt[k];
    for (int k = T_VOID; k <= T_MAT; k++) CW[k] = cnt[k] > 0 ? 255 * mn / cnt[k] : 0;
    for (int i = 0; i < NS; i++) SM[i].b0 = NB, NB += SM[i].bn[0] * SM[i].bn[1] * SM[i].bn[2];
    CUM = malloc((size_t)NB * sizeof *CUM);
    double acc = 0;
    for (int i = 0; i < NS; i++)
        for (int64_t b = 0; b < SM[i].bn[0] * SM[i].bn[1] * SM[i].bn[2]; b++) {
            for (int k = T_VOID; k <= T_MAT; k++) acc += CW[k] * SM[i].bc[b][k] * (1.0 / SOFT_U);
            CUM[SM[i].b0 + b] = acc;
        }
    fprintf(stderr, "ultra_train: class weights void %.4g papyrus %.4g ink %.4g other material %.4g\n", CW[T_VOID], CW[T_PAP], CW[T_INK], CW[T_MAT]);
}

/* ---- a training window (data.c pick, box_read, gather, data_targets, aug_draw, aug_apply) ---- */
typedef struct { int si, perm, flip, m[3]; int64_t o[3]; uint64_t r; } place;
static void pick(uint64_t i, place *p)
{
    uint64_t r = SEED * 0x9e3779b97f4a7c15ull ^ i * 0xd6e8feb86659fd93ull;
    r = rng(&r) ^ i;
    const double u = unif(&r) * CUM[NB - 1];
    int64_t lo = 0, hi = NB - 1;
    while (lo < hi) {
        const int64_t m = (lo + hi) / 2;
        if (CUM[m] > u) hi = m;
        else lo = m + 1;
    }
    int si = NS - 1;
    while (SM[si].b0 > lo) si--;
    const sample *s = &SM[si];
    const int64_t b = lo - s->b0, bp[3] = {b / (s->bn[1] * s->bn[2]) * BS, b / s->bn[2] % s->bn[1] * BS, b % s->bn[2] * BS};
    p->si = si, p->perm = (int)(rng(&r) % 6), p->flip = (int)(rng(&r) % 8);
    for (int a = 0; a < 3; a++) p->m[perms[p->perm][a]] = WN[a];
    for (int a = 0; a < 3; a++) p->o[a] = bp[a] + BS - p->m[a] + (int64_t)(rng(&r) % (uint64_t)(p->m[a] - BS + 1));
    p->r = r;
}
/* kinds of the box at lo, extent m: squared distance to material truncated at (R + 1)^2 by a separable min-plus over |k| <= R
   on the box padded by R */
static void box_kinds(const sample *s, const int64_t lo[3], const int64_t m[3], uint8_t *ct, uint8_t *kind)
{
    const int64_t R = s->rvoid, P[3] = {m[0] + 2 * R, m[1] + 2 * R, m[2] + 2 * R}, PV = P[0] * P[1] * P[2], V = m[0] * m[1] * m[2];
    uint8_t *cp = malloc((size_t)PV), *d = malloc((size_t)PV), *t = malloc((size_t)PV), *ink = malloc((size_t)V), *dep = malloc((size_t)V);
    const int64_t pc[6] = {lo[0] - R, lo[1] - R, lo[2] - R, P[0], P[1], P[2]}, bc[6] = {lo[0], lo[1], lo[2], m[0], m[1], m[2]};
    if (nt_arr_read(s->ct, pc, NT_D_U8, cp) || nt_arr_read(s->ink, bc, NT_D_U8, ink) || nt_arr_read(s->dep, bc, NT_D_U8, dep)) die(nt_data_error(), "read");
    const int tv = s->tvoid;
    const uint8_t cap = (uint8_t)((R + 1) * (R + 1));
    for (int64_t q = 0; q < PV; q++) t[q] = (uint8_t)(-(cp[q] < tv));   /* 255 off material, 0 on it */
    /* three passes: x, y, z; each d[l] = min over |k| <= R of src[l + k] + k^2, saturating at 255, starting at cap */
    for (int ax = 2; ax >= 0; ax--) {
        const int64_t st = ax == 2 ? 1 : ax == 1 ? P[2] : P[1] * P[2], L = P[ax];
        for (int64_t q = 0; q < PV; q++) {
            const int64_t l = q / st % L;
            unsigned v = cap;
            for (int64_t k = -R; k <= R; k++) {
                if (l + k < 0 || l + k >= L) continue;
                const unsigned w = t[q + k * st] + (unsigned)(k * k);
                const unsigned u = w > 255 ? 255 : w;
                v = u < v ? u : v;
            }
            d[q] = (uint8_t)v;
        }
        uint8_t *x = t;
        t = d, d = x;
    }
    /* t holds the distances now */
    const int R2 = (int)(R * R), b2 = 4 * s->band[0] - 2, b3 = 4 * s->band[1] + 1;
    for (int64_t z = 0; z < m[0]; z++)
        for (int64_t y = 0; y < m[1]; y++)
            for (int64_t x = 0; x < m[2]; x++) {
                const int64_t pq = ((z + R) * P[1] + y + R) * P[2] + x + R, q = (z * m[1] + y) * m[2] + x;
                const int c = cp[pq], in = ink[q], dp = dep[q], qd = dp - LABEL_DEP0;
                ct[q] = (uint8_t)c;
                kind[q] = !c ? T_IGN
                        : in != LABEL_UNK && dp && qd >= b2 && qd <= b3 ? (in == LABEL_INK ? T_INK : T_PAP)
                        : c < tv ? (t[pq] > R2 ? T_VOID : T_IGN)
                        : T_MAT;
            }
    free(cp), free(d), free(t), free(ink), free(dep);
}
typedef struct { double dr[2], dz[2], u[3], sb, sn; uint64_t h; } augp;
static void aug_draw(const sample *s, uint64_t r, augp *p)
{
    uint64_t h = r ^ 0xa0761d6478bd642full;
    double x[6];
    for (int k = 0; k < 6; k++) x[k] = AUG[k][0] + (AUG[k][1] - AUG[k][0]) * unif(&h);
    const double uz = 2 * unif(&h) - 1, ph = 2 * M_PI * unif(&h), ur = sqrt(1 - uz * uz);
    *p = (augp){.dr = {x[0], x[1]}, .dz = {x[2], x[3]}, .u = {uz, ur * cos(ph), ur * sin(ph)}, .sn = sqrt(fmax(x[4] * x[4] - s->noise * s->noise, 0)),
                .sb = sqrt(fmax(x[5] * x[5] - s->blur * s->blur, 0)), .h = rng(&h)};
}
static void blur_line(uint16_t *V16, uint16_t *M16, const int *n, int ax, int K, const float *wk, int64_t i)
{
    const int64_t n1 = n[1], n2 = n[2], L = n[ax], st = ax == 2 ? 1 : ax == 1 ? n2 : n1 * n2, X = ax == 2 ? 1 : n2,
                  b = ax == 2 ? i * n2 : ax == 1 ? i * n1 * n2 : i * n2;
    float *num = malloc((size_t)(L * X) * 4), *den = malloc((size_t)(L * X) * 4), W = wk[0];
    for (int k = 1; k <= K; k++) W += 2 * wk[k];
    for (int64_t l = 0; l < L; l++)
        for (int64_t x = 0; x < X; x++) {
            const int64_t q = b + l * st + x;
            const float m = M16[q] / 65535.f;
            den[l * X + x] = m, num[l * X + x] = V16[q] / 256.f * m;
        }
    const int64_t A = X == 1 ? L : X;
    float *an = malloc((size_t)A * 8), *ad = an + A;
    const float iw = 65535 / W;
    if (X == 1) {
        for (int64_t l = 0; l < L; l++) an[l] = wk[0] * num[l], ad[l] = wk[0] * den[l];
        for (int k = 1; k <= K && k < L; k++) {
            const float w = wk[k];
            for (int64_t l = 0; l < L - k; l++) an[l] += w * num[l + k], ad[l] += w * den[l + k];
            for (int64_t l = k; l < L; l++) an[l] += w * num[l - k], ad[l] += w * den[l - k];
        }
        uint16_t *v = V16 + b, *m = M16 + b;
        for (int64_t l = 0; l < L; l++) {
            const float sn = an[l], sd = ad[l];
            v[l] = (uint16_t)(sd > 0 ? sn / sd * 256 + 0.5f : 0), m[l] = (uint16_t)(sd * iw + 0.5f);
        }
    } else
        for (int64_t l = 0; l < L; l++) {
            const int k0 = l < K ? (int)-l : -K, k1 = L - 1 - l < K ? (int)(L - 1 - l) : K;
            {
                const float w = wk[abs(k0)], *pn = num + (l + k0) * X, *pd = den + (l + k0) * X;
                for (int64_t x = 0; x < X; x++) an[x] = w * pn[x], ad[x] = w * pd[x];
            }
            for (int k = k0 + 1; k <= k1; k++) {
                const float w = wk[abs(k)], *pn = num + (l + k) * X, *pd = den + (l + k) * X;
                for (int64_t x = 0; x < X; x++) an[x] += w * pn[x], ad[x] += w * pd[x];
            }
            uint16_t *v = V16 + b + l * st, *m = M16 + b + l * st;
            for (int64_t x = 0; x < X; x++) {
                const float sn = an[x], sd = ad[x];
                v[x] = (uint16_t)(sd > 0 ? sn / sd * 256 + 0.5f : 0), m[x] = (uint16_t)(sd * iw + 0.5f);
            }
        }
    free(an), free(num), free(den);
}
static inline uint32_t hash32(uint32_t x)
{
    x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
    return x;
}
static inline float ln01(float u)
{
    union { float f; uint32_t i; } b = {.f = u};
    const float e = (float)((int32_t)(b.i >> 23) - 127);
    b.i = (b.i & 0x007fffffu) | 0x3f800000u;
    const float t = (b.f - 1) / (b.f + 1), t2 = t * t;
    return e * 0.69314718f + 2 * t * (1 + t2 * (1.f / 3 + t2 * (1.f / 5 + t2 * (1.f / 7 + t2 * (1.f / 9)))));
}
static inline float cos2pi(float u)
{
    const float a = 3.14159265f * (2 * u - 1), r = a * a;
    const float c = 1 + r * (-1.f / 2 + r * (1.f / 24 + r * (-1.f / 720 + r * (1.f / 40320 + r * (-1.f / 3628800 + r * (1.f / 479001600
                     + r * (-1.f / 87178291200.f + r * (1.f / 20922789888000.f))))))));
    return -c;
}
static void aug_apply(const sample *s, const augp *p, uint8_t *ct, const int n[3], int za)
{
    const size_t V = (size_t)n[0] * n[1] * n[2];
    uint16_t *v = nullptr, *m = nullptr;
    if (p->sb > 0) {
        float wk[64];
        const int K = (int)fmin(ceil(p->sb * sqrt(2 * log(256.0))), 63);
        for (int k = 0; k <= K; k++) wk[k] = (float)exp(-k * k / (2 * p->sb * p->sb));
        v = malloc(V * 2), m = malloc(V * 2);
        for (size_t q = 0; q < V; q++) v[q] = (uint16_t)(ct[q] << 8), m[q] = ct[q] ? 65535 : 0;
        for (int a = 2; a >= 0; a--) {
            const int64_t cnt = a == 2 ? (int64_t)n[0] * n[1] : a == 1 ? n[0] : n[1];
            for (int64_t i = 0; i < cnt; i++) blur_line(v, m, n, a, K, wk, i);
        }
        free(m);
    }
    const float air = (float)s->air, ipa = (float)(1 / (s->pap - s->air)), sn = (float)p->sn, u2 = (float)p->u[2], ix = 1.f / n[2];
    const float dr0 = (float)p->dr[0], dr1 = (float)p->dr[1], dz0 = (float)p->dz[0], dz1 = (float)p->dz[1];
    const uint32_t h0 = (uint32_t)p->h, h1 = (uint32_t)(p->h >> 32) ^ 0x9e3779b9u;
    for (int64_t z = 0; z < n[0]; z++) {
        const double tz = (z + 0.5) / n[0] - 0.5;
        for (int64_t y = 0; y < n[1]; y++) {
            const double ty = (y + 0.5) / n[1] - 0.5;
            const float r0 = (float)(p->u[0] * tz + p->u[1] * ty), tzy = (float)(za == 0 ? tz : ty);
            const size_t q0 = ((size_t)z * n[1] + y) * n[2];
            uint8_t *c = ct + q0;
            const uint16_t *v16 = v ? v + q0 : nullptr;
            for (int64_t x = 0; x < n[2]; x++) {
                const float tx = (x + 0.5f) * ix - 0.5f, rho = r0 + u2 * tx, ta = za == 2 ? tx : tzy;
                const float vv = v16 ? v16[x] * (1.f / 256) : c[x];
                float f = (vv - air) * ipa;
                f = f < 0 ? 0 : f > 1 ? 1 : f;
                const float A = dr0 * rho + dz0 * ta, B = dr1 * rho + dz1 * ta;
                const uint32_t k = hash32((uint32_t)(q0 + x) ^ h0), k2 = hash32(k ^ h1);
                const float a = ((k >> 8) + 0.5f) * 0x1p-24f, b = (k2 >> 8) * 0x1p-24f;
                const float g = sn * sqrtf(-2 * ln01(a)) * cos2pi(b);
                float o = vv + A + (B - A) * f + g;
                o = o < 1 ? 1 : o > 255 ? 255 : o;
                c[x] = c[x] ? (uint8_t)(o + 0.5f) : 0;
            }
        }
    }
    free(v);
}
/* window i: ct (augmented), set (class bits) and wt (u8 weight), WN[0] x WN[1] x WN[2] */
static void window(uint64_t i, uint8_t *ct, uint8_t *set, uint8_t *wt)
{
    place p;
    pick(i, &p);
    const sample *s = &SM[p.si];
    const int *P = perms[p.perm];
    int za = 0;
    for (int a = 0; a < 3; a++) if (!P[a]) za = a;
    const int64_t m[3] = {p.m[0], p.m[1], p.m[2]}, V = m[0] * m[1] * m[2], st[3] = {m[1] * m[2], m[2], 1};
    uint8_t *bct = malloc((size_t)V), *bk = malloc((size_t)V);
    box_kinds(s, p.o, m, bct, bk);
    memset(ct, 0, (size_t)V), memset(set, 0, (size_t)V);   /* kind T_IGN = 0 outside the sample */
    int64_t dir[3], base[3];
    for (int a = 0; a < 3; a++) dir[a] = p.flip >> a & 1 ? -1 : 1, base[a] = p.o[P[a]] + (dir[a] < 0 ? WN[a] - 1 : 0);
    for (int64_t i0 = 0; i0 < WN[0]; i0++) {
        const int64_t c0 = base[0] + dir[0] * i0;
        if (c0 < 0 || c0 >= s->S[P[0]]) continue;
        for (int64_t i1 = 0; i1 < WN[1]; i1++) {
            const int64_t c1 = base[1] + dir[1] * i1;
            if (c1 < 0 || c1 >= s->S[P[1]]) continue;
            for (int64_t i2 = 0; i2 < WN[2]; i2++) {
                const int64_t c2 = base[2] + dir[2] * i2;
                if (c2 < 0 || c2 >= s->S[P[2]]) continue;
                const int64_t src = (c0 - p.o[P[0]]) * st[P[0]] + (c1 - p.o[P[1]]) * st[P[1]] + (c2 - p.o[P[2]]) * st[P[2]], q = (i0 * WN[1] + i1) * WN[2] + i2;
                ct[q] = bct[src], set[q] = bk[src];
            }
        }
    }
    free(bct), free(bk);
    float cw[T_N];
    for (int k = 0; k < T_N; k++) cw[k] = (float)CW[k];
    for (int64_t v = 0; v < V; v++) {   /* data_targets (no soft targets) */
        const int k = set[v];
        uint64_t h = p.r ^ (uint64_t)v * 0x9e3779b97f4a7c15ull;
        const float u = (float)(rng(&h) >> 40) * 0x1p-24f;
        const float x = floorf(cw[k] + u);
        wt[v] = (uint8_t)(x > 255 ? 255 : x);
        set[v] = SETS[k];
    }
    augp a;
    aug_draw(s, p.r, &a);
    aug_apply(s, &a, ct, WN, za);
}

/* ---- loader: windows first, first + 1, ... in order, `threads` workers, `cap` in flight ---- */
typedef struct { uint8_t *ct, *set, *wt; int ready; } slot;
static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    slot *s;
    int cap, stop;
    uint64_t head, next;
} LD = {PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER};
static void *lworker(void *)
{
    for (;;) {
        pthread_mutex_lock(&LD.mu);
        while (!LD.stop && LD.next >= LD.head + (uint64_t)LD.cap) pthread_cond_wait(&LD.cv, &LD.mu);
        if (LD.stop) { pthread_mutex_unlock(&LD.mu); return nullptr; }
        const uint64_t i = LD.next++;
        slot *s = &LD.s[i % (uint64_t)LD.cap];
        pthread_mutex_unlock(&LD.mu);
        window(i, s->ct, s->set, s->wt);
        pthread_mutex_lock(&LD.mu);
        s->ready = 1;
        pthread_cond_broadcast(&LD.cv);
        pthread_mutex_unlock(&LD.mu);
    }
}
static void loader_open(uint64_t first, int threads)
{
    const size_t V = (size_t)WN[0] * WN[1] * WN[2];
    LD.cap = threads + 1, LD.head = LD.next = first;
    LD.s = calloc((size_t)LD.cap, sizeof *LD.s);
    for (int i = 0; i < LD.cap; i++) LD.s[i].ct = malloc(V), LD.s[i].set = malloc(V), LD.s[i].wt = malloc(V);
    for (int t = 0; t < threads; t++) {
        pthread_t th;
        pthread_create(&th, nullptr, lworker, nullptr);
        pthread_detach(th);
    }
}
static slot *loader_wait(void)
{
    pthread_mutex_lock(&LD.mu);
    slot *s = &LD.s[LD.head % (uint64_t)LD.cap];
    while (!s->ready) pthread_cond_wait(&LD.cv, &LD.mu);
    pthread_mutex_unlock(&LD.mu);
    return s;
}
static void loader_done(void)
{
    pthread_mutex_lock(&LD.mu);
    LD.s[LD.head % (uint64_t)LD.cap].ready = 0, LD.head++;
    pthread_cond_broadcast(&LD.cv);
    pthread_mutex_unlock(&LD.mu);
}

/* ---- the net (NETSPEC 2) ---- */
static struct { nt *p; int n, k, cap; uint64_t seed; } PR;
static double gauss(uint64_t *s)
{
    const double u = (unif(s) + 0x1p-54), v = unif(s);
    return sqrt(-2 * log(u)) * cos(2 * M_PI * v);
}
static nt param(int rank, const int64_t *sh, int init, double a)   /* init 0 zero, 1 ones, 2 He normal (a: fan-in), 3 constant a */
{
    if (PR.k < PR.n) return PR.p[PR.k++];
    char name[32];
    snprintf(name, sizeof name, "p%d", PR.n);
    nt p = nt_param(name, rank, sh);
    int64_t n = 1;
    for (int i = 0; i < rank; i++) n *= sh[i];
    if (init) {
        float *v = malloc((size_t)n * 4);
        uint64_t s = ++PR.seed * 0x9e3779b97f4a7c15ull;
        for (int64_t i = 0; i < n; i++) v[i] = init == 1 ? 1.f : init == 3 ? (float)a : (float)(gauss(&s) * sqrt(2 / a));
        nt_param_set(p, v);
        free(v);
    }
    if (PR.n == PR.cap) PR.p = realloc(PR.p, (size_t)(PR.cap = PR.cap ? 2 * PR.cap : 256) * sizeof *PR.p);
    PR.p[PR.n++] = p, PR.k++;
    return p;
}
static nt live[6];
static nt chan(nt v, int64_t c) { return nt_reshape(v, 5, (int64_t[]){1, c, 1, 1, 1}); }
/* conv3 with scaled weight standardisation (learned gain), bias, reading relu(x) (relu) or x; zero at the masked cells of level l.
   up: the rows of each output channel's 8 sub-voxels start equal (nearest-neighbour upsampling at step 0) */
static nt wsconv(nt x, int64_t co, int relu, int l, int up)
{
    const int64_t ci = nt_dim(x, 1), fan = ci * 27;
    const int first = PR.k >= PR.n;
    nt w = param(5, (int64_t[]){co, ci, 3, 3, 3}, 2, (double)fan);
    if (first && up) {   /* channel c's sub-voxel rows are c 8 .. c 8 + 7 (nt_pixel_shuffle) */
        float *v = malloc((size_t)(co * fan) * 4);
        uint64_t s = ++PR.seed * 0x9e3779b97f4a7c15ull;
        for (int64_t c = 0; c < co / 8; c++)
            for (int64_t j = 0; j < fan; j++) {
                const float g = (float)(gauss(&s) * sqrt(2.0 / (double)fan));
                for (int r = 0; r < 8; r++) v[(c * 8 + r) * fan + j] = g;
            }
        nt_param_set(w, v);
        free(v);
    }
    nt g = param(1, (int64_t[]){co}, 1, 0), b = param(1, (int64_t[]){co}, 0, 0);
    w = nt_weight_std(w, g, 0);
    if (relu) w = nt_muls(w, sqrt(2 / (1 - 1 / M_PI)));
    nt y = nt_add(nt_conv(relu ? nt_relu(x) : x, w, nullptr, (int[]){1, 1, 1}, nullptr, 1), chan(b, co));
    return l >= 0 ? nt_mul(y, live[l]) : y;
}
static nt forward(nt ct)
{
    static const int w[6] = {32, 64, 96, 128, 160, 192}, r2[3] = {2, 2, 2};
    static float k8[32];
    for (int k = 0; k < 32; k++) k8[k] = 8.f * (float)k;
    nt x = nt_cast(ct, NT_F32);
    live[0] = nt_cast(nt_gt(x, nt_const(0)), NT_F32);
    for (int l = 1; l < 6; l++) live[l] = nt_max_pool(live[l - 1], (int[]){2, 2, 2}, nullptr, nullptr);
    nt h = nt_adds(nt_clamp(nt_sub(x, nt_input(NT_F32, 5, (int64_t[]){1, 32, 1, 1, 1}, k8)), 0, 8), -4);
    h = nt_mul(h, live[0]);   /* expand(0) is -4: the mask is zero at level 0 too */
    nt e[6];
    for (int l = 0; l < 6; l++) {
        if (l) h = nt_pixel_unshuffle(h, r2);
        h = wsconv(h, w[l], l > 0, l, 0);
        h = wsconv(h, w[l], 1, l, 0);
        e[l] = h;
    }
    for (int k = 0; k < 8; k++) {
        nt r = wsconv(wsconv(h, 192, 1, 5, 0), 192, 1, 5, 0);
        h = nt_add(h, nt_mul(r, nt_reshape(param(1, (int64_t[]){1}, 3, 1 / sqrt(8.0)), 5, (int64_t[]){1, 1, 1, 1, 1})));
    }
    for (int l = 4; l >= 0; l--) {
        h = nt_mul(nt_pixel_shuffle(wsconv(h, 8 * w[l], 1, l + 1, 1), r2), live[l]);
        h = nt_concat(2, (nt[]){h, e[l]}, 1);
        h = wsconv(h, w[l], 1, l, 0);
        h = wsconv(h, w[l], 1, l, 0);
    }
    return wsconv(h, 3, 1, -1, 0);   /* the head's rows 0..2 (ultra's rows >= K are zero) */
}

int main(int argc, char **argv)
{
    int async = 1, steps = 100, loaders = 8, dump = 0;
    const char *dumpdir = nullptr;
    double lr = 1e-3;
    const char *logp = nullptr;
    WN[0] = WN[1] = WN[2] = 128;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--win") && i + 1 < argc) WN[0] = WN[1] = WN[2] = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) SEED = strtoull(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--loaders") && i + 1 < argc) loaders = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--log") && i + 1 < argc) logp = argv[++i];
        else if (!strcmp(argv[i], "--lr") && i + 1 < argc) lr = atof(argv[++i]);
        else if (!strcmp(argv[i], "--sync")) async = 0;
        else if (!strcmp(argv[i], "--dump") && i + 2 < argc) dump = atoi(argv[++i]), dumpdir = argv[++i];
        else if (argv[i][0] == '-' || NS == MAXS) die("usage: ultra_train --win N --steps S [--seed 1] [--loaders 8] [--log FILE] [--lr 1e-3] [--sync] SAMPLE.zarr ...", nullptr);
        else sample_open(&SM[NS++], argv[i]);
    }
    if (!NS || WN[0] < 32 || WN[0] % 32) die("usage: ultra_train --win N (a multiple of 32) --steps S SAMPLE.zarr ...", nullptr);
    data_open();
    if (dump) {   /* windows 0 .. dump - 1 as raw ct, set, wt (to compare with ultra's data_window) */
        const size_t V = (size_t)WN[0] * WN[1] * WN[2];
        uint8_t *b = malloc(3 * V);
        for (int i = 0; i < dump; i++) {
            window((uint64_t)i, b, b + V, b + 2 * V);
            char p[1200];
            snprintf(p, sizeof p, "%s/n%d.raw", dumpdir, i);
            FILE *f = fopen(p, "wb");
            if (!f || fwrite(b, 1, 3 * V, f) != 3 * V) die("cannot write", p);
            fclose(f);
        }
        return 0;
    }
    loader_open(0, loaders);
    FILE *lf = logp ? fopen(logp, "w") : stdout;
    if (!lf) die("cannot write", logp);
    fprintf(lf, "# step\tloss\tstep_ms\twait_ms\n");
    const int64_t D = WN[0], H = WN[1], W = WN[2], V = D * H * W;
    uint8_t *allowed = malloc((size_t)(3 * V));
    nt_opt o = {0};
    /* a step that only builds the net: every parameter and the optimiser's state exist before the first real step */
    nt_step_begin();
    PR.k = 0;
    (void)forward(nt_full(NT_U8, 5, (int64_t[]){1, 1, D, H, W}, 0));
    nt_step_end();
    nt_opt_init(&o, NT_NORMUON, PR.n, PR.p);
    o.lr = lr, o.adam_lr = lr;
    int64_t np = 0;
    for (int i = 0; i < PR.n; i++) np += nt_numel(PR.p[i]);
    fprintf(stderr, "ultra_train: %d tensors, %.2fM weights, window %dx%dx%d\n", PR.n, (double)np * 1e-6, WN[0], WN[1], WN[2]);
    double tsum = 0, wsum = 0, tprev = 0;
    int tn = 0;
    float lvs[2] = {0, 0};
    double sms[2] = {0, 0}, wms[2] = {0, 0};
    /* a step's loss row once its loss is in (async: after the next step is launched) */
#define LOGROW(st)                                                                                                       \
    do {                                                                                                                 \
        const int q_ = (st) & 1;                                                                                         \
        fprintf(lf, "%d\t%.6f\t%.1f\t%.1f\n", (st) + 1, (double)lvs[q_], sms[q_], wms[q_]);                              \
        fflush(lf);                                                                                                      \
        if (!isfinite(lvs[q_])) die("non-finite loss", nullptr);                                                         \
    } while (0)
    for (int s = 0; s < steps; s++) {
        const double t0 = now();
        slot *sl = loader_wait();
        const double t1 = now();
        double sw = 0;
        for (int64_t v = 0; v < V; v++) {
            sw += sl->wt[v];
            for (int k = 0; k < 3; k++) allowed[k * V + v] = (uint8_t)(sl->set[v] >> k & 1);
        }
        const float inv = (float)(1 / fmax(sw, 1));
        nt_step_begin();
        PR.k = 0;
        nt ct = nt_input(NT_U8, 5, (int64_t[]){1, 1, D, H, W}, sl->ct);
        nt al = nt_cast(nt_input(NT_U8, 5, (int64_t[]){1, 3, D, H, W}, allowed), NT_F32);
        nt wt = nt_cast(nt_input(NT_U8, 4, (int64_t[]){1, D, H, W}, sl->wt), NT_F32);
        loader_done();
        nt z = forward(ct);
        nt sel = nt_where(nt_gt(al, nt_const(0.5)), z, nt_const(-1e30));
        nt per = nt_sub(nt_logsumexp(z, 1, 0), nt_logsumexp(sel, 1, 0));
        nt loss = nt_mul(nt_sum_all(nt_mul(per, wt)), nt_input(NT_F32, 0, nullptr, &inv));
        nt *g = malloc((size_t)PR.n * sizeof *g);
        nt_grad(loss, PR.n, PR.p, g);
        nt_opt_step(&o, g);
        free(g);
        nt_out(loss, &lvs[s & 1]);
        if (async) nt_step_end_async();
        else nt_step_end();
        const double t2 = now();
        if (s >= 5) tsum += t2 - t1, wsum += t2 - tprev, tn++;
        tprev = t2;
        sms[s & 1] = (t2 - t1) * 1e3, wms[s & 1] = (t1 - t0) * 1e3;
        if (!async) LOGROW(s);
        else if (s) LOGROW(s - 1);
    }
    if (async && steps) {
        nt_sync();
        LOGROW(steps - 1);
    }
    fprintf(stderr, "ultra_train: %d steps, mean step %.1f ms (after 5; with loader waits %.1f)\n", steps, tn ? tsum / tn * 1e3 : 0,
            tn ? wsum / tn * 1e3 : 0);
    return 0;
}
