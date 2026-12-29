/* inksurf: ink models on a published surface volume of any size, read from where it is published while they run.

     build/examples/inksurf URL|DIR OUT PROFILE[,tile=N][,stride=N][,batch=N][,views=N][,prec=FILE] [PROFILE..] [options]
       URL | DIR          one level of a zarr v2 surface volume [depth][H][W], raw uint8 chunks as deep as the volume (the open
                          bucket's SCROLL/segments/SEG/surface-volumes/VOLUME.zarr/0); http(s): fetched by curl, only the bytes of
                          the layers the models read (a chunk's layers are contiguous)
       OUT                a directory: OUT/PROFILE.u8 [rows][W], 0 where the model says nothing, else 1 + 254 p (rounded)
       PROFILE            an inksdk profile, forward; several run side by side on the same rows
         ,tile= ,stride=  other windows than the profile's (canonical_2um and hecate@2.4um: tile=512,stride=384,batch=1)
         ,views=N         ink2d: every window read 1 (default), 2, 4 or 8 times, turned and mirrored; the mean of the logits
         ,prec=FILE       its number formats (NWC_PREC_SET's file)
       --models DIR       the checkpoints (inksdk's; default models); none: made-up weights (tests)
       --order f|r        the layers as stored (default), or the other way round
       --bin N            the mean of N stored layers for one of the nets': a 2.4 um volume keeps its 2.4 um from layer to layer at every
                          level, so level 2 (9.6 um in the plane) with --bin 4 is what the nets of 8 to 9.6 um read
       --rows Y0 Y1       the map of these rows only (the windows covering them read up to a window beyond)
       --tmp DIR          the chunks on their way (default /tmp); --conns N: connections at once (default 64)

   The map is ink_infer's on the whole volume: one row of windows at a time, their sums added (ink_set_sums). A family without
   sums runs on all the rows in one call. Memory: a row of windows, the chunks under it and two bands of 2 rows of chunks more.
   A run that was stopped goes on from the rows its .u8 files hold: give it the same arguments. */
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "nt.h"
#include "nt_ink.h"

enum { MAXM = 8, BROWS = 2 };   /* a band: BROWS rows of chunks */
typedef struct {
    ink_profile p;
    ink_model *m;
    const char *prec;
    int64_t *ys, T;           /* the rows of windows' tops, their height */
    int ny, k, whole, views;  /* how many, the next one; how often a window is read (ink2d) */
    int logits;               /* the sums are of logits */
    float *num, *den, *map;   /* the sums of rows ys[k] .. + T, [T][W]; a call's map */
    uint8_t *ok, *okr;        /* ... the pixels valid in them */
    int64_t top, done;        /* the sums' first row; the next row to write */
    FILE *f;
    double s;
    int64_t tiles;
} mod;
static const char *url, *tmp = "/tmp";
static int http, conns = 64, rev, bin = 1;
static int64_t D, H, W, cy, cx, z0, nz, bh;   /* the volume, its chunks, the stored layers read [z0, z0 + nz), a band's rows */
static uint8_t **band;                        /* [nz][bh][W] in the stored order, null: not here */
static int64_t have, want, last;              /* the next band to fetch; fetch up to want; the end */
static int failed;
static double fetch_s;
static int64_t fetched;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;

[[noreturn]] static void die(const char *what, const char *arg)
{
    fprintf(stderr, "inksurf: %s%s%s\n", what, arg ? ": " : "", arg ? arg : "");
    exit(1);
}
static void *need(void *p)
{
    if (!p) die("out of memory", nullptr);
    return p;
}
static int plain(const char *s)   /* may stand between quotes on a shell's command line and in curl's config */
{
    for (; *s; s++)
        if (*s == '\'' || *s == '\\' || *s == '"' || (unsigned char)*s < 32) return 0;
    return 1;
}
static char *zarray(void)
{
    char cmd[1400];
    if (http) snprintf(cmd, sizeof cmd, "curl -sf --retry 5 '%s/.zarray'", url);
    else snprintf(cmd, sizeof cmd, "%s/.zarray", url);
    FILE *f = http ? popen(cmd, "r") : fopen(cmd, "r");
    char *s = need(calloc(1, 65536));
    if (f) fread(s, 1, 65535, f), http ? pclose(f) : fclose(f);
    if (!*s) die("no .zarray at", url);
    return s;
}
static void axes(const char *j, const char *key, int64_t *v)
{
    const char *s = strstr(j, key);
    if (!s || !(s = strchr(s, '['))) die(".zarray without", key);
    for (int i = 0; i < 3; i++) {
        char *e;
        v[i] = strtoll(++s, &e, 10);
        if (e == s) die(".zarray: not three axes", key);
        s = e + strspn(e, " \n\t\r");
        if (*s != (i < 2 ? ',' : ']')) die(".zarray: not three axes", key);
    }
}
static int has(const char *j, const char *key, const char *val)   /* "key": val */
{
    const char *s = strstr(j, key);
    if (!s) return 0;
    s += strlen(key), s += strspn(s, " \n\t\r:");
    return !strncmp(s, val, strlen(val));
}
static void put_chunk(uint8_t *dst, const uint8_t *c, int64_t i, int64_t j)   /* chunk (row i of the band, column j) */
{
    const int64_t w = W - j * cx < cx ? W - j * cx : cx;
    for (int64_t z = 0; z < nz; z++)
        for (int64_t y = 0; y < cy; y++) memcpy(dst + (z * bh + i * cy + y) * W + j * cx, c + (z * cy + y) * cx, (size_t)w);
}
static int read_at(const char *path, int64_t off, uint8_t *c, size_t n)
{
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    const int ok = !fseek(f, off, SEEK_SET) && fread(c, 1, n, f) == n;
    fclose(f);
    return ok ? 0 : -1;
}
/* band b's chunks into dst, absent ones 0; -1 when one could not be read */
static int fetch(int64_t b, uint8_t *dst)
{
    const int64_t nx = (W + cx - 1) / cx, nl = nz * cy * cx, off = z0 * cy * cx;
    const int n = (int)(BROWS * nx);
    uint8_t *c = need(malloc((size_t)nl)), *st = need(calloc((size_t)n, 1));   /* st: 1 done */
    char path[1400], cmd[1700];
    int left = 0;
    for (int q = 0; q < n; q++) {
        const int64_t y = b * BROWS + q / nx;
        if (y * cy >= H) { st[q] = 1; continue; }
        if (http) { left++; continue; }
        snprintf(path, sizeof path, "%s/0/%lld/%lld", url, (long long)y, (long long)(q % nx));
        if (access(path, F_OK) && errno == ENOENT) continue;
        if (read_at(path, off, c, (size_t)nl)) { fprintf(stderr, "inksurf: cannot read %s\n", path); left++; continue; }
        put_chunk(dst, c, q / nx, q % nx), fetched += nl;
    }
    for (int tries = 0; http && left && tries < 6; tries++) {
        if (tries) fprintf(stderr, "inksurf: rows %lld: %d chunks to fetch again\n", (long long)(b * bh), left), sleep(2u << tries);
        snprintf(path, sizeof path, "%s/list", tmp);
        FILE *l = fopen(path, "w");
        if (!l) die("cannot write", path);
        for (int q = 0; q < n; q++)
            if (!st[q])
                fprintf(l, "url = \"%s/0/%lld/%lld\"\noutput = \"%s/c%d\"\n", url, (long long)(b * BROWS + q / nx), (long long)(q % nx), tmp, q);
        if (fclose(l)) die("cannot write", path);
        snprintf(cmd, sizeof cmd, "curl -s -Z --parallel-max %d --retry 4 --connect-timeout 20 -m 600 -r %lld-%lld -w '%%{http_code} %%{filename_effective}\\n' -K '%s/list'",
                 conns, (long long)off, (long long)(off + nl - 1), tmp);
        FILE *p = popen(cmd, "r");
        if (!p) die("cannot run curl", nullptr);
        char ln[1500];
        while (fgets(ln, sizeof ln, p)) {
            const int code = atoi(ln);
            const char *s = strrchr(ln, '/');
            const int q = s && s[1] == 'c' ? atoi(s + 2) : -1;
            if (q < 0 || q >= n || st[q]) continue;
            snprintf(path, sizeof path, "%s/c%d", tmp, q);
            if (code == 404) st[q] = 1, left--;   /* (not stored: empty) */
            else if ((code == 206 || code == 200) && !read_at(path, code == 200 ? off : 0, c, (size_t)nl))
                put_chunk(dst, c, q / nx, q % nx), st[q] = 1, left--, fetched += nl;
            unlink(path);
        }
        pclose(p);
    }
    free(c), free(st);
    return left ? -1 : 0;
}
static void *fetcher(void *)
{
    pthread_mutex_lock(&mu);
    while (have < last && !failed) {
        if (have >= want) { pthread_cond_wait(&cv, &mu); continue; }
        const int64_t b = have;
        pthread_mutex_unlock(&mu);
        uint8_t *u = need(calloc((size_t)(nz * bh), (size_t)W));
        const double t = ink_now();
        const int bad = fetch(b, u);
        fetch_s += ink_now() - t;
        pthread_mutex_lock(&mu);
        band[b] = u, have = b + 1, failed = bad;
        pthread_cond_broadcast(&cv);
    }
    pthread_mutex_unlock(&mu);
    return nullptr;
}
/* rows [y, y + n) of the layers read, in the order asked for, from the bands (waits for them) */
static double rows(int64_t y, int64_t n, uint8_t *vol)
{
    const double t = ink_now();
    pthread_mutex_lock(&mu);
    const int64_t e = (y + n - 1) / bh + 1;
    if (want < e + 2) want = e + 2;   /* (and the next two while the nets run: a stride of 384 rows may enter two) */
    if (want > last) want = last;
    pthread_cond_broadcast(&cv);
    while (have < e && !failed) pthread_cond_wait(&cv, &mu);
    pthread_mutex_unlock(&mu);
    if (failed) die("chunks could not be read; run it again to go on from here", nullptr);
    const double w = ink_now() - t;
    for (int64_t z = 0; z < nz; z++)
        for (int64_t r = 0; r < n;) {
            const int64_t b = (y + r) / bh, i = (y + r) % bh, c = bh - i < n - r ? bh - i : n - r;
            if (bin == 1) memcpy(vol + (z * n + r) * W, band[b] + ((rev ? nz - 1 - z : z) * bh + i) * W, (size_t)(c * W));
            else if (z % bin == 0) {   /* the mean of the stored layers z .. z + bin - 1, rounded */
                uint8_t *o = vol + ((rev ? nz - bin - z : z) / bin * n + r) * W;
                for (int64_t x = 0; x < c * W; x++) {
                    int v = bin / 2;
                    for (int k = 0; k < bin; k++) v += band[b][((z + k) * bh + i) * W + x];
                    o[x] = (uint8_t)(v / bin);
                }
            }
            r += c;
        }
    return w;
}
/* the sums' rows before y are final: written, and the rest moved up */
static void flush(mod *q, int64_t y, int64_t y0, int64_t y1)
{
    static uint8_t *ln;
    if (!ln) ln = need(malloc((size_t)W));
    for (int64_t r = q->top; r < y && r < q->top + q->T; r++) {
        if (r < q->done || r < y0 || r >= y1) continue;
        const float *a = q->num + (r - q->top) * W, *b = q->den + (r - q->top) * W;
        const uint8_t *o = q->ok + (r - q->top) * W;
        for (int64_t x = 0; x < W; x++) {
            float p = o[x] && b[x] > 0 ? a[x] / b[x] : 0;
            if (q->logits && o[x] && b[x] > 0) p = 1 / (1 + expf(-p));
            ln[x] = p > 0 ? (uint8_t)(1 + lrintf(254 * fminf(p, 1))) : 0;
        }
        if (fwrite(ln, 1, (size_t)W, q->f) != (size_t)W) die("cannot write the map of", q->p.id);
        q->done = r + 1;
    }
    if (fflush(q->f)) die("cannot write the map of", q->p.id);
    const int64_t s = y - q->top < q->T ? y - q->top : q->T, keep = (q->T - s) * W;
    memmove(q->num, q->num + s * W, sizeof(float) * (size_t)keep), memset(q->num + keep, 0, sizeof(float) * (size_t)(s * W));
    memmove(q->den, q->den + s * W, sizeof(float) * (size_t)keep), memset(q->den + keep, 0, sizeof(float) * (size_t)(s * W));
    memmove(q->ok, q->ok + s * W, (size_t)keep), memset(q->ok + keep, 0, (size_t)(s * W));
    q->top = y;
}
int main(int argc, char **argv)
{
    static mod M[MAXM];
    const char *models = "models", *out = nullptr;
    int n = 0;
    int64_t y0 = 0, y1 = -1, sh[3], ch[3], half = 0, odd = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!strncmp(a, "--", 2) && !v) die("needs a value", a);
        if (!strcmp(a, "--models")) models = v, i++;
        else if (!strcmp(a, "--order")) {
            if (strcmp(v, "f") && strcmp(v, "r")) die("--order is f or r, not", v);
            rev = *v == 'r', i++;
        }
        else if (!strcmp(a, "--bin")) bin = atoi(v), i++;
        else if (!strcmp(a, "--tmp")) tmp = v, i++;
        else if (!strcmp(a, "--conns")) conns = atoi(v), i++;
        else if (!strcmp(a, "--rows")) {
            if (i + 2 >= argc) die("--rows needs two values", nullptr);
            y0 = atoll(v), y1 = atoll(argv[i + 2]), i += 2;
        }
        else if (!strncmp(a, "--", 2)) die("no such option", a);
        else if (!url) url = a;
        else if (!out) out = a;
        else {
            char *s = need(strdup(a)), *o = strchr(s, ',');
            const char *prec = nullptr;
            if (o) *o++ = 0;
            const ink_profile *p = ink_profile_find(s);
            if (!p) die("no such profile", s);
            if (n == MAXM) die("too many profiles", nullptr);
            mod *q = &M[n++];
            q->p = *p;
            if (p->fam == INK_STUDIO) q->p.batch = 16;
            for (o = o ? strtok(o, ",") : nullptr; o; o = strtok(nullptr, ",")) {
                if (!strncmp(o, "tile=", 5)) q->p.tile = atoi(o + 5);
                else if (!strncmp(o, "stride=", 7)) q->p.stride = atoi(o + 7);
                else if (!strncmp(o, "batch=", 6)) q->p.batch = atoi(o + 6);
                else if (!strncmp(o, "views=", 6)) q->views = atoi(o + 6);
                else if (!strncmp(o, "prec=", 5)) prec = o + 5;
                else die("no such setting", o);
            }
            if ((q->p.tile != p->tile || q->p.stride != p->stride) && p->fam != INK_CANONICAL && p->fam != INK_HECATE && p->fam != INK_DINO3D &&
                p->fam != INK_READER5 && p->fam != INK_INK2D)
                die("windows other than its own only for canonical_2um, hecate, dino3d, reader5 and ink2d, not", s);
            if (p->fam == INK_STUDIO && !strcmp(p->id, "studio@softloss-20261023")) nt_prec_net("studio");   /* (inksdk's --prec mixed) */
            if (q->p.tile < 32 || q->p.stride < 1 || q->p.stride > q->p.tile || q->p.batch < 1) die("bad windows for", s);
            q->prec = prec;
            q->whole = !ink_has_sums(p), q->logits = ink_has_sums(p) == 2;
        }
    }
    if (!n) die("URL|DIR OUT PROFILE.. (see the top of examples/inksurf.c)", nullptr);
    if (!plain(url) || !plain(tmp) || strlen(url) > 1000 || strlen(tmp) > 1000) die("quotes or control characters in, or too long", "the volume or --tmp");
    if (conns < 1 || bin < 1 || bin > 64) die("--conns: at least 1; --bin: 1 to 64", nullptr);
    for (int i = 0; i < n; i++) {
        mod *q = &M[i];
        const int synth = !strcmp(models, "none");
        char path[1024];
        snprintf(path, sizeof path, "%s/%s", models, q->p.ckpt);
        if (!(q->m = ink_model_open(&q->p, synth ? nullptr : path, q->p.batch))) die("cannot open", path);
        if (synth) ink_model_synth(q->m);
        if (q->prec) ink_model_prec(q->m, q->prec);
        if (q->views && ink_set_views(q->m, q->views)) die("views=1, 2, 4 or 8, for ink2d; not for", q->p.id);
    }
    http = !strncmp(url, "http://", 7) || !strncmp(url, "https://", 8);
    const char *j = zarray();
    axes(j, "\"shape\"", sh), axes(j, "\"chunks\"", ch);
    if (!has(j, "\"compressor\"", "null") || !has(j, "\"dtype\"", "\"|u1\"") || !has(j, "\"dimension_separator\"", "\"/\"") || !has(j, "\"order\"", "\"C\""))
        die("not raw uint8 chunks named z/y/x", url);
    D = sh[0], H = sh[1], W = sh[2], cy = ch[1], cx = ch[2], bh = BROWS * cy;
    if (ch[0] < D) die("chunks less deep than the volume", url);
    if (y1 < 0 || y1 > H) y1 = H;
    if (y0 < 0 || y0 >= y1) die("no such rows", nullptr);
    /* the layers read: the middle ones, with the middle D / 2 where the models look for it */
    for (int i = 0; i < n; i++) {
        const int64_t d = M[i].p.depth;
        if (d * bin > D) die("more layers than the volume has, needed by", M[i].p.id);
        if (d / 2 > half) half = d / 2;
        if (d - d / 2 > odd) odd = d - d / 2;
    }
    nz = half + odd;
    if (nz / 2 != half) nz = 2 * half + 1;
    z0 = D / 2 - half * bin - bin / 2, nz *= bin;
    if (z0 < 0 || z0 + nz > D) die("the volume is too shallow", nullptr);
    if (rev) z0 = D - z0 - nz;
    mkdir(out, 0777), mkdir(tmp, 0777);
    int64_t first = H, end = 0, volrows = 0;
    for (int i = 0; i < n; i++) {
        mod *q = &M[i];
        q->T = q->whole ? y1 - y0 : q->p.tile;
        if (H < q->T || W < q->p.tile) die("the volume is smaller than a window of", q->p.id);
        char path[1024];
        snprintf(path, sizeof path, "%s/%s.u8", out, q->p.id);
        struct stat sb;
        q->done = y0 + (stat(path, &sb) ? 0 : sb.st_size / W);
        if (q->whole && q->done < y1) q->done = y0;
        if (!(q->f = fopen(path, "ab")) || ftruncate(fileno(q->f), (q->done - y0) * W)) die("cannot write", path);
        /* the rows of windows of the whole volume that cover rows [done, y1) */
        q->ys = need(malloc(sizeof(int64_t) * (size_t)(H / q->p.stride + 3)));
        if (q->whole) q->ys[q->ny++] = y0;
        else
            for (int64_t s = 0;; s += q->p.stride) {
                const int64_t t = s < H - q->T ? s : H - q->T;
                if (t + q->T > q->done && t < y1) q->ys[q->ny++] = t;
                if (t == H - q->T) break;
            }
        if (q->done >= y1) q->ny = 0;
        if (!q->ny) continue;
        const size_t px = (size_t)(q->T * W);
        q->top = q->ys[0];
        q->num = need(calloc(px, sizeof(float))), q->den = need(calloc(px, sizeof(float))), q->map = need(malloc(px * sizeof(float)));
        q->ok = need(calloc(px, 1)), q->okr = need(malloc(px));
        if (q->ys[0] < first) first = q->ys[0];
        if (q->ys[q->ny - 1] + q->T > end) end = q->ys[q->ny - 1] + q->T;
        if (q->T > volrows) volrows = q->T;
    }
    printf("volume [%lld][%lld][%lld], stored layers %lld..%lld%s, rows %lld..%lld\n", (long long)D, (long long)H, (long long)W, (long long)z0,
           (long long)(z0 + nz - 1), rev ? " reversed" : "", (long long)y0, (long long)(y1 - 1));
    if (!volrows) { printf("nothing left to do\n"); return 0; }
    band = need(calloc((size_t)((H + bh - 1) / bh + 1), sizeof *band));
    have = want = first / bh, last = (end + bh - 1) / bh;
    uint8_t *vol = need(malloc((size_t)(nz / bin * volrows * W)));
    pthread_t th;
    if (pthread_create(&th, nullptr, fetcher, nullptr)) die("no thread", nullptr);
    double wait = 0;
    const double t0 = ink_now();
    int64_t gone = first / bh;
    for (;;) {
        mod *q = nullptr;   /* the model furthest behind */
        for (int i = 0; i < n; i++)
            if (M[i].k < M[i].ny && (!q || M[i].ys[M[i].k] < q->ys[q->k])) q = &M[i];
        if (!q) break;
        const int64_t y = q->ys[q->k];
        for (; gone < y / bh; gone++) free(band[gone]), band[gone] = nullptr;
        flush(q, y, y0, y1);
        wait += rows(y, q->T, vol);
        const double t = ink_now();
        if (!q->whole) ink_set_sums(q->num, q->den);
        const int64_t k = ink_infer(q->m, vol, nz / bin, q->T, W, INK_FORWARD, q->map, nullptr, q->okr);
        ink_set_sums(nullptr, nullptr);
        if (k < 0) die("failed", q->p.id);
        for (int64_t i = 0; i < q->T * W; i++) q->ok[i] |= q->okr[i];
        if (q->whole) for (int64_t i = 0; i < q->T * W; i++) q->num[i] = q->map[i], q->den[i] = 1;
        q->tiles += k, q->s += ink_now() - t;
        if (++q->k == q->ny) flush(q, y + q->T, y0, y1);
        printf("%s rows %lld..%lld: %lld windows; %.0f s, %.0f s of them waiting for data\n", q->p.id, (long long)y, (long long)(y + q->T - 1), (long long)k,
               ink_now() - t0, wait);
        fflush(stdout);
    }
    pthread_join(th, nullptr);
    for (int i = 0; i < n; i++) {
        if (fclose(M[i].f)) die("cannot write the map of", M[i].p.id);
        printf("%s: %lld windows, %.1f s; %s/%s.u8 [%lld][%lld]\n", M[i].p.id, (long long)M[i].tiles, M[i].s, out, M[i].p.id, (long long)(y1 - y0), (long long)W);
    }
    printf("all %.1f s, %.1f s of them waiting for data; %.2f GB read in %.1f s\n", ink_now() - t0, wait, (double)fetched / 1e9, fetch_s);
    return 0;
}
