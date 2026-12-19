/* cmp8 REF.zarr TEST.zarr: u8 error of TEST vs REF (zarr v2, blosc, any chunking, "/" separator; a missing chunk is fill 0): RMS and
   % within +-1 over the processed voxels (either nonzero) and over all, the max |error|, the mean error. (cmp8.py's numbers, no python) */
#include <blosc.h>
#include <ftw.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
static const char *R, *T;
static size_t RL, TL;
static long long n, na, w1, mx;
static double s2, se;
static unsigned char *rd(const char *p, size_t *len)
{
    FILE *f = fopen(p, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *c = malloc((size_t)z); if (fread(c, 1, (size_t)z, f) != (size_t)z) { fclose(f); free(c); return nullptr; }
    fclose(f);
    size_t nb = 0, cb = 0, bs = 0; blosc_cbuffer_sizes(c, &nb, &cb, &bs);
    unsigned char *o = malloc(nb); if (blosc_decompress(c, o, nb) < 0) { free(c); free(o); return nullptr; }
    free(c); *len = nb; return o;
}
static void one(const char *rel)
{
    char a[4096], b[4096]; size_t la = 0, lb = 0;
    snprintf(a, sizeof a, "%s/%s", R, rel); snprintf(b, sizeof b, "%s/%s", T, rel);
    unsigned char *x = rd(a, &la), *y = rd(b, &lb);
    size_t m = la > lb ? la : lb;
    if (!m) return;
    for (size_t i = 0; i < m; i++) {
        int u = x && i < la ? x[i] : 0, v = y && i < lb ? y[i] : 0, d = v - u;
        na++; se += d;
        if (abs(d) > mx) mx = abs(d);
        if (u || v) { n++; s2 += (double)d * d; if (abs(d) <= 1) w1++; }
        else w1 += 0;
    }
    free(x); free(y);
}
static int seen(const char *rel)   /* chunks of TEST already done from REF's walk */
{
    char a[4096]; struct stat st;
    snprintf(a, sizeof a, "%s/%s", R, rel);
    return stat(a, &st) == 0;
}
static int wr(const char *p, const struct stat *s, int fl, struct FTW *f) { (void)s; (void)f; if (fl == FTW_F && strstr(p, "/.z") == nullptr) one(p + RL + 1); return 0; }
static int wt(const char *p, const struct stat *s, int fl, struct FTW *f) { (void)s; (void)f; if (fl == FTW_F && strstr(p, "/.z") == nullptr && !seen(p + TL + 1)) one(p + TL + 1); return 0; }
int main(int argc, char **argv)
{
    if (argc != 3) return fprintf(stderr, "usage: cmp8 REF.zarr TEST.zarr\n"), 2;
    R = argv[1]; T = argv[2]; RL = strlen(R); TL = strlen(T); blosc_init();
    nftw(R, wr, 32, FTW_PHYS); nftw(T, wt, 32, FTW_PHYS);
    long long w1all = w1 + (na - n);
    printf("cmp8: processed %lld of %lld voxels: RMS %.3f levels, within +-1 %.2f %%, max %lld; all voxels: RMS %.3f, within +-1 %.2f %%; mean err %+.4f\n",
           n, na, sqrt(s2 / (n ? n : 1)), 100.0 * w1 / (n ? n : 1), mx, sqrt(s2 / (na ? na : 1)), 100.0 * w1all / (na ? na : 1), se / (na ? na : 1));
    return 0;
}
