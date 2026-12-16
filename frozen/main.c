/* The main of a frozen program: `run` (one step of program 0), `train` (steps with the optimiser's scalars) and `volume` (the tiling
   nt_infer_volume planned, over zarr volumes). Usage in nt_data.h (nt_freeze_write). */
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <time.h>
#include "nt_data.h"
#include "rt.h"

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct { const char *name, *file; } nf;
static nf ins[64], outs[64];
static int nins, nouts;
static const char *ckpt, *save_to, *out_dir, *raw_out;
static int steps = 1, gauss = -1;
static double lr = -1, overlap = -1;

static int usage(void)
{
    fprintf(stderr,
            "usage: prog run [--ckpt f] [--in name=file.bin] [--out name=file.f32]\n"
            "       prog train [--ckpt f] [--steps n] [--lr x] [--in name=file.bin] [--save f]\n"
            "       prog volume [--ckpt f] [--overlap x] [--gauss] (--out dir | --raw file) zarr...\n");
    return 2;
}

/* ---- run, train ---- */
static void *input_data(const fz_slot *q, int i, int64_t step, void **own)
{
    static float sc[64];
    (void)step;
    const char *file = nullptr;
    for (int j = 0; j < nins; j++)
        if (!strcmp(ins[j].name, q->name)) file = ins[j].file;
    if (!file && q->dflt) file = fz_path(q->dflt);
    if (!file) nwc_fail("input '%s': no file (--in %s=file)", q->name, q->name);
    size_t n;
    void *d = fz_read_file(file, &n);
    if (!d) nwc_fail("cannot read %s", file);
    if (n != q->bytes) nwc_fail("%s: %zu bytes, input '%s' takes %zu", file, n, q->name, q->bytes);
    (void)sc, (void)i;
    *own = d;
    return d;
}

static int run_train(int train)
{
    const fz_prog *P = &fz_progs[0];
    fz_state *S = fz_open(0);
    void *data[64], *own[64];
    float *out[64];
    int nout = 0;
    for (int i = 0; i < P->ninput; i++) {
        const fz_slot *q = &P->slot[P->input_slot[i]];
        if (train && !strncmp(q->name, "opt.", 4)) data[i] = nullptr, own[i] = nullptr;
        else data[i] = input_data(q, i, 0, &own[i]);
    }
    for (int i = 0; i < P->nroot; i++)
        if (P->root[i].kind == 0) out[nout++] = malloc((size_t)(P->root[i].numel ? P->root[i].numel : 1) * 4);
    const double t0 = now();
    double t1 = t0;   /* (after the first step: its module load and graph capture apart) */
    for (int s = 0; s < steps; s++) {
        float sc[5][1];
        if (train) {
            const int64_t t = fz_meta.t + 1;
            const double c1 = 1.0 / (1.0 - pow(fz_meta.beta1, (double)t)), c2 = 1.0 / (1.0 - pow(fz_meta.beta2, (double)t));
            for (int i = 0; i < P->ninput; i++) {
                const char *nm = P->slot[P->input_slot[i]].name;
                if (strncmp(nm, "opt.", 4)) continue;
                const uint64_t hs = (0x737273ull ^ (uint64_t)t) * 0x9e3779b97f4a7c15ull;   /* (opt.srs: bf16 masters' shift, any uniform) */
                const double v = !strcmp(nm, "opt.lr") ? fz_meta.lr : !strcmp(nm, "opt.adam_lr") ? fz_meta.adam_lr : !strcmp(nm, "opt.c1") ? c1
                               : !strcmp(nm, "opt.srs") ? (double)(hs >> 40) * 0x1p-24 : c2;
                const int k = !strcmp(nm, "opt.lr") ? 0 : !strcmp(nm, "opt.adam_lr") ? 1 : !strcmp(nm, "opt.c1") ? 2 : !strcmp(nm, "opt.srs") ? 4 : 3;
                sc[k][0] = (float)v, data[i] = sc[k];
            }
        }
        if (fz_step(S, (const void *const *)data, out)) return 1;
        if (!s) t1 = now();
        if (train) fz_meta.t++;
        if (train || s == steps - 1)
            for (int i = 0, j = 0; i < P->nroot; i++) {
                const fz_root *r = &P->root[i];
                if (r->kind) continue;
                double sum = 0;
                for (int64_t e = 0; e < r->numel; e++) sum += out[j][e];
                if (r->numel == 1) printf("step %d %s %.9g\n", s, r->name, out[j][0]);
                else printf("step %d %s numel %lld sum %.9g\n", s, r->name, (long long)r->numel, sum);
                j++;
            }
    }
    const double dt = now() - t0;
    for (int i = 0, j = 0; i < P->nroot; i++)
        if (!P->root[i].kind) {
            for (int k = 0; k < nouts; k++)
                if (!strcmp(outs[k].name, P->root[i].name)) {
                    FILE *f = fopen(outs[k].file, "wb");
                    if (!f || fwrite(out[j], 4, (size_t)P->root[i].numel, f) != (size_t)P->root[i].numel) nwc_fail("cannot write %s", outs[k].file);
                    fclose(f);
                }
            j++;
        }
    if (steps > 1) fprintf(stderr, "frozen: %d steps, the first %.1f ms, then %.3f ms a step\n", steps, (t1 - t0) * 1e3, (t0 + dt - t1) / (steps - 1) * 1e3);
    else fprintf(stderr, "frozen: 1 step, %.3f ms\n", dt * 1e3);
    if (save_to && fz_save(save_to)) nwc_fail("cannot write %s", save_to);
    return 0;
}

/* ---- volume: nt_infer_volume's tiling (src/tile.c) ---- */
static int64_t origins(int64_t V, int64_t T, int64_t S, int64_t *org)
{
    int64_t n = 0;
    if (T >= V) return org[n++] = 0, n;
    for (int64_t o = 0;; o += S) {
        if (o + T >= V) {
            org[n++] = V - T;
            break;
        }
        org[n++] = o;
    }
    return n;
}

typedef struct {
    nt_arr **arr;
    int cin;
    int64_t T[3], (*crop)[3], ntile;
    float *buf[2];
    int64_t ready[2], next;
    int stop, err;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} reader;
static void *reader_main(void *arg)
{
    reader *R = arg;
    const int64_t TV = R->T[0] * R->T[1] * R->T[2];
    pthread_mutex_lock(&R->mu);
    while (!R->stop && R->next < R->ntile) {
        const int b = (int)(R->next & 1);
        if (R->ready[b] >= 0) {
            pthread_cond_wait(&R->cv, &R->mu);
            continue;
        }
        const int64_t k = R->next++;
        pthread_mutex_unlock(&R->mu);
        for (int c = 0; c < R->cin; c++) {
            const int64_t crop[6] = {R->crop[k][0], R->crop[k][1], R->crop[k][2], R->T[0], R->T[1], R->T[2]};
            if (nt_arr_read(R->arr[c], crop, NT_D_F32, R->buf[b] + c * TV)) R->err = 1;
        }
        pthread_mutex_lock(&R->mu);
        R->ready[b] = k;
        pthread_cond_broadcast(&R->cv);
    }
    pthread_mutex_unlock(&R->mu);
    return nullptr;
}

typedef struct {
    const float *y;
    float *acc, *wsum;
    const float *w[3];
    int64_t Tq[3], vlo[3], vhi[3], go[3], Vq[3];
    int cout;
} accjob;
static void acc_slice(void *ctx, int64_t z0, int64_t z1)
{
    const accjob *j = ctx;
    const int64_t TV = j->Tq[0] * j->Tq[1] * j->Tq[2], VV = j->Vq[0] * j->Vq[1] * j->Vq[2];
    for (int64_t z = j->vlo[0] + z0; z < j->vlo[0] + z1; z++)
        for (int64_t y = j->vlo[1]; y <= j->vhi[1]; y++) {
            const float wzy = j->w[0][z] * j->w[1][y];
            const int64_t g = ((j->go[0] + z) * j->Vq[1] + j->go[1] + y) * j->Vq[2] + j->go[2], t = (z * j->Tq[1] + y) * j->Tq[2];
            for (int64_t x = j->vlo[2]; x <= j->vhi[2]; x++) {
                const float w = wzy * j->w[2][x];
                j->wsum[g + x] += w;
                for (int c = 0; c < j->cout; c++) j->acc[c * VV + g + x] += w * j->y[c * TV + t + x];
            }
        }
}

static int write_zarr(const char *dir, const int64_t shape[3], const int64_t chunk[3], const float *data)
{
    if (mkdir(dir, 0755) && errno != EEXIST) return -1;
    char path[1200];
    snprintf(path, sizeof path, "%s/.zarray", dir);
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    fprintf(f, "{\"zarr_format\": 2, \"shape\": [%lld, %lld, %lld], \"chunks\": [%lld, %lld, %lld], \"dtype\": \"<f4\", \"compressor\": null, "
               "\"fill_value\": 0, \"order\": \"C\", \"filters\": null}\n",
            (long long)shape[0], (long long)shape[1], (long long)shape[2], (long long)chunk[0], (long long)chunk[1], (long long)chunk[2]);
    fclose(f);
    float *cb = malloc((size_t)(chunk[0] * chunk[1] * chunk[2]) * sizeof *cb);
    for (int64_t cz = 0; cz * chunk[0] < shape[0]; cz++)
        for (int64_t cy = 0; cy * chunk[1] < shape[1]; cy++)
            for (int64_t cx = 0; cx * chunk[2] < shape[2]; cx++) {
                for (int64_t z = 0; z < chunk[0]; z++)
                    for (int64_t y = 0; y < chunk[1]; y++)
                        for (int64_t x = 0; x < chunk[2]; x++) {
                            const int64_t gz = cz * chunk[0] + z, gy = cy * chunk[1] + y, gx = cx * chunk[2] + x;
                            cb[(z * chunk[1] + y) * chunk[2] + x] =
                                gz < shape[0] && gy < shape[1] && gx < shape[2] ? data[(gz * shape[1] + gy) * shape[2] + gx] : 0.0f;
                        }
                snprintf(path, sizeof path, "%s/%lld.%lld.%lld", dir, (long long)cz, (long long)cy, (long long)cx);
                if (!(f = fopen(path, "wb"))) return free(cb), -1;
                fwrite(cb, sizeof *cb, (size_t)(chunk[0] * chunk[1] * chunk[2]), f);
                fclose(f);
            }
    free(cb);
    return 0;
}

static int volume(int nin, char **zin)
{
    const fz_volplan *V = fz_volume;
    if (!V) nwc_fail("this program was frozen without a volume plan (nt_freeze_opts.volume)");
    if (nin != V->cin) nwc_fail("%d input volumes given, the net takes %d channels", nin, V->cin);
    const fz_prog *P = &fz_progs[0];
    /* the tile program's input 0 is the tile; the others are constants the net made (interpolation matrices, index tables): captured */
    void *cdata[64], *own[64];
    if (P->ninput < 1 || P->ninput > 64) nwc_fail("the tile program has %d inputs", P->ninput);
    for (int i = 1; i < P->ninput; i++) cdata[i] = input_data(&P->slot[P->input_slot[i]], i, 0, &own[i]);
    nt_arr *arr[16];
    int64_t shape[3] = {0, 0, 0};
    for (int c = 0; c < nin; c++) {
        if (!(arr[c] = nt_arr_open(zin[c]))) nwc_fail("%s: %s", zin[c], nt_data_error());
        int64_t s[3];
        nt_arr_shape(arr[c], s);
        if (!c) memcpy(shape, s, sizeof s);
        else if (memcmp(s, shape, sizeof s)) nwc_fail("input volumes of different shapes");
    }
    const double ov = overlap >= 0 ? overlap : V->overlap;
    const int gs = gauss >= 0 ? gauss : V->gauss;
    int64_t Vp[3], Vq[3], Tq[3], oshape[3], no[3], *org[3];
    for (int a = 0; a < 3; a++) {
        const int64_t A = V->align[a];
        Vp[a] = (shape[a] + A - 1) / A * A;
        Vq[a] = Vp[a] * V->num[a] / V->den[a];
        oshape[a] = shape[a] * V->num[a] / V->den[a];
        Tq[a] = V->T[a] * V->num[a] / V->den[a];
        if (Vp[a] < V->T[a]) nwc_fail("axis %d: the volume (%lld, padded %lld) is smaller than the frozen tile (%lld): freeze for a smaller tile", a, (long long)shape[a], (long long)Vp[a], (long long)V->T[a]);
        int64_t S = (int64_t)((double)(V->vhi[a] - V->vlo[a] + 1) * (1 - ov)) * V->den[a] / V->num[a] / V->align[a] * V->align[a];
        if (S < V->align[a]) S = V->align[a];
        org[a] = malloc((size_t)(Vp[a] / V->align[a] + 2) * sizeof *org[a]);
        no[a] = origins(Vp[a], V->T[a], S, org[a]);
    }
    const int64_t ntiles = no[0] * no[1] * no[2], TV = V->T[0] * V->T[1] * V->T[2], TQ = Tq[0] * Tq[1] * Tq[2], VV = Vq[0] * Vq[1] * Vq[2];
    float *w[3];
    for (int a = 0; a < 3; a++) {
        w[a] = malloc((size_t)Tq[a] * sizeof *w[a]);
        const double sg = (V->sigma > 0 ? V->sigma : 0.125) * (double)Tq[a], cc = (Tq[a] - 1) / 2.0;
        for (int64_t j = 0; j < Tq[a]; j++) w[a][j] = gs ? (float)fmax(exp(-(j - cc) * (j - cc) / (2 * sg * sg)), 1e-4) : 1.0f;
    }
    float *acc = calloc((size_t)(VV * V->cout), sizeof *acc), *wsum = calloc((size_t)VV, sizeof *wsum), *ybuf = malloc((size_t)(TQ * V->cout) * sizeof *ybuf);
    if (!acc || !wsum || !ybuf) nwc_fail("out of host memory");
    reader R = {.arr = arr, .cin = nin, .ntile = ntiles, .ready = {-1, -1}};
    memcpy(R.T, V->T, sizeof R.T);
    R.crop = malloc((size_t)ntiles * sizeof *R.crop);
    for (int64_t k = 0, i = 0; i < no[0]; i++)
        for (int64_t j = 0; j < no[1]; j++)
            for (int64_t l = 0; l < no[2]; l++, k++) R.crop[k][0] = org[0][i], R.crop[k][1] = org[1][j], R.crop[k][2] = org[2][l];
    R.buf[0] = malloc((size_t)(TV * nin) * 4), R.buf[1] = malloc((size_t)(TV * nin) * 4);
    pthread_mutex_init(&R.mu, nullptr), pthread_cond_init(&R.cv, nullptr);
    pthread_t th;
    pthread_create(&th, nullptr, reader_main, &R);
    fz_state *S = fz_open(0);
    const double t0 = now();
    double t1 = t0;
    for (int64_t k = 0; k < ntiles; k++) {
        const int b = (int)(k & 1);
        pthread_mutex_lock(&R.mu);
        while (R.ready[b] != k) pthread_cond_wait(&R.cv, &R.mu);
        pthread_mutex_unlock(&R.mu);
        cdata[0] = R.buf[b];
        float *o1[1] = {ybuf};
        fz_step(S, (const void *const *)cdata, o1);   /* (the input is uploaded before it returns: the buffer is free again) */
        pthread_mutex_lock(&R.mu);
        R.ready[b] = -1;
        pthread_cond_broadcast(&R.cv);
        pthread_mutex_unlock(&R.mu);
        accjob J = {.y = ybuf, .acc = acc, .wsum = wsum, .cout = V->cout};
        for (int a = 0; a < 3; a++) {
            const int64_t og = R.crop[k][a];
            J.w[a] = w[a], J.Tq[a] = Tq[a], J.Vq[a] = Vq[a], J.go[a] = og * V->num[a] / V->den[a];
            J.vlo[a] = og == 0 ? 0 : V->vlo[a];
            J.vhi[a] = og + V->T[a] >= Vp[a] ? Tq[a] - 1 : V->vhi[a];
        }
        nwc_pfor(J.vhi[0] - J.vlo[0] + 1, 1, acc_slice, &J);
        if (k == 0) t1 = now();
    }
    pthread_join(th, nullptr);
    if (R.err) nwc_fail("reading the input: %s", nt_data_error());
    const double t2 = now();
    const int64_t OV = oshape[0] * oshape[1] * oshape[2];
    float *out = malloc((size_t)(OV * V->cout) * sizeof *out);
    for (int c = 0; c < V->cout; c++)
        for (int64_t z = 0; z < oshape[0]; z++)
            for (int64_t y = 0; y < oshape[1]; y++)
                for (int64_t x = 0; x < oshape[2]; x++) {
                    const int64_t g = (z * Vq[1] + y) * Vq[2] + x;
                    out[((c * oshape[0] + z) * oshape[1] + y) * oshape[2] + x] = wsum[g] > 0 ? acc[c * VV + g] / wsum[g] : NAN;
                }
    if (out_dir) {
        mkdir(out_dir, 0755);
        for (int c = 0; c < V->cout; c++) {
            char p[1100];
            snprintf(p, sizeof p, "%s/%d", out_dir, c);
            if (write_zarr(p, oshape, (int64_t[]){64, 64, 64}, out + c * OV)) nwc_fail("cannot write %s", p);
        }
    }
    if (raw_out) {
        FILE *f = fopen(raw_out, "wb");
        if (!f || fwrite(out, 4, (size_t)(OV * V->cout), f) != (size_t)(OV * V->cout)) nwc_fail("cannot write %s", raw_out);
        fclose(f);
    }
    const double vox = (double)shape[0] * (double)shape[1] * (double)shape[2];
    fprintf(stderr, "frozen: %lld tiles of %lldx%lldx%lld: first %.2f s, the rest %.2f s (%.3g voxels/s)\n", (long long)ntiles, (long long)V->T[0],
            (long long)V->T[1], (long long)V->T[2], t1 - t0, t2 - t1, ntiles > 1 ? vox * (double)(ntiles - 1) / (double)ntiles / (t2 - t1) : vox / (t1 - t0));
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 2) return usage();
    const char *mode = argv[1];
    char *pos[64];
    int npos = 0;
    fz_meta.t = fz_optim.t, fz_meta.lr = fz_optim.lr, fz_meta.adam_lr = fz_optim.adam_lr, fz_meta.beta1 = fz_optim.beta1, fz_meta.beta2 = fz_optim.beta2;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--ckpt") && i + 1 < argc) ckpt = argv[++i];
        else if (!strcmp(a, "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(a, "--lr") && i + 1 < argc) lr = atof(argv[++i]);
        else if (!strcmp(a, "--overlap") && i + 1 < argc) overlap = atof(argv[++i]);
        else if (!strcmp(a, "--save") && i + 1 < argc) save_to = argv[++i];
        else if (!strcmp(a, "--gauss")) gauss = 1;
        else if (!strcmp(a, "--raw") && i + 1 < argc) raw_out = argv[++i];
        else if ((!strcmp(a, "--in") || !strcmp(a, "--out")) && i + 1 < argc) {
            char *v = argv[++i], *eq = strchr(v, '=');
            const int isin = !strcmp(a, "--in");
            if (!strcmp(mode, "volume") && !isin) out_dir = v;
            else if (!eq) return usage();
            else {
                *eq = 0;
                if (isin && nins < 64) ins[nins++] = (nf){v, eq + 1};
                else if (!isin && nouts < 64) outs[nouts++] = (nf){v, eq + 1};
            }
        } else if (a[0] == '-' && a[1] == '-') return usage();
        else if (npos < 64) pos[npos++] = argv[i];
    }
    if (!fz_nprogs) nwc_fail("no programs");
    const char *ck = ckpt ? ckpt : fz_path("params.nwc");
    if (ckpt || !access(ck, 0)) {
        if (fz_load(ck)) return 1;
    }
    if (lr >= 0) fz_meta.lr = lr;
    if (!strcmp(mode, "run")) return run_train(0);
    if (!strcmp(mode, "train")) return run_train(1);
    if (!strcmp(mode, "volume")) return npos ? volume(npos, pos) : usage();
    return usage();
}
