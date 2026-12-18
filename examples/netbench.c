/* netbench: the Vesuvius net ports (examples/nets) against the GPU's roofline.
   build/examples/netbench [-s steps] [-m train|infer|both] [net[:patch] ...]   (default: every net, both modes)
   Per net and mode it runs build/examples/nets/<net> twice: plain (step time: min and median of `steps` after the net's
   warm-up, which compiles, tunes and searches) and with NWC_PROFILE=1 (each kernel's device time, DRAM bytes, multiply-adds
   and roofline floor = max(bytes / bandwidth, MACs / tensor rate)); a step's floor is the larger of its kernels' floors and
   its host transfers at the link's rate (NETBENCH_PCIE_GBS, 28). It prints markdown: a summary row per net and mode
   (step time, the kernels' time, the sum of their floors, step / floor) and per net the 10 kernels losing the most time
   against their floor. The environment passes through (NWC_BACKEND=gpu, NWC_GEMM=bf16, NWC_CACHE, ...). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct { double ms, floor, mb, gmac, lost; int k; char bound[4], what[96]; } kline;
typedef struct {
    char net[64], mode[8], in[64], real[64], params[16];
    double smin, smed, kms, fms, kfms, gmac, mb, arena, hmb, hms;
    int nk, ok;
    kline top[10];
} result;

static char dir[1024], tmp[1100];

static int run(const char *cmd)
{
    const int r = system(cmd);
    return r;
}
static char *slurp(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) return nullptr;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    s[fread(s, 1, (size_t)n, f)] = 0;
    fclose(f);
    return s;
}
static int bylost(const void *a, const void *b)
{
    const double x = ((const kline *)a)->lost, y = ((const kline *)b)->lost;
    return x < y ? 1 : x > y ? -1 : 0;
}

static void bench(const char *spec, const char *mode, int steps, result *r)
{
    char net[64], patch[32] = "";
    snprintf(net, sizeof net, "%s", spec);
    char *c = strchr(net, ':');
    if (c) *c = 0, snprintf(patch, sizeof patch, "%s", c + 1);
    memset(r, 0, sizeof *r);
    snprintf(r->net, sizeof r->net, "%s", net), snprintf(r->mode, sizeof r->mode, "%s", mode);
    char cmd[4096], out[1200], err[1200];
    snprintf(out, sizeof out, "%s/%s-%s.out", tmp, net, mode), snprintf(err, sizeof err, "%s/%s-%s.err", tmp, net, mode);
    const char *to = getenv("NETBENCH_TIMEOUT") ? getenv("NETBENCH_TIMEOUT") : "2400";   /* seconds a run may take */
    snprintf(cmd, sizeof cmd, "timeout %s %s/nets/%s %s %d %s > %s 2> %s", to, dir, net, mode, steps, patch[0] ? patch : "", out, err);
    if (run(cmd)) {
        fprintf(stderr, "netbench: %s %s failed (see %s)\n", net, mode, err);
        return;
    }
    char *s = slurp(out), *p = s ? strstr(s, "net ") : nullptr;
    if (!p) return;
    /* net <name> mode <m> in <shape> real <real...> params <p>M step_ms <min> <med> */
    char *q = strstr(p, " in "), *re = strstr(p, " real "), *pa = strstr(p, " params "), *st = strstr(p, " step_ms ");
    if (!q || !re || !pa || !st) return;
    snprintf(r->in, sizeof r->in, "%.*s", (int)(re - q - 4), q + 4);
    snprintf(r->real, sizeof r->real, "%.*s", (int)(pa - re - 6), re + 6);
    sscanf(pa + 8, "%15s", r->params);
    sscanf(st + 9, "%lf %lf", &r->smin, &r->smed);
    char *hm = strstr(p, " host_mb ");
    if (hm) r->hmb = atof(hm + 9);
    free(s);
    s = slurp(err);   /* NWC_PLAN_VERBOSE=1 (set here): the step's device arena (the last program's) */
    for (char *a = s; a && (a = strstr(a, "nwc plan: ")); a++) {
        char *m = strstr(a, " arena ");
        if (m) r->arena = atof(m + 7);
    }
    free(s);
    snprintf(err, sizeof err, "%s/%s-%s.prof", tmp, net, mode);
    snprintf(cmd, sizeof cmd, "NWC_PROFILE=1 NWC_PROFILE_TOP=1000000 timeout %s %s/nets/%s %s 3 %s > /dev/null 2> %s", to, dir, net, mode,
             patch[0] ? patch : "", err);
    if (run(cmd)) {
        fprintf(stderr, "netbench: %s %s (profile) failed (see %s)\n", net, mode, err);
        return;
    }
    s = slurp(err);
    kline *ks = nullptr;
    int nk = 0, cap = 0;
    for (char *line = s ? strtok(s, "\n") : nullptr; line; line = strtok(nullptr, "\n")) {
        kline k = {0};
        double pct;
        if (sscanf(line, " %lf%% %lf ms/run k%d", &pct, &k.ms, &k.k) != 3) continue;
        char *w = strstr(line, "ms/run  k"), *mb = strstr(line, " MB "), *fl = strstr(line, " floor ");
        if (!w || !mb || !fl) continue;
        w = strchr(w + 8, ' ');
        while (*w == ' ') w++;
        char *e = mb;
        while (e > w && e[-1] != ' ') e--;   /* back over the MB number */
        while (e > w && e[-1] == ' ') e--;
        snprintf(k.what, sizeof k.what, "%.*s", (int)(e - w), w);
        sscanf(e, " %lf MB %lf GMAC", &k.mb, &k.gmac);
        sscanf(fl, " floor %lf ms (%3[a-z])", &k.floor, k.bound);
        k.lost = k.ms - k.floor;
        if (nk == cap) ks = realloc(ks, (size_t)(cap = cap ? 2 * cap : 256) * sizeof *ks);
        ks[nk++] = k;
        r->kms += k.ms, r->fms += k.floor, r->gmac += k.gmac, r->mb += k.mb;
    }
    r->nk = nk;
    qsort(ks, (size_t)nk, sizeof *ks, bylost);
    for (int i = 0; i < nk && i < 10; i++) r->top[i] = ks[i];
    free(ks), free(s);
    r->ok = nk > 0;
    /* the host link: a step's input up and output down (or target up) can be no faster than PCIe, NETBENCH_PCIE_GBS (default
       28: measured on a 5060 Ti, PCIe 5.0 x8 - ssl_heads at 32^3 downloads 1.07 GB in 38.3 ms). The floor is the larger of
       the kernels' floors and that (they may overlap: the download is pipelined with the step's last kernels) - else an output-bound step (ssl_heads' 8.6 GB of logits) reads
       as a slow kernel set */
    const double pcie = getenv("NETBENCH_PCIE_GBS") ? atof(getenv("NETBENCH_PCIE_GBS")) : 28.0;
    r->hms = r->hmb / pcie;   /* MB / (GB/s) = ms */
    r->kfms = r->fms;         /* (the kernels' own floor: "kernels x" is against it) */
    if (r->hms > r->fms) r->fms = r->hms;
}

int main(int argc, char **argv)
{
    int steps = 10, i = 1;
    const char *modes = "both";
    for (; i < argc && argv[i][0] == '-'; i += 2) {
        if (i + 1 >= argc) break;
        if (!strcmp(argv[i], "-s")) steps = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "-m")) modes = argv[i + 1];
    }
    snprintf(dir, sizeof dir, "%s", argv[0]);
    char *sl = strrchr(dir, '/');
    if (sl) *sl = 0;
    else snprintf(dir, sizeof dir, ".");
    snprintf(tmp, sizeof tmp, "%s/netbench.%d", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", (int)getpid());
    char mk[1200];
    snprintf(mk, sizeof mk, "mkdir -p %s", tmp);
    if (run(mk)) return 1;
    setenv("NWC_PLAN_VERBOSE", "1", 1);
    {   /* (which machine code the GPU runs: an A/B compares the same on both sides) */
        const char *s = getenv("MCUDA_SASS");   /* (set from NWC_SASS by libnwc before main) */
        printf("GPU code: %s (NWC_SASS=%s)\n\n", s && !strcmp(s, "driver") ? "NVIDIA ptxas" : s && !strcmp(s, "own") ? (getenv("PX_FAST") && atoi(getenv("PX_FAST")) > 0 ? "mcc's own SASS (made once, PX_FAST)" : "mcc's own SASS (full)") : s ? s : "?",
               getenv("NWC_SASS") ? getenv("NWC_SASS") : "unset: own");
    }
    static const char *all[] = {"wind96", "ift3", "papyrus", "ufsm_tiny", "restore", "dino_train", "vwt", "villawind", "dinovol",
                                "surfrecto", "gambiarra", "dino3d", "v8in", "hecate96", "reader_v3", "ultra", "ssl_heads",
                                "vesuvius_ps128", "fiber", "ink3d", "hybrid21", "unet25d", "guided_unet", "mednext", "primus",
                                "dinovol_vit", "kaggle_surf", "lasagna", "resnet3d_ink", "timesformer", "scrollsr"};
    const char **nets = (const char **)argv + i;
    int nn = argc - i;
    if (!nn) nets = all, nn = (int)(sizeof all / sizeof *all);
    printf("| net | mode | input | real | params | step ms (min / med) | arena GB | kernels | kernel ms | floor ms | step / floor | TFLOP/s |\n");
    printf("|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    fflush(stdout);
    result *rs = calloc((size_t)nn * 2, sizeof *rs);
    int nr = 0;
    for (int n = 0; n < nn; n++)
        for (int m = 0; m < 2; m++) {
            const char *mode = m ? "infer" : "train";
            if (strcmp(modes, "both") && strcmp(modes, mode)) continue;
            result *r = &rs[nr++];
            bench(nets[n], mode, steps, r);
            if (!r->ok) {
                printf("| %s | %s | | | | failed | | | | | | |\n", r->net, mode);
                fflush(stdout);
                continue;
            }
            printf("| %s | %s | %s | %s | %s | %.1f / %.1f | %.1f | %d | %.1f | %.2f | %.1f | %.1f |\n", r->net, mode, r->in, r->real,
                   r->params, r->smin, r->smed, r->arena / 1e3, r->nk, r->kms, r->fms, r->smin / r->fms, 2 * r->gmac / r->smin);   /* GFLOP / ms */
            fflush(stdout);
        }
    for (int j = 0; j < nr; j++) {
        const result *r = &rs[j];
        if (!r->ok) continue;
        printf("\n### %s, %s (%s): %.1f ms a step, kernels %.1f ms, floor %.2f ms (step x%.1f, kernels x%.1f), %.0f GMAC, %.2f GB, "
               "host %.0f MB (%.1f ms on the link)\n\n",
               r->net, r->mode, r->in, r->smin, r->kms, r->fms, r->smin / r->fms, r->kms / r->kfms, r->gmac, r->mb / 1e3, r->hmb, r->hms);
        printf("| kernel | ms | floor ms | bound | x | lost ms |\n|---|---|---|---|---|---|\n");
        for (int t = 0; t < 10 && t < r->nk; t++)
            printf("| k%d %s | %.3f | %.3f | %s | %.1f | %.3f |\n", r->top[t].k, r->top[t].what, r->top[t].ms, r->top[t].floor, r->top[t].bound,
                   r->top[t].floor > 0 ? r->top[t].ms / r->top[t].floor : 0.0, r->top[t].lost);
    }
    return 0;
}
