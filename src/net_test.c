/* Multi-node tests: the codecs and framing in process; then a coordinator and several workers (this binary's
   `nwc net-child`, the CPU backend) as processes on localhost: sync data parallel against one process at the whole batch,
   DiLoCo at H = 1 against sync, a worker killed mid-run, a worker joining late, the coordinator restarted, a checkpoint
   resume reading the same data, fp8 with error feedback, chaos (drops, delays, corrupted frames) and the job queue. */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include "nwc.h"
#include "net.h"
#include "nt_net.h"

extern char **environ;

/* ---- the worker: a small MLP regression, data a pure function of the sample index ---- */
enum { DI = 8, DH = 16 };
static void sample(int64_t idx, float *x, float *y)
{
    double t = 0;
    for (int j = 0; j < DI; j++) x[j] = (float)sin((double)idx * 0.37 + j * 1.3 + 0.01 * (double)(idx % 17)), t += x[j] * (j % 3 - 1) * 0.7;
    *y = (float)(tanh(t) + 0.1 * cos((double)idx));
}
int nwc_net_child(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: nwc net-child OUT STEPS BATCH\n"); return 2; }
    const char *out = argv[0];
    const int steps = atoi(argv[1]);
    int B = atoi(argv[2]);
    /* NWC_TEST_DEVICES=n: data-parallel replicas; NWC_TEST_ACC=k: each step's batch in k micro-batches (split over the
       replicas), their gradients accumulated unreduced and all-reduced once for the optimiser (nt_grad_reduce, nt_allreduce) */
    const int ndev = getenv("NWC_TEST_DEVICES") ? atoi(getenv("NWC_TEST_DEVICES")) : 1, K = getenv("NWC_TEST_ACC") ? atoi(getenv("NWC_TEST_ACC")) : 1;
    nt_set_devices(ndev);
    nt w1 = nt_param("w1", 2, (int64_t[]){DI, DH}), b1 = nt_param("b1", 1, (int64_t[]){DH});
    nt w2 = nt_param("w2", 2, (int64_t[]){DH, 1}), b2 = nt_param("b2", 1, (int64_t[]){1});
    nt_init_normal(w1, 0.4, 1), nt_init_normal(w2, 0.3, 2);
    nt ps[4] = {w1, b1, w2, b2};
    nt_opt o;
    const int adam = getenv("NWC_TEST_OPT") && !strcmp(getenv("NWC_TEST_OPT"), "adamw");
    nt_opt_init(&o, adam ? NT_ADAMW : NT_SGD, 4, ps);
    o.lr = adam ? 0.01 : 0.1;
    /* NWC_TEST_REF="b0,b1,...": one process at the union of the batches nodes in slots 0, 1, ... would take */
    int nref = 0, rb[16];
    const char *ref = getenv("NWC_TEST_REF");
    for (const char *s = ref; s && *s && nref < 16;) {
        rb[nref++] = atoi(s);
        s = strchr(s, ',');
        s = s ? s + 1 : nullptr;
    }
    nt_net_cfg c;
    nt_net_defaults(&c);
    c.steps = steps, c.batch = B, c.dataset = getenv("NWC_TEST_DATASET") ? atoll(getenv("NWC_TEST_DATASET")) : 0;
    if (nref) {
        c.coord = nullptr, B = 0;
        for (int i = 0; i < nref; i++) B += rb[i];
    }
    nt_net *n = nt_net_start(&c, 4, ps, &o);
    FILE *f = fopen(out, "a");
    const int die = getenv("NWC_TEST_DIE_AT") ? atoi(getenv("NWC_TEST_DIE_AT")) : -1, sl = getenv("NWC_TEST_SLEEP_MS") ? atoi(getenv("NWC_TEST_SLEEP_MS")) : 0;
    float *x = malloc((size_t)B * DI * sizeof *x), *y = malloc((size_t)B * sizeof *y);
    int64_t *ix = malloc((size_t)B * sizeof *ix);
    /* NWC_TEST_SLEEP_X: also sleep that many times the step's own time (a node slower than the others by a factor, however loaded
       the machine: a fixed sleep is lost in the steps of a loaded one) */
    const double slx = getenv("NWC_TEST_SLEEP_X") ? atof(getenv("NWC_TEST_SLEEP_X")) : 0;
    while (nt_net_more(n)) {
        const double ts0 = nn_now();
        const int64_t st = nt_net_step(n);
        if (nref)
            for (int j = 0, k = 0; j < nref; j++)
                for (int i = 0; i < rb[j]; i++) ix[k++] = (st * c.slots + j) * rb[j] + i;
        else
            for (int i = 0; i < B; i++) ix[i] = nt_net_sample(n, i);
        for (int i = 0; i < B; i++) sample(ix[i], x + i * DI, y + i);
        float l = 0;
        if (ndev > 1 || K > 1) {   /* (the global batch B: k micro-batches of B / k rows, each split over the replicas) */
            static nt acc[4];
            for (int i = 0; i < 4 && K > 1 && !acc[i]; i++) {
                char an[16];
                snprintf(an, sizeof an, "acc%d", i);
                acc[i] = nt_state(an, nt_rank(ps[i]), (int64_t[]){nt_dim(ps[i], 0), nt_rank(ps[i]) > 1 ? nt_dim(ps[i], 1) : 1});
            }
            const int mb = B / K;
            for (int k = 0; k < K; k++) {
                float lk = 0;
                nt_step_begin();
                nt X = nt_input_split(NT_F32, 2, (int64_t[]){mb, DI}, x + (size_t)k * mb * DI), Y = nt_input_split(NT_F32, 2, (int64_t[]){mb, 1}, y + (size_t)k * mb);
                nt L = nt_mse(nt_linear(nt_tanh(nt_linear(X, w1, b1)), w2, b2), Y);
                nt g[4];
                nt_grad_reduce(K == 1);
                nt_grad(L, 4, ps, g);
                nt_grad_reduce(1);
                if (K == 1) nt_opt_step(&o, g);
                else
                    for (int i = 0; i < 4; i++) nt_assign(acc[i], k ? nt_add(acc[i], g[i]) : g[i]);
                nt_out(L, &lk);
                nt_step_end();
                l += lk / (float)K;
            }
            if (K > 1) {
                nt_step_begin();
                nt g[4];
                for (int i = 0; i < 4; i++) g[i] = nt_muls(nt_allreduce(acc[i]), 1.0 / K);
                nt_opt_step(&o, g);
                nt_step_end();
            }
        } else {
            nt_step_begin();
            nt X = nt_input(NT_F32, 2, (int64_t[]){B, DI}, x), Y = nt_input(NT_F32, 2, (int64_t[]){B, 1}, y);
            nt L = nt_mse(nt_linear(nt_tanh(nt_linear(X, w1, b1)), w2, b2), Y);
            nt g[4];
            nt_grad(L, 4, ps, g);
            nt_opt_step(&o, g);
            nt_out(L, &l);
            nt_step_end();
        }
        fprintf(f, "S %lld", (long long)st);
        for (int i = 0; i < B; i++) fprintf(f, " %lld", (long long)ix[i]);
        fprintf(f, " L %.9g\n", l);
        fflush(f);
        nt_net_end_step(n, l);
        if (st == die) fprintf(stderr, "net-child: dying at step %d\n", die), fflush(stderr), usleep(300000), raise(SIGKILL);   /* (its last checkpoint written) */
        if (sl || slx) {
            const double ms = fmax(sl, slx * 1000 * (nn_now() - ts0));
            usleep((useconds_t)(ms * 1000));
        }
        const char *stall = getenv("NWC_TEST_STALL");   /* "step:ms": one long pause */
        if (stall && atoi(stall) == st) usleep((useconds_t)atoi(strchr(stall, ':') + 1) * 1000);
    }
    nt_net_stop(n);
    fprintf(f, "P");
    for (int i = 0; i < 4; i++) {
        const int64_t m = nt_numel(ps[i]);
        float *v = malloc((size_t)m * sizeof *v);
        nt_param_get(ps[i], v);
        for (int64_t j = 0; j < m; j++) fprintf(f, " %.9g", v[j]);
        free(v);
    }
    fprintf(f, "\n");
    fclose(f);
    nt_opt_free(&o);
    return 0;
}

/* ---- the parent: processes ---- */
static char exe[1024], dir[256];
static int port;
static int lfd = -1;       /* the coordinator's listening socket, bound by the test and kept: no other process can take the port in between */
static int spawn_fd = -1;  /* inherited by the next child (the coordinator) */
/* every child of a test, and a deadline for the test: when it passes, the children are killed, so a hung run fails (the
   waits below give up when `expired` is set) */
enum { MAXKIDS = 64, DEADLINE_S = 240 };
static volatile pid_t kids[MAXKIDS];
static volatile sig_atomic_t expired;
static void on_alarm(int sig)
{
    (void)sig;
    expired = 1;
    for (int i = 0; i < MAXKIDS; i++)
        if (kids[i] > 0) kill(kids[i], SIGKILL);
}
static void kid_add(pid_t p)
{
    for (int i = 0; i < MAXKIDS; i++)
        if (kids[i] <= 0) { kids[i] = p; return; }
}
static void kid_del(pid_t p)
{
    for (int i = 0; i < MAXKIDS; i++)
        if (kids[i] == p) kids[i] = 0;
}
static pid_t spawn(const char *log, const char *const *env, const char *const *args)
{
    int ne = 0, na = 0;
    while (environ[ne]) ne++;
    while (env && env[na]) na++;
    char **ev = calloc((size_t)(ne + na + 1), sizeof *ev);
    int k = 0;
    for (int i = 0; i < ne; i++) {
        int over = 0;
        for (int j = 0; j < na && !over; j++) {
            const size_t l = strcspn(env[j], "=");
            over = !strncmp(environ[i], env[j], l + 1);
        }
        if (!over) ev[k++] = environ[i];
    }
    for (int j = 0; j < na; j++) {   /* (a later entry of the same name wins) */
        const size_t l = strcspn(env[j], "=");
        int later = 0;
        for (int i = j + 1; i < na && !later; i++) later = !strncmp(env[i], env[j], l + 1);
        if (!later) ev[k++] = (char *)env[j];
    }
    int nargs = 0;
    while (args[nargs]) nargs++;
    char **av = calloc((size_t)nargs + 2, sizeof *av);
    av[0] = exe;
    for (int i = 0; i < nargs; i++) av[i + 1] = (char *)args[i];
    char lp[512];
    snprintf(lp, sizeof lp, "%s/%s", dir, log);
    fflush(stdout), fflush(stderr);
    const pid_t p = fork();
    if (p == 0) {
        freopen(lp, "a", stderr), freopen(lp, "a", stdout);
        if (spawn_fd >= 0) fcntl(spawn_fd, F_SETFD, 0);
        execve(exe, av, ev);
        _exit(127);
    }
    free(ev), free(av);
    kid_add(p);
    return p;
}
static int reap(pid_t p, double timeout)   /* exit status, or -1 (killed on timeout) */
{
    const double t0 = nn_now();
    int st;
    for (;;) {
        const pid_t r = waitpid(p, &st, WNOHANG);
        if (r == p) return kid_del(p), WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        if (r < 0) return kid_del(p), -1;
        if (nn_now() > t0 + timeout) {
            kill(p, SIGKILL), waitpid(p, &st, 0), kid_del(p);
            fprintf(stderr, "  (pid %d timed out)\n", (int)p);
            return -1;
        }
        usleep(20000);
    }
}
static void cat(const char *log)
{
    char p[512], line[512];
    snprintf(p, sizeof p, "%s/%s", dir, log);
    FILE *f = fopen(p, "r");
    if (!f) return;
    fprintf(stderr, "---- %s\n", log);
    while (fgets(line, sizeof line, f)) fputs(line, stderr);
    fclose(f);
}
static void rmtree(const char *d)   /* (directories the tests made) */
{
    DIR *D = opendir(d);
    if (!D) return;
    struct dirent *e;
    char p[1024];
    while ((e = readdir(D))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        snprintf(p, sizeof p, "%s/%s", d, e->d_name);
        struct stat s;
        if (!lstat(p, &s) && S_ISDIR(s.st_mode)) rmtree(p);
        else unlink(p);
    }
    closedir(D);
    rmdir(d);
}
static int setup(void)
{
    const ssize_t l = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (l <= 0) return -1;
    exe[l] = 0;
    const char *t = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp";
    snprintf(dir, sizeof dir, "%s/nwc-net-XXXXXX", t);
    if (!mkdtemp(dir)) return -1;
    /* a token of this test's own in every frame (NWC_NET_TOKEN, inherited by its children): a stray peer, from another
       suite running at the same time, is dropped at its first frame */
    static int ntest;
    char tok[96];
    snprintf(tok, sizeof tok, "net-test-%d-%d-%.0f", (int)getpid(), ntest++, nn_now() * 1e6);
    setenv("NWC_NET_TOKEN", tok, 1);
    if (lfd >= 0) close(lfd);
    lfd = nn_listen("127.0.0.1:0");
    struct sockaddr_in a;
    socklen_t al = sizeof a;
    if (lfd < 0 || getsockname(lfd, (struct sockaddr *)&a, &al)) return -1;
    fcntl(lfd, F_SETFD, FD_CLOEXEC);
    port = ntohs(a.sin_port);
    expired = 0;
    for (int i = 0; i < MAXKIDS; i++) kids[i] = 0;
    struct sigaction sa = {.sa_handler = on_alarm};
    sigaction(SIGALRM, &sa, nullptr);
    const char *dl = getenv("NWC_NET_TEST_DEADLINE");
    alarm(dl ? (unsigned)atoi(dl) : DEADLINE_S);
    return 0;
}
static char hp[64], netenv[96];
static const char *settle_env = "NWC_NET_SETTLE=0";
static const char *straggle_env = "NWC_NET_STRAGGLE=60";
static const char *toenv = "NWC_NET_TIMEOUT=3";   /* (heartbeat silence that drops a member: tests that kill nobody raise it, a loaded machine stalls a process for seconds) */
static const char *minenv = "NWC_NET_MIN=2";   /* (workers starting together wait for each other) */   /* (a coordinator that restarts: 3 s) */
static pid_t coord_start(const char *state)
{
    snprintf(hp, sizeof hp, "127.0.0.1:%d", port), snprintf(netenv, sizeof netenv, "NWC_NET=%s", hp);
    char sd[512];
    snprintf(sd, sizeof sd, "%s/%s", dir, state ? state : "coord");
    char fe[32];
    snprintf(fe, sizeof fe, "NWC_COORD_FD=%d", lfd);
    const char *env[] = {"NWC_NET_HB=0.2", toenv, "NWC_NET_GRACE=1", "NWC_NET_CHAOS=", settle_env, straggle_env, fe, getenv("NWC_NET_HANDSHAKE") ? "NWC_NET_HB=0.2" : "NWC_NET_HANDSHAKE=30", nullptr};
    spawn_fd = lfd;
    const pid_t p = spawn("coord.log", env, (const char *[]){"coord", hp, sd, nullptr});
    spawn_fd = -1;
    for (int i = 0; i < 200; i++) {
        const int fd = nn_connect(hp, 1);
        if (fd >= 0) { close(fd); return p; }
        usleep(20000);
    }
    return p;
}
/* a worker: out file name, steps, batch, extra env */
static pid_t worker(const char *name, int steps, int batch, const char *const *extra)
{
    const char *env[24] = {netenv, "NWC_NET_HB=0.2", toenv, "NWC_NET_CHUNK=256", "NWC_NET_CODEC=f32", "NWC_BACKEND=cpu", minenv};
    int k = 7;
    char nm[64];
    snprintf(nm, sizeof nm, "NWC_NET_NAME=%s", name);
    env[k++] = nm;
    for (int i = 0; extra && extra[i] && k < 23; i++) env[k++] = extra[i];
    env[k] = nullptr;
    char out[512], log[80], st[16], b[16];
    snprintf(out, sizeof out, "%s/%s.out", dir, name), snprintf(log, sizeof log, "%s.log", name);
    snprintf(st, sizeof st, "%d", steps), snprintf(b, sizeof b, "%d", batch);
    return spawn(log, env, (const char *[]){"net-child", out, st, b, nullptr});
}

/* results: the last parameters line, the last loss, the steps seen (with their sample lists) */
typedef struct { float p[256]; int np; double loss[256]; char *idx[256]; int nst; } res;   /* (declared zeroed: a load the && of a CHECK skips leaves nothing for unload to free) */
static int load(const char *name, res *r)
{
    char p[512];
    snprintf(p, sizeof p, "%s/%s.out", dir, name);
    memset(r, 0, sizeof *r);
    FILE *f = fopen(p, "r");
    if (!f) return -1;
    static char line[1 << 16];
    while (fgets(line, sizeof line, f)) {
        if (line[0] == 'S') {
            long long s;
            if (sscanf(line, "S %lld", &s) != 1 || s < 0 || s >= 256) continue;
            char *L = strstr(line, " L ");
            if (!L) continue;
            r->loss[s] = atof(L + 3);
            *L = 0;
            free(r->idx[s]), r->idx[s] = strdup(line);
            if (s + 1 > r->nst) r->nst = (int)s + 1;
        } else if (line[0] == 'P') {
            r->np = 0;
            for (char *t = strtok(line + 1, " \n"); t && r->np < 256; t = strtok(nullptr, " \n")) r->p[r->np++] = (float)atof(t);
        }
    }
    fclose(f);
    return r->np ? 0 : -1;
}
static void unload(res *r)
{
    for (int i = 0; i < 256; i++) free(r->idx[i]);
}
static double pdiff(const res *a, const res *b)
{
    if (a->np != b->np || !a->np) return INFINITY;
    double e = 0;
    for (int i = 0; i < a->np; i++) e = fmax(e, fabs((double)a->p[i] - b->p[i]));
    return e;
}
static double final_loss(const res *r, int k)   /* mean of the last k steps' losses */
{
    double s = 0;
    const int i0 = r->nst > k ? r->nst - k : 0;   /* (a run of fewer than k steps: all of them) */
    for (int i = i0; i < r->nst; i++) s += r->loss[i];
    return r->nst > i0 ? s / (r->nst - i0) : NAN;
}

#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "  FAIL %s:%d: ", __FILE__, __LINE__), fprintf(stderr, __VA_ARGS__), fputc('\n', stderr); bad = 1; } } while (0)
static void finish(int bad, const char *const *logs)
{
    alarm(0);
    if (expired) fprintf(stderr, "  (the test passed its %d s deadline: its processes were killed)\n", DEADLINE_S);
    for (int i = 0; i < MAXKIDS; i++)
        if (kids[i] > 0) kill(kids[i], SIGKILL), waitpid(kids[i], nullptr, 0), kids[i] = 0;
    if (lfd >= 0) close(lfd), lfd = -1;
    if (bad)
        for (int i = 0; logs[i]; i++) cat(logs[i]);
    if (!bad && !getenv("NWC_NET_TEST_KEEP")) rmtree(dir);
    else fprintf(stderr, "  (files in %s)\n", dir);
}
static void coord_stop(pid_t c)
{
    kill(c, SIGKILL), reap(c, 5);
}

/* ---- in process: codecs, error feedback, frames ---- */
static void fn(void *ctx, nconn *cc, const nhdr *h, const uint8_t *p);
static void fn(void *ctx, nconn *cc, const nhdr *h, const uint8_t *p)
{
    (void)cc;
    struct { int n, hb; size_t len; int ok; } *g = ctx;
    if (h->type == NM_HB && g->n == 0) g->hb = 1;
    if (h->type == NM_CONTRIB) {
        g->ok = h->len == 300000 * 4 && h->key == 7;
        for (int i = 0; g->ok && i < 300000; i += 997) {
            float v;
            memcpy(&v, p + 4 * i, 4);
            g->ok = v == (float)(i % 100);
        }
    }
    g->n++;
}
static int test_net_codec(void)
{
    int bad = 0;
    enum { N = 1000 };
    float x[N], y[N], ef[N] = {0}, acc[N] = {0}, acc0[N] = {0};
    uint8_t b[N * 4 + 64];
    for (int i = 0; i < N; i++) x[i] = (float)(sin(i * 0.1) * pow(10, (i % 7) - 3));
    for (int c = 0; c < 3; c++) {
        nn_encode(c, x, nullptr, N, b);
        nn_decode(c, b, N, y);
        double e = 0;
        for (int i = 0; i < N; i++) e = fmax(e, fabs(y[i] - x[i]) / (fabs(x[i]) + 1e-30));
        if (c == NC_FP8) {   /* per block: error relative to the block's largest */
            e = 0;
            for (int i = 0; i < N; i++) {
                double am = 0;
                for (int j = i / 256 * 256; j < (i / 256 + 1) * 256 && j < N; j++) am = fmax(am, fabs(x[j]));
                e = fmax(e, fabs(y[i] - x[i]) / am);
            }
        }
        CHECK(e < (c == NC_F32 ? 1e-7 : c == NC_BF16 ? 4e-3 : 0.07), "codec %s: error %g", nn_codec_name(c), e);
    }
    /* error feedback: the sum of 200 quantised sends tracks the true sum (within one quantum of the largest entry); without, small entries of a
       block with a large one are lost every time */
    for (int t = 0; t < 200; t++) {
        nn_encode(NC_FP8, x, ef, N, b), nn_decode_add(NC_FP8, b, N, 1, acc);
        nn_encode(NC_FP8, x, nullptr, N, b), nn_decode_add(NC_FP8, b, N, 1, acc0);
    }
    double e1 = 0, e0 = 0, xm = 0;
    for (int i = 0; i < N; i++) e1 = fmax(e1, fabs(acc[i] - 200.0 * x[i])), e0 = fmax(e0, fabs(acc0[i] - 200.0 * x[i])), xm = fmax(xm, fabs(x[i]));
    CHECK(e1 < 0.05 * xm && e0 > 10 * e1, "error feedback: max error of the sum %g (without: %g), largest entry %g", e1, e0, xm);
    /* frames over a socket pair: chunks, compression, a corrupted frame is caught */
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) return 1;
    nn_sockopts(sv[0]), nn_sockopts(sv[1]);
    nconn a, c;
    nconn_init(&a, sv[0]), nconn_init(&c, sv[1]);
    setenv("NWC_NET_ZSTD", "1", 1);
    static float big[300000];
    for (int i = 0; i < 300000; i++) big[i] = (float)(i % 100);
    nconn_send(&a, NM_CONTRIB, 7, 0, 300000, 1, 2, 0, big, sizeof big, 1);
    nconn_send(&a, NM_HB, 0, 0, 0, 5, 0, 0, nullptr, 0, 0);
    struct { int n, hb; size_t len; int ok; } got = {0};
    for (int it = 0; it < 2000 && got.n < 2; it++) {
        nconn_flush(&a);
        nconn_read(&c, fn, &got);
    }
    CHECK(got.n == 2 && got.hb == 1 && got.ok, "frames: %d received, heartbeat first %d, payload ok %d", got.n, got.hb, got.ok);
    nn_chaos = (nchaos){.on = 1, .corrupt = 1};
    nconn_send(&a, NM_CONTRIB, 7, 0, 300000, 1, 2, 0, big, 4096 * 4, 1);
    int r = 0;
    for (int it = 0; it < 2000 && r == 0; it++) nconn_flush(&a), r = nconn_read(&c, fn, &got);
    nn_chaos = (nchaos){0};
    unsetenv("NWC_NET_ZSTD");
    CHECK(r < 0 && got.n == 2, "a corrupted frame was not caught");
    nconn_close(&a), nconn_close(&c);
    return bad;
}
NWC_TEST_F(net_codec, NWC_T_QUICK);

/* ---- several processes ---- */
/* sync data parallel, two workers of batches 2 and 6, chunks of 256 floats spanning the gradients: equal to one process
   at the batch of 8 (the weighted mean), and to each other bit for bit */
static int sync_case(const char *bk)
{
    if (setup()) return 1;
    int bad = 0;
    toenv = "NWC_NET_TIMEOUT=30";   /* nobody dies here: a process starved for seconds must not be dropped as dead */
    const pid_t c = coord_start(nullptr);
    const pid_t a = worker("a", 12, 2, (const char *[]){"NWC_NET_SLOT=0", bk, nullptr}), b = worker("b", 12, 6, (const char *[]){"NWC_NET_SLOT=1", bk, nullptr});
    const pid_t r = worker("ref", 12, 0, (const char *[]){"NWC_TEST_REF=2,6", "NWC_NET=", bk, nullptr});
    CHECK(!reap(a, 230) && !reap(b, 230) && !reap(r, 230), "a worker failed");
    coord_stop(c);
    res A = {0}, B = {0}, R = {0};
    CHECK(!load("a", &A) && !load("b", &B) && !load("ref", &R), "results missing");
    CHECK(pdiff(&A, &B) == 0, "the workers differ: %g", pdiff(&A, &B));
    CHECK(pdiff(&A, &R) < 1e-5, "sync DP vs one process at the whole batch: %g", pdiff(&A, &R));
    CHECK(final_loss(&A, 3) < 0.8 * A.loss[0], "no progress: %g -> %g", A.loss[0], final_loss(&A, 3));
    fprintf(stderr, "  sync vs one process: max param diff %.3g; loss %.4f -> %.4f\n", pdiff(&A, &R), A.loss[0], final_loss(&A, 3));
    unload(&A), unload(&B), unload(&R);
    toenv = "NWC_NET_TIMEOUT=3";
    finish(bad, (const char *[]){"coord.log", "a.log", "b.log", "ref.log", nullptr});
    return bad;
}
static int test_net_sync(void) { return sync_case("NWC_BACKEND=cpu"); }
NWC_TEST_F(net_sync, NWC_T_QUICK);
/* the same on the GPU backend: the gradients go to the network from pinned host copies made on the communication stream */
static int test_net_sync_gpu(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) || n < 1) return printf("  no GPU\n"), NWC_SKIP;
    return sync_case("NWC_BACKEND=gpu");
}
NWC_TEST(net_sync_gpu);

/* DiLoCo with H = 1, inner SGD, outer lr 1 and no momentum: the same steps as sync data parallel */
static int test_net_diloco_h1(void)
{
    if (setup()) return 1;
    int bad = 0;
    toenv = "NWC_NET_TIMEOUT=30";
    pid_t c = coord_start(nullptr);
    const char *dl[] = {"NWC_NET_MODE=diloco", "NWC_DILOCO_H=1", "NWC_DILOCO_LR=1", "NWC_DILOCO_MOM=0", "NWC_DILOCO_ADAPT=0", nullptr};
    const char *d0[8] = {"NWC_NET_SLOT=0"}, *d1[8] = {"NWC_NET_SLOT=1"};
    for (int i = 0; dl[i]; i++) d0[i + 1] = d1[i + 1] = dl[i];
    pid_t a = worker("da", 10, 4, d0), b = worker("db", 10, 4, d1);
    CHECK(!reap(a, 230) && !reap(b, 230), "a DiLoCo worker failed");
    coord_stop(c);
    c = coord_start(nullptr);
    a = worker("sa", 10, 4, (const char *[]){"NWC_NET_SLOT=0", nullptr}), b = worker("sb", 10, 4, (const char *[]){"NWC_NET_SLOT=1", nullptr});
    CHECK(!reap(a, 230) && !reap(b, 230), "a sync worker failed");
    coord_stop(c);
    res DA = {0}, DB = {0}, SA = {0};
    CHECK(!load("da", &DA) && !load("db", &DB) && !load("sa", &SA), "results missing");
    CHECK(pdiff(&DA, &DB) < 1e-6, "DiLoCo workers differ: %g", pdiff(&DA, &DB));
    CHECK(pdiff(&DA, &SA) < 1e-5, "DiLoCo H=1 vs sync: %g", pdiff(&DA, &SA));
    fprintf(stderr, "  DiLoCo H=1 vs sync: max param diff %.3g\n", pdiff(&DA, &SA));
    unload(&DA), unload(&DB), unload(&SA);
    toenv = "NWC_NET_TIMEOUT=3";
    finish(bad, (const char *[]){"coord.log", "da.log", "db.log", "sa.log", nullptr});
    return bad;
}
NWC_TEST_F(net_diloco_h1, NWC_T_QUICK);

/* a worker's time waiting on the network, from its log's last "done" line; -1 when there is none */
static double net_wait(const char *name)
{
    char p[512], line[512];
    snprintf(p, sizeof p, "%s/%s.log", dir, name);
    FILE *f = fopen(p, "r");
    double w = -1;
    if (!f) return -1;
    while (fgets(line, sizeof line, f)) {
        const char *d = strstr(line, "] done: ");
        if (!d) continue;
        const char *q = strstr(d, " s waiting on the network");
        if (!q) continue;
        while (q > d && q[-1] != ' ') q--;
        w = atof(q);
    }
    fclose(f);
    return w;
}

/* streaming DiLoCo (2 fragments, an overlap of 1 inner step) converges near sync; adaptive rounds with a slow node: the
   fast one is not held up and does more of the samples; a straggler in sync (a 3 s stall, the deadline 0.5 s) does not
   hold the other up and stays equal to it */
static int test_net_hetero(void)
{
    if (setup()) return 1;
    int bad = 0;
    toenv = "NWC_NET_TIMEOUT=30";   /* nobody dies here (the straggler is cut by NWC_NET_STRAGGLE's deadline, not dropped) */
    pid_t c = coord_start(nullptr);
    const char *st[] = {"NWC_NET_MODE=diloco", "NWC_DILOCO_H=4", "NWC_DILOCO_FRAGS=2", "NWC_DILOCO_OVERLAP=1", "NWC_DILOCO_LR=0.7", "NWC_DILOCO_MOM=0.5", nullptr};
    pid_t a = worker("fa", 40, 4, st), b = worker("fb", 40, 4, st);
    CHECK(!reap(a, 230) && !reap(b, 230), "a streaming worker failed");
    const char *ad[] = {"NWC_NET_MODE=diloco", "NWC_DILOCO_H=8", "NWC_DILOCO_ADAPT=1", "NWC_DILOCO_MOM=0.5", nullptr};
    const char *ad2[] = {"NWC_NET_MODE=diloco", "NWC_DILOCO_H=8", "NWC_DILOCO_ADAPT=1", "NWC_DILOCO_MOM=0.5", "NWC_TEST_SLEEP_MS=120", "NWC_TEST_SLEEP_X=4", nullptr};
    const double t0 = nn_now();
    a = worker("qa", 40, 4, ad), b = worker("qb", 40, 4, ad2);
    CHECK(!reap(a, 230), "the fast adaptive worker failed");
    const double tf = nn_now() - t0;
    CHECK(!reap(b, 230), "the slow adaptive worker failed");
    coord_stop(c);
    straggle_env = "NWC_NET_STRAGGLE=0.5";
    c = coord_start(nullptr);
    straggle_env = "NWC_NET_STRAGGLE=60";
    const double t1 = nn_now();
    a = worker("sa", 20, 4, nullptr), b = worker("sb", 20, 4, (const char *[]){"NWC_TEST_STALL=5:3000", nullptr});
    CHECK(!reap(a, 230), "the sync worker failed");
    const double ts = nn_now() - t1;
    CHECK(!reap(b, 230), "the stalled sync worker failed");
    const double tsb = nn_now() - t1;
    coord_stop(c);
    const pid_t r = worker("ref", 40, 8, (const char *[]){"NWC_NET=", nullptr});
    CHECK(!reap(r, 230), "the reference failed");
    res FA = {0}, FB = {0}, QA = {0}, QB = {0}, SA = {0}, SB = {0}, R = {0};
    CHECK(!load("fa", &FA) && !load("fb", &FB) && !load("qa", &QA) && !load("qb", &QB) && !load("sa", &SA) && !load("sb", &SB) && !load("ref", &R), "results missing");
    const double lf = final_loss(&FA, 4), lr = final_loss(&R, 4);
    CHECK(lf < 3 * lr + 0.01 && lf < 0.5 * FA.loss[0], "streaming DiLoCo: loss %g (sync reference %g, first %g)", lf, lr, FA.loss[0]);
    CHECK(QA.nst > QB.nst, "adaptive: the fast node ran %d steps, the slow one %d", QA.nst, QB.nst);
    CHECK(pdiff(&SA, &SB) == 0, "sync straggler: the workers differ by %g", pdiff(&SA, &SB));
    /* not held up: the other's time waiting on the network (its log's "done" line) well under the 3 s stall. (Not wall clock: on a
       loaded host its own steps can take as long as the stall, so the stalled one catches up and both finish together.) */
    const double wa = net_wait("sa");
    CHECK(wa >= 0 && wa < 1.5, "sync straggler: the other worker waited %.2f s on the network (the stall 3 s); it took %.2f s, the stalled one %.2f s", wa, ts, tsb);
    fprintf(stderr, "  streaming DiLoCo loss %.4f (sync one process %.4f); adaptive: fast %d steps in %.1f s, slow %d; straggler run %.2f s (stalled one %.2f s), %.2f s waiting\n", lf, lr,
            QA.nst, tf, QB.nst, ts, tsb, wa);
    unload(&FA), unload(&FB), unload(&QA), unload(&QB), unload(&SA), unload(&SB), unload(&R);
    toenv = "NWC_NET_TIMEOUT=3";
    finish(bad, (const char *[]){"coord.log", "fa.log", "qa.log", "qb.log", "sa.log", "sb.log", nullptr});
    return bad;
}
NWC_TEST(net_hetero);

static int steps_done(const char *name)
{
    res r;
    load(name, &r);
    const int n = r.nst;
    unload(&r);
    return n;
}
/* waits (up to timeout s) until coord.log has the line part: 0 when it does */
static int coord_logged(const char *part, double timeout)
{
    char p[512], line[512];
    snprintf(p, sizeof p, "%s/coord.log", dir);
    for (const double t0 = nn_now(); !expired && nn_now() < t0 + timeout; usleep(20000)) {
        FILE *f = fopen(p, "r");
        int got = 0;
        while (f && !got && fgets(line, sizeof line, f)) got = strstr(line, part) != nullptr;
        if (f) fclose(f);
        if (got) return 0;
    }
    return -1;
}
/* three workers; one killed (SIGKILL) mid-run: the others go on, end equal to each other, and the loss is that of one
   process within tolerance; then a fourth joins late, fetches the state and ends equal to them */
static int test_net_kill_join(void)
{
    if (setup()) return 1;
    int bad = 0;
    const pid_t c = coord_start(nullptr);
    const char *slow[] = {"NWC_TEST_SLEEP_MS=60", nullptr};
    minenv = "NWC_NET_MIN=3";
    const pid_t a = worker("a", 60, 4, slow), b = worker("b", 60, 4, slow), k = worker("k", 60, 4, slow);
    minenv = "NWC_NET_MIN=2";
    while (steps_done("k") < 10 && !expired) usleep(10000);
    kill(k, SIGKILL), reap(k, 5);
    const double tk = nn_now();
    while (steps_done("a") < 30 && !expired) usleep(10000);
    const pid_t j = worker("j", 60, 4, slow);
    CHECK(!reap(a, 180) && !reap(b, 180) && !reap(j, 180), "a worker failed");
    coord_stop(c);
    const pid_t r = worker("ref", 60, 8, (const char *[]){"NWC_NET=", nullptr});
    CHECK(!reap(r, 230), "the reference failed");
    res A = {0}, B = {0}, J = {0}, R = {0};
    CHECK(!load("a", &A) && !load("b", &B) && !load("j", &J) && !load("ref", &R), "results missing");
    CHECK(pdiff(&A, &B) == 0 && pdiff(&A, &J) == 0, "survivors / joiner differ: %g %g", pdiff(&A, &B), pdiff(&A, &J));
    const double la = final_loss(&A, 10), lr = final_loss(&R, 10);
    CHECK(fabs(la - lr) < 0.25 * lr + 2e-3, "loss after the kill %g vs one process %g", la, lr);
    int first = -1;
    for (int s = 0; s < J.nst && first < 0; s++) first = J.idx[s] ? s : -1;
    CHECK(first > 25 && J.nst == 60, "the joiner ran steps %d..%d", first, J.nst - 1);
    fprintf(stderr, "  kill at %.1f s; loss %.4f (one process %.4f); joiner from step %d\n", tk, la, lr, first);
    unload(&A), unload(&B), unload(&J), unload(&R);
    finish(bad, (const char *[]){"coord.log", "a.log", "b.log", "k.log", "j.log", nullptr});
    return bad;
}
NWC_TEST(net_kill_join);

/* the coordinator killed mid-run and started again on the same port: the workers reconnect, redo the collective in
   flight and end exactly where an undisturbed run does; with chaos (drops, delays, corrupted frames) too */
static int test_net_coord_restart(void)
{
    if (setup()) return 1;
    int bad = 0;
    pid_t c = coord_start(nullptr);
    const char *e0[] = {"NWC_NET_SLOT=0", "NWC_TEST_SLEEP_MS=40", nullptr}, *e1[] = {"NWC_NET_SLOT=1", "NWC_TEST_SLEEP_MS=40", nullptr};
    pid_t a = worker("a", 40, 4, e0), b = worker("b", 40, 4, e1);
    while (steps_done("a") < 12 && !expired) usleep(10000);
    coord_stop(c);
    usleep(1500000);
    settle_env = "NWC_NET_SETTLE=3";
    c = coord_start(nullptr);
    settle_env = "NWC_NET_SETTLE=0";
    CHECK(!reap(a, 180) && !reap(b, 180), "a worker failed");
    coord_stop(c);
    c = coord_start(nullptr);
    const char *x0[] = {"NWC_NET_SLOT=0", "NWC_NET_CHAOS=drop=0.03,delay=3,corrupt=0.02", nullptr}, *x1[] = {"NWC_NET_SLOT=1", "NWC_NET_CHAOS=drop=0.03,delay=3,corrupt=0.02", nullptr};
    a = worker("xa", 40, 4, x0), b = worker("xb", 40, 4, x1);
    CHECK(!reap(a, 180) && !reap(b, 180), "a chaos worker failed");
    coord_stop(c);
    c = coord_start(nullptr);
    a = worker("ra", 40, 4, (const char *[]){"NWC_NET_SLOT=0", nullptr}), b = worker("rb", 40, 4, (const char *[]){"NWC_NET_SLOT=1", nullptr});
    CHECK(!reap(a, 180) && !reap(b, 180), "a reference worker failed");
    coord_stop(c);
    res A = {0}, B = {0}, XA = {0}, RA = {0};
    CHECK(!load("a", &A) && !load("b", &B) && !load("xa", &XA) && !load("ra", &RA), "results missing");
    CHECK(pdiff(&A, &B) == 0, "workers differ after the restart: %g", pdiff(&A, &B));
    CHECK(pdiff(&A, &RA) == 0, "restart vs undisturbed: %g", pdiff(&A, &RA));
    CHECK(pdiff(&XA, &RA) == 0, "chaos vs undisturbed: %g", pdiff(&XA, &RA));
    unload(&A), unload(&B), unload(&XA), unload(&RA);
    finish(bad, (const char *[]){"coord.log", "a.log", "b.log", "xa.log", "xb.log", nullptr});
    return bad;
}
NWC_TEST(net_coord_restart);

/* a run killed at step 7 (checkpoints every 2 steps, in the background) and started again resumes from its checkpoint
   and reads the same samples (an epoch-permuted dataset of 50) as an undisturbed run, ending at the same weights; alone
   and as two DiLoCo workers */
static int test_net_resume(void)
{
    if (setup()) return 1;
    int bad = 0;
    char cd[512], ce[600], cd2[512], ce2[600];
    snprintf(cd, sizeof cd, "%s/ck", dir), snprintf(ce, sizeof ce, "NWC_CKPT_DIR=%s", cd);
    const char *e[] = {"NWC_NET=", "NWC_TEST_DATASET=50", "NWC_CKPT_EVERY=2", ce, "NWC_TEST_DIE_AT=7", nullptr};
    pid_t p = worker("res", 12, 4, e);
    reap(p, 230);
    e[4] = nullptr;
    p = worker("res", 12, 4, e);
    CHECK(!reap(p, 230), "the resumed run failed");
    p = worker("one", 12, 4, (const char *[]){"NWC_NET=", "NWC_TEST_DATASET=50", nullptr});
    CHECK(!reap(p, 230), "the undisturbed run failed");
    res R = {0}, O = {0};
    CHECK(!load("res", &R) && !load("one", &O), "results missing");
    CHECK(R.nst == 12 && O.nst == 12, "steps %d %d", R.nst, O.nst);
    for (int s = 0; s < 12 && !bad; s++) CHECK(R.idx[s] && O.idx[s] && !strcmp(R.idx[s], O.idx[s]), "step %d reads other samples", s);
    CHECK(pdiff(&R, &O) == 0, "resumed vs undisturbed: %g", pdiff(&R, &O));
    unload(&R), unload(&O);
    /* DiLoCo, two workers, H 2: both killed after round 3 and restarted */
    pid_t c = coord_start(nullptr);
    snprintf(cd2, sizeof cd2, "%s/ck2", dir), snprintf(ce2, sizeof ce2, "NWC_CKPT_DIR=%s", cd2), snprintf(ce, sizeof ce, "NWC_CKPT_DIR=%s/ck1", dir);
    const char *d0[] = {"NWC_NET_SLOT=0", "NWC_NET_MODE=diloco", "NWC_DILOCO_H=2", "NWC_DILOCO_ADAPT=0", "NWC_TEST_DATASET=50", "NWC_CKPT_EVERY=1", ce, "NWC_TEST_DIE_AT=7", nullptr};
    const char *d1[] = {"NWC_NET_SLOT=1", "NWC_NET_MODE=diloco", "NWC_DILOCO_H=2", "NWC_DILOCO_ADAPT=0", "NWC_TEST_DATASET=50", "NWC_CKPT_EVERY=1", ce2, "NWC_TEST_DIE_AT=7", nullptr};
    pid_t a = worker("da", 12, 4, d0), b = worker("db", 12, 4, d1);
    reap(a, 230), reap(b, 230);
    /* (their slots free again before they come back for them: the slot orders the data. A fixed 1.5 s was not enough
       when the coordinator stalled: the restarted workers took slots 2 and 3 and read other samples) */
    CHECK(!coord_logged("slot 0 (da) gone", 60) && !coord_logged("slot 1 (db) gone", 60), "the killed workers' slots stay taken");
    d0[7] = d1[7] = nullptr;
    a = worker("da", 12, 4, d0), b = worker("db", 12, 4, d1);
    CHECK(!reap(a, 230) && !reap(b, 230), "resumed DiLoCo workers failed");
    d0[6] = d1[6] = nullptr;
    coord_stop(c);
    c = coord_start(nullptr);
    a = worker("ua", 12, 4, d0), b = worker("ub", 12, 4, d1);
    CHECK(!reap(a, 230) && !reap(b, 230), "undisturbed DiLoCo workers failed");
    coord_stop(c);
    res DA = {0}, UA = {0};
    CHECK(!load("da", &DA) && !load("ua", &UA), "DiLoCo results missing");
    for (int s = 0; s < 12 && !bad; s++) CHECK(DA.idx[s] && UA.idx[s] && !strcmp(DA.idx[s], UA.idx[s]), "DiLoCo step %d reads other samples", s);
    CHECK(pdiff(&DA, &UA) < 1e-6, "DiLoCo resumed vs undisturbed: %g", pdiff(&DA, &UA));
    unload(&DA), unload(&UA);
    finish(bad, (const char *[]){"res.log", "coord.log", "da.log", "db.log", nullptr});
    return bad;
}
NWC_TEST_F(net_resume, NWC_T_QUICK);

/* an elastic resume: a run on 2 replicas (a batch of 4, 2 rows each) killed at step 7 goes on from its checkpoint on 1 replica
   with 2 micro-batches of 2 (the same global batch, the gradients accumulated and all-reduced once), and on 4 replicas of 1
   row, and ends where an undisturbed 2-replica run does; the micro-batch path itself against the plain one (2 replicas, 2
   micro-batches of 2 = 4 replicas of 1) */
static int test_net_elastic(void)
{
    if (setup()) return 1;
    int bad = 0;
    char ce[600], ce2[600];
    snprintf(ce, sizeof ce, "NWC_CKPT_DIR=%s/eck", dir), snprintf(ce2, sizeof ce2, "NWC_CKPT_DIR=%s/eck2", dir);
    const char *e[] = {"NWC_NET=", "NWC_TEST_DATASET=50", "NWC_TEST_OPT=adamw", "NWC_CKPT_EVERY=2", ce, "NWC_TEST_DEVICES=2", "NWC_TEST_DIE_AT=7", nullptr};
    reap(worker("el", 12, 4, e), 230);
    e[5] = "NWC_TEST_DEVICES=1", e[6] = "NWC_TEST_ACC=2";
    CHECK(!reap(worker("el", 12, 4, e), 230), "the resumed run (1 replica, 2 micro-batches) failed");
    e[4] = ce2, e[5] = "NWC_TEST_DEVICES=2", e[6] = "NWC_TEST_DIE_AT=7";
    reap(worker("el4", 12, 4, e), 230);
    e[5] = "NWC_TEST_DEVICES=4", e[6] = nullptr;
    CHECK(!reap(worker("el4", 12, 4, e), 230), "the resumed run (4 replicas) failed");
    const char *u[] = {"NWC_NET=", "NWC_TEST_DATASET=50", "NWC_TEST_OPT=adamw", "NWC_TEST_DEVICES=2", nullptr};
    CHECK(!reap(worker("eu", 12, 4, u), 230), "the undisturbed run failed");
    const char *m[] = {"NWC_NET=", "NWC_TEST_DATASET=50", "NWC_TEST_OPT=adamw", "NWC_TEST_DEVICES=2", "NWC_TEST_ACC=2", nullptr};
    CHECK(!reap(worker("em", 12, 4, m), 230), "the micro-batched run failed");
    const char *f[] = {"NWC_NET=", "NWC_TEST_DATASET=50", "NWC_TEST_OPT=adamw", "NWC_TEST_DEVICES=4", nullptr};
    CHECK(!reap(worker("ef", 12, 4, f), 230), "the 4-replica run failed");
    res R = {0}, R4 = {0}, U = {0}, M = {0}, F = {0};
    CHECK(!load("el", &R) && !load("el4", &R4) && !load("eu", &U) && !load("em", &M) && !load("ef", &F), "results missing");
    CHECK(R.nst == 12 && R4.nst == 12 && U.nst == 12, "steps %d %d %d", R.nst, R4.nst, U.nst);
    for (int s = 0; s < 12 && !bad; s++) CHECK(R.idx[s] && U.idx[s] && !strcmp(R.idx[s], U.idx[s]), "step %d reads other samples", s);
    printf("  resumed on 1 replica x 2 micro-batches vs 2 replicas undisturbed: %.3g; on 4 replicas: %.3g; 2 x 2 micro vs 4 x 1: %.3g; "
           "loss at the end %.6f %.6f %.6f\n", pdiff(&R, &U), pdiff(&R4, &U), pdiff(&M, &F), R.loss[11], R4.loss[11], U.loss[11]);
    CHECK(pdiff(&R, &U) < 1e-6 && pdiff(&R4, &U) < 1e-6 && pdiff(&M, &F) < 1e-6, "elastic runs differ");
    unload(&R), unload(&R4), unload(&U), unload(&M), unload(&F);
    finish(bad, (const char *[]){"el.log", "el4.log", "eu.log", "em.log", "ef.log", nullptr});
    return bad;
}
NWC_TEST_F(net_elastic, NWC_T_QUICK);

/* fp8 gradients with error feedback converge as f32 ones do (adamw, sync, two workers); bf16 too */
static int test_net_ef(void)
{
    if (setup()) return 1;
    int bad = 0;
    double l[3];
    res A0 = {0};
    for (int c = 0; c < 3; c++) {
        const pid_t co = coord_start(nullptr);
        const char *cod = c == 0 ? "NWC_NET_CODEC=f32" : c == 1 ? "NWC_NET_CODEC=fp8" : "NWC_NET_CODEC=bf16";
        char na[8], nb[8];
        snprintf(na, sizeof na, "a%d", c), snprintf(nb, sizeof nb, "b%d", c);
        const pid_t a = worker(na, 60, 4, (const char *[]){cod, "NWC_TEST_OPT=adamw", nullptr}), b = worker(nb, 60, 4, (const char *[]){cod, "NWC_TEST_OPT=adamw", nullptr});
        CHECK(!reap(a, 230) && !reap(b, 230), "worker failed (%s)", cod);
        coord_stop(co);
        res A = {0}, B = {0};
        CHECK(!load(na, &A) && !load(nb, &B), "results missing");
        CHECK(pdiff(&A, &B) == 0, "%s: the workers differ", cod);
        l[c] = 0.5 * (final_loss(&A, 10) + final_loss(&B, 10));
        if (!c) A0 = A;
        else {
            CHECK(pdiff(&A, &A0) > 1e-5, "%s: the same weights as f32", cod);
            unload(&A);
        }
        unload(&B);
    }
    fprintf(stderr, "  final loss: f32 %.5f, fp8 + error feedback %.5f, bf16 %.5f\n", l[0], l[1], l[2]);
    CHECK(l[1] < 1.15 * l[0] + 1e-3 && l[2] < 1.1 * l[0] + 1e-3, "compressed runs converge worse");
    unload(&A0);
    finish(bad, (const char *[]){"coord.log", "a1.log", nullptr});
    return bad;
}
NWC_TEST_F(net_ef, NWC_T_QUICK);

/* the job queue: jobs run once each; a job whose worker is killed runs again elsewhere; the queue survives a restart of
   the coordinator */
static int jobs_cmd(const char *const *args, char *out, size_t on)
{
    char p[512];
    snprintf(p, sizeof p, "%s/jobs.txt", dir);
    unlink(p);
    const pid_t c = spawn("jobs.txt", nullptr, args);
    const int r = reap(c, 20);
    FILE *f = fopen(p, "r");
    out[0] = 0;
    if (f) out[fread(out, 1, on - 1, f)] = 0, fclose(f);
    return r;
}
static int test_net_jobs(void)
{
    if (setup()) return 1;
    int bad = 0;
    pid_t c = coord_start("cs");
    char out[8192], cmd[600];
    for (int i = 0; i < 3; i++) {
        snprintf(cmd, sizeof cmd, "echo job%d >> %s/ran.txt", i, dir);
        jobs_cmd((const char *[]){"jobs", hp, "add", cmd, nullptr}, out, sizeof out);
    }
    snprintf(cmd, sizeof cmd, "touch %s/long.started; sleep 3; echo long >> %s/ran.txt", dir, dir);
    jobs_cmd((const char *[]){"jobs", hp, "add", cmd, nullptr}, out, sizeof out);
    char wd[600];
    snprintf(wd, sizeof wd, "NWC_WORK_DIR=%s", dir);
    const char *we[] = {netenv, "NWC_NET_HB=0.2", "NWC_NET_TIMEOUT=3", wd, nullptr};
    pid_t w1 = spawn("w1.log", we, (const char *[]){"work", hp, nullptr});
    char ls[600];
    snprintf(ls, sizeof ls, "%s/long.started", dir);
    for (int i = 0; i < 1000 && access(ls, F_OK); i++) usleep(20000);
    kill(w1, SIGKILL), reap(w1, 5);   /* (the long job dies with it) */
    coord_stop(c);
    c = coord_start("cs");   /* the queue from the journal */
    pid_t w2 = spawn("w2.log", we, (const char *[]){"work", hp, nullptr});
    const double t0 = nn_now();
    int done = 0;
    while (!done && !expired && nn_now() < t0 + 120) {   /* (a loaded machine: other suites alongside) */
        jobs_cmd((const char *[]){"jobs", hp, "list", nullptr}, out, sizeof out);
        done = !strstr(out, "pending") && !strstr(out, "running") && strstr(out, "job 3");
        usleep(200000);
    }
    CHECK(done, "jobs not done:\n%s", out);
    kill(w2, SIGKILL), reap(w2, 5);
    coord_stop(c);
    char rp[600], buf[256] = "";
    snprintf(rp, sizeof rp, "%s/ran.txt", dir);
    FILE *f = fopen(rp, "r");
    if (f) buf[fread(buf, 1, sizeof buf - 1, f)] = 0, fclose(f);
    int n[4] = {0};
    for (char *s = buf; (s = strstr(s, "job")); s += 3) n[s[3] - '0' < 3 ? s[3] - '0' : 3]++;
    CHECK(n[0] == 1 && n[1] == 1 && n[2] == 1 && strstr(buf, "long") && !strstr(strstr(buf, "long") + 4, "long"), "jobs ran: %s", buf);
    finish(bad, (const char *[]){"coord.log", "w1.log", "w2.log", nullptr});
    return bad;
}
NWC_TEST(net_jobs);

/* strays on the coordinator's port while a job runs: a peer that connects and says nothing, one sending garbage, half a
   header, a well-formed frame under another job's token and one with none, a peer that sends and then lingers. None of
   them becomes a member or holds up a collective: the workers finish, equal to each other and to a run without strays */
static int stray(const char *token, int kind)
{
    const int fd = nn_connect(hp, 2);
    if (fd < 0) return -1;
    if (kind == 0) return fd;   /* silent */
    if (kind == 1) {
        char g[200];
        for (int i = 0; i < 200; i++) g[i] = (char)(i * 37 + 11);
        if (write(fd, g, sizeof g) < 0) {}
        return fd;
    }
    if (kind == 2) {   /* half of a header */
        const uint32_t m = NF_MAGIC;
        char h[30] = {0};
        memcpy(h, &m, 4);
        if (write(fd, h, sizeof h) < 0) {}
        return fd;
    }
    char *old = getenv("NWC_NET_TOKEN") ? strdup(getenv("NWC_NET_TOKEN")) : nullptr;
    if (token) setenv("NWC_NET_TOKEN", token, 1);
    else unsetenv("NWC_NET_TOKEN");
    nconn c;
    nconn_init(&c, fd);
    nconn_send(&c, NM_HELLO, 0x1234, 0, 0, (uint64_t)-1, 0, 0, "stray\0x", 8, 0);   /* (a HELLO that would take a slot) */
    for (int i = 0; i < 50 && nconn_want_write(&c); i++) nconn_flush(&c), usleep(1000);
    if (old) setenv("NWC_NET_TOKEN", old, 1);
    else unsetenv("NWC_NET_TOKEN");
    free(old);
    c.fd = -1;   /* (kept open by the caller) */
    nconn_close(&c);
    return fd;
}
static int test_net_foreign(void)
{
    if (setup()) return 1;
    int bad = 0;
    setenv("NWC_NET_HANDSHAKE", "1", 1);
    pid_t c = coord_start(nullptr);
    const char *e0[] = {"NWC_NET_SLOT=0", "NWC_TEST_SLEEP_MS=60", nullptr}, *e1[] = {"NWC_NET_SLOT=1", "NWC_TEST_SLEEP_MS=60", nullptr};
    pid_t a = worker("a", 30, 4, e0), b = worker("b", 30, 4, e1);
    int fds[16], nf = 0;
    for (int round = 0; round < 3; round++) {
        while (steps_done("a") < 3 + 5 * round && !expired) usleep(10000);
        for (int k = 0; k < 5; k++) fds[nf++] = stray(k == 3 ? "another-job" : nullptr, k);
        if (round == 0) fds[nf++] = stray("another-job", 3);
    }
    CHECK(!reap(a, 100) && !reap(b, 100), "a worker failed with strays about");
    for (int i = 0; i < nf; i++)
        if (fds[i] >= 0) close(fds[i]);
    coord_stop(c);
    c = coord_start(nullptr);
    pid_t ra = worker("ra", 30, 4, (const char *[]){"NWC_NET_SLOT=0", "NWC_TEST_SLEEP_MS=60", nullptr}),
          rb = worker("rb", 30, 4, (const char *[]){"NWC_NET_SLOT=1", "NWC_TEST_SLEEP_MS=60", nullptr});
    CHECK(!reap(ra, 100) && !reap(rb, 100), "a reference worker failed");
    coord_stop(c);
    res A = {0}, B = {0}, R = {0};
    CHECK(!load("a", &A) && !load("b", &B) && !load("ra", &R), "results missing");
    CHECK(pdiff(&A, &B) == 0, "workers differ: %g", pdiff(&A, &B));
    CHECK(pdiff(&A, &R) == 0, "strays vs none: %g", pdiff(&A, &R));
    unload(&A), unload(&B), unload(&R);
    unsetenv("NWC_NET_HANDSHAKE");
    finish(bad, (const char *[]){"coord.log", "a.log", "b.log", "ra.log", nullptr});
    return bad;
}
NWC_TEST(net_foreign);
