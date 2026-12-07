/* Training end to end on the reference: a small MLP learns two interleaved spirals; AdamW and SGD against hand-computed steps. */
#include <math.h>
#include <stdio.h>
#include "../src/nwc.h"
#include "../third_party/ultra/fp.h"

enum { NPTS = 256, HID = 32 };

static void spirals(float *x, int32_t *y)
{
    for (int i = 0; i < NPTS; i++) {
        const int c = i & 1;
        const double r = (double)(i / 2) / (NPTS / 2) * 4 + 0.3, a = r * 1.6 + c * 3.14159265358979;
        x[2 * i] = (float)(r * cos(a) / 4), x[2 * i + 1] = (float)(r * sin(a) / 4), y[i] = c;
    }
}

/* returns the final accuracy (and the first and last loss) after `steps` full-batch steps */
double nwc_train_spirals(int kind, int steps, double lr, double *loss0, double *loss1)
{
    float x[2 * NPTS];
    int32_t y[NPTS];
    spirals(x, y);
    nt W1 = nt_param("W1", 2, (int64_t[]){2, HID}), b1 = nt_param("b1", 1, (int64_t[]){HID});
    nt W2 = nt_param("W2", 2, (int64_t[]){HID, HID}), b2 = nt_param("b2", 1, (int64_t[]){HID});
    nt W3 = nt_param("W3", 2, (int64_t[]){HID, 2}), b3 = nt_param("b3", 1, (int64_t[]){2});
    nt_init_he(W1, 2, 1), nt_init_he(W2, HID, 2), nt_init_he(W3, HID, 3);
    nt ps[6] = {W1, b1, W2, b2, W3, b3};
    nt_opt o;
    nt_opt_init(&o, kind, 6, ps);
    o.lr = lr, o.momentum = kind == NT_SGD ? 0.9 : 0;
    float lossv = 0, logits[2 * NPTS];
    for (int s = 0; s < steps; s++) {
        nt_step_begin();
        nt X = nt_input(NT_F32, 2, (int64_t[]){NPTS, 2}, x), Y = nt_input(NT_I32, 1, (int64_t[]){NPTS}, y);
        nt h = nt_relu(nt_linear(X, W1, b1));
        h = nt_relu(nt_linear(h, W2, b2));
        nt z = nt_linear(h, W3, b3);
        nt loss = nt_mean_all(nt_cross_entropy(z, Y));
        nt g[6];
        nt_grad(loss, 6, ps, g);
        nt_opt_step(&o, g);
        nt_out(loss, &lossv), nt_out(z, logits);
        nt_step_end();
        if (s == 0) *loss0 = lossv;
    }
    *loss1 = lossv;
    int right = 0;
    for (int i = 0; i < NPTS; i++) right += (logits[2 * i + 1] > logits[2 * i]) == y[i];
    nt_opt_free(&o);
    return (double)right / NPTS;
}

static int test_train_spirals(void)
{
    double l0, l1;
    const double acc = nwc_train_spirals(NT_ADAMW, 400, 0.01, &l0, &l1);
    printf("  adamw: loss %.4f -> %.4f, accuracy %.3f\n", l0, l1, acc);
    nt_free_all();
    double m0, m1;
    const double acc2 = nwc_train_spirals(NT_SGD, 400, 0.05, &m0, &m1);
    printf("  sgd:   loss %.4f -> %.4f, accuracy %.3f\n", m0, m1, acc2);
    return !(fp_le(0.97, acc) && fp_lt(l1, 0.1 * l0) && fp_lt(m1, 0.8 * m0));
}
NWC_TEST(train_spirals);

/* two AdamW steps with weight decay against the formula, in double */
static int test_adamw_exact(void)
{
    nt p = nt_param("p", 1, (int64_t[]){3});
    nt_param_set(p, (float[]){1, -2, 0.5f});
    nt_opt o;
    nt_opt_init(&o, NT_ADAMW, 1, &p);
    o.lr = 0.1, o.wd = 0.01;
    const float gv[2][3] = {{0.3f, -1, 2}, {-0.5f, 0.25f, 1}};
    double ref[3] = {1, -2, 0.5}, m[3] = {0}, v[3] = {0};
    for (int s = 0; s < 2; s++) {
        nt_step_begin();
        nt g = nt_input(NT_F32, 1, (int64_t[]){3}, gv[s]);
        nt_opt_step(&o, &g);
        nt_step_end();
        for (int i = 0; i < 3; i++) {
            m[i] = 0.9 * m[i] + 0.1 * gv[s][i], v[i] = 0.999 * v[i] + 0.001 * gv[s][i] * gv[s][i];
            const double mh = m[i] / (1 - pow(0.9, s + 1)), vh = v[i] / (1 - pow(0.999, s + 1));
            ref[i] -= 0.1 * (mh / (sqrt(vh) + 1e-8) + 0.01 * ref[i]);
        }
    }
    float got[3];
    nt_param_get(p, got);
    nt_opt_free(&o);
    int bad = 0;
    for (int i = 0; i < 3; i++)
        if (!fp_le(fabs(got[i] - ref[i]), 1e-6)) printf("  p[%d] = %.9g, want %.9g\n", i, got[i], ref[i]), bad = 1;
    return bad;
}
NWC_TEST(adamw_exact);
