/* nt_sample3 (include/nt_sample3.h) */
#include "nt_sample3.h"

static nt axis(nt p, int a, const int64_t od[3])   /* [3][od] -> its a-th coordinate [od] */
{
    return nt_reshape(nt_slice(p, (int64_t[]){a, 0, 0, 0}, (int64_t[]){a + 1, od[0], od[1], od[2]}), 3, od);
}
static nt in01(nt i, int64_t n)   /* 1 where 0 <= i < n (i whole, f32), else 0 */
{
    return nt_mul(nt_cast(nt_ge(i, nt_const(0)), NT_F32), nt_cast(nt_lt(i, nt_const((double)n)), NT_F32));
}
/* vol.flat at whole positions (i0, i1, i2), fill where outside */
static nt at(nt vf, const int64_t d[3], nt i0, nt i1, nt i2, double fill)
{
    nt in = nt_mul(nt_mul(in01(i0, d[0]), in01(i1, d[1])), in01(i2, d[2]));
    nt c0 = nt_cast(nt_clamp(i0, 0, (double)(d[0] - 1)), NT_I32), c1 = nt_cast(nt_clamp(i1, 0, (double)(d[1] - 1)), NT_I32),
       c2 = nt_cast(nt_clamp(i2, 0, (double)(d[2] - 1)), NT_I32);
    nt idx = nt_add(nt_mul(nt_add(nt_mul(c0, nt_full(NT_I32, 0, nullptr, (double)d[1])), c1), nt_full(NT_I32, 0, nullptr, (double)d[2])), c2);
    nt v = nt_gather(vf, idx);
    if (nt_type(v) != NT_F32) v = nt_cast(v, NT_F32);   /* (a u8 volume gathered as u8: no f32 copy of it) */
    return fill == 0 ? nt_mul(v, in) : nt_add(nt_mul(nt_adds(v, -fill), in), nt_const(fill));
}
nt nt_sample3(nt vol, nt lat, const int64_t od[3], int mode, double fill, nt *mask)
{
    const int64_t d[3] = {nt_dim(vol, 0), nt_dim(vol, 1), nt_dim(vol, 2)};
    const int64_t nk[3] = {nt_dim(lat, 1), nt_dim(lat, 2), nt_dim(lat, 3)};
    nt vf = nt_reshape(vol, 1, (int64_t[]){d[0] * d[1] * d[2]});   /* (in its own type: at casts what it gathers) */
    nt p = nt_reshape(nt_upsample_linear(nt_reshape(lat, 5, (int64_t[]){1, 3, nk[0], nk[1], nk[2]}), od, 1), 4, (int64_t[]){3, od[0], od[1], od[2]});
    nt q0 = axis(p, 0, od), q1 = axis(p, 1, od), q2 = axis(p, 2, od);
    nt n0 = nt_floor(nt_adds(q0, 0.5)), n1 = nt_floor(nt_adds(q1, 0.5)), n2 = nt_floor(nt_adds(q2, 0.5));
    if (mask) *mask = nt_mul(nt_mul(in01(n0, d[0]), in01(n1, d[1])), in01(n2, d[2]));
    if (mode == NT_S3_NEAREST) return at(vf, d, n0, n1, n2, fill);
    nt f0 = nt_floor(q0), f1 = nt_floor(q1), f2 = nt_floor(q2);
    nt a0 = nt_sub(q0, f0), a1 = nt_sub(q1, f1), a2 = nt_sub(q2, f2);
    nt g0 = nt_adds(f0, 1), g1 = nt_adds(f1, 1), g2 = nt_adds(f2, 1);
    /* (the reference's order: along x, then y, then z, each a + t (b - a)) */
    nt x00 = nt_add(at(vf, d, f0, f1, f2, fill), nt_mul(a2, nt_sub(at(vf, d, f0, f1, g2, fill), at(vf, d, f0, f1, f2, fill))));
    nt x01 = nt_add(at(vf, d, f0, g1, f2, fill), nt_mul(a2, nt_sub(at(vf, d, f0, g1, g2, fill), at(vf, d, f0, g1, f2, fill))));
    nt x10 = nt_add(at(vf, d, g0, f1, f2, fill), nt_mul(a2, nt_sub(at(vf, d, g0, f1, g2, fill), at(vf, d, g0, f1, f2, fill))));
    nt x11 = nt_add(at(vf, d, g0, g1, f2, fill), nt_mul(a2, nt_sub(at(vf, d, g0, g1, g2, fill), at(vf, d, g0, g1, f2, fill))));
    nt y0 = nt_add(x00, nt_mul(a1, nt_sub(x01, x00))), y1 = nt_add(x10, nt_mul(a1, nt_sub(x11, x10)));
    return nt_add(y0, nt_mul(a0, nt_sub(y1, y0)));
}
