/* 7. villawind (ufsm src/villawind_net.c, inference in ufsm): vwt with 6 heads of 32, relative-distance bias clamped at 128
   instead of RoPE, MLP 768 (see vwt.c). Real: 128 x 128 x 384. */
#define NET_NAME "villawind"
#define VILLA
#include "vwt.c"
