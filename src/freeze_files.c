/* The sources a frozen program is built from (frozen/, the zarr reader, the CPU pool, the public headers), embedded in libnwc
   so nt_freeze_write can copy them next to the generated code. */
#include <stddef.h>

/* (one array each: #embed, then the terminating zero) */
static const char f_rt_h[] = {
#embed "../frozen/rt.h"
    , 0};
static const char f_rt_c[] = {
#embed "../frozen/rt.c"
    , 0};
static const char f_main_c[] = {
#embed "../frozen/main.c"
    , 0};
static const char f_pool_c[] = {
#embed "pool.c"
    , 0};
static const char f_data_c[] = {
#embed "../lib/data.c"
    , 0};
static const char f_volcomp_h[] = {
#embed "../third_party/volcomp/volcomp.h"
    , 0};
static const char f_nt_h[] = {
#embed "../include/nt.h"
    , 0};
static const char f_nt_data_h[] = {
#embed "../include/nt_data.h"
    , 0};

/* nt_export_c's template (export.c) */
const char nwc_one_c[] = {
#embed "../frozen/one.c"
    , 0};

const struct { const char *name, *text; size_t n; } nwc_frozen_files[] = {
    {"rt.h", f_rt_h, sizeof f_rt_h - 1},       {"rt.c", f_rt_c, sizeof f_rt_c - 1},       {"main.c", f_main_c, sizeof f_main_c - 1},
    {"pool.c", f_pool_c, sizeof f_pool_c - 1}, {"data.c", f_data_c, sizeof f_data_c - 1}, {"nt.h", f_nt_h, sizeof f_nt_h - 1},
    {"nt_data.h", f_nt_data_h, sizeof f_nt_data_h - 1}, {"volcomp.h", f_volcomp_h, sizeof f_volcomp_h - 1}, {nullptr, nullptr, 0}};
