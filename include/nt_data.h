/* nt_data: zarr v2/v3 arrays on local disk, cropped reads, and a background crop sampler for training.
 *
 * Arrays are rank 3 (z,y,x), chunked, C order, little endian; stored as uint8/int8/uint16/int16/uint32/int32/float32/float64.
 * Codecs: raw, zstd, blosc, zlib/gzip, volcomp (third_party/volcomp: 128^3 chunks), crc32c; v3 sharding (sharding_indexed, index
 * at the end or start, bytes + crc32c index codecs). Not supported: F order / transpose, big endian, rank != 3 (reported by
 * nt_data_error()). Missing chunks (and chunks a shard's index lists as absent) read as the array's fill_value. Reads are thread
 * safe; a read decodes its chunks on NT_READ_THREADS threads (default: the CPUs, at most 32) and keeps them in the array's LRU
 * cache (NT_ZARR_CACHE_MB, default 1024; nt_arr_cache), so overlapping crops decode a chunk once. */
#ifndef NT_DATA_H
#define NT_DATA_H
#include <stdint.h>
#include "nt.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { NT_D_U8, NT_D_U16, NT_D_F32 } nt_dtype_host;   /* element type of the buffer a crop is read into */

typedef struct nt_arr nt_arr;
typedef struct nt_sampler nt_sampler;

const char *nt_data_error(void);   /* message of the last failure on this thread */

nt_arr *nt_arr_open(const char *path);   /* directory holding .zarray (v2) or zarr.json (v3); NULL on failure */
nt_arr *nt_arr_open_channel(const char *path, int ch);   /* a v2 rank-4 array [c, z, y, x] whose chunks hold every channel, or one channel each: channel ch */
void nt_arr_close(nt_arr *);
void nt_arr_shape(const nt_arr *, int64_t shape[3]);
void nt_arr_chunks(const nt_arr *, int64_t chunks[3]);   /* the decode unit (a shard's inner chunk) */
void nt_arr_cache(nt_arr *, int64_t bytes);              /* the decoded-chunk cache's cap (0: none kept between reads; the fastest way for u8 volcomp boxes of 512^3 and more that share little) */

/* crop = {z, y, x, d, h, w}: reads the box into dst (d*h*w elements of `as`), converting (floats round and saturate into integers).
 * Parts outside the array read as 0. Returns 0, or -1 (see nt_data_error). */
int nt_arr_read(nt_arr *, const int64_t crop[6], nt_dtype_host as, void *dst);

/* the same crop as an input tensor of shape [d,h,w]: NT_U8 for u8 data (as is), else NT_F32 (values as stored) */
nt nt_arr_input(nt_arr *, const int64_t crop[6], nt_dtype dt);

/* Background sampler: `threads` workers keep `slots` crops of size [d,h,w] filled; crop k is a pure function of (seed, k), so the
 * sequence does not depend on the thread count. A crop is centred on a random voxel whose mask value is nonzero (mask may be NULL
 * or have a different shape: the voxel maps proportionally); after 1000 misses the last candidate is used. */
nt_sampler *nt_sampler_open(nt_arr *a, nt_arr *mask, const int64_t size[3], nt_dtype_host as, int slots, int threads, uint64_t seed);
int nt_sampler_next(nt_sampler *, void *dst, int64_t origin[3]);   /* blocks for the next crop; origin (may be NULL) = {z,y,x} */
nt nt_sampler_input(nt_sampler *, int64_t origin[3]);              /* next crop as a [d,h,w] input tensor (NT_U8 or NT_F32) */
void nt_sampler_close(nt_sampler *);                               /* stops the workers; does not close the arrays */

/* a float volume [d][h][w] as a zarr v2 array (f32, raw chunks) in dir; 0 or -1 */
int nt_zarr_write(const char *dir, const int64_t shape[3], const int64_t chunk[3], const float *data);

/* ---- whole-volume inference (src/tile.c) ----
 * net(ctx, x) builds the net on x [1][cin][d][h][w] and returns [1][cout][d'][h'][w'] (its parameters made beforehand).
 * The compiler analyses the net's graph for its receptive field along each axis (convs, pools, upsamples, windows, ...): the
 * halo, the period tiles must be aligned to (strides, windows) and whether statistics over the whole input (group norm) make it
 * depend on everything; it picks the largest tile whose program fits the memory budget, runs the tiles (input crops read by a
 * thread while the device computes the previous ones), keeps only each tile's outputs whose field lies inside it (or at the
 * volume's border) and blends overlaps. Without whole-input statistics the result equals the net run on the whole volume.
 * Tiles are read (and their chunks decoded on several threads) `batch` at a time into one contiguous input while the device
 * runs the previous batch, and its outputs are scattered by another thread. */
enum { NT_BLEND_CONST, NT_BLEND_GAUSS };
enum { NT_EMPTY_ZERO, NT_EMPTY_NET };
typedef struct {
    int cin;                  /* input channels */
    nt_arr **arr;             /* one rank-3 array per input channel (read as f32), or null */
    const float *src;         /* or a host volume [cin][d][h][w] */
    const uint8_t *src_u8;    /* or a host u8 volume [cin][d][h][w]: tiles go to the device as u8 and are widened there (a quarter of
                                 f32's bytes over the bus; skip_below / below compare its values) */
    int64_t shape[3];         /* the volume (src; from the arrays when given) */
    float *dst;               /* output [cout][d'][h'][w'], or null */
    uint8_t *dst_u8;          /* or the output as bytes (store mode, src_u8, one channel at the input's scale): an output y of 0 exactly
                                 takes the input's byte, else (uint8_t)clamp((y - u8_lo) / u8_k + 0.5, 0, 255) as IEEE single
                                 (made on the device: a quarter of f32's bytes down) */
    float u8_lo, u8_k;
    const char *dst_zarr;     /* and / or a directory: one f32 zarr v2 array per output channel, <dir>/<c> */
    int64_t vram;             /* device memory budget, bytes; 0: NWC_VRAM, else 85% of the free device memory (CPU: RAM / 4) */
    int64_t tile[3];          /* 0: chosen */
    int blend;                /* NT_BLEND_CONST (default) or NT_BLEND_GAUSS */
    double sigma;             /* gaussian sigma / tile (default 0.125) */
    double overlap;           /* overlap beyond the halo, a fraction of a tile's valid core (default 0) */
    int probe;                /* the analysis' extent along the other axes (0: the first of 16, 32, 64, 128 the net builds at) */
    int verbose;
    int plan_only;            /* no input needed: choose the tile, run one tile of zeros (compiles the tile program, which nt_freeze_begin
                                 records) and return; the volume's `shape` is given */
    int64_t box[6];           /* a region of the arrays: z y x d h w (d 0: all of them) */
    int batch;                /* tiles a step (0: 1): gathered into one input [batch][cin][tile], the tile chosen for the batch */
    int64_t halo, period;     /* halo > 0: window mode, no field analysis: a tile's outputs are kept but for halo input voxels at each
                                 side (sliding windows; approximate when the net's field is wider, e.g. deep nnU-Nets); origins are
                                 multiples of period (default 32), which the net's input must be a multiple of */
    /* sparsity (docs/internals.md "Spatial sparsity"): tiles whose input is empty are not run (with a mask, not read either) */
    const char *mask_zarr;    /* occupancy: a coarse array over the whole arrays, 0 = empty (an OME-Zarr pyramid level: "<vol>/5") */
    const uint8_t *mask;      /* or a host mask [mask_shape] (any resolution: a voxel covers ceil(shape / mask_shape) voxels) */
    int64_t mask_shape[3];
    int mask_dilate;          /* coarse voxels the mask grows by (0: 1; negative: none); a tile is skipped when its whole input
                                 (valid core and halo) meets only empty coarse voxels */
    int skip_below;           /* 1: also skip tiles whose input, once read, is all <= below */
    double below;
    int empty;                /* skipped outputs: NT_EMPTY_ZERO (default) 0; NT_EMPTY_NET the net's response to a zero tile */
    int block;                /* > 0: block-sparse convs inside a tile (nt_sparse_begin), blocks of this many input voxels, active
                                 where the input has a value > below, grown by block_dilate blocks (0: 1; negative: none);
                                 outputs of inactive blocks are filled as `empty` says */
    int block_dilate;
    /* results */
    int64_t tiles_skipped;    /* the dense grid's tiles less those run */
    int64_t tiles_run;
    int stored;               /* outputs written in place (exact net, constant blend) rather than blended through weight sums */
    double read_s, wait_s, write_s;   /* reading (on the reader's thread), the device waiting for it, scattering outputs (writer's) */
    double block_frac;        /* block > 0: the fraction of active blocks over the tiles run */
    double total_s;           /* the whole call, reading and writing included */
    int cout, exact;          /* exact: no whole-input statistics, so the tiles give the whole-volume result */
    int64_t out_shape[3], scale_num[3], scale_den[3];   /* output = input x num / den along each axis */
    int64_t valid_lo[3], valid_hi[3];                   /* a tile's valid outputs: [lo, hi] of its output extent (tile_used x scale) */
    int64_t halo_lo[3], halo_hi[3], align[3];           /* input voxels a tile needs below / above its valid outputs; tile origins' period */
    int64_t tile_used[3], ntiles;
    int64_t peak_bytes;       /* the tile program's device memory: arena + parameters */
    double analyse_s, first_s, seconds, voxels_per_s;   /* analysis + tile choice, first tile (compile), the rest; throughput of the rest */
} nt_vol_opts;
typedef nt (*nt_net_fn)(void *ctx, nt x);
int nt_infer_volume(nt_net_fn net, void *ctx, nt_vol_opts *o);   /* 0, or -1 (message on stderr) */
int nt_net_field(nt_net_fn net, void *ctx, nt_vol_opts *o);      /* the analysis only: cout, exact, scale, halo, align */

/* ---- freezing (src/freeze.c): a standalone program from captured steps ----
 * nt_freeze_begin() starts recording; every step the program then runs (nt_step_end) or nt_infer_volume compiles is a program
 * of the frozen model. nt_freeze_write(dir, &opts) writes, in dir: the generated kernels (C, or CUDA C for the GPU backend), the
 * launch and arena plan, the parameter table, the runtime (rt.c, a main, the zarr reader) and a Makefile: `make` there builds
 * a program with mcc alone, no libnwc, that runs without JIT:
 *   prog run [--ckpt f] [--in name=file.bin] [--out name=file.f32]    one step of program 0 (checkpoint: nwc or safetensors; default
 *                                                                      params.nwc, the values at freeze; inputs: captured)
 *   prog train [--ckpt f] [--steps n] [--lr x] [--save f]             steps of program 0 with the optimiser's scalars (opts.opt)
 *   prog volume [--ckpt f] [--overlap x] [--gauss] --out dir|--raw file zarr...   opts.volume's tiled inference over zarr volumes
 * Name inputs and outputs of a step (nt_name, nt.h) to select them by name. The backend is the one the steps ran on (cpu or gpu). Not frozen:
 * programs with host offload (nt_set_vram) or nt_read graph breaks. Write before nt_free_all. */
typedef struct {
    const nt_vol_opts *volume;   /* a finished nt_infer_volume (plan_only is enough): the tiling the volume mode runs */
    const nt_opt *opt;           /* the optimiser the step uses: its scalars (lr, betas, t) and checkpoint metadata */
    int no_params;               /* do not write params.nwc (the current values) */
} nt_freeze_opts;
void nt_freeze_begin(void);
int nt_freeze_write(const char *dir, const nt_freeze_opts *);   /* 0, or -1 (message on stderr) */

/* ---- one C file (src/export.c) ----
 * nt_export_c(path, &opts) writes an inference step as one C11 file that gcc, clang, MSVC or mcc compiles (cc -O2 net.c -lm -ldl
 * -lpthread) and that needs nothing of nwc, mcc or CUDA's toolkit: a small C interface (its head describes it), a main, the CPU's
 * kernels as C and the GPU's as machine code of our own assembler, NVIDIA's driver library found at run time. opts.step runs one
 * step (nt_step_begin .. nt_step_end, its inputs and outputs named with nt_name); it is called once for each target. Without
 * opts.step: the step run since nt_freeze_begin, on the backend it ran on. The weights go to a safetensors file beside it.
 * Inputs
 * without a name (the tables the library makes) are fixed in the file as they were in the recorded step. Refused, with the reason on stderr: steps that assign to parameters (training), stochastic rounding, several shapes, nt_read. */
enum { NT_EXPORT_CPU = 1, NT_EXPORT_GPU = 2 };
typedef struct {
    const char *name;            /* begins the interface's names: "net" gives net_open, net_run .. (null: net) */
    void (*step)(void *ctx);
    void *ctx;
    int targets;                 /* with step: NT_EXPORT_*; 0: both on the GPU backend, else the CPU */
    int embed;                   /* the weights in the C file (base 85: 1.25 bytes a byte), not beside it; 1500 MB at most */
    const char *weights;         /* the safetensors file to write (null: path with .safetensors for .c) */
    const char *archs;           /* with step: the GPUs to write machine code for, compute capabilities as "120,89,86,80" (null: this
                                    machine's). Another generation's is compiled, not run; one our assembler does not know gets PTX */
    int ptx;                     /* each one's kernels as PTX too, which the driver compiles: of 8.x, for all later GPUs */
    const char *const *fixed;    /* names, null at the end: inputs whose data in the recorded step is put in the file */
    const char *about, *license; /* lines for the file's head: what the net is; its weights' licence */
} nt_export_opts;
int nt_export_c(const char *path, const nt_export_opts *);   /* 0, or -1 (message on stderr) */

#ifdef __cplusplus
}
#endif
#endif
