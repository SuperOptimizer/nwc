/* nt_data: zarr v2/v3 arrays on local disk, cropped reads, and a background crop sampler for training.
 *
 * Arrays are rank 3 (z,y,x), chunked, C order, little endian; stored as uint8/int8/uint16/int16/uint32/int32/float32/float64.
 * Codecs: raw, zstd, blosc, zlib/gzip. Not supported: sharding, F order, big endian, rank != 3 (reported by nt_data_error()).
 * Missing chunks read as the array's fill_value. Reads are thread safe. */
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
void nt_arr_close(nt_arr *);
void nt_arr_shape(const nt_arr *, int64_t shape[3]);
void nt_arr_chunks(const nt_arr *, int64_t chunks[3]);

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

#ifdef __cplusplus
}
#endif
#endif
