/* nt_wds: surface-supervised 3D training data, the winding surface model's (lib/wds.c), ported from ScrollPrize/villa 514d256b8
 * vesuvius/src/vesuvius/neural_tracing/winding_models: atlas_winding/dataset.py (the window index, the train / val split by
 * held-out tiles, surface drawing and the band / code / normal / point targets), atlas_surface/dataset.py (JointAtlasDataset:
 * canonical sheet grids, jitter, the 48 flips and transposes, unlabelled and pseudo-sheet crops) and atlas_surface/geometry.py.
 *
 * Surfaces are surface-compressor files (.sfc, third_party/sfc): a tifxyz grid of (x, y, z) per vertex, invalid vertices -1,
 * meta.json as the container's metadata. villa's surfaces are dense auto-traced patches (its quads must be under 6 voxels to be
 * drawn); published segments are stored at 1/scale voxels per vertex (20 at scale 0.05), so a reader can upsample the grid by an
 * integer factor (bilinear within each quad, a vertex valid when the quad's corners it depends on are). */
#ifndef NT_WDS_H
#define NT_WDS_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char *nt_wds_error(void);   /* the last failure on this thread */

/* a tifxyz surface: rows x cols vertices, xyz[(r * cols + c) * 3 + {x, y, z}], invalid ones -1 (valid[] 0) */
typedef struct {
    int64_t rows, cols;
    float *xyz;
    uint8_t *valid;
    double scale[2];       /* meta.json's (x, y): stored vertices per voxel */
    double bbox[6];        /* x0 y0 z0 x1 y1 z1 (NaN without one) */
    double area;           /* area_vx2 (0 without) */
    char *meta;            /* the metadata as stored */
} nt_surf;
int nt_surf_read(const char *path, nt_surf *s);           /* 0 or -1; a .sfc */
int nt_surf_meta(const char *path, nt_surf *s);           /* only the metadata (no grid) */
void nt_surf_upsample(const nt_surf *in, int k, int64_t r0, int64_t r1, int64_t c0, int64_t c1, nt_surf *out);   /* rows r0..r1 */
void nt_surf_free(nt_surf *s);
int nt_surf_upsample_for(double scale);                   /* the factor for 3-voxel quads at this scale: ceil(1 / (3 scale)) */

/* the window index (build_or_load_window_index): side^3 cells meeting a patch's bbox, split by blake2s-held 1024^3 tiles with a
 * 256 guard, the train windows shuffled and up to max_val val windows (85% multi-patch) by Python's random.Random(42). A
 * sheets config is villa's: {"data": {"patches_dir": [...], "patch_volumes": [...]}}, a patches dir holding .sfc files (the
 * scroll its parent's name). The index is JSON in villa's layout, written to index_path, or read from it when it exists. */
typedef struct { char *path; double lo[3], hi[3], area; } nt_wds_patch;
typedef struct { char *scroll, *volume; int npatch; nt_wds_patch *patch; } nt_wds_scroll;
typedef struct { int scroll; int64_t low[3]; int n; } nt_wds_window;   /* low: x y z */
typedef struct {
    int side, nscroll, ntrain, nval;
    nt_wds_scroll *scroll;
    nt_wds_window *train, *val;
} nt_wds_index;
enum { NT_WDS_BIG_PATCHES = 1 };   /* flags: a patch whose bbox spans over 512 cells (villa leaves it out) adds the cells its
                                      valid vertices are in (published segments are large) */
int nt_wds_index_build(const char *sheets_config, const char *index_path, int side, int max_val, int flags, nt_wds_index *ix);
int nt_wds_index_load(const char *index_path, nt_wds_index *ix);
void nt_wds_index_free(nt_wds_index *ix);

/* pieces, exposed for tests and parity checks */
int nt_wds_tile_held(const char *scroll, int64_t tx, int64_t ty, int64_t tz);
void nt_blake2s(const void *in, size_t n, uint8_t *out, int outlen);
void nt_wds_pyshuffle(uint32_t seed, int *v, int n);          /* random.Random(seed).shuffle(v) */
int nt_wds_pyfloat(char *buf, size_t n, double x);            /* repr(x) */

#ifdef __cplusplus
}
#endif
#endif
