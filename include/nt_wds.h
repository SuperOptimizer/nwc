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
int nt_wds_index_save(const char *index_path, const nt_wds_index *ix);   /* villa's JSON (a temporary file, then renamed) */
void nt_wds_index_free(nt_wds_index *ix);

/* JointAtlasDataset (atlas_surface/dataset.py): a side^3 cube with the winding targets (_build_crop_targets: band, code,
 * normal, stratified sheet points) and up to max_ssheets canonical grid x grid surface sheets. The defaults are joint_train's
 * with configs/atlas_joint_192_v4.json. split 0 = train (augmented: jitter, flips and transposes, random points; seeded by
 * the caller), 1 = val (villa's own: no randomness, bit for bit). Thread safe: one dataset serves several workers. */
typedef struct {
    int side, grid, max_wsheets, pts_per_sheet, max_ssheets, min_valid_verts;
    int upsample;   /* the surfaces' grid refinement: 0 nt_surf_upsample_for(scale), else this factor (1: as stored) */
    double spacing, anchor_jitter_vx, normal_jitter_deg, anchor_center_frac;
    /* the train split's other crops: villa's manifests ({"items": [{"path": .npy u8 cube}]}, unlabelled: band / code / normal
       unsupervised, no sheets; pseudo: {"items": [{"ct_path": .npy, "sheets_path": .npz of pts_zyx f16 [K][R][C][3] and valid}]},
       sheets from generate_pseudo_sheets.py: points and surface sheets, code 0) and their shares of the draws */
    const char *unlabeled_manifest, *pseudo_manifest;
    double unlabeled_fraction, pseudo_fraction;
    int force_aug, aug_flip[3], aug_perm[3];   /* parity checks: this flip and transpose, also on the val split */
} nt_wds_cfg;
void nt_wds_cfg_default(nt_wds_cfg *c);
typedef struct nt_wds nt_wds;
typedef struct {
    int side, npts, M, grid;
    uint8_t *ct, *band, *code;   /* [S][S][S] (z y x) */
    int8_t *normal;              /* [3][S][S][S]: x y z, 127 = 1 */
    float *pts_zyx;              /* [npts][3] */
    int64_t *pts_sid;            /* [npts], -1 unused */
    uint8_t *pts_valid;          /* [npts] */
    int dominant_axis, num_sheets;
    float *anchor, *frame, *gt_pts;   /* [M][3], [M][3][3] (rows t_u, t_v, n; z y x), [M][grid][grid][3] */
    uint8_t *gt_valid;                /* [M][grid][grid] */
    int64_t low[3];                   /* x y z */
    int scroll, window, kind;         /* kind: 0 labelled, 1 pseudo-sheet, 2 unlabelled */
    /* parity checks (nt_wds_get with keep set): every attempt's cube read and the surface windows it drew */
    int nattempt;
    struct nt_wds_attempt { int64_t low[3]; uint8_t *ct; int nsurf; char **path; nt_surf *grid; } *attempt;
} nt_wds_item;
nt_wds *nt_wds_open(const nt_wds_index *ix, int split, const nt_wds_cfg *cfg);
int nt_wds_len(const nt_wds *d);
int nt_wds_get(nt_wds *d, int64_t idx, uint64_t seed, int keep, nt_wds_item *out);   /* 0, or -1 (no valid cube in 20 tries) */
void nt_wds_item_free(nt_wds_item *it);
void nt_wds_close(nt_wds *d);

/* pieces, exposed for tests and parity checks */
/* scipy.ndimage.distance_transform_edt(~mask, return_indices=True)'s feature transform (its Voronoi algorithm, so its ties):
   ft[(z * H + y) * W + x][3] = the nearest mask voxel (z y x), -1 when there is none */
void nt_wds_feature_transform(const uint8_t *mask, int D, int H, int W, int32_t *ft);
char **nt_wds_manifest(const char *path, const char *k1, const char *k2, int *n);
/* a .npy (or member NAME of a .npz: stored or deflated) as its bytes: descr ("|u1", "<f2", "|b1" ...), shape; malloc'd */
void *nt_npy_read(const char *path, const char *member, char descr[16], int64_t shape[8], int *rank);
int nt_wds_tile_held(const char *scroll, int64_t tx, int64_t ty, int64_t tz);
void nt_blake2s(const void *in, size_t n, uint8_t *out, int outlen);
void nt_wds_pyshuffle(uint32_t seed, int *v, int n);          /* random.Random(seed).shuffle(v) */
int nt_wds_pyfloat(char *buf, size_t n, double x);            /* repr(x) */

#ifdef __cplusplus
}
#endif
#endif
