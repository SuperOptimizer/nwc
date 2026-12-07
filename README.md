# nwc

network compiler: neural nets for the Vesuvius Challenge, written as plain C against a lazy tensor API (`include/nt.h`),
compiled into fused C / CUDA C / PTX kernels by microc's `mcc`.

    make                      build/nwc and build/libnwc.a (MCC defaults to ~/.local/mcc/mcc)
    build/nwc test [name...]  the tests
    make examples             build/examples/* (tinyconv: a 3D conv net segmenting sheets)

A program builds each training step with `nt_*` calls between `nt_step_begin` / `nt_step_end`; nothing runs until the
step ends. `nt_grad` differentiates the graph, `nt_opt_step` adds the optimiser update, and `nt_step_end` computes the
outputs and assignments. `NWC_BACKEND` picks how: `cpu` (default) and `gpu` compile the step, `ref` runs the reference
interpreter (`src/ref.c`, double precision), the oracle every compiled kernel is tested against.

Compiling a step: the graph is serialised to a canonical key; a step with a key seen before replays its program. A new
one is lowered (`src/lower.c`: movement ops become index arithmetic, elementwise chains fuse into their consumer,
reductions / matmul / conv are kernels), its kernels are written as C or CUDA C (`src/emit.c`) over hash-consed scalar
expressions with bounds and div/mod simplification (`src/expr.c`), compiled by mcc through the cache in `~/.cache/nwc`
(`NWC_CACHE`; `NWC_KEEP_SOURCE=1` keeps the generated source there) and loaded with dlopen or as PTX (`src/jit.c`).

| file | what |
|---|---|
| `include/nt.h` | the API |
| `src/graph.c` | nodes, shape rules, builders, steps, parameters |
| `src/ref.c` | reference interpreter |
| `src/lower.c`, `src/expr.c`, `src/emit.c` | lowering, scalar expressions, C / CUDA emitters |
| `src/jit.c`, `src/cc.c`, `src/pool.c` | program cache and runtime, mcc compile cache, CPU thread pool |
| `src/grad.c` | reverse-mode autodiff (the backward pass is ordinary nodes) |
| `lib/nn.c`, `lib/optim.c` | layers, losses, norms, attention; SGD, AdamW, EMA |
| `third_party/ultra` | fp / bf16 / MX4 helpers vendored from ultra (commit in `COMMIT`) |

Tests register with `NWC_TEST(name)` after `static int test_name(void)` (0 pass, `NWC_SKIP` skip) in any `*_test.c`.

## Running on the GPU (WSL2)
mcuda finds the NVIDIA driver through `LD_LIBRARY_PATH=/usr/lib/wsl/lib`; without it, it silently uses its CPU emulator.
`MCUDA_BACKEND=gpu` turns that fallback into an error.

## microc notes
Things nwc works around that belong in microc:
- a static program's dlopen gives a shared object only the GNU-ABI table of glibcabi.c, so generated CPU kernels get
  their math (expf, tanhf, ...) through a table nwc fills (`struct nwc_libm`);
- mcuda caches a launch by the address of the kernel name, so nwc passes interned names;
- mcuda keeps every module record and its PTX forever (no unregister), so nwc never frees them.
