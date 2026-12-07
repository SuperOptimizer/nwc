# nwc

network compiler: neural nets for the Vesuvius Challenge, written as plain C against a lazy tensor API (`include/nt.h`),
compiled into fused C / CUDA C / PTX kernels by microc's `mcc`.

    make                      build/nwc and build/libnwc.a (MCC defaults to ~/.local/mcc/mcc)
    build/nwc test [name...]  the tests
    make examples             build/examples/* (tinyconv: a 3D conv net segmenting sheets)

A program builds each training step with `nt_*` calls between `nt_step_begin` / `nt_step_end`; nothing runs until the
step ends. `nt_grad` differentiates the graph, `nt_opt_step` adds the optimiser update, and `nt_step_end` computes the
outputs and assignments. Today every step runs on the reference interpreter (`src/ref.c`, double precision), which stays
as the oracle for the compiled kernels.

| file | what |
|---|---|
| `include/nt.h` | the API |
| `src/graph.c` | nodes, shape rules, builders, steps, parameters |
| `src/ref.c` | reference interpreter |
| `src/grad.c` | reverse-mode autodiff (the backward pass is ordinary nodes) |
| `lib/nn.c`, `lib/optim.c` | layers, losses, norms, attention; SGD, AdamW, EMA |
| `third_party/ultra` | fp / bf16 / MX4 helpers vendored from ultra (commit in `COMMIT`) |

Tests register with `NWC_TEST(name)` after `static int test_name(void)` (0 pass, `NWC_SKIP` skip) in any `*_test.c`.

## Running on the GPU (WSL2)
mcuda finds the NVIDIA driver through `LD_LIBRARY_PATH=/usr/lib/wsl/lib`; without it, it silently uses its CPU emulator.
`MCUDA_BACKEND=gpu` turns that fallback into an error.
