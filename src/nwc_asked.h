/* included after cuda_runtime.h and jit.h: each allocation asked of the driver keeps its size, for nwc_refused's message (jit.c) */
#pragma once
#define cudaMalloc(p, n) (nwc_asked = (n), cudaMalloc((p), nwc_asked))
#define cudaMallocHost(p, n) (nwc_asked = (n), cudaMallocHost((p), nwc_asked))
#define cudaHostAlloc(p, n, f) (nwc_asked = (n), cudaHostAlloc((p), nwc_asked, (f)))
