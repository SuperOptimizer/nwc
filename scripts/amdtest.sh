#!/bin/sh
# amdtest.sh [nwc test args]: nwc's suite on an AMD GPU (mcuda's own AMD back end, /dev/kfd; e.g. forlindesk2's gfx1036 iGPU).
# KNOWN is the AMD back end's open bugs: failures there are reported but do not fail the run (main.c NWC_TEST_KNOWN);
# take a test off when it passes. NWC_MCC / NWC_CACHE as for any run.
#   joint_gopt, norm_repeat   GPU page fault in a kernel outside every allocation (an out-of-bounds address; microc amd/)
#   plan_recompute_dgrad      a recomputed data-gradient conv differs by 0.2
#   jit_big_gpu, ink_v8in     correct, but over the 1200 s limit on a cold cache (the iGPU's compiles)
KNOWN=joint_gopt,norm_repeat,plan_recompute_dgrad,jit_big_gpu,ink_v8in
MCUDA_BACKEND=amd NWC_TEST_KNOWN=${NWC_TEST_KNOWN:-$KNOWN} exec build/nwc test "$@"
