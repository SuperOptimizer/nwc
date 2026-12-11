#!/bin/sh
# amdtest.sh [nwc test args]: nwc's suite on an AMD GPU (mcuda's own AMD back end, /dev/kfd; e.g. forlindesk2's gfx1036 iGPU).
# KNOWN is the AMD back end's open bugs: failures there are reported but do not fail the run (main.c NWC_TEST_KNOWN);
# take a test off when it passes. NWC_MCC / NWC_CACHE as for any run.
#   joint_gopt, norm_repeat   a GPU page fault when dispatches queue up (not with MCUDA_AMD_SYNC=1; microc amd/)
#   plan_recompute_dgrad      a recomputed data-gradient conv differs by 0.2
#   ink_v8in                  the same fault as joint_gopt (its results before it right)
KNOWN=joint_gopt,norm_repeat,plan_recompute_dgrad,ink_v8in
MCUDA_BACKEND=amd NWC_TEST_KNOWN=${NWC_TEST_KNOWN:-$KNOWN} exec build/nwc test "$@"
