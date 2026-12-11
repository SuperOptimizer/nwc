#!/bin/sh
# amdtest.sh [nwc test args]: nwc's suite on an AMD GPU (mcuda's own AMD back end, /dev/kfd; e.g. forlindesk2's gfx1036 iGPU).
# KNOWN is the AMD back end's open bugs: failures there are reported but do not fail the run (main.c NWC_TEST_KNOWN);
# take a test off when it passes. NWC_MCC / NWC_CACHE as for any run.
# None now (the whole suite passes on the gfx1036: 128 of 132, 4 skipped). Fixed: joint_gopt, norm_repeat, ink_v8in faulted
# with dispatches queued (the AQL ring was in non-snooped GTT, microc 578da30); plan_recompute_dgrad's recomputed
# data-gradient conv was 0.2 off (plan.c 559821d: a recompute's inputs live at its own time).
KNOWN=
MCUDA_BACKEND=amd NWC_TEST_KNOWN=${NWC_TEST_KNOWN:-$KNOWN} exec build/nwc test "$@"
