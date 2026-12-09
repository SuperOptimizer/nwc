#!/bin/sh
# scripts/warmmain.sh [MCC]: after a push to main, on forlindesk2: the gate on origin/main, which replaces the canonical warm
# cache (/data/nwc-warm) with its own (-U: even when a job failed), so the next gate, test run or net starts warm. Kernels are
# named by their text (jit.c nwc_kcanon), so the cache's kernels serve every net, test and mode with this mcc.
#   ssh forlindesk2 'cd /data/fin-nwc && git fetch -q && git checkout -q origin/main && sh scripts/warmmain.sh'
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
MCC=${1:-${NWC_MCC:-$HOME/.local/mcc/mcc}}
git -C "$here" fetch -q origin main
sha=$(git -C "$here" rev-parse FETCH_HEAD)
exec sh "$here/scripts/intgate.sh" -s "$sha" -m "$MCC" -U -x smoke:dinovol_vit gpu0 gpu1 cpu
