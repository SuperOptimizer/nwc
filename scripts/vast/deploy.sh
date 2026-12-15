#!/bin/sh
# deploy.sh NAME [TYPE]: an interruptible vast.ai instance nwc-NAME (scripts/vast/vast.py deploy: the cheapest offer that
# passes the filters, within the spend cap, ssh waited for; TYPE: "bid:GPU" / "ondemand:GPU" for that GPU only (e.g.
# "bid:RTX 5060 Ti"); "ondemand" for one that is never outbid; "big" for 30 GB or more, 5090 or RTX PRO 6000; NxGPU (4x5090) a multi-GPU box; else ignored).
# The pod-scripts interface of /data/nwc-pods (intgate.sh pod:auto, PODS=/data/nwc-vast).
P=$(cd "$(dirname "$0")" && pwd)
# (its output kept in PODS/deploy.log when the caller drops it: why a rent failed was nowhere, 2026-12-14)
[ "$(readlink /proc/$$/fd/1)" = /dev/null ] && exec >> "$P/deploy.log" 2>&1; echo "== $(date +%F\ %T) deploy $*"
case ${2:-} in
bid:*|ondemand:*)   # (MODE:GPU: "bid:RTX 5060 Ti" that card only, "bid:-RTX 5090" any card but that one, "bid:any" any card
    # passing the filters (sm_120, 16 GB); interruptible or on-demand: the gate's autotypes)
    m=${2%%:*} g=${2#*:}; [ "$m" = ondemand ] && m=--ondemand || m=
    case $g in any) g= x= ;; -*) x=${g#-} g= ;; *) x= ;; esac
    exec env PODS="$P" VAST_GPU_NAME="$g" VAST_GPU_EXCL="$x" python3 "$P/vast.py" deploy "$1" $m ;;
ondemand) exec env PODS="$P" python3 "$P/vast.py" deploy "$1" --ondemand ;;
big) exec env PODS="$P" VAST_GPU_GB=${VAST_BIG_GB:-30} python3 "$P/vast.py" deploy "$1" --ondemand ;;   # (on-demand: two bid 5090s were stopped mid-prep, ssh refused, 2026-12-14)   # (a job over 16 GB: 5090, PRO 6000)
[1-9]x*) n=${2%%x*} g=${2#*x}   # (NxGPU, e.g. 4x5090, 8xPRO6000: a box of N, its topology recorded; the per-GPU filters stay)
    case $g in PRO6000) g="RTX PRO 6000 WS" ;; [0-9]*) g="RTX $g" ;; esac
    exec env PODS="$P" VAST_NGPU=$n VAST_GPU_NAME="$g" python3 "$P/vast.py" deploy "$1" ;;
esac
exec env PODS="$P" python3 "$P/vast.py" deploy "$1"
