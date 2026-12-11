#!/bin/sh
# deploy.sh NAME [TYPE]: an interruptible vast.ai instance nwc-NAME (scripts/vast/vast.py deploy: the cheapest offer that
# passes the filters, within the spend cap, ssh waited for; TYPE: "ondemand" for one that is never outbid; "big" for 30 GB or more, 5090 or RTX PRO 6000; else ignored).
# The pod-scripts interface of /data/nwc-pods (intgate.sh pod:auto, PODS=/data/nwc-vast).
P=$(cd "$(dirname "$0")" && pwd)
case ${2:-} in
ondemand) exec env PODS="$P" python3 "$P/vast.py" deploy "$1" --ondemand ;;
big) exec env PODS="$P" VAST_GPU_GB=${VAST_BIG_GB:-30} python3 "$P/vast.py" deploy "$1" ;;   # (a job over 16 GB: 5090, PRO 6000)
esac
exec env PODS="$P" python3 "$P/vast.py" deploy "$1"
