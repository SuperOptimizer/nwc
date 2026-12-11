#!/bin/sh
# install.sh [DIR]: the vast backend's scripts into DIR (default /data/nwc-vast), the PODS directory of a vast gate
# (GATEQ/podsdir naming it) or of a pod user: `PODS=/data/nwc-vast sh /data/nwc-vast/deploy.sh NAME`. State (NAME/ssh,
# NAME/create.json, spend.ledger) lives there too. The key is ~/vastai, never printed.
D=${1:-/data/nwc-vast}; S=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$D" || exit 1
cp "$S/vast.py" "$S/deploy.sh" "$S/status.sh" "$S/terminate.sh" "$S/spend.sh" "$S/autotypes" "$S/train.sh" "$S/sweep.sh" "$D/" && echo "vast backend in $D"
echo "crontab line: */10 * * * * sh $D/sweep.sh >> $D/sweep.log 2>&1"
