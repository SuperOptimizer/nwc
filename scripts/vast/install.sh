#!/bin/sh
# install.sh [DIR]: the vast backend's scripts into DIR (default /data/nwc-vast), the PODS directory of a vast gate
# (GATEQ/podsdir naming it) or of a pod user: `PODS=/data/nwc-vast sh /data/nwc-vast/deploy.sh NAME`. State (NAME/ssh,
# NAME/create.json, spend.ledger) lives there too. The key is ~/vastai, never printed.
D=${1:-/data/nwc-vast}; S=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$D" || exit 1
cp "$S/vast.py" "$S/deploy.sh" "$S/status.sh" "$S/terminate.sh" "$S/spend.sh" "$S/autotypes" "$S/train.sh" "$S/sweep.sh" "$S/run.sh" "$S/podmcc.sh" "$D/" && echo "vast backend in $D"
[ -f "$D/caps" ] || printf '%s\n' '# $/h by purpose (vast.py caps): edit to change; total bounds them all' 'gate 1.50' 'perf 1.00' 'mega-train 2.50' 'general 1.00' 'total 2.50' > "$D/caps"
echo "crontab line: */10 * * * * sh $D/sweep.sh >> $D/sweep.log 2>&1"
