#!/bin/sh
# status.sh: every nwc-* vast instance: name id STATUS gpu $/h ssh-address bid|ondemand (writes PODS/NAME/ssh). STATUS
# RUNNING, LOADING, EXITED, PREEMPTED (an interruptible one outbid: vast stopped it)
P=$(cd "$(dirname "$0")" && pwd)
exec env PODS="$P" python3 "$P/vast.py" status
