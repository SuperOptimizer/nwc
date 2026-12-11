#!/bin/sh
# sweep.sh [GRACE]: destroy the nwc-* vast instances that no live process owns (vast.py sweep); the gate queue runs it
# with its pod sweep, and forlindesk2's crontab every 10 min (install.sh prints the line)
P=$(cd "$(dirname "$0")" && pwd)
exec env PODS="$P" python3 "$P/vast.py" sweep "$@"
