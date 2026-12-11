#!/bin/sh
# terminate.sh NAME: destroy vast instance nwc-NAME (its disk with it)
P=$(cd "$(dirname "$0")" && pwd)
exec env PODS="$P" python3 "$P/vast.py" terminate "$1"
