#!/bin/sh
# spend.sh [RATE [CLASS [NAME]]]: the vast spend and caps ($2.50/h in all, $1.50/h for gates); with RATE, exit 1 when it
# would pass a cap. A check only: deploy.sh records the approval of the offer it rents (vast.py spend)
P=$(cd "$(dirname "$0")" && pwd)
exec env PODS="$P" VAST_SPEND_DRY=1 python3 "$P/vast.py" spend "$@"
