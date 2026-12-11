#!/bin/sh
# spend.sh [RATE [CLASS [NAME]]]: the vast spend by purpose against PODS/caps (gate, perf, mega-train, general, and the
# total; vast.py caps()); with RATE, exit 1 when it would pass its class's cap or the total. A check only: deploy.sh
# records the approval of the offer it rents
P=$(cd "$(dirname "$0")" && pwd)
exec env PODS="$P" VAST_SPEND_DRY=1 python3 "$P/vast.py" spend "$@"
