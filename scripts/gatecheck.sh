#!/bin/sh
# scripts/gatecheck.sh: intgate-host.sh calls the gate's helpers from its own directory ("$HS/NAME.sh"), not the gated
# tree's scripts/, because the queue runs main's gate scripts against trees that may be older than them (2026-12-11: a
# relative scripts/gpumem.sh, new on main, failed every net job of warmmain's gate on b45f100 in 0 s). Only the scripts
# that test the tree itself may be called from the tree. Run by the gate's cpu job.
here=$(cd "$(dirname "$0")" && pwd)
TREE="testmodes.sh lint.sh mkcheck.sh nancheck.sh gatecheck.sh"
bad=$(grep -v '^ *#' "$here/intgate-host.sh" | grep -o 'sh scripts/[A-Za-z0-9_.-]*\.sh' | sed 's|sh scripts/||' | sort -u |
    while read -r f; do case " $TREE " in *" $f "*) ;; *) echo "$f" ;; esac; done)
[ -z "$bad" ] || { echo "gatecheck: intgate-host.sh calls scripts/$(echo $bad | sed 's/ / scripts\//g') from the gated tree: use \"\$HS/...\" (the gate's own scripts; the tree may be older)"; exit 1; }
for f in $(grep -o '\$HS/[A-Za-z0-9_.-]*\.sh' "$here/intgate-host.sh" | sed 's|\$HS/||' | sort -u); do
    [ -f "$here/$f" ] || { echo "gatecheck: intgate-host.sh calls \$HS/$f, which is not in scripts/"; exit 1; }
done
# (on a remote host intgate-host.sh runs from the copy intgate.sh ships, with only the helpers in its HOSTHELPERS beside it)
hh=$(sed -n 's/^HOSTHELPERS="\([^"]*\)".*/\1/p' "$here/intgate.sh")
for f in $(grep -v '^ *#' "$here/intgate-host.sh" | grep -o '\$HS/[A-Za-z0-9_.-]*\.sh' | sed 's|\$HS/||' | sort -u); do
    case " $hh " in *" $f "*) ;; *) echo "gatecheck: intgate-host.sh calls \$HS/$f, which intgate.sh does not ship to remote hosts (HOSTHELPERS)"; exit 1 ;; esac
done
echo "gatecheck: ok"
