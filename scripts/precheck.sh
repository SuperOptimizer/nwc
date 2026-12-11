#!/bin/sh
# scripts/precheck.sh [MCC]: before a gate, in this checkout: the build (-Werror, as the gate builds it), scripts/lint.sh and
# the quick CPU suite. What failed 5 of 16 gates' cpu jobs (a new warning) shows here in a minute or two instead of an hour
# in. scripts/intgate.sh runs the same checks as its pre-flight, before any job.
#   MCC: default $NWC_MCC, else ~/.local/mcc/mcc.  PRECHECK_NOTEST=1: build and lint only.
# Off forlindesk2 (the laptop runs the session that coordinates the agents: an OOM or a loaded CPU there slows or kills
# it) everything runs at nice 19 with 4 jobs: make -j4, NWC_TEST_J=4, lint 4 at a time.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
cd "$here"
MCC=${1:-${NWC_MCC:-$HOME/.local/mcc/mcc}}
J=$(nproc) NICE=
case $(hostname) in forlindesk2*) ;; *) J=4 NICE="nice -n 19" ;; esac
t0=$(date +%s)
step() { echo "precheck: $1 ($(($(date +%s) - t0)) s)"; }
out=$($NICE make -s -j"$J" MCC="$MCC" all examples 2>&1) || { printf '%s\n' "$out" | grep -E -m20 'error|warning'; step "build FAILED"; exit 1; }
step "build ok"
LINT_J=$J MCC=$MCC $NICE sh scripts/lint.sh > /tmp/precheck-lint.$$ 2>&1 || { grep -E -m20 'warning:|error:' /tmp/precheck-lint.$$; rm -f /tmp/precheck-lint.$$; step "lint FAILED"; exit 1; }
rm -f /tmp/precheck-lint.$$
step "lint ok"
[ "${PRECHECK_NOTEST:-0}" = 1 ] && exit 0
r=$(MCUDA_BACKEND=cpu NWC_BACKEND=cpu NWC_TUNE=0 NWC_SEARCH=0 NWC_TEST_J=$J $NICE build/nwc test --quick 2>&1 | tee /tmp/precheck-test.$$ | grep -E '^[0-9]+ tests:' | tail -1)
case $r in *" 0 failed"*) rm -f /tmp/precheck-test.$$; step "cpu quick ok: $r" ;;
*) grep -E '^failed:|FAIL' /tmp/precheck-test.$$ | head -10; rm -f /tmp/precheck-test.$$; step "cpu quick FAILED: ${r:-no summary}"; exit 1 ;; esac
