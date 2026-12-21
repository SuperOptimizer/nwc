#!/bin/sh
# scripts/microctest.sh DIR MCC OUTDIR: the gate's microc job (scripts/intgate-host.sh): microc's own test suite in the built
# checkout DIR, or, where this exact compiler already passed all of it on this kind of host, "skipped, passed on DATE".
# Prints one RESULT line. (57 gates of 2026-12-19..21 ran the suite every time, on 6 compilers: 403 s median; the desk's CPU jobs
# ended 150 s after the last pod job at the median, 1327 s at worst.)
#
# A pass is a file of MICROCPASS (a directory; unset or not writable: every run is a full one, none recorded), named by
# the sha256 of: MCC's bytes, DIR's commit, the test command, the environment the suite reads, and the host (name, OS,
# kernel, CPU, cores, C compiler, NVIDIA driver, this user). It holds that text, DIR's built compilers' bytes, the date and the
# suites' counts, and every one is compared again before a skip. Anything unknown, missing or different runs the suite in full:
# DIR not a clean checkout of a commit, no compiler built, a record that does not parse. Recorded only when make exits 0, the
# main suite and at least MINSUITES others reported, none with a failure, and nothing of the key changed during the run.
# MICROCFULL=1 (intgate.sh -F): the full suite whatever is recorded.
set -u
D=$1 MCC=$2 O=$3
P=${MICROCPASS:-} MINSUITES=${MICROCPASS_MIN:-8}
TESTCMD="make test"
N=$(nproc)
sum() { sha256sum | cut -d' ' -f1; }
# the key's text; fails (nothing recorded, nothing skipped) when a part of it cannot be had
keytext() {
    k_c=$(git -C "$D" rev-parse --verify -q 'HEAD^{commit}') && [ -n "$k_c" ] || return 1
    [ "$(cd "$D" && git rev-parse --show-toplevel 2>/dev/null)" = "$(cd "$D" && pwd -P)" ] || return 1
    # (untracked files count: a test dropped in changes the suite. .built is intgate.sh's own mark)
    k_s=$(git -C "$D" status --porcelain 2>/dev/null) || return 1
    [ -z "$(printf '%s\n' "$k_s" | grep -v '^?? \.built$')" ] || return 1
    [ -s "$MCC" ] && k_m=$(sum < "$MCC") && [ -n "$k_m" ] || return 1
    k_o=$(sed -n 's/^PRETTY_NAME=//p' /etc/os-release 2>/dev/null) k_p=$(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo 2>/dev/null | head -1)
    k_cc=$(cc --version 2>/dev/null | head -1)
    [ -n "$k_o" ] && [ -n "$k_p" ] && [ -n "$k_cc" ] || return 1
    echo "mcc $k_m"; echo "microc $k_c"; echo "test $TESTCMD"
    echo "host $(uname -nsrm) | $k_o | $k_p | $N | $k_cc | $(head -1 /proc/driver/nvidia/version 2>/dev/null) | $(id -u)"
    # (every variable a compiler, a driver or make takes; not those naming this gate's own directories)
    env | grep -E '^(MCC|MCUDA|NVRM|NWC|SASS|PX|MU|MB|MAKE|CC|CFLAGS|LDFLAGS|CUDA|ASAN|UBSAN|LANG|LC)' |
        grep -vE '^(NWC_MCC|NWC_CACHE|MICROC[A-Z]*|MAKELEVEL|MU_J)=' | LC_ALL=C sort | sed 's/^/env /'
}
built() { for b_f in "$D"/build/stage*/mcc; do [ -s "$b_f" ] || return 1; echo "built ${b_f#"$D"/} $(sum < "$b_f")"; done; }

K= F=
unset CUDA_VISIBLE_DEVICES   # (the cpu host's empty value hides mcuda's CPU device too, and tc5 runs on it)
if [ -n "$P" ] && mkdir -p "$P" 2>/dev/null && [ -w "$P" ] && K=$(keytext); then F=$P/$(printf '%s\n' "$K" | sum); else K= F=; fi
if [ -n "$F" ] && [ "${MICROCFULL:-0}" != 1 ] && [ -f "$F" ]; then
    want=$(printf '%s\n' "$K"; built) && when=$(sed -n 's/^passed on //p' "$F") && s=$(sed -n 's/^suites //p' "$F") &&
        [ "$(sed '/^passed on /,$d' "$F")" = "$want" ] && [ "$(tail -n 1 "$F")" = end ] && [ -n "$s" ] &&
        case $when in [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]\ *) true ;; *) false ;; esac &&
        { echo "RESULT OK skipped, passed on $when ($s)"; exit 0; }
    echo "microctest: the record of a pass does not match: the full suite"
fi

mkdir -p "$O"
# (half the cores, as the cpu job's suite)
out=$(cd "$D" && $TESTCMD J="${MU_J:-$(( (N + 1) / 2 ))}" 2>&1); rc=$?
printf '%s\n' "$out" > "$O/microc.log"
s=$(printf '%s\n' "$out" | grep -E 'passed' | tr '\n' ';')
[ $rc = 0 ] || { echo "RESULT FAIL $s $(printf '%s\n' "$out" | grep -m3 FAIL | tr '\n' ' ')"; exit 0; }
if [ -n "$F" ]; then
    # (a full pass: the main suite's own line, the others', each with 0 failed)
    all=$(printf '%s\n' "$out" | grep -cE '[0-9]+ passed'); ok=$(printf '%s\n' "$out" | grep -cE '(^|[^0-9])[1-9][0-9]* passed, 0 failed')
    if [ "$all" = "$ok" ] && [ "$ok" -gt "$MINSUITES" ] && printf '%s\n' "$out" | grep -qE '^[1-9][0-9]* passed, 0 failed' &&
        [ "$(keytext)" = "$K" ] && b=$(built) && [ -n "$b" ]; then
        { printf '%s\n%s\n' "$K" "$b"; echo "passed on $(TZ=UTC date '+%Y-%m-%d %H:%M UTC')"; echo "suites $s"; echo end; } > "$F.$$" && mv "$F.$$" "$F"
    else
        echo "microctest: passed, not recorded ($ok of $all suites clean, or the compiler or its checkout changed)"
    fi
fi
echo "RESULT OK $s"
