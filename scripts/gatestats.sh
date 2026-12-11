#!/bin/sh
# scripts/gatestats.sh [N]: the last N gate runs (default 16) on this machine (/data/intgate-*): wall time, jobs, failures by
# cause (host busy, lint, the rest), the hosts' prep (the wait for a host another run holds) and the jobs' lock waits ("job:
# lock wait N s", intgate-host.sh), then the median wall
N=${1:-16}
ls -td /data/intgate-*/ 2>/dev/null | while read -r d; do [ -f "$d/summary.txt" ] && echo "$d"; done | head -n "$N" | while read -r d; do
    w=$(sed -n 's/^wall \([0-9]*\) s.*/\1/p' "$d/summary.txt")
    nj=$(wc -l < "$d/results" 2>/dev/null)
    busy=$(grep -c '|FAIL|.*host busy' "$d/results" 2>/dev/null)
    lint=$(grep -c '^cpu|.*|FAIL|.*lint' "$d/results" 2>/dev/null)
    fail=$(grep -c '|FAIL|' "$d/results" 2>/dev/null)
    prep=$(awk -F'|' '$1 == "prep" { s += $4 - $3 } END { print s + 0 }' "$d/time.log" 2>/dev/null)
    lw=$(cat "$d"/jobs/*.out 2>/dev/null | sed -n 's/^job: lock wait \([0-9]*\) s/\1/p' | awk '{ s += $1; if ($1 > m) m = $1 } END { printf "%d/%d", s, m }')
    printf '%-46s wall %5s s  jobs %3s  failed %2s (busy %s, lint %s)  prep %5s s  lock wait sum/max %s\n' "$(basename "$d")" "${w:-?}" "$nj" "$fail" "$busy" "$lint" "$prep" "${lw:-0/0}"
done | tee /tmp/gatestats.$$
awk '{ for (i = 1; i <= NF; i++) if ($i == "wall") print $(i + 1) }' /tmp/gatestats.$$ | grep -v '?' | sort -n |
    awk '{ a[NR] = $1 } END { if (NR) printf "median wall %d s of %d runs\n", NR % 2 ? a[(NR + 1) / 2] : (a[NR / 2] + a[NR / 2 + 1]) / 2, NR }'
rm -f /tmp/gatestats.$$
