#!/bin/sh
# scripts/jobtimes.sh [N]: per gate job over the last N runs on this machine (default 30, /data/intgate-*/results): runs,
# median and max seconds, failures (host busy apart), longest first; then the sum of the medians (the GPU-seconds a gate's
# job set costs warm)
N=${1:-30}
ls -td /data/intgate-*/ 2>/dev/null | while read -r d; do [ -s "$d/results" ] && echo "$d"; done | head -n "$N" | while read -r d; do cat "$d/results"; done |
    awk -F'|' '$1 != "prep" { t[$1] = t[$1] " " $4; n[$1]++; if ($3 == "FAIL" && $6 !~ /host busy|host taken/) f[$1]++; if ($3 == "FAIL" && $6 ~ /host busy|host taken/) b[$1]++ }
        END { for (j in t) { m = split(substr(t[j], 2), a, " "); for (i = 1; i <= m; i++) for (k = i + 1; k <= m; k++) if (a[k] + 0 < a[i] + 0) { x = a[i]; a[i] = a[k]; a[k] = x }
                             printf "%-26s %4d %6d %6d %4d %4d\n", j, n[j], a[int((m + 1) / 2)], a[m], f[j] + 0, b[j] + 0 } }' |
    sort -k3,3nr > /tmp/jobtimes.$$
printf '%-26s %4s %6s %6s %4s %4s\n' job runs median max fail busy
cat /tmp/jobtimes.$$
awk '$1 != "cpu" && $1 != "microc" { s += $3 } END { printf "GPU jobs: %d s of medians\n", s }' /tmp/jobtimes.$$
rm -f /tmp/jobtimes.$$
