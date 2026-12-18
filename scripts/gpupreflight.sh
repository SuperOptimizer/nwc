#!/bin/sh
# gpupreflight.sh [GPU...] (the coordinator's coordinator/preflight.sh: keep the two the same): is this host's NVIDIA stack fit
# to take a new CUDA job? (2026-12-11: after 869 Xid 13 errors on gpu0 the card stopped completing work, and the next CUDA start
# spun in UVM holding the lock every other CUDA process then waited on; the desk needed a reboot.)
# Refused when, in the last PREFLIGHT_WINDOW seconds (1800), the kernel log has an NVRM Xid line for one of the GPUs (by index,
# nvidia-smi's order; default CUDA_VISIBLE_DEVICES, else all) or any hung-task report; or a process held in D state (over 10 s) has an
# NVIDIA device open; or nvidia-smi does not answer in 30 s. A kernel log this host does not let us read (a container) is not a refusal:
# the other checks still run.
# Prints "preflight: clear" (exit 0), or "preflight: refused: REASON" (exit 3). Also "xid GPU N" lines: Xid counts per GPU since
# boot, for the dashboard.
W=${PREFLIGHT_WINDOW:-1800}
gpus=$*
[ -n "$gpus" ] || gpus=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr , ' ')
refuse() { echo "preflight: refused: $*"; exit 3; }
map=$(timeout 30 nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader 2>/dev/null) ||
    refuse "nvidia-smi did not answer in 30 s"
[ -n "$gpus" ] || gpus=$(echo "$map" | cut -d, -f1)
# (the kernel log with seconds since boot: dmesg's raw form; journalctl's when dmesg is not readable)
log=$(dmesg 2>/dev/null) || log=$(journalctl -k -b -o short-monotonic --no-pager 2>/dev/null) || log=
up=$(cut -d. -f1 /proc/uptime)
recent=$(echo "$log" | awk -v t=$((up - W)) '{ s = $0; sub(/^\[ */, "", s); if (s + 0 >= t) print }')
for g in $gpus; do
    short=$(echo "$map" | awk -F', *' -v g="$g" '$1 == g { print tolower($2) }' | sed -n 's/.*:\([0-9a-f][0-9a-f]:[0-9a-f][0-9a-f]\)\.[0-9a-f]*$/\1/p')
    [ -n "$short" ] || continue
    echo "xid GPU $g $(echo "$log" | grep -ci "NVRM: Xid (PCI:[0-9a-f]*:$short")"
    n=$(echo "$recent" | grep -ci "NVRM: Xid (PCI:[0-9a-f]*:$short")
    [ "$n" -eq 0 ] || refuse "$n NVRM Xid lines for GPU $g ($short) in the last $((W / 60)) min: $(echo "$recent" | grep -i "NVRM: Xid (PCI:[0-9a-f]*:$short" | tail -1 | cut -c1-160)"
done
n=$(echo "$recent" | grep -c "blocked for more than")
[ "$n" -eq 0 ] || refuse "$n hung-task reports in the last $((W / 60)) min: $(echo "$recent" | grep "blocked for more than" | tail -1 | cut -c1-160)"
# (D state for a moment is ordinary - disk I/O, a context torn down at exit: only one held over 10 s counts. Sampled 6 times.
# A process waiting on storage is not a driver hang: one whose wait channel is a block, page-cache, writeback or file-system
# wait is skipped (2026-12-18: mega's scrollsr writes throttled in balance_dirty_pages on a busy /data refused gpu0 for recon
# for an hour). Any other wait - nvidia/uvm, or one the kernel does not name - still counts)
iowait='^(balance_dirty_pages|folio_wait|wait_on_page|__lock_page|io_schedule|rq_qos_wait|read_extent_buffer|blk_|bio_|submit_bio|wait_for_completion_io|filemap_|do_writepages|wb_|writeback|jbd2|ext4_|btrfs_|xfs_|nfs|cifs|smb|fuse_|ovl_|squashfs)'
dn() { for p in $(ps -eo pid=,stat= | awk '$2 ~ /^D/ { print $1 }'); do
    ls -l /proc/$p/fd 2>/dev/null | grep -q /dev/nvidia || continue
    w=$(cat /proc/$p/wchan 2>/dev/null); [ -n "$w" ] && [ "$w" != 0 ] && echo "$w" | grep -qE "$iowait" && continue
    echo $p; done; }
d=$(dn)
for i in 1 2 3 4 5; do [ -n "$d" ] || break; sleep 2; n=$(dn); d=$(for p in $d; do echo "$n" | grep -qx "$p" && echo $p; done); done
for p in $d; do refuse "pid $p held in D state over 10 s with an NVIDIA device open: $(ps -o args= -p $p | cut -c1-120)"; done
echo "preflight: clear"
