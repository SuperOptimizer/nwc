#!/bin/sh
# scripts/gpumem.sh GPU FIELD: GPU's FIELD (memory.total, memory.free, memory.used, utilization.gpu, ...; MiB or %, no
# units), from mcuda-smi: microc's, on the NVIDIA driver's RM API (cuda/nvrm/smi.c), no NVML and no nvidia-smi. It is
# looked for on PATH (the pod image's /usr/bin), then beside $NWC_MCC (mkinstall.sh puts it there), then beside
# ~/.local/mcc/mcc. GPU is the driver's index (nvidia-smi's -i). Prints nothing if no GPU answers.
# FIELD procs: the processes with memory on GPU, one a line (pid, MiB, command).
# (Until every mcc in use ships mcuda-smi - the one after microc cc8e81e - an mcc without it falls back to nvidia-smi,
# and on a pod image without either to gpuinfo's NVML line: both go when README's mcc has mcuda-smi.)
G=${1:?usage: gpumem.sh GPU FIELD}; F=${2:?usage: gpumem.sh GPU FIELD}
m=$(command -v mcuda-smi 2>/dev/null)
for c in "${NWC_MCC:-}" "$HOME/.local/mcc/mcc"; do
    [ -z "$m" ] && [ -n "$c" ] && [ -x "$(dirname "$(readlink -f "$c")")/mcuda-smi" ] && m=$(dirname "$(readlink -f "$c")")/mcuda-smi
done
# (mcuda-smi answering nothing - a pod's container, where the RM API and libcuda's queries may both be closed to it - falls
# through to nvidia-smi and gpuinfo, as an mcc without it does: every pod job failed "total memory unknown" before)
if [ "$F" = procs ]; then
    v=; [ -n "$m" ] && v=$("$m" -i "$G" -p 2>/dev/null | sed 's/^ *[0-9]* */  /')
    [ -n "$v" ] || v=$(nvidia-smi -i "$G" --query-compute-apps=pid,used_memory,name --format=csv,noheader 2>/dev/null | sed 's/^/  /')
    [ -z "$v" ] || echo "$v"
    exit 0
fi
v=; [ -n "$m" ] && v=$("$m" -i "$G" --query "$F" 2>/dev/null | head -1)
if [ -n "$v" ]; then echo "$v"; exit 0; fi
v=$(nvidia-smi -i "$G" --query-gpu="$F" --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ -z "$v" ] && [ "$F" = memory.total ]; then
    # (an old pod image: gpuinfo's "nvml 0: NAME, memory 0.50 of 25.66 GB used": 10^9 bytes, two decimals, to MiB x 0.9537)
    v=$(gpuinfo 2>/dev/null | sed -n "s/^nvml $G:.* of \([0-9]*\)\.\([0-9][0-9]\) GB used.*/\1\2/p" | head -1)
    [ -z "$v" ] || v=$((v * 9537 / 1000))
fi
echo "$v"
