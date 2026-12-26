#!/bin/sh
# scripts/fusecmp.sh [NET ..]: does fusing kernels change an answer? One training step of each examples/nets net (default all)
# at its smoke size, twice: with every fusion switched off, and as it is; the loss and every parameter's gradient compared
# (examples/nets/net.h, NET_GRADS). The two do the same sums in another order, so they may differ by rounding alone. How much
# that is depends on the net: with random weights some gradients move by a percent for a change of the weights' last bits. So
# one that is off by more than its mode allows is run a third time, unfused, with every weight times 1 +- 1e-7 (NET_JITTER), and
# passes where the fusions move it by no more than 4 times that.
# The switches are read out of the source, so that a new NWC_NO_* is covered the day it lands; a fusion without one is not.
# What no net does, this cannot see: `nwc fuzz -c` (scripts/gfuzz.sh -c) makes graphs of the same kind at random.
#   FUSECMP_MODES  comma separated: f32 (NWC_GEMM=f32; rounding is smallest there), bf16 (the 16-bit direct convs, with fusions
#                  of their own), fp8, mx4 (both with bf16 weights, as nets run them).   default f32,bf16
#   OUT            the logs' directory (default ./fusecmp); the gradients (up to a GB a net) are deleted as they are compared
# A line a net and mode; exit status 1 when one is off by more than that, or does not run.
here=$(cd "$(dirname "$0")/.." && pwd)
o=${OUT:-fusecmp}
mkdir -p "$o" || exit 2
[ $# -gt 0 ] || set -- $(ls "$here"/examples/nets/*.c | sed 's|.*/||; s|\.c$||')
# (not fusions: the memory plan, a check, the matrix-multiply paths themselves)
off=$(grep -oh 'getenv("NWC_NO_[A-Z0-9_]*"' "$here"/src/*.c "$here"/lib/*.c | sed 's/getenv("//; s/"//' | sort -u |
      grep -v -x -E 'NWC_NO_(PLAN|RECOMP|LMEM_CHECK|GEMM|SPARSE|SPMMA|MXMMA|DCONV|DCONV_STRIDE|MULTI)' | sed 's/$/=1/')
off="$off NWC_HFUSE=0 NWC_ATTN_FUSE=0 NWC_UP_FUSE=0 NWC_STAT_EPI=0 NWC_QSUM_VIEW=0 NWC_VNORM=0 NWC_RECOMP_SHARE=0 NWC_RECOMP_DEEP=0"
# run MODE'S LOG VAR=VAL ..: one step of net n, its comparison line
run() {
    lg=$1; shift
    env NWC_SMOKE=1 NWC_TUNE=0 NWC_SEARCH=0 NET_WARM=0 "$@" timeout 1800 "$b" train 1 > "$lg" 2>&1 && grep "^net .* grads loss" "$lg"
}
rc=0
for m in $(echo "${FUSECMP_MODES:-f32,bf16}" | tr , ' '); do
    # the largest relative difference allowed: of the loss, of all gradients together, of one parameter's
    case $m in
    f32) e="NWC_GEMM=f32 NWC_PREC=f32" t="1e-5 1e-3 1e-2" ;;
    bf16) e="NWC_GEMM=bf16" t="5e-3 5e-2 3e-1" ;;
    fp8) e="NWC_GEMM=bf16 NWC_ACT=fp8" t="5e-2 3e-1 1" ;;
    mx4) e="NWC_GEMM=bf16 NWC_ACT=mx4" t="1e-1 5e-1 2" ;;
    *) echo "fusecmp: unknown mode $m" >&2; exit 2 ;;
    esac
    for n; do
        b=$here/build/examples/nets/$n l=$o/$n-$m
        rm -f "$l.ref" "$l.new"
        # shellcheck disable=SC2086
        if run "$l.off.log" $e $off NET_GRADS="$l.ref" > /dev/null && r=$(run "$l.log" $e NET_GRADS="$l.new" NET_GRADS_REF="$l.ref"); then
            j=
            for pass in 1 2; do
                v=$(printf '%s\n%s\n' "$r" "$j" | awk -v t="$t" 'BEGIN { split(t, a, " ") }
                    { k = 0; for (i = 1; i < NF; i++) if ($i == "off" || $i == "worst") v[NR, ++k] = $(i + 1) + 0 }
                    END { w = "ok"; for (i = 1; i <= 3; i++) if (!(v[1, i] <= a[i] || v[1, i] <= 4 * v[2, i])) w = "OFF"; print w }')
                [ "$v" = OFF ] && [ $pass = 1 ] || break
                # shellcheck disable=SC2086
                j=$(run "$l.jit.log" $e $off NET_JITTER=1e-7 NET_GRADS="$l.new" NET_GRADS_REF="$l.ref") || break
            done
            [ "$v" = ok ] || rc=1
            echo "$m $v $r${j:+; its own spread$(echo "$j" | sed 's/.*ref [^ ]*//; s/ (.*//')}"
        else
            echo "$m NOT RUN net $n: $(grep -h -m1 -i -E 'error|nwc:|fail' "$l.off.log" "$l.log" 2> /dev/null | tail -1 | cut -c1-160)"; rc=1
        fi
        rm -f "$l.ref" "$l.new"
    done
done
exit $rc
