#!/bin/sh
# n2sjob.sh HFPUT (a vast instance, coord perf job, -S hf): the blind-spot denoiser (n2i train-n2s) of one scan, then its whole volume
# (n2i volume, volcomp q 1), the model and the output to verditelabs/mega-data recon/n2s/out/SCAN/. Env: SCAN (an HF pack recon/n2s/SCAN,
# NP parts), VOL (the volume inside the pack, relative), TRAIN (train-n2s's volume, default VOL), STEPS (15000), BOX (160,160,160),
# INFER (volumes to denoise, space separated, default VOL). Prints the times, then N2SJOB DONE. Launch from an nwc checkout:
#   RUN_SECRETS=hf sh scripts/gpurun.sh -g vast env SCAN=.. NP=.. VOL=.. sh examples/n2s/n2sjob.sh examples/n2s/hfput.sh
# (cmp8.c beside it, built on the instance with mcc: the fp8 arms against bf16 by the u8 rule)
set -u
HP=$(readlink -f "$1"); H=/root/.hf_hdr; [ -s "$H" ] || { echo "n2sjob: no HF token header"; exit 1; }
U=https://huggingface.co/datasets/verditelabs/mega-data/resolve/main MD=/root/md; mkdir -p $MD
t0=$(date +%s)
i=0; while [ $i -lt $NP ]; do curl -sfL --retry 5 -H @"$H" $U/recon/n2s/$SCAN/part$(printf %02d $i) || { echo "n2sjob: fetch part $i failed" >&2; exit 9; }; i=$((i + 1)); done |
  zstd -dcq | tar -C $MD -xf - || { echo "n2sjob: unpack failed"; exit 1; }
echo "n2sjob: data in $(( $(date +%s) - t0 )) s, $(du -sh $MD | cut -f1)"
[ -x build/examples/n2i ] || make -j"$(nproc)" MCC=$(readlink -f /root/mcc) build/examples/n2i > /root/build.log 2>&1 || { tail -5 /root/build.log; exit 1; }
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1
export N2I_LOHI=-0.25,0.5 NWC_GEMM=bf16
O=/root/out/$SCAN; mkdir -p $O
t1=$(date +%s)
build/examples/n2i train-n2s $O/n2s.nwc ${STEPS:-15000} ${BOX:-160,160,160} $MD/${TRAIN:-$VOL} --width 24 > $O/train.log 2>&1 || { tail -5 $O/train.log; exit 1; }
grep -E "^n2s: (training|saved)|^step (0|[0-9]*000) " $O/train.log | tail -6
t2=$(date +%s); echo "n2sjob: train $((t2 - t1)) s"
for v in ${INFER:-$VOL}; do
  nm=$(echo $v | tr / _ | sed 's/\.zarr$//')
  build/examples/n2i volume $O/n2s.nwc $MD/$v $O/$nm.n2s.zarr --width 24 --below 0 > $O/$nm.infer.log 2>&1 || { tail -5 $O/$nm.infer.log; exit 1; }
  tail -1 $O/$nm.infer.log
done
t3=$(date +%s); echo "n2sjob: infer $((t3 - t2)) s"
# fp8 arm (coordinator 12-18: the same 8-bit rule as N2I): the first INFER volume as bf16 and NWC_ACT=fp8, blosc, cmp8.py vs bf16
M8=$(readlink -f /root/mcc); E8=$(dirname $M8)/linux-x64/ext; [ -x /root/cmp8 ] || $M8 -static -std=c23 -O2 -isystem $E8/include -o /root/cmp8 $(dirname "$0")/cmp8.c -L$E8/lib -lblosc -lzstd -llz4 -lz -lm -lpthread || echo "cmp8 build failed"
v=$(echo ${INFER:-$VOL} | cut -d" " -f1); Q=/root/q8; mkdir -p $Q
for a in b 8 F; do e=; [ $a = 8 ] && e=NWC_ACT=fp8; [ $a = F ] && e="NWC_ACT=fp8 NWC_CONV_FP8=1"
  env N2I_CODEC=blosc $e build/examples/n2i volume $O/n2s.nwc $MD/$v $Q/$a.zarr --width 24 --below 0 > $Q/$a.log 2>&1 || { tail -3 $Q/$a.log; break; }
  echo "n2s arm $a: $(grep -o "device [0-9.]* s ([^)]*)" $Q/$a.log | tail -1)"; done
for a in 8 F; do [ -d $Q/$a.zarr ] && echo "n2s $a vs bf16: $(/root/cmp8 $Q/b.zarr $Q/$a.zarr)"; done; rm -rf $Q; t3=$(date +%s)
(cd /root/out && tar -cf - $SCAN) | zstd -1 -T0 -q | (mkdir -p /root/up && cd /root/up && split -b 1900M -d -a 2 - part)
k=0; for p in $(ls /root/up | sort); do HF_HDR=$H sh $HP /root/up/$p recon/n2s/out/$SCAN/$p || { echo "n2sjob: upload $p failed"; exit 1; }; k=$((k + 1)); done
rm -f "$H"
echo "n2sjob: out recon/n2s/out/$SCAN $k parts, $(( $(date +%s) - t3 )) s up; total $(( $(date +%s) - t0 )) s"
echo N2SJOB DONE
