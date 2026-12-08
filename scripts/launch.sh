#!/usr/bin/env bash
# nwc launch: start a multi-node run (docs/multinode.md).
#
#   scripts/launch.sh [options] WORKER... -- COMMAND [ARGS...]
#
# Starts the coordinator here (build/nwc coord) unless -c names a running one, then one worker per WORKER running
# COMMAND (e.g. build/examples/nets/ufsm_tiny train 1000) with NWC_NET pointing at the coordinator. Remote workers reach
# it through an ssh reverse tunnel (-R), so only ssh has to be reachable (RunPod pods expose only port 22).
#
# WORKER:
#   local[:DEVICES[:GPUS[:DIR]]]          this machine; GPUS: CUDA_VISIBLE_DEVICES (e.g. 1, or 0,1)
#   [USER@]HOST[:DEVICES[:GPUS[:DIR]]]    over ssh
#   pod:NAME[:DEVICES[:GPUS[:DIR]]]       a RunPod pod set up by /data/nwc-pods (its ssh line in /data/nwc-pods/NAME/ssh)
# DEVICES is NWC_DEVICES for that worker (default 1), DIR its working dir (default -w). Each worker gets
# NWC_NET_NAME=<label>, NWC_CACHE=<dir>/cache (the tuner and schedule caches are kept per GPU model in it) and, with -k,
# NWC_CKPT_DIR=<dir>/ckpt-<label>. A file <dir>/nwc.env on the worker (VAR=VALUE lines, e.g. NWC_MCC) is read first.
#
# options:
#   -p PORT        coordinator port (default 29400; remote worker i listens on PORT+1+i on its side of the tunnel)
#   -c HOST:PORT   use this coordinator (reachable from every worker) instead of starting one
#   -s DIR         coordinator state dir (job journal, pushed checkpoints; default <log dir>/coord)
#   -w DIR         working dir on the workers, holding build/ (default: this directory's path)
#   -e VAR=VALUE   environment of every worker (repeatable)
#   -l DIR         local log dir (default launch-<date>)
#   -k             checkpoints: NWC_CKPT_DIR=<dir>/ckpt-<label> on each worker
#   -n             print the commands only
# Each worker's output goes to <log dir>/<label>.log; the script waits for the workers, then stops the coordinator.
# Stop a worker: kill its ssh (the remote process gets SIGHUP), or `ssh HOST pkill -9 -f COMMAND` to test a crash.
set -uo pipefail
PORT=29400 COORD= SDIR= WDIR=$PWD LOGD=launch-$(date +%Y%m%d-%H%M%S) CK=0 DRY=0
ENVS=()
while getopts "p:c:s:w:e:l:kn" o; do
  case $o in
    p) PORT=$OPTARG ;; c) COORD=$OPTARG ;; s) SDIR=$OPTARG ;; w) WDIR=$OPTARG ;; e) ENVS+=("$OPTARG") ;;
    l) LOGD=$OPTARG ;; k) CK=1 ;; n) DRY=1 ;; *) sed -n '2,30p' "$0"; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
WORKERS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do WORKERS+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
[ ${#WORKERS[@]} -gt 0 ] && [ $# -gt 0 ] || { sed -n '2,30p' "$0"; exit 2; }
CMD="$*"
[ $DRY = 1 ] || mkdir -p "$LOGD"
NWC=${NWC:-$PWD/build/nwc}
q() { printf "%q" "$1"; }

CPID=
if [ -z "$COORD" ]; then
  SDIR=${SDIR:-$LOGD/coord}
  echo "coordinator: $NWC coord 127.0.0.1:$PORT $SDIR (log $LOGD/coord.log)"
  if [ $DRY = 0 ]; then
    "$NWC" coord 0.0.0.0:$PORT "$SDIR" > "$LOGD/coord.log" 2>&1 & CPID=$!
    sleep 0.5
  fi
fi

PIDS=()
i=0
for w in "${WORKERS[@]}"; do
  IFS=: read -r a b c d e5 <<< "$w"
  if [ "$a" = pod ]; then host=$b dev=${c:-1} gpus=${d:-} wd=${e5:-$WDIR}; label=$b
  else host=$a dev=${b:-1} gpus=${c:-} wd=${d:-$WDIR}; label=${a##*@}; fi
  label=$label-$i
  env="NWC_NET_NAME=$label NWC_DEVICES=$dev NWC_CACHE=$wd/cache"
  [ -n "$gpus" ] && env="$env CUDA_VISIBLE_DEVICES=$gpus"
  [ $CK = 1 ] && env="$env NWC_CKPT_DIR=$wd/ckpt-$label"
  for e in "${ENVS[@]}"; do env="$env $(q "$e")"; done
  if [ "$host" = local ]; then
    net=${COORD:-127.0.0.1:$PORT}
    line="cd $(q "$wd") && { [ ! -f nwc.env ] || { set -a; . ./nwc.env; set +a; }; } && env NWC_NET=$net $env $CMD"
    echo "$label: $line"
    [ $DRY = 0 ] && { bash -c "$line" > "$LOGD/$label.log" 2>&1 & PIDS+=($!); }
  else
    rp=$((PORT + 1 + i))
    if [ -n "$COORD" ]; then net=$COORD fwd=(); else net=127.0.0.1:$rp fwd=(-R "$rp:127.0.0.1:$PORT"); fi
    line="cd $(q "$wd") && { [ ! -f nwc.env ] || { set -a; . ./nwc.env; set +a; }; } && exec env NWC_NET=$net $env $CMD"
    if [ "$a" = pod ]; then
      s=/data/nwc-pods/$host/ssh
      [ -f "$s" ] || { echo "no $s: run /data/nwc-pods/status.sh"; exit 1; }
      # the pod's ssh line, with the tunnel added before the destination
      read -r -a sshv <<< "$(sed -e 's/ "\$@"$//' -e 's/^ssh //' "$s")"
      dest=${sshv[-1]}; unset 'sshv[-1]'
      ssh_cmd=(ssh "${sshv[@]}" -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes "${fwd[@]}" "$dest")
    else
      ssh_cmd=(ssh -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes "${fwd[@]}" "$host")
    fi
    echo "$label: ${ssh_cmd[*]} $line"
    [ $DRY = 0 ] && { "${ssh_cmd[@]}" "$line" > "$LOGD/$label.log" 2>&1 < /dev/null & PIDS+=($!); }
  fi
  i=$((i + 1))
done
[ $DRY = 1 ] && exit 0
rc=0
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
[ -n "$CPID" ] && kill "$CPID" 2> /dev/null && wait "$CPID" 2> /dev/null
echo "logs in $LOGD"
exit $rc
