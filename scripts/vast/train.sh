#!/bin/sh
# train.sh NAME CMD: a long training run on an interruptible vast.ai instance, kept going across preemptions; run on
# forlindesk2, in a session of its own (setsid nohup), from the PODS directory (install.sh):
#   cd /data/nwc-vast && setsid nohup sh train.sh mega1 'sh scripts/train.sh run1' > mega1.log 2>&1 &
# The instance nwc-NAME (VAST_JOB=TRAIN_JOB ranking, mega-b: nearly free bandwidth, fast downloads; TRAIN_DISK GB, 150) gets the
# training repo at TRAIN_REF from GitHub (TRAIN_REPO, default SuperOptimizer/mega, with its submodules - nwc), an mcc of
# TRAIN_MCC's revision (the image's, else built from GitHub: boot.sh's podmcc.sh), and runs CMD in it with
# NWC_CKPT_DIR=/root/ckpt: CMD must resume from the newest checkpoint there and fetch its own data (nothing is uploaded
# from here: the desk's uplink is ~0.6 MB/s). Every TRAIN_PULL seconds (600) the checkpoints come down to TRAIN_KEEP
# (/data/mega/ckpt/NAME) - a copy for evaluation and the record, not for resuming (that would be an upload).
# Preemption: an outbid instance is stopped by vast, its disk kept; it starts again when its bid is the highest. While it
# is down the bid goes up 15 % every TRAIN_REBID seconds (900), within the spend cap and at most TRAIN_MAXDPH ($/h, 0.40);
# back up, CMD starts again and resumes from /root/ckpt. Lost for good (destroyed, or down TRAIN_GIVEUP s, 3 h): a new
# instance, and CMD resumes from TRAIN_RESUME_URL when set (a place the instances push checkpoints to, e.g. a Hugging
# Face repo: CMD's own business; its token, TRAIN_TOKEN_FILE - ~/huggingface - goes over ssh's stdin into the instance's
# /root/.hf_token, mode 600, CMD told its path in HF_TOKEN_FILE), else from scratch - said in the log. Ends when CMD does (its exit code in /root/train.rc):
# the checkpoints pulled a last time, the instance destroyed.
set -u
N=$1 CMD=$2
P=$(cd "$(dirname "$0")" && pwd); export PODS=$P
TREE=${TRAIN_NWC:-/data/ovs/vastmain}   # (an nwc checkout on main: its scripts/podmcc.sh builds the instance's mcc)
S=$P/$N/ssh KEEP=${TRAIN_KEEP:-/data/mega/ckpt/$N}
REPO=${TRAIN_REPO:-https://github.com/SuperOptimizer/mega} REF=${TRAIN_REF:-main}
MREV=${TRAIN_MCC:-$(cat "$HOME/.local/mcc/VERSION" 2>/dev/null)}
TOKF=${TRAIN_TOKEN_FILE:-$HOME/huggingface}
PULL=${TRAIN_PULL:-600} REBID=${TRAIN_REBID:-900} GIVEUP=${TRAIN_GIVEUP:-10800} MAXDPH=${TRAIN_MAXDPH:-0.40}
log() { echo "train $N $(date '+%m-%d %H:%M:%S'): $*"; }
st() { sh "$P/status.sh" 2>/dev/null | awk -F'\t' -v n="nwc-$N" '$1 == n { print $3 }'; }
mkdir -p "$KEEP" "$P/$N"
printf '#!/bin/sh\nshift\nexec sh %s "$*"\n' "$S" > "$P/$N/rsh"
setup() {   # the instance's repo, mcc and the command's start
    sh "$S" "cd /root && { [ -d mega/.git ] || git clone -q --recurse-submodules $REPO mega; } && cd mega && git fetch -q origin $REF &&
        git checkout -q -f FETCH_HEAD && git submodule update -q --init --recursive && git log --oneline -1" || return 1
    sh "$S" "cat > /root/podmcc.sh" < "$TREE/scripts/podmcc.sh" || return 1
    # (the checkpoint repo's token: over ssh's stdin into a 600 file, never in the instance's env, its onstart or the vast
    # API body - those show in vast's console and logs; CMD gets its path, HF_TOKEN_FILE)
    if [ -n "${TRAIN_RESUME_URL:-}" ] && [ -s "$TOKF" ]; then
        sh "$S" "umask 077; cat > /root/.hf_token && chmod 600 /root/.hf_token" < "$TOKF" || return 1
    fi
    sh "$S" "if [ \"\$(cat /usr/VERSION 2>/dev/null)\" = $MREV ] && [ -x /usr/mcc ]; then rm -rf /root/mccd && mkdir -p /root/mccd && for f in mcc linux-x64 cuda VERSION; do ln -s /usr/\$f /root/mccd/\$f; done && ln -sf /root/mccd/mcc /root/mcc; else
        [ -x /root/mcc-$MREV/mcc ] || sh /root/podmcc.sh $MREV /root/mcc-$MREV > /root/podmcc.log 2>&1 || exit 1; ln -sf /root/mcc-$MREV/mcc /root/mcc; fi" || return 1
}
start() {   # CMD in the background on the instance, unless it runs already or has ended
    sh "$S" "cd /root/mega && [ ! -f /root/train.rc ] && { [ -f /root/train.pid ] && kill -0 \$(cat /root/train.pid) 2>/dev/null ||
        { mkdir -p /root/ckpt; NWC_MCC=/root/mcc NWC_CKPT_DIR=/root/ckpt TRAIN_RESUME_URL='${TRAIN_RESUME_URL:-}' HF_TOKEN_FILE=/root/.hf_token setsid nohup sh -c '$CMD; r=\$?; rm -f /root/.hf_token; echo \$r > /root/train.rc' >> /root/train.log 2>&1 < /dev/null &
          echo \$! > /root/train.pid; echo started; }; }"
}
pull() { rsync -a --partial -e "sh $P/$N/rsh" "x:/root/ckpt/" "$KEEP/" 2>&1 | tail -2; rsync -a -e "sh $P/$N/rsh" "x:/root/train.log" "$KEEP/train.log" 2>/dev/null; }
# (the token file off the instance when the run ends, here or there - CMD's wrapper deletes it on exit - or this supervisor
# is stopped; a destroyed instance takes its disk with it)
untoken() { [ -f "$S" ] && sh "$S" "rm -f /root/.hf_token" 2>/dev/null; }
trap 'untoken; exit 143' INT TERM
up=0 down=0 lastpull=0 lastbid=0 fresh=1
while :; do
    s=$(st)
    case $s in
    "")
        [ $fresh = 1 ] || log "nwc-$N is gone: a new instance$( [ -n "${TRAIN_RESUME_URL:-}" ] && echo ", resuming from $TRAIN_RESUME_URL" || echo ": the run starts again from scratch (no TRAIN_RESUME_URL)")"
        VAST_JOB=${TRAIN_JOB:-mega-b} VAST_DISK=${TRAIN_DISK:-150} VAST_RAM_GB=${TRAIN_RAM_GB:-30} sh "$P/deploy.sh" "$N" >> "$P/$N/deploy.log" 2>&1 ||
            { log "no instance to be had (deploy.log): again in 5 min"; sleep 300; continue; }
        fresh=0 up=0 down=0
        log "rented: $(tail -2 "$P/$N/deploy.log" | head -1 | cut -c1-200)" ;;
    RUNNING)
        if [ $up = 0 ]; then
            setup > "$P/$N/setup.log" 2>&1 || { log "setup failed ($P/$N/setup.log): again in 2 min"; sleep 120; continue; }
            log "set up: $(tail -1 "$P/$N/setup.log")"; up=1 down=0
        fi
        r=$(start 2>/dev/null); [ "$r" = started ] && log "CMD started (resumes from /root/ckpt)"
        if [ $(($(date +%s) - lastpull)) -ge "$PULL" ]; then pull > /dev/null; lastpull=$(date +%s); fi
        rc=$(sh "$S" "cat /root/train.rc 2>/dev/null")
        if [ -n "$rc" ]; then
            pull; untoken; log "CMD ended, exit $rc: checkpoints in $KEEP; instance destroyed"; sh "$P/terminate.sh" "$N"; exit "$rc"
        fi ;;
    *)
        [ $down = 0 ] && { down=$(date +%s); log "nwc-$N $s (preempted?): waiting for it to come back"; }
        up=0
        now=$(date +%s)
        if [ $((now - down)) -ge "$GIVEUP" ]; then
            log "down $(((now - down) / 60)) min: given up, destroyed (its disk, the token file with it)"; sh "$P/terminate.sh" "$N"; continue
        fi
        if [ $((now - lastbid)) -ge "$REBID" ] && [ $((now - down)) -ge "$REBID" ]; then
            PODS=$P python3 "$P/vast.py" rebid "$N" 1.15 "$MAXDPH" && log "bid raised"
            lastbid=$now
        fi ;;
    esac
    sleep 60
done
