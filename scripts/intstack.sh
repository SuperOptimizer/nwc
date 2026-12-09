#!/bin/sh
# scripts/intstack.sh: stack ready branches onto main for an integration round, in a worktree of its own.
#
#   scripts/intstack.sh [-b BASE] [-w DIR] [-n NAME] [-s] BRANCH...     stack
#   scripts/intstack.sh -c [-w DIR] [-s]                                  continue after a conflict was resolved
#
# Each BRANCH (wf/x, a local branch, a sha; origin's copy when origin has one, fetched first) is merged in order with
# `git merge --no-edit` onto NAME (default int/stack-MMDD-HHMM), made at BASE (default origin/main) in the worktree DIR
# (default ../nwc-intstack-MMDD-HHMM beside this checkout). A branch that is already in the stack is passed over.
# At the first conflict it stops: the branch, its conflicting files, the merge left in DIR to resolve (fix, `git add`,
# `git commit --no-edit`, then intstack.sh -c -w DIR), the branches still to come in DIR/.intstack-todo. -s: skip a
# conflicting branch instead (merge aborted, branch listed as skipped, the rest stacked; hand it back to its agent).
# Log: DIR/.intstack.log "branch|result|seconds|files changed|conflicting files", printed as a table at the end. Nothing
# is pushed: gate the result (scripts/intgate.sh -s NAME's sha -r DIR) and push it yourself.
# Exit: 0 all stacked, 1 stopped at a conflict, 2 usage, 3 some skipped (-s).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
usage() { sed -n '2,/^set -u/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
ts=$(date +%m%d-%H%M)
BASE=origin/main DIR= NAME=int/stack-$ts SKIP=0 CONT=0
while getopts b:w:n:sch o; do
    case $o in b) BASE=$OPTARG ;; w) DIR=$OPTARG ;; n) NAME=$OPTARG ;; s) SKIP=1 ;; c) CONT=1 ;; *) usage ;; esac
done
shift $((OPTIND - 1))
DIR=${DIR:-$(dirname "$here")/nwc-intstack-$ts}

if [ $CONT = 1 ]; then
    [ -f "$DIR/.intstack-todo" ] || { echo "intstack: nothing to continue in $DIR" >&2; exit 2; }
    if git -C "$DIR" rev-parse -q --verify MERGE_HEAD >/dev/null; then echo "intstack: the merge in $DIR is not committed yet" >&2; exit 1; fi
    awk -F'|' -v OFS='|' '$2 == "CONFLICT" { $2 = "resolved by hand" } { print }' "$DIR/.intstack.log" > "$DIR/.intstack.t" && mv "$DIR/.intstack.t" "$DIR/.intstack.log"
    set -- $(cat "$DIR/.intstack-todo")
    cur=$(git -C "$DIR" rev-parse --abbrev-ref HEAD)
    echo "intstack: continuing $cur in $DIR: $*"
else
    [ $# -gt 0 ] || usage
    git -C "$here" fetch -q origin || { echo "intstack: fetch failed" >&2; exit 1; }
    git -C "$here" worktree add -q -b "$NAME" "$DIR" "$BASE" || exit 1
    : > "$DIR/.intstack.log"
    echo "intstack: $NAME at $(git -C "$DIR" rev-parse --short HEAD) ($BASE) in $DIR: $# branches"
fi
LOG=$DIR/.intstack.log
rc=0
while [ $# -gt 0 ]; do
    b=$1; shift
    echo "$*" > "$DIR/.intstack-todo"
    # origin's copy when origin has it (an agent's pushed wf/ branch), else the ref as given
    if git -C "$DIR" fetch -q origin "$b" 2>/dev/null; then ref=$(git -C "$DIR" rev-parse FETCH_HEAD)
    else ref=$(git -C "$DIR" rev-parse -q --verify "$b^{commit}" || git -C "$DIR" rev-parse -q --verify "origin/$b^{commit}") || { echo "intstack: no branch $b"; echo "$b|missing|0|0|0" >> "$LOG"; rc=1; break; }; fi
    if git -C "$DIR" merge-base --is-ancestor "$ref" HEAD; then echo "$b|in already|0|0|0" >> "$LOG"; echo "  $b: in already"; continue; fi
    t0=$(date +%s)
    nf=$(git -C "$DIR" diff --name-only "HEAD...$ref" | wc -l)
    if git -C "$DIR" merge -q --no-edit -m "Merge $b" "$ref" >/dev/null 2>&1; then
        t1=$(date +%s); echo "$b|merged|$((t1 - t0))|$nf|0" >> "$LOG"; echo "  $b: merged ($nf files, $((t1 - t0)) s)"
        continue
    fi
    t1=$(date +%s)
    cf=$(git -C "$DIR" diff --name-only --diff-filter=U)
    nc=$(echo "$cf" | grep -c .)
    if [ $SKIP = 1 ]; then
        git -C "$DIR" merge --abort
        echo "$b|skipped (conflict)|$((t1 - t0))|$nf|$nc" >> "$LOG"; echo "  $b: CONFLICT in $nc files, skipped: $(echo $cf)"
        rc=3; continue
    fi
    echo "$b|CONFLICT|$((t1 - t0))|$nf|$nc" >> "$LOG"
    echo "  $b: CONFLICT in $nc of its $nf files:"; echo "$cf" | sed 's/^/      /'
    echo "intstack: stopped at $b. Resolve in $DIR (git add, git commit --no-edit), then: $0 -c -w $DIR$( [ $# -gt 0 ] && echo " (still to come: $*)")"
    rc=1; break
done
[ $rc = 1 ] || rm -f "$DIR/.intstack-todo"
echo
printf '%-32s %-20s %6s %6s %9s\n' branch result s files conflicts
awk -F'|' '{ printf "%-32s %-20s %6s %6s %9s\n", $1, $2, $3, $4, $5 }' "$LOG"
echo "head: $(git -C "$DIR" rev-parse HEAD) ($(git -C "$DIR" rev-parse --abbrev-ref HEAD))"
exit $rc
