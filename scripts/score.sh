#!/bin/bash
# Usage: [RUNS="name1 name2"] [COMBINER_ARGS=--per_model] bash scripts/score.sh TAG TRACKS [COMBINER=name1:name2:...] ...
# Builds each combiner (logistic regression, out-of-fold on val) from work/predictions/<name>, scores single runs and
# combiners with DashCop's tr_eval.py (operating point chosen on val, test scored once) -> results/TAG/results.md
source "$(dirname "$0")/common.sh"
TAG=$1; TRACKS=$2; shift 2
D=$ROOT/work/tracks/$TRACKS; O=$ROOT/results/$TAG; mkdir -p "$O"; R=""
for r in ${RUNS:-}; do R="$R,$ROOT/work/predictions/$r"; done
for s in "$@"; do
  n=${s%%=*}; rs=${s#*=}; L=""
  for r in ${rs//:/ }; do L="$L,$ROOT/work/predictions/$r"; done
  python combiner/combiner.py --data "$D" --runs "${L#,}" --out "$O/$n" ${COMBINER_ARGS:-} | tail -2
  R="$R,$O/$n"
done
python evaluation/evaluate_dashcop.py --data "$D" --runs "${R#,}" --out "$O/results.md" --workers "$WORKERS" --tmp "$O/tmp"
cat "$O/results.md"
