#!/bin/zsh
# Main comparison: single-source CFL 300x80, 10 instances x 3 seeds x arms {A0, A7, A2, A4},
# 900 s per run, 60 s per heuristic, pipelined LLM decisions, 3 runs in parallel.
# Jobs are ordered seed -> instance -> arm, so a partial run still gives complete paired blocks.
cd "$(dirname "$0")"
: ${LLM_BACKEND:=asu} ${LLM_MODEL:=aws/claude5_5_opus}
export LLM_BACKEND LLM_MODEL
[ -z "$ASU_CREATEAI_TOKEN" ] && eval "$(grep "^export ASU_CREATEAI_TOKEN=" ~/.zshrc | tail -1)"
OUT=${OUT:-results/main}
ARMS=(${=ARMS:-A0 A7 A2 A4})
mkdir -p $OUT logs
jobs_list=()
for seed in ${=SEEDS:-0 1 2}; do
  for stem in instances/cflss_main/cflss_00{0..9}; do
    for arm in $ARMS; do
      f="$OUT/cflss_main-$(basename $stem)__${arm}__s${seed}.json"
      [ -f "$f" ] || jobs_list+=("$stem $arm $seed")   # resumable
    done
  done
done
echo "$(date) starting ${#jobs_list[@]} runs" >> logs/main.log
printf "%s\n" "${jobs_list[@]}" | xargs -P 3 -L 1 zsh -c '.venv/bin/python run.py --stem $0 --arm $1 --seed $2 --time 900 --heur_time 60 --min_cycle 10 --pipeline 1 --out '$OUT' >> logs/main.log 2>&1'
echo "$(date) done" >> logs/main.log
