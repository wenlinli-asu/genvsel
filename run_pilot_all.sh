#!/bin/zsh
# All arms on the same hard instances; 3 runs in parallel (each uses 2 cores).
cd "$(dirname "$0")"
: ${LLM_BACKEND:=asu} ${LLM_MODEL:=aws/claude5_5_opus}
export LLM_BACKEND LLM_MODEL
[ -z "$ASU_CREATEAI_TOKEN" ] && eval "$(grep "^export ASU_CREATEAI_TOKEN=" ~/.zshrc | tail -1)"
OUT=${OUT:-results/pilot_v2}
mkdir -p $OUT logs
jobs_list=()
for stem in instances/sc_hard/setcover_00{0,1,2} instances/cfl_hard/cfl_00{0,1,2}; do
  for arm in A0 A0w A7 A2 A4 A5; do jobs_list+=("$stem $arm"); done
done
printf "%s\n" "${jobs_list[@]}" | xargs -P 3 -L 1 zsh -c '.venv/bin/python run.py --stem $0 --arm $1 --time 300 --heur_time 30 --seed 0 --out '$OUT' >> logs/pilot_v2.log 2>&1'
.venv/bin/python analyze.py $OUT
