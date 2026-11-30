#!/bin/bash
# Tables and figures of the supplement's later sections (paper/sidestep_bench/supp) from the benchmark logs:
#   logs/bench           main grid (rendered frames)       -> tables/main_rows.tex, comparison tables, figures/{outcomes,speed}.pdf
#   logs/bench_ablations ablations (seed 1)                -> tables/ablation_rows.tex
#   logs/bench_contacts  contact-logged replicate          -> tables/contacts_rows.tex (with logs/bench)
#   logs/bench_teacher   RL teacher analysis conditions    -> tables/teacher_rows.tex
#   logs/bench_crowd     every pedestrian perceives the robot -> tables/crowd_rows.tex
#   logs/bench_vlmnav_r2l VLMnav arrows numbered right to left -> tables/numbering_rows.tex
#   logs/bench_realism   renders vs Cosmos transfers       -> tables/realism_rows.tex, figures/cosmos.pdf
#   logs/bench_gallery   every robot recorded (one run)    -> figures/scenes.pdf
# Usage (from the repository root, in the Isaac Lab environment):
#   bash scripts/bench/make_paper.sh
set -e
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
P=paper/sidestep_bench/supp
R=logs/bench/report
python scripts/bench/report.py --root logs/bench --out $R
python scripts/bench/ablations.py --root logs/bench_ablations --base logs/bench --out $R
python scripts/bench/behavior.py --root logs/bench --out $R/behavior.json
python scripts/bench/contacts.py --roots logs/bench_contacts logs/bench logs/bench_plan --out $R \
  --body_models idle forward goal_seeker rl_teacher vlmnav_rule qwen3.5-27b-vlmnav qwen3.5-27b-vlmnav_p0.5 \
  qwen3.5-27b-vlmnav_prev gemma-4-31b-vlmnav qwen3.8-flash-vlmnav internvla-n1-s2 internvla-n1-dual lightnav-0
cp $R/contacts_rows.tex $P/tables/contacts_rows.tex
cp $R/contacts_all_rows.tex $P/tables/contacts_all_rows.tex
if [ -d logs/bench_teacher ]; then
  python scripts/bench/crowd.py --root logs/bench_teacher --base logs/bench --base_model rl_teacher --out $R \
    --name teacher_rows.tex
  cp $R/teacher_rows.tex $P/tables/teacher_rows.tex
fi
# Analysis variants of a sampled model are compared with its replicate in logs/bench_contacts (same inference server
# configuration: Qwen3.5-27B with tensor parallelism over two GPUs); deterministic policies play the main grid's episodes
# identically in both roots.
if [ -d logs/bench_plan ]; then
  python scripts/bench/crowd.py --root logs/bench_plan --base logs/bench_contacts --out $R --name plan_rows.tex \
    --models qwen3.5-27b-vlmnav_p0.5 qwen3.5-27b-vlmnav_prev \
    --base_model "qwen3.5-27b-vlmnav_p0.5=qwen3.5-27b-vlmnav,qwen3.5-27b-vlmnav_prev=qwen3.5-27b-vlmnav"
  python scripts/bench/crowd.py --root logs/bench_plan --base logs/bench --out $R --name plan_rule_rows.tex \
    --models vlmnav_rule_p0.3 --base_model vlmnav_rule
  cat $R/plan_rule_rows.tex $R/plan_rows.tex > $P/tables/plan_rows.tex
fi
if [ -d logs/bench_crowd ]; then
  python scripts/bench/crowd.py --root logs/bench_crowd --base logs/bench_contacts --out $R
  cp $R/crowd_rows.tex $P/tables/crowd_rows.tex
fi
if [ -d logs/bench_vlmnav_r2l ]; then
  python scripts/bench/crowd.py --root logs/bench_vlmnav_r2l --base logs/bench --out $R --name numbering_rows.tex
  cp $R/numbering_rows.tex $P/tables/numbering_rows.tex
fi
if [ -d logs/bench_realism_sim ]; then  # (the best model with Cosmos3-Nano-Sim-Transfer frames; numbers/sim_transfer_text.tex)
  python scripts/bench/report.py --root logs/bench_realism_sim --out logs/bench_realism_sim/report
fi
if [ -d logs/bench_realism ]; then
  python scripts/bench/report.py --root logs/bench_realism --out logs/bench_realism/report
  [ -f logs/bench_realism/report/paper_realism.tex ] && cp logs/bench_realism/report/paper_realism.tex $P/tables/realism_rows.tex
  if [ -d logs/bench_realism_base ]; then
    python scripts/bench/transfer_settings.py --fast logs/bench_realism --guided logs/bench_realism_base \
      --out logs/bench_realism/report
    cp logs/bench_realism/report/transfer_rows.tex $P/tables/transfer_rows.tex
  fi
fi
python scripts/bench/figures.py --root logs/bench --gallery logs/bench_gallery --realism logs/bench_realism \
  --results $R/results.json --out $P/figures
cp $R/paper_main.tex $P/tables/main_rows.tex
cp $R/paper_ablations.tex $P/tables/ablation_rows.tex
cp $R/paper_kinds.tex $P/tables/kinds_rows.tex
cp $R/paper_levels.tex $P/tables/levels_rows.tex
python scripts/bench/crowd.py --root logs/bench_contacts --base logs/bench --out $R --name replicate_rows.tex
cp $R/replicate_rows.tex $P/tables/replicate_rows.tex
for f in interface scaffold baseline specialist pretraining; do
  [ -f $R/paper_comparisons_$f.tex ] && cp $R/paper_comparisons_$f.tex $P/tables/comparisons_${f}_rows.tex
done
