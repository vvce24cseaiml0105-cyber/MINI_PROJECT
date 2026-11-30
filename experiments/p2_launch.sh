#!/bin/bash
# Proposal P2 (model-induced vs input-induced explanation instability).
# Tuesday random split (3 seeds) and Wednesday temporal split (2 seeds, attack classes capped), as in Phases 7/8.
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=3
mkdir -p reports/model_instability/tuesday reports/model_instability/wednesday
for s in 42 7 123; do
  python -m experiments.run_model_instability --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s \
    --out reports/model_instability/tuesday/seed_$s > reports/model_instability/tuesday/seed_$s.log 2>&1 &
done
for s in 42 7; do
  python -m experiments.run_model_instability --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal \
    --gap 0.05 --attack-cap 6000 --seed $s \
    --out reports/model_instability/wednesday/seed_$s > reports/model_instability/wednesday/seed_$s.log 2>&1 &
done
wait
echo ALL DONE
