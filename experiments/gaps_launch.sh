#!/bin/bash
# Gap extensions (AL-Essa et al. 2026 future work 1 and 3): explanation-directed search, LIME, counterfactuals.
# Tuesday random split (3 seeds, as Phase 7) and Wednesday temporal split (2 seeds, as Phase 8).
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=3
mkdir -p reports/gaps/tuesday reports/gaps/wednesday
for s in 42 7 123; do
  python -m experiments.run_gap_extensions --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv \
    --records-per-class 30 --seed $s --out reports/gaps/tuesday/seed_$s > reports/gaps/tuesday/seed_$s.log 2>&1 &
done
for s in 42 7; do
  python -m experiments.run_gap_extensions --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal --gap 0.05 \
    --attack-cap 6000 --records-per-class 20 --seed $s --out reports/gaps/wednesday/seed_$s > reports/gaps/wednesday/seed_$s.log 2>&1 &
done
wait
echo ALL DONE
