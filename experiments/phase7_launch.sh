#!/bin/bash
# Phase 7: 5 seeds x 100 records/class x 10 candidates, all metrics
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=3
for s in 42 7 123 2024 31337; do
  python -m experiments.run_robustness_profiles --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv \
    --records-per-class 100 --candidates 10 --seed $s --out reports/phase7/seed_$s > reports/phase7/seed_$s.log 2>&1 &
done
wait
echo ALL DONE
