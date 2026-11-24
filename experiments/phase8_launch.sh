#!/bin/bash
# Phase 8: temporal (blocked, purged) split; Tuesday (FTP/SSH brute force) + Wednesday (DoS family)
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=3
mkdir -p reports/phase8/tuesday reports/phase8/wednesday
for s in 42 7 123; do
  python -m experiments.run_robustness_profiles --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --split temporal --gap 0.05 \
    --records-per-class 100 --candidates 10 --seed $s --out reports/phase8/tuesday/seed_$s > reports/phase8/tuesday/seed_$s.log 2>&1 &
done
for s in 42 7; do
  python -m experiments.run_robustness_profiles --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal --gap 0.05 --attack-cap 6000 \
    --records-per-class 50 --candidates 10 --seed $s --out reports/phase8/wednesday/seed_$s > reports/phase8/wednesday/seed_$s.log 2>&1 &
done
wait
echo ALL DONE
