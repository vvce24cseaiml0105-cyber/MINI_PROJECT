#!/bin/bash
# Proposals P3 (defences) and P4 (attacks). Outputs only under reports/studies/p3_p4/ (studies.guard).
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=2
R=reports/studies/p3_p4
mkdir -p $R/tuesday $R/wednesday
for part in p4 p3; do
  for s in 42 7; do
    python -m studies.run_p3_p4 --part $part --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s \
      --records-per-class 20 --out $R/tuesday/seed_$s > $R/tuesday/seed_${s}_$part.log 2>&1 &
    python -m studies.run_p3_p4 --part $part --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal \
      --gap 0.05 --attack-cap 6000 --seed $s --records-per-class 10 \
      --out $R/wednesday/seed_$s > $R/wednesday/seed_${s}_$part.log 2>&1 &
  done
done
wait
echo ALL DONE
