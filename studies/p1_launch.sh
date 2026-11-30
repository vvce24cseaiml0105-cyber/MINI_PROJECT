#!/bin/bash
# Proposal P1 (packet-level realisability). Outputs only under reports/studies/p1_realisability/.
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=1
R=reports/studies/p1_realisability
mkdir -p $R/tuesday $R/wednesday
for s in 42 7 123; do
  python -m studies.run_p1_realisability --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s \
    --out $R/tuesday/seed_$s > $R/tuesday/seed_$s.log 2>&1
done
for s in 42 7; do
  python -m studies.run_p1_realisability --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal \
    --gap 0.05 --attack-cap 6000 --seed $s --out $R/wednesday/seed_$s > $R/wednesday/seed_$s.log 2>&1
done
echo ALL DONE
