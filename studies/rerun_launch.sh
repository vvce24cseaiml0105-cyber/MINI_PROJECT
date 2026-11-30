#!/bin/bash
# Rerun of P3/P4 and P5 with per-record / per-variant checkpoints (safe to re-run after an interruption:
# finished work is skipped). Starts are staggered so that no two processes parse a CSV at the same time.
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=2
S=reports/studies
log() { echo "[$(date +%H:%M:%S)] $*"; }
mkdir -p $S/p3_p4/tuesday $S/p3_p4/wednesday $S/p5_query_validity/tuesday $S/p5_query_validity/wednesday

log "P3/P4"
for part in p4 p3; do
  for s in 42 7; do
    python -m studies.run_p3_p4 --part $part --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s \
      --records-per-class 10 --out $S/p3_p4/tuesday/seed_$s >> $S/p3_p4/tuesday/seed_${s}_$part.log 2>&1 &
    sleep 90
    python -m studies.run_p3_p4 --part $part --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal \
      --gap 0.05 --attack-cap 6000 --seed $s --records-per-class 6 \
      --out $S/p3_p4/wednesday/seed_$s >> $S/p3_p4/wednesday/seed_${s}_$part.log 2>&1 &
    sleep 90
  done
done
wait
log "P5"
for s in 42 7; do
  python -m studies.run_p5_query_validity --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s --records-per-class 5 \
    --lime-samples 1000 --kshap-samples 200 --out $S/p5_query_validity/tuesday/seed_$s >> $S/p5_query_validity/tuesday/seed_$s.log 2>&1
done
python -m studies.run_p5_query_validity --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal --gap 0.05 \
  --attack-cap 6000 --seed 42 --records-per-class 3 --lime-samples 1000 --kshap-samples 200 \
  --out $S/p5_query_validity/wednesday/seed_42 >> $S/p5_query_validity/wednesday/seed_42.log 2>&1
log "ALL DONE"
