#!/bin/bash
# Sequential follow-up runs (memory-safe next to the P3/P4 jobs). All outputs under reports/studies/ (studies.guard).
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=2
S=reports/studies
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "P1 rerun (shared bound repair)"
for s in 42 7 123; do
  python -m studies.run_p1_realisability --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s \
    --out $S/p1_realisability/tuesday/seed_$s > $S/p1_realisability/tuesday/seed_$s.log 2>&1
done
for s in 42 7; do
  python -m studies.run_p1_realisability --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal --gap 0.05 \
    --attack-cap 6000 --seed $s --out $S/p1_realisability/wednesday/seed_$s > $S/p1_realisability/wednesday/seed_$s.log 2>&1
done

log "P6 rule transfer and mining"
mkdir -p $S/p6_transfer
python -m studies.run_p6_transfer --out $S/p6_transfer/rules > $S/p6_transfer/rules.log 2>&1

log "P6 dependency effect on new days"
declare -A DAYCSV=( [thursday_web]="D:/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
                    [friday_ddos]="D:/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
                    [friday_portscan]="D:/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
                    [friday_bot]="D:/Friday-WorkingHours-Morning.pcap_ISCX.csv" )
for day in thursday_web friday_ddos friday_portscan friday_bot; do
  mkdir -p $S/p6_transfer/$day
  for s in 42 7; do
    python -m studies.run_p1_realisability --study p6_transfer --csv "${DAYCSV[$day]}" --attack-cap 6000 --seed $s \
      --out $S/p6_transfer/$day/seed_$s > $S/p6_transfer/$day/seed_$s.log 2>&1
  done
done

log "P5 full runs"
mkdir -p $S/p5_query_validity/tuesday $S/p5_query_validity/wednesday
for s in 42 7; do
  python -m studies.run_p5_query_validity --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s \
    --out $S/p5_query_validity/tuesday/seed_$s > $S/p5_query_validity/tuesday/seed_$s.log 2>&1
done
python -m studies.run_p5_query_validity --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal --gap 0.05 \
  --attack-cap 6000 --seed 42 --records-per-class 6 \
  --out $S/p5_query_validity/wednesday/seed_42 > $S/p5_query_validity/wednesday/seed_42.log 2>&1

log "P3 Wednesday (rerun after out-of-memory)"
for s in 42 7; do
  python -m studies.run_p3_p4 --part p3 --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal --gap 0.05 \
    --attack-cap 6000 --seed $s --records-per-class 10 --out $S/p3_p4/wednesday/seed_$s > $S/p3_p4/wednesday/seed_${s}_p3.log 2>&1
done
log "ALL DONE"
