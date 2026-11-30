#!/bin/bash
# Finishing run: P3 capped per class (earlier per-record checkpoints are reused), P5 in parallel,
# then summaries and the results document once every study process (including P4) has finished.
cd /d/MINI_PROJECT
export OMP_NUM_THREADS=1
S=reports/studies
log() { echo "[$(date +%H:%M:%S)] $*"; }
log "P3 (capped) and P5"
for s in 42 7; do
  python -m studies.run_p3_p4 --part p3 --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s --records-per-class 10 \
    --cap-per-class 5 --out $S/p3_p4/tuesday/seed_$s >> $S/p3_p4/tuesday/seed_${s}_p3.log 2>&1 &
  sleep 45
  python -m studies.run_p3_p4 --part p3 --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal --gap 0.05 \
    --attack-cap 6000 --seed $s --records-per-class 6 --cap-per-class 3 \
    --out $S/p3_p4/wednesday/seed_$s >> $S/p3_p4/wednesday/seed_${s}_p3.log 2>&1 &
  sleep 45
done
for s in 42 7; do
  python -m studies.run_p5_query_validity --csv D:/Tuesday-WorkingHours.pcap_ISCX.csv --seed $s --records-per-class 5 \
    --lime-samples 1000 --kshap-samples 200 --out $S/p5_query_validity/tuesday/seed_$s >> $S/p5_query_validity/tuesday/seed_$s.log 2>&1 &
  sleep 45
done
python -m studies.run_p5_query_validity --csv D:/Wednesday-workingHours.pcap_ISCX.csv --split temporal --gap 0.05 \
  --attack-cap 6000 --seed 42 --records-per-class 3 --lime-samples 1000 --kshap-samples 200 \
  --out $S/p5_query_validity/wednesday/seed_42 >> $S/p5_query_validity/wednesday/seed_42.log 2>&1 &
wait
log "waiting for P4 workers"
while tasklist 2>/dev/null | grep -qi "python.exe"; do
  powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'run_p3_p4' }) { exit 0 } else { exit 1 }" || break
  sleep 30
done
log "summaries and report"
python -m studies.summarize_studies
python -m studies.make_studies_report
log "ALL DONE"
