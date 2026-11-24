# Dataset Directory (XAI-IDS)

This directory is intended for storing dataset files such as the Canadian Institute for Cybersecurity Intrusion Detection System 2017 (CICIDS2017) CSV files.

### Recommended Files:
- `Wednesday-workingHours.pcap_ISCX.csv` (includes DoS / Heartbleed)
- `Tuesday-WorkingHours.pcap_ISCX.csv` (includes FTP-Patator and SSH-Patator)
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` (PortScan)
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (DDoS)

### How to use:
1. Download the official CICIDS2017 CSV files from the UNB Canadian Institute for Cybersecurity repository:
   https://www.unb.ca/cic/datasets/ids-2017.html
2. Place the extracted CSV files in this directory or upload them directly using the **Dataset Explorer** in the XAI-IDS web interface.
3. For interface testing only, the application can generate **synthetic** demo flows that follow the CICIDS2017 column schema. These are not real traffic and not CICIDS2017 records; never report results computed on them.
