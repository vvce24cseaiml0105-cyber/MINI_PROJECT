"""
Analyst study interface for proposal P8 (separate from the project's Streamlit app).

    streamlit run studies/analyst_study_app.py -- --trials reports/studies/p8_analyst/trials_tuesday.json

Each participant sees every trial once, in a random order. Each trial is assigned at random to one
condition: no explanation, the true explanation, or the manipulated explanation (the detector's decision
is the same in all three). The participant chooses benign / malicious / escalate, rates confidence, and
the response time is logged. Responses are appended to reports/studies/p8_analyst/responses.csv.

Use only after ethics approval; the consent text below is a placeholder to be replaced by the approved one.
"""

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESPONSES = ROOT / "reports" / "studies" / "p8_analyst" / "responses.csv"
CONDITIONS = ("none", "true", "manipulated")


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", default="reports/studies/p8_analyst/trials_tuesday.json")
    return ap.parse_args(sys.argv[1:])


def bars(expl):
    import pandas as pd
    df = pd.DataFrame(expl).set_index("feature")
    st.bar_chart(df["contribution"], horizontal=True)
    st.caption("Positive = pushes towards 'attack'; negative = towards 'benign'.")


def main():
    st.set_page_config(page_title="Alert triage study", layout="centered")
    trials = json.loads((ROOT / args().trials).read_text(encoding="utf-8"))["trials"]
    s = st.session_state
    if "pid" not in s:
        st.title("Alert triage study")
        st.info("PLACEHOLDER consent text: replace with the ethics-approved information sheet and consent form.")
        pid = st.text_input("Participant ID")
        if st.button("I consent, start") and pid:
            rng = random.Random(pid)
            order = list(range(len(trials)))
            rng.shuffle(order)
            s.pid, s.order, s.i = pid, order, 0
            s.cond = {k: rng.choice(CONDITIONS) for k in order}
            s.t0 = time.time()
            st.rerun()
        return
    if s.i >= len(s.order):
        st.success("Thank you, the study is complete.")
        return
    k = s.order[s.i]
    tr, cond = trials[k], s.cond[k]
    st.subheader(f"Alert {s.i + 1} of {len(s.order)}")
    st.write(f"Detector decision: **{tr['decision']}** (log-odds {tr['log_odds']:+.2f})")
    st.table({"feature": list(tr["flow"]), "value": [f"{v:.6g}" for v in tr["flow"].values()]})
    if cond != "none":
        st.write("Why the detector decided this:")
        bars(tr["explanation_true"] if cond == "true" else tr["explanation_manipulated"])
    choice = st.radio("Your decision", ["benign", "malicious", "escalate"], index=None, key=f"c{s.i}")
    conf = st.slider("Confidence", 1, 5, 3, key=f"f{s.i}")
    if st.button("Submit", disabled=choice is None):
        RESPONSES.parent.mkdir(parents=True, exist_ok=True)
        new = not RESPONSES.exists()
        with open(RESPONSES, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["participant", "trial_id", "condition", "true_label", "decision_shown", "choice",
                            "confidence", "seconds"])
            w.writerow([s.pid, tr["trial_id"], cond, tr["true_label"], tr["decision"], choice, conf,
                        round(time.time() - s.t0, 2)])
        s.i += 1
        s.t0 = time.time()
        st.rerun()


if __name__ == "__main__":
    main()
