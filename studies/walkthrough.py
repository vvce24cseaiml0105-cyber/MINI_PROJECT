"""
Step-by-step run of the project with captured outputs, written up as
docs/studies/walkthrough/Project_Run_Walkthrough.(docx|pdf).

Every step really runs; the document quotes its actual output. Nothing protected is written:
outputs go to reports/studies/walkthrough/ and docs/studies/walkthrough/ (studies.guard).

    python -m studies.walkthrough
"""

import glob
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from studies.guard import doc_path, output_dir  # noqa: E402

OUT = output_dir("walkthrough")
PY = sys.executable


def run(cmd, timeout=1800, env_threads=4):
    import os
    env = {**os.environ, "OMP_NUM_THREADS": str(env_threads), "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=env, encoding="utf-8",
                       errors="replace")
    lines = [l for l in (p.stdout + "\n" + p.stderr).splitlines()
             if l.strip() and "Warning" not in l and "warn(" not in l and "Loading weights" not in l
             and "ScriptRunContext" not in l]
    return {"cmd": " ".join(c if " " not in c else f'"{c}"' for c in cmd).replace(PY, "python"),
            "returncode": p.returncode, "seconds": round(time.time() - t0, 1), "output": lines}


def tail(r, n=12):
    return r["output"][-n:]


STEPS = []


def step(key, cmd, **kw):
    print(f"running {key} ...", flush=True)
    r = run(cmd, **kw)
    STEPS.append({"key": key, **r})
    print(f"  exit {r['returncode']} in {r['seconds']}s", flush=True)
    return r


PAGE_CHECK = r'''
import glob, json
from streamlit.testing.v1 import AppTest
res = []
for f in ["app.py"] + sorted(glob.glob("pages/*.py"), key=lambda s: int(s.split("/")[-1].split("\\")[-1].split("_")[0])):
    at = AppTest.from_file(f, default_timeout=240).run()
    title = next((e.value for e in list(at.title) + list(at.header)), "")
    res.append({"page": f.replace("\\", "/"), "ok": not at.exception, "title": str(title)[:80],
                "metrics": [f"{m.label}: {m.value}" for m in at.metric][:4],
                "tables": len(at.dataframe) + len(at.table), "charts": len(at.get("plotly_chart")),
                "info": [str(i.value)[:120] for i in at.info][:1],
                "error": [str(e.value)[:150] for e in at.exception][:1]})
print("PAGES_JSON=" + json.dumps(res))
'''

DEMO_ATTACK = r'''
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from src.experiment_data import prepare_split
from src.model_instability import build_family
from src.config import FEATURE_CONSTRAINTS
from studies.attack_engine import AttackEngine, AttackSpec
from studies.llm_explanations import TemplateNarrator, cited_features
split, _, _ = prepare_split("D:/Tuesday-WorkingHours.pcap_ISCX.csv", random_seed=42)
Xf, Xv, yf, yv = train_test_split(split["X_train"], split["y_train"], test_size=0.2, stratify=split["y_train"], random_state=42)
m = build_family("xgb", Xf, yf, Xv, yv, 42)
names = list(Xf.columns)
y = (pd.Series(np.asarray(split["y_raw_test"]).astype(str)).str.lower() != "benign").astype(int).to_numpy()
i = int(np.flatnonzero((y == 1) & (m.predict(split["X_test"]) == 1))[0])
x0 = split["X_test"].iloc[i]
print("Flow under test: true class", np.asarray(split["y_raw_test"])[i], "| detector says", "attack" if m.predict(pd.DataFrame([x0]))[0] else "benign")
eng = AttackEngine(m, Xf, FEATURE_CONSTRAINTS, names)
for pol in ("random", "greedy"):
    r = eng.run(x0, AttackSpec(pol, 192, "coupled", None, seed=7))
    xf = pd.DataFrame([r["_final_x"]])
    print(f"{pol:7s} search, 192 queries: label kept = {bool(m.predict(xf)[0] == m.predict(pd.DataFrame([x0]))[0])}, ERS = {r['ers']:.3f}, top-5 overlap = {r['top5_overlap']:.2f}")
    if pol == "greedy":
        nar = TemplateNarrator(k=3)
        t0 = nar(names, x0[names].to_numpy(float), r["_phi0"], "attack", 0)
        t1 = nar(names, r["_final_x"][names].to_numpy(float), r["_phi"], "attack", 0)
        print("Explanation before:", ", ".join(cited_features(t0, names)))
        print("Explanation after: ", ", ".join(cited_features(t1, names)))
'''


def main():
    step("env", [PY, "-c", "import sys, sklearn, xgboost, shap, pandas, streamlit, torch; "
                           "print('Python', sys.version.split()[0]); "
                           "print('xgboost', xgboost.__version__, '| shap', shap.__version__, '| scikit-learn', sklearn.__version__); "
                           "print('pandas', pandas.__version__, '| streamlit', streamlit.__version__, '| torch', torch.__version__)"])
    step("tests", [PY, "-m", "pytest", "-q", "-p", "no:warnings"], timeout=3600)
    step("guard", [PY, "-m", "studies.guard", "check"])
    step("pages", [PY, "-c", PAGE_CHECK], timeout=3600)
    step("demo_p1", [PY, "-m", "studies.run_p1_realisability", "--csv", "D:/Tuesday-WorkingHours.pcap_ISCX.csv",
                     "--seed", "42", "--records-per-class", "3", "--n-candidates", "3", "--n-boot", "200",
                     "--out", "reports/studies/p1_realisability/_walkthrough"])
    step("demo_attack", [PY, "-c", DEMO_ATTACK])
    step("summaries", [PY, "-m", "studies.summarize_studies"])
    (OUT / "steps.json").write_text(json.dumps(STEPS, indent=1), encoding="utf-8")
    print("saved", OUT / "steps.json")


if __name__ == "__main__":
    main()
