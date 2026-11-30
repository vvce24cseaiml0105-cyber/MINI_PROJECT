"""
Output guard and publication manifest.

    output_dir("p3_defences", "tuesday", "seed_42")  -> reports/studies/p3_defences/tuesday/seed_42
    doc_path("p3_defences", "draft.docx")            -> docs/studies/p3_defences/draft.docx

Both refuse paths that escape their study folder or that are listed in the publication
manifest, so a new study cannot overwrite an earlier result even by mistake.

    python -m studies.guard freeze   # (re)write publications/manifest.json from FROZEN_GLOBS
    python -m studies.guard check    # verify every recorded file is unchanged
"""

import fnmatch
import hashlib
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
STUDY_REPORTS = ROOT / "reports" / "studies"
STUDY_DOCS = ROOT / "docs" / "studies"
MANIFEST = ROOT / "publications" / "manifest.json"

# Everything behind the earlier publications: main manuscript (Phases 1-10), gap report,
# literature documents, P2 draft, their code and their results.
FROZEN_GLOBS = [
    "docs/*.md", "docs/*.docx", "docs/*.pdf",
    "src/*.py", "experiments/*.py", "experiments/*.sh", "pages/*.py", "app.py",
    "tests/test_*.py",
    "reports/phase4_pilot/**/*", "reports/phase7/**/*", "reports/phase8/**/*", "reports/paper_tables/**/*",
    "reports/phase9_margin_checks.json", "reports/gaps/**/*", "reports/model_instability/**/*",
]
EXCLUDE = ["*/_smoke/*", "*.log", "tests/test_publication_freeze.py"]


class ProtectedPathError(RuntimeError):
    pass


def _rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_files() -> List[Path]:
    out = set()
    for g in FROZEN_GLOBS:
        for p in ROOT.glob(g):
            if p.is_file() and not any(fnmatch.fnmatch(_rel(p), e) for e in EXCLUDE):
                out.add(p)
    return sorted(out)


def load_manifest() -> Dict[str, str]:
    if not MANIFEST.exists():
        return {}
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]


def freeze() -> Dict[str, str]:
    files = {_rel(p): _sha256(p) for p in frozen_files()}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"description": "SHA-256 of files behind earlier publications; "
                                                   "must not change (tests/test_publication_freeze.py).",
                                    "git_tag": "publication-v1", "files": files}, indent=1), encoding="utf-8")
    return files


def check() -> Dict[str, List[str]]:
    changed, missing = [], []
    for rel, digest in load_manifest().items():
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
        elif _sha256(p) != digest:
            changed.append(rel)
    return {"changed": changed, "missing": missing}


def _assert_free(p: Path) -> Path:
    p = p.resolve()
    try:
        rel = _rel(p)
    except ValueError:
        raise ProtectedPathError(f"{p} is outside the project")
    if rel in load_manifest():
        raise ProtectedPathError(f"{rel} belongs to an earlier publication and must not be overwritten")
    return p


def output_dir(study: str, *parts: str) -> Path:
    base = (STUDY_REPORTS / study).resolve()
    p = base.joinpath(*parts).resolve()
    if base != p and base not in p.parents:
        raise ProtectedPathError(f"{p} escapes {base}")
    _assert_free(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def doc_path(study: str, filename: str) -> Path:
    base = (STUDY_DOCS / study).resolve()
    p = (base / filename).resolve()
    if p.parent != base:
        raise ProtectedPathError(f"{p} escapes {base}")
    base.mkdir(parents=True, exist_ok=True)
    return _assert_free(p)


def guarded_out(path: str, study: str) -> Path:
    """For --out arguments: the path must lie inside reports/studies/<study>/."""
    p = (ROOT / path).resolve() if not Path(path).is_absolute() else Path(path).resolve()
    base = (STUDY_REPORTS / study).resolve()
    if base != p and base not in p.parents:
        raise ProtectedPathError(f"--out must be inside {base.relative_to(ROOT)}, got {path}")
    _assert_free(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "freeze":
        print(f"recorded {len(freeze())} files in {MANIFEST.relative_to(ROOT)}")
    else:
        r = check()
        print(f"changed: {len(r['changed'])}, missing: {len(r['missing'])}")
        for k in ("changed", "missing"):
            for f in r[k]:
                print(f"  {k}: {f}")
        sys.exit(1 if r["changed"] or r["missing"] else 0)
