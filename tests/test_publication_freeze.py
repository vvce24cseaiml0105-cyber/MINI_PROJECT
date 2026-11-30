"""Earlier publications must not be overwritten by new studies (studies/guard.py)."""

import pytest

from studies.guard import (ProtectedPathError, ROOT, check, doc_path, guarded_out, load_manifest,
                           output_dir)


def test_manifest_exists_and_is_large():
    files = load_manifest()
    assert len(files) > 100
    assert "docs/manuscript.md" in files
    assert any(f.startswith("reports/phase7/") for f in files)


def test_no_frozen_file_changed():
    r = check()
    # Results in reports/ are git-ignored: on a fresh clone they are absent, which is not a change.
    missing_tracked = [f for f in r["missing"] if not f.startswith("reports/")]
    assert not r["changed"], f"earlier publication files changed: {r['changed'][:10]}"
    assert not missing_tracked, f"earlier publication files deleted: {missing_tracked[:10]}"


def test_guard_refuses_escapes_and_protected_files():
    with pytest.raises(ProtectedPathError):
        output_dir("p3_defences", "..", "..", "phase7")
    with pytest.raises(ProtectedPathError):
        guarded_out("reports/phase7/new_run", "p3_defences")
    with pytest.raises(ProtectedPathError):
        doc_path("p3_defences", "../manuscript.md")
    p = output_dir("_guard_test")
    assert p.is_dir() and "studies" in p.parts
    p.rmdir()
