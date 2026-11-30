"""
New studies (P1-P8 of docs/Open_Gaps_and_Proposed_Publications.pdf).

Rules for this package, so earlier publications are never overwritten:
  - Code here only IMPORTS the existing pipeline (src/, experiments/); it never edits it.
  - Every output goes under reports/studies/<study>/ or docs/studies/<study>/, via
    studies.guard.output_dir / doc_path, which refuse any other location.
  - publications/manifest.json records SHA-256 hashes of every file behind the earlier
    publications; tests/test_publication_freeze.py fails if any of them changes.
"""
