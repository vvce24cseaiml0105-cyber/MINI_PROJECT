"""Narrative explanations (P7): citation parsing and scoring; no API calls."""

import numpy as np

from studies.llm_explanations import TemplateNarrator, cited_features, faithfulness, stability

NAMES = ["Packet Length Mean", "Fwd Packet Length Mean", "Flow Duration", "Destination Port", "Flow Bytes/s"]


def test_cited_features_longest_match_and_order():
    t = "Destination Port pushed towards attack; fwd packet length mean too, and Flow Duration."
    assert cited_features(t, NAMES) == ["Destination Port", "Fwd Packet Length Mean", "Flow Duration"]
    assert cited_features(None, NAMES) == []


def test_template_is_faithful_and_stable_on_identical_input():
    phi = np.array([0.1, -0.5, 0.05, 2.0, 0.3])
    vals = np.arange(5.0)
    t = TemplateNarrator(k=3)(NAMES, vals, phi, "attack", 2.5)
    c = cited_features(t, NAMES)
    assert c == ["Destination Port", "Fwd Packet Length Mean", "Flow Bytes/s"]
    f = faithfulness(c, NAMES, phi)
    assert f["cited_in_shap_topk"] == 1.0 and f["top1_cited_first"]
    assert stability(c, c) == {"cited_jaccard": 1.0, "same_first_feature": True}
