"""
Narrative (LLM-written) explanations of flow alerts and their robustness (proposal P7).

Narrators turn a flow's exact TreeSHAP attributions into a short text for an analyst:
    TemplateNarrator  deterministic sentences from the top-k attributions (faithful by construction;
                      the baseline and the test harness)
    ClaudeNarrator    Claude (claude-opus-5-5) writes the narrative from the same attribution table.
                      Requires the `anthropic` package and credentials; never called unless the runner
                      is given --run-llm (API calls cost money).

Scoring reads what an analyst reads: cited_features() finds the feature names a narrative mentions,
in order of first mention. faithfulness() compares them with the SHAP top-k; stability() compares the
features cited for a flow and for its perturbed version.
"""

import re
from typing import Dict, List, Optional, Sequence

import numpy as np

MODEL = "claude-opus-5-5"
SYSTEM = (
    "You explain alerts from a network intrusion detector to a security analyst. You receive the "
    "detector's decision for one network flow and the feature contributions computed by SHAP for that "
    "decision. Write 3 to 5 sentences that explain the decision. Name every feature you rely on exactly as "
    "it is written in the table, and say whether it pushed the flow towards 'attack' or towards 'benign'. "
    "Rely only on the table; do not speculate about attack types that the table does not support."
)


def attribution_table(names: Sequence[str], values: Sequence[float], phi: np.ndarray, k: int = 10) -> str:
    order = np.argsort(-np.abs(phi))[:k]
    lines = ["feature | value | contribution (log-odds; + = towards attack)"]
    for i in order:
        lines.append(f"{names[i]} | {values[i]:.6g} | {phi[i]:+.4f}")
    return "\n".join(lines)


def prompt(decision: str, margin: float, table: str) -> str:
    return (f"Detector decision: {decision} (log-odds {margin:+.3f}).\n\n"
            f"SHAP contributions, largest magnitude first:\n{table}\n\nExplain this decision.")


class TemplateNarrator:
    name = "template"

    def __init__(self, k: int = 4):
        self.k = k

    def __call__(self, names, values, phi, decision, margin) -> str:
        order = np.argsort(-np.abs(phi))[:self.k]
        parts = [f"The flow was classified as {decision}."]
        for i in order:
            direction = "attack" if phi[i] > 0 else "benign"
            parts.append(f"{names[i]} (value {values[i]:.4g}) pushed the decision towards {direction} "
                         f"by {abs(phi[i]):.3f} log-odds.")
        return " ".join(parts)


class ClaudeNarrator:
    """Claude Opus 5.5, low effort (a short summarisation task), server-side refusal fallback enabled."""
    name = MODEL

    def __init__(self, effort: str = "low"):
        import anthropic                      # optional dependency: pip install anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()   # resolves ANTHROPIC_API_KEY / auth token / `ant auth login` profile
        self.effort = effort
        self.calls = 0
        self.refusals = 0

    def __call__(self, names, values, phi, decision, margin) -> Optional[str]:
        self.calls += 1
        response = self.client.beta.messages.create(
            model=MODEL,
            max_tokens=2000,
            system=SYSTEM,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": prompt(decision, margin, attribution_table(names, values, phi))}],
        )
        if response.stop_reason == "refusal":
            self.refusals += 1
            return None
        return "".join(b.text for b in response.content if b.type == "text").strip()


class LocalNarrator:
    """A free, locally run open-weight instruct model (Hugging Face transformers, CPU), same prompt as
    ClaudeNarrator. Greedy decoding, so narratives are reproducible. Default: Qwen2.5-1.5B-Instruct
    (Apache-2.0, no login needed; ~3 GB download on first use)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-1.5B-Instruct", max_new_tokens: int = 150, dtype: str = "float32"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.name = model_id.split("/")[-1]
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, dtype))
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.calls = 0
        self.refusals = 0

    def __call__(self, names, values, phi, decision, margin) -> Optional[str]:
        self.calls += 1
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": prompt(decision, margin, attribution_table(names, values, phi))}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self.torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def cited_features(text: Optional[str], names: Sequence[str]) -> List[str]:
    """Feature names mentioned in the text, in order of first mention (longest names matched first,
    so 'Fwd Packet Length Mean' is not also counted as 'Packet Length Mean')."""
    if not text:
        return []
    found, taken = [], np.zeros(len(text), bool)
    for n in sorted(set(names), key=len, reverse=True):
        for m in re.finditer(re.escape(n), text, flags=re.IGNORECASE):
            if not taken[m.start():m.end()].any():
                taken[m.start():m.end()] = True
                found.append((m.start(), n))
    seen, out = set(), []
    for _, n in sorted(found):
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _jaccard(a, b) -> Optional[float]:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else None


def faithfulness(cited: Sequence[str], names: Sequence[str], phi: np.ndarray) -> Dict:
    if not cited:
        return {"n_cited": 0, "cited_in_shap_topk": None, "top1_cited_first": None}
    k = len(cited)
    topk = [names[i] for i in np.argsort(-np.abs(phi))[:k]]
    return {"n_cited": k, "cited_in_shap_topk": len(set(cited) & set(topk)) / k,
            "top1_cited_first": cited[0] == names[int(np.argmax(np.abs(phi)))]}


def stability(cited_a: Sequence[str], cited_b: Sequence[str]) -> Dict:
    return {"cited_jaccard": _jaccard(cited_a, cited_b),
            "same_first_feature": (cited_a[0] == cited_b[0]) if cited_a and cited_b else None}
