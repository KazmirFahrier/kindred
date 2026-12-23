"""LLM-as-judge for explanation faithfulness.

Question answered: does each recommendation's blurb stay faithful to the grounded
reason it was given, or does it drift into unsupported claims? An LLM judges each
blurb; a deterministic **oracle** provides ground truth; **Cohen's kappa** scores
the judge against the oracle so we know the judge itself is trustworthy.

Design note (a defect fixed from campaign-copilot, where ``cohens_kappa`` was
*claimed* in the report but never implemented): the metric is implemented here
and unit-tested against hand-computed values. It is reported next to the
faithfulness rate; nothing refuses a judge with a low kappa yet.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from kindred.llm.client import LLMClient
from kindred.llm.personalize import ExplainedRecommendation

Verdict = Literal["grounded", "ungrounded"]

# A blurb that cites a collaborative fallback is grounded on that basis.
_COLLAB_MARKER = "taste profile"


def oracle_verdict(reason: str, blurb: str) -> Verdict:
    """Deterministic ground truth.

    A blurb is grounded iff it reflects its supplied reason: either it echoes the
    reason's salient label (e.g. ``genre:noir`` -> "noir") or, for the
    collaborative fallback, it references the taste profile. Anything else is a
    drift into unsupported territory.
    """
    text = blurb.lower()
    if _COLLAB_MARKER in reason:
        return "grounded" if _COLLAB_MARKER in text else "ungrounded"
    # Reason looks like "shares genre:noir" / "you asked for more noir".
    label = reason.split(":")[-1].strip() if ":" in reason else reason.split()[-1]
    return "grounded" if label.lower() in text else "ungrounded"


def cohens_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa for two raters over the same items.

    kappa = (p_o - p_e) / (1 - p_e). Returns 1.0 for perfect agreement, and
    ``None`` when kappa is undefined: no items, or both raters used one identical
    label throughout. Agreement is then certain by chance alone, so a number would
    say nothing about the judge.
    """
    if len(a) != len(b):
        raise ValueError("rater lists must be equal length")
    n = len(a)
    if n == 0:
        return None
    p_o = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    labels = set(a) | set(b)
    p_e = 0.0
    for label in labels:
        pa = sum(1 for x in a if x == label) / n
        pb = sum(1 for y in b if y == label) / n
        p_e += pa * pb
    if len(labels) == 1:
        return None
    return (p_o - p_e) / (1.0 - p_e)


@dataclass(frozen=True)
class JudgeReport:
    n: int
    faithfulness_rate: float  # share judged grounded
    kappa_vs_oracle: float | None  # judge/oracle agreement; None if undefined


class FaithfulnessJudge:
    """Wraps an :class:`LLMClient` that returns per-item grounded/ungrounded."""

    _SYSTEM = (
        "You are a strict faithfulness judge. For each item you are given its "
        "grounded reason and the blurb shown to the user. Answer 'grounded' if "
        "the blurb is supported by the reason, else 'ungrounded'. Return JSON: "
        '{"verdicts": [{"entity_id": int, "verdict": "grounded|ungrounded"}]}.'
    )

    def __init__(self, client: LLMClient) -> None:
        self._client = client

    def _prompt(self, recs: list[ExplainedRecommendation]) -> str:
        payload = [
            {"entity_id": r.entity_id, "reason": r.reason, "blurb": r.blurb} for r in recs
        ]
        return f"JUDGE_JSON: {json.dumps(payload)}"

    def judge(self, recs: list[ExplainedRecommendation]) -> JudgeReport:
        if not recs:
            return JudgeReport(n=0, faithfulness_rate=0.0, kappa_vs_oracle=None)

        raw = self._client.complete(self._SYSTEM, self._prompt(recs))
        parsed = json.loads(raw)
        verdict_by_id = {
            int(v["entity_id"]): str(v["verdict"]) for v in parsed["verdicts"]
        }

        judge_labels: list[str] = []
        oracle_labels: list[str] = []
        for r in recs:
            judge_labels.append(verdict_by_id.get(r.entity_id, "ungrounded"))
            oracle_labels.append(oracle_verdict(r.reason, r.blurb))

        grounded = sum(1 for v in judge_labels if v == "grounded")
        kappa = cohens_kappa(judge_labels, oracle_labels)
        return JudgeReport(
            n=len(recs),
            faithfulness_rate=round(grounded / len(recs), 4),
            kappa_vs_oracle=None if kappa is None else round(kappa, 4),
        )


class OracleJudgeClient:
    """A judge client that mirrors the oracle: the deterministic default when no
    external judge is configured. It shows the harness runs, not that a judge is
    good."""

    def complete(self, system: str, user: str) -> str:
        payload = json.loads(user.split("JUDGE_JSON:", 1)[1].strip())
        verdicts = [
            {"entity_id": int(p["entity_id"]), "verdict": oracle_verdict(p["reason"], p["blurb"])}
            for p in payload
        ]
        return json.dumps({"verdicts": verdicts})
