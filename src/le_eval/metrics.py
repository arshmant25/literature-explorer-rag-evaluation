"""Custom Ragas metric: Reference Coverage.

Ragas' FactualCorrectness splits BOTH texts into claims. Its precision counts answer claims
supported by the reference; its "recall" mode is tp / (tp + fn), where tp is still the number
of ANSWER claims supported by the reference. With short reference answers, a correct answer that
adds the model or dataset name ("the big Transformer reached 28.4 BLEU on WMT 2014 En-De")
has no answer claim "supported" by the reference ("28.4 BLEU ..."), so F1 and recall are both 0.

Reference Coverage asks only: what share of the REFERENCE's claims does the answer support?
It uses the same claim-decomposition and NLI prompts as FactualCorrectness.
"""
from dataclasses import dataclass, field

import numpy as np
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._factual_correctness import FactualCorrectness


@dataclass
class ReferenceCoverage(FactualCorrectness):
    name: str = "reference_coverage"
    mode: str = field(default="recall")

    async def _single_turn_ascore(self, sample: SingleTurnSample, callbacks) -> float:
        assert self.llm is not None, "LLM must be set"
        assert sample.reference is not None and sample.response is not None
        # decompose the REFERENCE into claims and check each against the answer (premise)
        supported = await self.decompose_and_verify_claims(
            reference=sample.response, response=sample.reference, callbacks=callbacks)
        if len(supported) == 0:
            return np.nan
        return float(np.round(np.mean(supported), 2))
