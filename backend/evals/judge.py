"""Binary (`PASS` / `FAIL`) LLM-as-a-Judge evaluator over the RAG Triad (Subtask 4.2).

Evaluates open-ended allowed responses along up to three orthogonal dimensions:
1. `context_relevance`: Do the retrieved PRIIPs KID chunks address the user query?
2. `groundedness`: Is every factual/numerical statement strictly supported by chunks or tools?
3. `answer_relevance`: Does the synthesized answer directly and completely resolve the query?

Refused guardrail cases (`judge_rubric.enabled == False`) bypass the judge completely,
consuming 0 LLM calls and 0 tokens.
"""

from __future__ import annotations

import json

from aegis_wealth.application.agent_orchestrator import AgentResponse
from aegis_wealth.application.ports import LLMProviderPort, TokenUsage
from evals.golden_dataset import GoldenEvalCase, JudgeTriadEvaluation

_JUDGE_SYSTEM_INSTRUCTION = (
    "You are an uncompromising Principal Fintech & MiFID II Compliance Auditor grading "
    "responses of Aegis Wealth, a European retail investment and Spanish IRPF (Ley 35/2006) "
    "system. Grade ONLY the active RAG Triad dimensions requested in the prompt using strict "
    "binary PASS (passed=true) or FAIL (passed=false) verdicts. You MUST write step-by-step "
    "factual evidence_reasoning citing specific chunks, tool outputs, or statutory rules "
    "BEFORE setting passed. Any fabricated ISIN, fee percentage, risk indicator (SRI), tax "
    "figure, or unsupported claim MUST receive passed=false on groundedness."
)


class JudgeEvaluationError(RuntimeError):
    """Raised when the LLM-as-a-Judge omits a required RAG Triad verdict."""


def format_judge_prompt(case: GoldenEvalCase, response: AgentResponse) -> str:
    """Build the structured auditing prompt for `LLMJudgeEvaluator`."""
    rubric = case.judge_rubric
    active_dimensions: list[str] = []
    if rubric.check_context_relevance:
        active_dimensions.append(
            "- context_relevance (REQUIRED): Verify retrieved KID chunks contain the relevant "
            "product/cost/risk sections for the query without off-target noise."
        )
    else:
        active_dimensions.append("- context_relevance: NOT APPLICABLE (leave null).")

    if rubric.check_groundedness:
        active_dimensions.append(
            "- groundedness (REQUIRED): Verify every product fact, ISIN, TER, SRI, and monetary "
            "or tax number in Candidate Answer is strictly supported by Retrieved Chunks, "
            "Deterministic Tool Outputs, or cited Spanish LIRPF / EU MiFID II statutes."
        )
    else:
        active_dimensions.append("- groundedness: NOT APPLICABLE (leave null).")

    if rubric.check_answer_relevance:
        active_dimensions.append(
            "- answer_relevance (REQUIRED): Verify Candidate Answer directly, clearly, and "
            "completely answers User Query without evading key sub-questions."
        )
    else:
        active_dimensions.append("- answer_relevance: NOT APPLICABLE (leave null).")

    if response.retrieved_chunks:
        chunks_block = "\n\n".join(
            (
                f"[{idx}] document_id={sc.chunk.metadata.document_id!r} | "
                f"ISIN={sc.chunk.metadata.isin.value} | "
                f"section={sc.chunk.metadata.section_id!r} (p.{sc.chunk.metadata.page_number})\n"
                f"{sc.chunk.content}"
            )
            for idx, sc in enumerate(response.retrieved_chunks, start=1)
        )
    else:
        chunks_block = "None"

    if response.executed_tools:
        tools_block = "\n".join(
            (
                f"- {res.tool_name}({json.dumps(res.normalized_arguments, ensure_ascii=False)}) "
                f"-> {json.dumps(res.serialized_output, ensure_ascii=False)}"
            )
            for res in response.executed_tools
        )
    else:
        tools_block = "None"

    return (
        f"Case ID: {case.case_id}\n"
        f"User Query:\n{case.user_query}\n\n"
        f"Case-Specific Binary Grading Criteria:\n{rubric.grading_criteria}\n\n"
        f"Active RAG Triad Dimensions:\n" + "\n".join(active_dimensions) + "\n\n"
        f"Retrieved PRIIPs KID Chunks:\n{chunks_block}\n\n"
        f"Deterministic Tool Outputs:\n{tools_block}\n\n"
        f"Candidate Agent Answer:\n{response.answer_markdown}"
    )


def all_active_judge_verdicts_passed(
    case: GoldenEvalCase,
    evaluation: JudgeTriadEvaluation | None,
) -> bool:
    """Return True if all enabled RAG Triad checks in `case.judge_rubric` passed."""
    rubric = case.judge_rubric
    if not rubric.enabled:
        return True
    if evaluation is None:
        return False

    if rubric.check_context_relevance and (
        evaluation.context_relevance is None or not evaluation.context_relevance.passed
    ):
        return False
    if rubric.check_groundedness and (
        evaluation.groundedness is None or not evaluation.groundedness.passed
    ):
        return False
    return not (
        rubric.check_answer_relevance
        and (evaluation.answer_relevance is None or not evaluation.answer_relevance.passed)
    )


class LLMJudgeEvaluator:
    """Executes binary RAG Triad evaluations via an injected `LLMProviderPort`."""

    def __init__(self, judge_llm: LLMProviderPort) -> None:
        self._judge_llm = judge_llm

    def evaluate_case(
        self,
        case: GoldenEvalCase,
        response: AgentResponse,
    ) -> tuple[JudgeTriadEvaluation | None, TokenUsage | None]:
        """Grade `response` against `case.judge_rubric`; skip disabled/refusal cases."""
        rubric = case.judge_rubric
        if not rubric.enabled:
            return None, None

        prompt = format_judge_prompt(case, response)
        llm_res = self._judge_llm.generate_structured(
            prompt=prompt,
            response_model=JudgeTriadEvaluation,
            system_instruction=_JUDGE_SYSTEM_INSTRUCTION,
        )
        raw_eval = llm_res.parsed

        if rubric.check_context_relevance and raw_eval.context_relevance is None:
            raise JudgeEvaluationError(
                f"Judge omitted required 'context_relevance' verdict for case {case.case_id!r}."
            )
        if rubric.check_groundedness and raw_eval.groundedness is None:
            raise JudgeEvaluationError(
                f"Judge omitted required 'groundedness' verdict for case {case.case_id!r}."
            )
        if rubric.check_answer_relevance and raw_eval.answer_relevance is None:
            raise JudgeEvaluationError(
                f"Judge omitted required 'answer_relevance' verdict for case {case.case_id!r}."
            )

        normalized_eval = JudgeTriadEvaluation(
            context_relevance=(
                raw_eval.context_relevance if rubric.check_context_relevance else None
            ),
            groundedness=raw_eval.groundedness if rubric.check_groundedness else None,
            answer_relevance=raw_eval.answer_relevance if rubric.check_answer_relevance else None,
        )
        return normalized_eval, llm_res.usage
