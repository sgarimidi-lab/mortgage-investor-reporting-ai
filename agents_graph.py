"""Multi-Agent LangGraph for Mortgage Banking -> Investor Reporting.

Combines 4 patterns practiced in Mission 7 on Groq's openai/gpt-oss-120b:
1. Router: Classifies the Investor Regime (GNMA / FNMA / FHLMC / PLS) & Risk Tier.
2. Orchestrator-Worker (via Send): Plans & runs up to 4 isolated Level-2 tool-using
   specialists in parallel (Custodial Cash, Payoff/Pool Math, Delinquency/Advancing, SLA/Compliance).
3. Supervisor / Controller Synthesizer: Compiles unified Remittance & Exception Sign-Off Brief.
4. Maker-Checker Parallel Review Panel (3 independent auditors via Send) + Revision Loop.
"""

from __future__ import annotations

import operator
import re
import time
from typing import Annotated, Any, Literal

from groq import RateLimitError
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from domain_tools import (
    assess_compensatory_fee_and_sla,
    audit_delinquency_and_loss_mit,
    audit_payoff_and_curtailments,
    calculate_remittance_funding,
    calculate_servicer_advancing,
    lookup_investor_guideline,
    reconcile_custodial_bank,
    register_case,
    verify_pool_upb_variance,
)

MODEL_NAME = "openai/gpt-oss-120b"
MAX_REVISIONS = 1


def _build_llm(api_key: str, max_tokens: int = 500) -> ChatGroq:
    """Create a ChatGroq client for openai/gpt-oss-120b."""
    # openai/gpt-oss-120b counts low-effort reasoning toward max_tokens; add headroom.
    return ChatGroq(
        model=MODEL_NAME,
        api_key=api_key,
        temperature=0.0,
        max_tokens=max_tokens + 400,
        reasoning_effort="low",
        max_retries=2,
    )


def _invoke_with_backoff(runnable: Any, payload: Any, max_attempts: int = 4) -> Any:
    """Invoke a runnable and honor Groq's 429 retry-after hints cleanly."""
    for attempt in range(max_attempts):
        try:
            return runnable.invoke(payload)
        except RateLimitError as exc:
            if attempt == max_attempts - 1:
                raise
            match = re.search(r"try again in ([0-9.]+)s", str(exc))
            wait_sec = float(match.group(1)) + 1.0 if match else (8.0 * (attempt + 1))
            time.sleep(min(wait_sec, 25.0))


# ------------------------------------------------------------------ Schemas
class RegimeRoute(BaseModel):
    investor_regime: Literal["GNMA", "FNMA", "FHLMC", "PLS"] = Field(
        description="Investor reporting regime matching the pool and remittance rules."
    )
    severity: Literal["MEDIUM", "HIGH", "CRITICAL"] = Field(
        description="Operational & cutoff severity based on days to cutoff and dollar/reporting gaps."
    )
    routing_rationale: str = Field(
        description="One concise sentence explaining the regime and severity classification."
    )


class SpecialistAssignment(BaseModel):
    specialist: Literal["custodial_cash", "payoff_pool_math", "delinquency_advancing", "sla_compliance"] = Field(
        description="Which specialist agent to dispatch."
    )
    focus: str = Field(
        description="One concise sentence telling this specialist what exceptions or amounts to investigate."
    )


class InvestigationPlan(BaseModel):
    assignments: list[SpecialistAssignment] = Field(
        description="2 to 4 parallel specialist assignments tailored to the case."
    )


class AuditVote(BaseModel):
    passed: bool = Field(
        description="True only if all numbers, loan IDs, investor rules, and remediation actions are accurate and complete."
    )
    finding: str = Field(
        description="One concise sentence explaining what passed or exactly what must be corrected."
    )


# ------------------------------------------------------------------ Graph State
class InvestorReportingState(TypedDict):
    case_id: str
    case_summary: str
    investor_regime: str
    severity: str
    routing_rationale: str
    assignments: list[dict[str, str]]
    specialist_reports: Annotated[list[dict[str, Any]], operator.add]
    draft_report: str
    audit_votes: Annotated[list[dict[str, Any]], operator.add]
    revisions: int
    final_status: str
    trace: Annotated[list[str], operator.add]


class WorkerTaskState(TypedDict):
    case_id: str
    case_summary: str
    investor_regime: str
    specialist: str
    focus: str


class ReviewerTaskState(TypedDict):
    case_id: str
    investor_regime: str
    case_summary: str
    specialist_evidence: str
    draft_report: str
    auditor_role: str
    auditor_rubric: str


# ------------------------------------------------------------------ Helpers
def _summarize_case(case_data: dict[str, Any]) -> str:
    cb = case_data["custodial_bank"]
    loan_lines = [
        f"- {l['loan_id']} ({l['event_type']}): UPB impact=${l['upb_impact']:,.2f}, "
        f"Servicing='{l['servicing_status']}', InvestorReported='{l['investor_reported_status']}', "
        f"DPD={l.get('delinquency_days', 0)}, InterestDays={l.get('interest_collected_days', 30)}, "
        f"CurtailmentApplied={l.get('curtailment_applied_correctly', True)}"
        + (f" | Note: {l['issue_note']}" if l.get("issue_note") else "")
        for l in case_data["loans"]
    ]
    return (
        f"Case ID: {case_data['case_id']}\n"
        f"Pool ID: {case_data['pool_id']} | Investor: {case_data['investor']}\n"
        f"Remittance Type: {case_data['remittance_type']}\n"
        f"Period: {case_data['reporting_period']} | Days to Cutoff: {case_data['days_to_cutoff']}\n"
        f"Beginning UPB: ${case_data['beginning_upb']:,.2f} | Reported Ending UPB: ${case_data['reported_ending_upb']:,.2f}\n"
        f"Scheduled Principal: ${case_data['scheduled_principal']:,.2f} | Net Scheduled Interest: ${case_data['scheduled_interest_net']:,.2f}\n"
        f"Custodial Bank ({cb['account_number']}): Trial Balance=${cb['trial_balance_expected_cash']:,.2f}, "
        f"Bank Statement=${cb['bank_statement_ending_cash']:,.2f}, NSF=${cb.get('nsf_reversals', 0):,.2f}, "
        f"In-Transit Wires=${cb.get('in_transit_payoff_wires', 0):,.2f}, "
        f"Unidentified Deposits=${cb.get('unidentified_deposits', 0):,.2f}, "
        f"T&I Commingled=${cb.get('ti_escrow_commingled', 0):,.2f}\n"
        f"Loans in Exception Scope:\n" + "\n".join(loan_lines) + "\n"
        f"Analyst Notes: {case_data.get('analyst_notes', '')}"
    )


def _extract_tool_logs(messages: list[Any]) -> list[dict[str, str]]:
    """Extract deterministic tool call names, args, and outputs from an agent message trace."""
    logs: list[dict[str, str]] = []
    pending_calls: dict[str, tuple[str, str]] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                pending_calls[tc.get("id", "")] = (tc.get("name", ""), str(tc.get("args", {})))
        elif isinstance(msg, ToolMessage):
            name, args = pending_calls.get(msg.tool_call_id, (msg.name or "tool", ""))
            logs.append({"tool": name, "args": args, "output": str(msg.content)})
    return logs


# ------------------------------------------------------------------ Graph Factory
def build_investor_reporting_graph(api_key: str):
    """Compile the multi-agent Mortgage Investor Reporting LangGraph."""
    fast_llm = _build_llm(api_key, max_tokens=350)
    writer_llm = _build_llm(api_key, max_tokens=950)

    router_model = fast_llm.with_structured_output(RegimeRoute, method="json_schema", strict=True)
    planner_model = fast_llm.with_structured_output(InvestigationPlan, method="json_schema", strict=True)
    reviewer_model = fast_llm.with_structured_output(AuditVote, method="json_schema", strict=True)

    # Level-2 isolated tool-using specialists
    specialist_agents = {
        "custodial_cash": (
            "Custodial Cash & Remittance Specialist",
            create_agent(
                model=fast_llm,
                tools=[reconcile_custodial_bank, calculate_remittance_funding],
                system_prompt=(
                    "You are a Mortgage Custodial Cash Specialist. "
                    "Call BOTH reconcile_custodial_bank and calculate_remittance_funding with the case_id. "
                    "Reply in 4 concise bullets with exact dollar figures."
                ),
            ),
        ),
        "payoff_pool_math": (
            "Payoff, Curtailment & Pool Math Specialist",
            create_agent(
                model=fast_llm,
                tools=[audit_payoff_and_curtailments, verify_pool_upb_variance],
                system_prompt=(
                    "You are a Mortgage Payoff & Pool-to-Security Specialist. "
                    "Call BOTH audit_payoff_and_curtailments and verify_pool_upb_variance with the case_id. "
                    "Reply in 4 concise bullets with exact PPIS, curtailment, and Ending UPB figures."
                ),
            ),
        ),
        "delinquency_advancing": (
            "Delinquency, Loss-Mit & Advancing Specialist",
            create_agent(
                model=fast_llm,
                tools=[audit_delinquency_and_loss_mit, calculate_servicer_advancing],
                system_prompt=(
                    "You are a Mortgage Delinquency & Advancing Specialist. "
                    "Call BOTH audit_delinquency_and_loss_mit and calculate_servicer_advancing with the case_id. "
                    "Reply in 4 concise bullets listing loan_ids, mismatches, and advance obligations."
                ),
            ),
        ),
        "sla_compliance": (
            "Investor Guidelines & SLA Risk Specialist",
            create_agent(
                model=fast_llm,
                tools=[lookup_investor_guideline, assess_compensatory_fee_and_sla],
                system_prompt=(
                    "You are a Mortgage Investor Compliance & SLA Specialist. "
                    "Call assess_compensatory_fee_and_sla with the case_id and lookup_investor_guideline for the regime. "
                    "Reply in 4 concise bullets on cutoff urgency, rule breaches, and compensatory fee exposure."
                ),
            ),
        ),
    }

    # Node 1: Router
    def investor_router(state: InvestorReportingState) -> dict[str, Any]:
        route = _invoke_with_backoff(
            router_model,
            "Classify the Mortgage Investor Reporting regime and severity:\n\n" + state["case_summary"],
        )
        return {
            "investor_regime": route.investor_regime,
            "severity": route.severity,
            "routing_rationale": route.routing_rationale,
            "trace": [
                f"[Router] Classified regime={route.investor_regime}, severity={route.severity} — {route.routing_rationale}"
            ],
        }

    # Node 2: Orchestrator Planner
    def orchestrator_planner(state: InvestorReportingState) -> dict[str, Any]:
        plan = _invoke_with_backoff(
            planner_model,
            f"Orchestrator for {state['investor_regime']} (severity: {state['severity']}). "
            "Dispatch specialists needed (custodial_cash, payoff_pool_math, delinquency_advancing, sla_compliance):\n\n"
            + state["case_summary"],
        )
        # Deduplicate specialist keys while preserving order
        seen: set[str] = set()
        unique_assignments = []
        for item in plan.assignments:
            if item.specialist not in seen:
                seen.add(item.specialist)
                unique_assignments.append(item.model_dump())

        names = ", ".join(a["specialist"] for a in unique_assignments)
        return {
            "assignments": unique_assignments,
            "trace": [f"[Orchestrator] Dispatching {len(unique_assignments)} parallel specialists: {names}"],
        }

    # Fan-out edge to Level-2 Specialists
    def dispatch_specialists(state: InvestorReportingState) -> list[Send]:
        return [
            Send(
                "specialist_worker",
                {
                    "case_id": state["case_id"],
                    "case_summary": state["case_summary"],
                    "investor_regime": state["investor_regime"],
                    "specialist": a["specialist"],
                    "focus": a["focus"],
                },
            )
            for a in state["assignments"]
        ]

    # Node 3: Parallel Level-2 Tool-Using Specialist
    def specialist_worker(state: WorkerTaskState) -> dict[str, Any]:
        label, agent = specialist_agents[state["specialist"]]
        prompt = (
            f"case_id: {state['case_id']}\n"
            f"Investor Regime: {state['investor_regime']}\n"
            f"Focus: {state['focus']}"
        )
        result = _invoke_with_backoff(agent, {"messages": [HumanMessage(content=prompt)]})
        findings = result["messages"][-1].content.strip()
        tool_logs = _extract_tool_logs(result["messages"])
        tools_used = ", ".join(t["tool"] for t in tool_logs) or "none"
        return {
            "specialist_reports": [
                {
                    "specialist_key": state["specialist"],
                    "label": label,
                    "focus": state["focus"],
                    "tools_used": tool_logs,
                    "findings": findings,
                }
            ],
            "trace": [f"[Specialist: {label}] Executed tools ({tools_used})"],
        }

    # Node 4: Controller / Supervisor Synthesizer
    def controller_synthesizer(state: InvestorReportingState) -> dict[str, Any]:
        evidence_blocks = []
        for rep in state["specialist_reports"]:
            tool_outputs = "\n".join(
                f"  Tool `{t['tool']}` output:\n  {t['output']}" for t in rep["tools_used"]
            )
            evidence_blocks.append(
                f"### {rep['label']}\nFindings:\n{rep['findings']}\nVerified Tool Evidence:\n{tool_outputs}"
            )
        evidence_text = "\n\n".join(evidence_blocks)

        revision_context = ""
        if state.get("revisions", 0) > 0 and state.get("audit_votes"):
            # Take latest round of audit notes (up to 3)
            recent_notes = state["audit_votes"][-3:]
            notes_str = "\n".join(
                f"- {v['auditor_role']} ({'PASS' if v['passed'] else 'FAIL'}): {v['finding']}"
                for v in recent_notes
            )
            revision_context = (
                "\n\nREVISION REQUIRED — Address every failed audit finding below explicitly:\n"
                + notes_str
            )

        prompt = (
            f"You are the Mortgage Investor Reporting Controller preparing the executive Monthly Remittance & "
            f"Exception Sign-Off Package for {state['investor_regime']} (Severity: {state['severity']}).\n"
            "Synthesize ONLY the verified figures, loan IDs, and rules from the specialist reports and tool outputs below. "
            "Do not invent numbers.\n\n"
            "Structure your report clearly in Markdown with these exact sections:\n"
            "1. **Executive Sign-Off Recommendation** (State HOLD vs CONDITIONAL CLEARANCE and top risk)\n"
            "2. **Custodial Cash & Remittance Funding Bridge** (Markdown table reconciling Trial Balance -> Bank -> Net Funding Gap)\n"
            "3. **Pool UPB & Payoff/Curtailment Variance Analysis** (Cover PPIS, UPB mismatch, and affected loan IDs)\n"
            "4. **Delinquency, Loss-Mitigation & Advancing Exceptions**\n"
            "5. **Prioritized Pre-Cutoff Remediation Action Queue** (Table: Priority | Loan/Account | Root Cause | Action & Owner | Target Before Cutoff)\n\n"
            f"Case Context:\n{state['case_summary']}\n\n"
            f"Specialist Reports & Tool Outputs:\n{evidence_text}"
            f"{revision_context}"
        )
        msg = _invoke_with_backoff(writer_llm, prompt)
        round_num = state.get("revisions", 0) + 1
        return {
            "draft_report": msg.content.strip(),
            "trace": [f"[Controller] Compiled Remittance Sign-Off Package (Draft v{round_num})"],
        }

    # Fan-out to 3 Parallel Maker-Checker Auditors
    AUDITORS = [
        (
            "Financial & Reconciliation Accuracy Auditor",
            "Verify every dollar figure (custodial variance, residual, funding gap, PPIS, Ending UPB variance) matches the tool outputs exactly with zero arithmetic errors.",
        ),
        (
            "GSE / Investor Guideline Compliance Auditor",
            "Audit the REPORT'S compliance analysis (not whether the raw pool data is violation-free). Vote PASS if the report accurately explains the investor-specific rules (GNMA full-month PPIS & T&I segregation, FNMA Actual/Actual, FHLMC S/A advancing, or PLS stop-advance) and flags each breach.",
        ),
        (
            "Operational Actionability Auditor",
            "Verify every open exception loan ID and bank reconciling item has a concrete owner, accounting/servicing remediation action, and pre-cutoff deadline.",
        ),
    ]

    def dispatch_reviewers(state: InvestorReportingState) -> list[Send]:
        evidence_summary = "\n\n".join(
            f"{rep['label']}:\n{rep['findings']}"
            for rep in state["specialist_reports"]
        )
        return [
            Send(
                "reviewer_worker",
                {
                    "case_id": state["case_id"],
                    "investor_regime": state["investor_regime"],
                    "case_summary": "",
                    "specialist_evidence": evidence_summary,
                    "draft_report": state["draft_report"],
                    "auditor_role": role,
                    "auditor_rubric": rubric,
                },
            )
            for role, rubric in AUDITORS
        ]

    # Node 5: Parallel Reviewer Worker
    def reviewer_worker(state: ReviewerTaskState) -> dict[str, Any]:
        vote = _invoke_with_backoff(
            reviewer_model,
            f"You are the {state['auditor_role']} reviewing a {state['investor_regime']} Sign-Off Package.\n"
            f"Rubric: {state['auditor_rubric']}\n\n"
            f"Specialist Findings:\n{state['specialist_evidence']}\n\n"
            f"Draft Report:\n{state['draft_report']}\n\n"
            "Vote PASS only if the draft satisfies your rubric.",
        )
        verdict = "PASS" if vote.passed else "FAIL"
        return {
            "audit_votes": [
                {
                    "auditor_role": state["auditor_role"],
                    "passed": vote.passed,
                    "finding": vote.finding,
                }
            ],
            "trace": [f"[Auditor: {state['auditor_role']}] {verdict} — {vote.finding}"],
        }

    # Node 6: Review Gate & Revision Decision
    def review_gate(state: InvestorReportingState) -> dict[str, Any]:
        latest_votes = state["audit_votes"][-len(AUDITORS) :]
        passes = sum(1 for v in latest_votes if v["passed"])
        if passes >= 2:
            return {
                "final_status": f"APPROVED BY AUDIT PANEL ({passes}/{len(AUDITORS)} PASS)",
                "trace": [f"[Audit Gate] Passed ({passes}/{len(AUDITORS)} votes) — Finalized."],
            }
        if state.get("revisions", 0) >= MAX_REVISIONS:
            return {
                "final_status": f"CONDITIONAL SIGN-OFF WITH AUDIT EXCEPTIONS ({passes}/{len(AUDITORS)} PASS after {state['revisions']} revision)",
                "trace": [f"[Audit Gate] Reached max revisions ({MAX_REVISIONS}) — Finalized with audit notes."],
            }
        return {
            "revisions": state.get("revisions", 0) + 1,
            "trace": [f"[Audit Gate] Failed ({passes}/{len(AUDITORS)} PASS) — Sending back to Controller for revision."],
        }

    def route_after_gate(state: InvestorReportingState) -> str:
        if state.get("final_status"):
            return "done"
        return "revise"

    builder = StateGraph(InvestorReportingState)
    builder.add_node("investor_router", investor_router)
    builder.add_node("orchestrator_planner", orchestrator_planner)
    builder.add_node("specialist_worker", specialist_worker)
    builder.add_node("controller_synthesizer", controller_synthesizer)
    builder.add_node("reviewer_worker", reviewer_worker)
    builder.add_node("review_gate", review_gate)

    builder.add_edge(START, "investor_router")
    builder.add_edge("investor_router", "orchestrator_planner")
    builder.add_conditional_edges("orchestrator_planner", dispatch_specialists, ["specialist_worker"])
    builder.add_edge("specialist_worker", "controller_synthesizer")
    builder.add_conditional_edges("controller_synthesizer", dispatch_reviewers, ["reviewer_worker"])
    builder.add_edge("reviewer_worker", "review_gate")
    builder.add_conditional_edges("review_gate", route_after_gate, {"revise": "controller_synthesizer", "done": END})

    return builder.compile()


def run_investor_reporting_workflow(
    case_data: dict[str, Any],
    api_key: str,
    on_trace: Any = None,
) -> dict[str, Any]:
    """Register case data, run the multi-agent workflow, and return full structured results."""
    case_id = register_case(case_data)
    graph = build_investor_reporting_graph(api_key=api_key)
    initial_state: InvestorReportingState = {
        "case_id": case_id,
        "case_summary": _summarize_case(case_data),
        "investor_regime": "",
        "severity": "",
        "routing_rationale": "",
        "assignments": [],
        "specialist_reports": [],
        "draft_report": "",
        "audit_votes": [],
        "revisions": 0,
        "final_status": "",
        "trace": [],
    }
    if on_trace is None:
        return graph.invoke(initial_state, config={"max_concurrency": 2})

    final_state: dict[str, Any] = dict(initial_state)
    for mode, chunk in graph.stream(
        initial_state,
        config={"max_concurrency": 2},
        stream_mode=["updates", "values"],
    ):
        if mode == "updates":
            for node_update in chunk.values():
                if isinstance(node_update, dict):
                    for line in node_update.get("trace", []):
                        on_trace(line)
        elif mode == "values":
            final_state = chunk
    return final_state
