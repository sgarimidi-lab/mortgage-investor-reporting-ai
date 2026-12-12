"""Streamlit UI for the Multi-Agent Mortgage Investor Reporting Copilot."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agents_graph import MODEL_NAME, run_investor_reporting_workflow
from scenarios import SCENARIOS, parse_custom_csv_or_json

load_dotenv()

st.set_page_config(
    page_title="Mortgage Investor Reporting AI",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _resolve_groq_key() -> tuple[str, str]:
    """Return (api_key, source_label) from st.secrets or environment without exposing the value."""
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
        if isinstance(secret_key, str) and secret_key.strip():
            return secret_key.strip(), "Streamlit secrets (`secrets.toml`)"
    except Exception:
        pass

    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key, "Environment (`.env` / OS)"
    return "", "Not configured"


# ------------------------------------------------------------------ Styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(120deg, #0F2942 0%, #1B4F72 60%, #21618C 100%);
        color: #FFFFFF;
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        margin-bottom: 1.2rem;
    }
    .hero-banner h1 { margin: 0 0 0.3rem 0; font-size: 1.7rem; color: #FFFFFF; }
    .hero-banner p { margin: 0; font-size: 0.95rem; color: #E2E8F0; }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
        background: rgba(255,255,255,0.16);
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div>
            <span class="badge">Mortgage Banking · Investor Reporting</span>
            <span class="badge">Groq · {MODEL_NAME}</span>
            <span class="badge">Router + Orchestrator + Tool Specialists + Maker-Checker</span>
        </div>
        <h1>Investor Remittance & Custodial Reconciliation Copilot</h1>
        <p>Multi-agent system automating monthly GSE/PLS custodial reconciliation, prepayment interest shortfall (PPIS) math, delinquency/advancing audits, and 3-auditor sign-off review.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.header("Cycle & Portfolio Input")
    scenario_name = st.selectbox("Select Investor Reporting Cycle", list(SCENARIOS.keys()))
    active_case: dict[str, Any] = json.loads(json.dumps(SCENARIOS[scenario_name]))

    uploaded_file = st.file_uploader(
        "Optional: Upload Loan CSV or Scenario JSON",
        type=["csv", "json"],
        help="Upload custom loan exceptions (CSV) or a complete scenario payload (JSON).",
    )
    if uploaded_file is not None:
        try:
            raw_text = uploaded_file.getvalue().decode("utf-8")
            active_case = parse_custom_csv_or_json(raw_text, active_case)
            st.success(f"Loaded custom payload ({len(active_case['loans'])} loans).")
        except Exception as exc:
            st.error(f"Could not parse uploaded file: {exc}")

    sample_csv = pd.DataFrame(SCENARIOS[scenario_name]["loans"]).to_csv(index=False)
    st.download_button(
        "Download Sample Loan Exception CSV",
        data=sample_csv,
        file_name=f"{active_case['pool_id']}_sample_loans.csv",
        mime="text/csv",
        width="stretch",
    )

    analyst_notes = st.text_area(
        "Analyst Context / Cutoff Notes",
        value=active_case.get("analyst_notes", ""),
        height=110,
    )
    active_case["analyst_notes"] = analyst_notes

    st.divider()
    st.subheader("Groq API Configuration")
    resolved_key, key_source = _resolve_groq_key()
    st.caption(f"Key status: **{key_source}**")
    override_key = st.text_input(
        "Override GROQ_API_KEY (optional)",
        type="password",
        placeholder="Leave blank to use secrets.toml / .env",
    )
    effective_key = override_key.strip() or resolved_key

    st.divider()
    st.markdown(
        """
        **Multi-Agent Architecture**
        1. **Router** — Investor regime (`GNMA/FNMA/FHLMC/PLS`) & severity.
        2. **Orchestrator** — Plans tailored parallel tasks.
        3. **4 Level-2 Specialists** — Isolated Python math & guideline tools run concurrently.
        4. **Controller** — Synthesizes the remittance sign-off package.
        5. **3 Parallel Auditors** — Maker-Checker vote + revision loop.
        """
    )

# ------------------------------------------------------------------ KPI Header
cb = active_case["custodial_bank"]
gross_cash_gap = float(cb["trial_balance_expected_cash"]) - float(cb["bank_statement_ending_cash"])
mismatches = sum(1 for l in active_case["loans"] if l["servicing_status"] != l["investor_reported_status"])

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Investor / Pool", active_case["pool_id"], active_case["investor"].split(" (")[0])
k2.metric("Beginning UPB", f"${active_case['beginning_upb']:,.0f}", f"Cutoff: {active_case['days_to_cutoff']}d")
k3.metric("Trial Bal vs Bank Gap", f"${gross_cash_gap:,.2f}", f"Acct {cb['account_number']}")
k4.metric("Exception Loans", str(len(active_case["loans"])), f"{mismatches} status mismatches")
k5.metric("Security / Svc Fee", f"{active_case['security_rate']}%", f"{active_case['servicing_fee_bps']} bps")

with st.expander("Inspect Custodial Bank & Loan-Level Exception Data", expanded=False):
    c_left, c_right = st.columns([1, 2])
    with c_left:
        st.markdown("**Custodial Bank & Pool Figures**")
        bank_rows = [
            {"Metric": "Reporting Period", "Value": active_case["reporting_period"]},
            {"Metric": "Remittance Type", "Value": active_case["remittance_type"]},
            {"Metric": "Trial Balance Expected Cash", "Value": f"${cb['trial_balance_expected_cash']:,.2f}"},
            {"Metric": "Bank Statement Ending Cash", "Value": f"${cb['bank_statement_ending_cash']:,.2f}"},
            {"Metric": "NSF Reversals", "Value": f"${cb.get('nsf_reversals', 0):,.2f}"},
            {"Metric": "In-Transit Payoff Wires", "Value": f"${cb.get('in_transit_payoff_wires', 0):,.2f}"},
            {"Metric": "Unidentified Deposits", "Value": f"${cb.get('unidentified_deposits', 0):,.2f}"},
            {"Metric": "T&I Escrow Commingled", "Value": f"${cb.get('ti_escrow_commingled', 0):,.2f}"},
        ]
        st.dataframe(pd.DataFrame(bank_rows), width="stretch", hide_index=True)
    with c_right:
        st.markdown("**Loan-Level Exceptions**")
        st.dataframe(pd.DataFrame(active_case["loans"]), width="stretch", hide_index=True)

# ------------------------------------------------------------------ Run Workflow
run_clicked = st.button("Run Multi-Agent Reconciliation & Audit", type="primary", width="stretch")

if run_clicked:
    if not effective_key:
        st.error("Missing GROQ_API_KEY. Configure `.streamlit/secrets.toml` or paste a key in the sidebar.")
        st.stop()

    with st.status(
        f"Running Multi-Agent Team on Groq ({MODEL_NAME})...",
        expanded=True,
    ) as live_status:
        started = time.perf_counter()
        try:
            def _show_step(line: str) -> None:
                st.write(f"• {line}")

            result = run_investor_reporting_workflow(
                active_case,
                api_key=effective_key,
                on_trace=_show_step,
            )
            elapsed = time.perf_counter() - started
            live_status.update(
                label=f"Completed in {elapsed:.1f}s — {result.get('final_status', 'Done')}",
                state="complete",
                expanded=False,
            )
            st.session_state["last_result"] = result
            st.session_state["last_elapsed"] = elapsed
            st.session_state["last_case_id"] = active_case["case_id"]
        except Exception as exc:
            live_status.update(label=f"Workflow failed: {exc}", state="error")
            st.error(f"Workflow failed: {exc}")
            st.stop()

# ------------------------------------------------------------------ Display Results
if "last_result" in st.session_state:
    res = st.session_state["last_result"]
    elapsed = st.session_state.get("last_elapsed", 0.0)

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Routed Regime", res["investor_regime"], f"Severity: {res['severity']}")
    r2.metric("Parallel Specialists", str(len(res["specialist_reports"])), "Executed concurrently")
    r3.metric("Audit Revisions", str(res.get("revisions", 0)), f"Votes recorded: {len(res['audit_votes'])}")
    r4.metric("Execution Time", f"{elapsed:.1f}s", MODEL_NAME)

    if "APPROVED" in res.get("final_status", ""):
        st.success(f"**Audit Gate Verdict:** {res['final_status']}")
    else:
        st.warning(f"**Audit Gate Verdict:** {res.get('final_status', 'COMPLETED')}")

    tab_report, tab_specialists, tab_audit, tab_trace = st.tabs(
        [
            "Executive Sign-Off Package",
            "Parallel Specialists & Tool Evidence",
            "Maker-Checker Audit Panel",
            "Execution Trace & Architecture",
        ]
    )

    with tab_report:
        st.markdown(res["draft_report"])
        st.download_button(
            "Download Sign-Off Package (.md)",
            data=res["draft_report"],
            file_name=f"{res['case_id']}_signoff_package.md",
            mime="text/markdown",
        )

    with tab_specialists:
        st.caption("Each Level-2 specialist received only its own domain tools and ran in parallel via LangGraph Send.")
        for rep in res["specialist_reports"]:
            with st.expander(f"{rep['label']} — Focus: {rep['focus']}", expanded=True):
                st.markdown("**Specialist Findings**")
                st.markdown(rep["findings"])
                if rep["tools_used"]:
                    st.markdown("**Deterministic Tool Calls Executed**")
                    for t in rep["tools_used"]:
                        st.code(f"{t['tool']}({t['args']})\n{t['output']}", language="json")

    with tab_audit:
        st.caption("Three independent auditors checked the Controller's draft in parallel before sign-off.")
        votes = res["audit_votes"]
        # Group into rounds of 3
        for idx in range(0, len(votes), 3):
            round_num = (idx // 3) + 1
            st.markdown(f"#### Audit Round {round_num}")
            cols = st.columns(3)
            for col, vote in zip(cols, votes[idx : idx + 3]):
                with col:
                    if vote["passed"]:
                        st.success(f"**PASS** — {vote['auditor_role']}\n\n{vote['finding']}")
                    else:
                        st.error(f"**FAIL** — {vote['auditor_role']}\n\n{vote['finding']}")

    with tab_trace:
        st.markdown("**Ordered Node Execution Trace**")
        for step_idx, line in enumerate(res["trace"], start=1):
            st.markdown(f"{step_idx}. `{line}`")
        st.markdown("**Multi-Agent Graph Topology**")
        st.code(
            """
START
  -> investor_router (Router: Regime & Severity)
  -> orchestrator_planner (Orchestrator: Dynamic Plan)
  -> [Parallel Send] specialist_worker x 4 (Isolated Level-2 Tool Agents)
       |-- custodial_cash        [reconcile_custodial_bank, calculate_remittance_funding]
       |-- payoff_pool_math      [audit_payoff_and_curtailments, verify_pool_upb_variance]
       |-- delinquency_advancing [audit_delinquency_and_loss_mit, calculate_servicer_advancing]
       '-- sla_compliance        [lookup_investor_guideline, assess_compensatory_fee_and_sla]
  -> controller_synthesizer (Supervisor Synthesis)
  -> [Parallel Send] reviewer_worker x 3 (Maker-Checker Audit Panel)
       |-- Financial & Reconciliation Accuracy Auditor
       |-- GSE / Investor Guideline Compliance Auditor
       '-- Operational Actionability Auditor
  -> review_gate
       |-- (< 2 PASS & revisions < 1) -> loop back to controller_synthesizer
       '-- (>= 2 PASS or max revisions) -> END
            """.strip(),
            language="text",
        )
