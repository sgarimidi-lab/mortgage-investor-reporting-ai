"""Deterministic Mortgage Investor Reporting tools isolated by specialist domain."""

from __future__ import annotations

import json
import threading
from typing import Any

from langchain_core.tools import tool

# Thread-safe store of active cases keyed by case_id so parallel LangGraph workers
# always read the exact scenario/uploaded portfolio without shared-state races.
_CASE_LOCK = threading.Lock()
_CASE_STORE: dict[str, dict[str, Any]] = {}


def register_case(case_data: dict[str, Any]) -> str:
    """Register case payload and return its case_id."""
    case_id = case_data["case_id"]
    with _CASE_LOCK:
        _CASE_STORE[case_id] = case_data
    return case_id


def _get_case(case_id: str) -> dict[str, Any]:
    with _CASE_LOCK:
        if case_id in _CASE_STORE:
            return _CASE_STORE[case_id]
        # Fallback if model passed pool_id instead of case_id
        for item in _CASE_STORE.values():
            if item.get("pool_id") == case_id:
                return item
    raise KeyError(f"Case '{case_id}' not found in active case registry.")


INVESTOR_RULEBOOK: dict[str, dict[str, str]] = {
    "gnma": {
        "ppis": (
            "Ginnie Mae MBS requires full-month interest remittance on any payoff regardless of payoff date. "
            "Any difference between borrower interest collected and 30 days at the security rate is a "
            "Servicer-funded Prepayment Interest Shortfall (PPIS) and must be funded from corporate cash."
        ),
        "remittance": (
            "GNMA Pool-to-Security (RFS): RFS monthly report due by 2nd business day; pool-to-security "
            "variance must be zeroed prior to final RFS lock; P&I wire executes on the 19th (GNMA II) / 15th (GNMA I)."
        ),
        "custodial": (
            "GNMA requires strict segregation of P&I vs T&I custodial accounts (HUD 11709). Any T&I escrow "
            "commingled inside a P&I custodial account must be transferred out within 1 business day."
        ),
        "advancing": (
            "GNMA requires servicer P&I advancing on delinquent loans until buyout/liquidation. "
            "Non-collection from borrower does not reduce the required security holder distribution."
        ),
    },
    "fnma": {
        "ppis": (
            "Fannie Mae Actual/Actual remits only actual interest collected from the borrower; no servicer "
            "PPIS corporate funding applies on Actual/Actual pools."
        ),
        "remittance": (
            "FNMA SURF LAR reporting due by 1st/2nd business day after cutoff. Payoffs on Actual/Actual "
            "must be reported and wired under daily/rapid remittance SLAs."
        ),
        "custodial": (
            "FNMA Servicing Guide F-1-04 requires daily custodial reconciliation with aged clearing items "
            "cleared within 30 days and zero unposted borrower curtailments across month-end cutoff."
        ),
        "advancing": (
            "Actual/Actual loans do not require servicer P&I advancing; delinquency and trial modification "
            "statuses must still match SURF LAR action codes accurately."
        ),
    },
    "fhlmc": {
        "ppis": (
            "Freddie Mac Scheduled/Scheduled requires full-month scheduled interest on payoffs; "
            "servicer covers any shortfall between payoff interest collected and scheduled security interest."
        ),
        "remittance": (
            "FHLMC EDR (Electronic Default Reporting) due by 3rd business day; Gold Cash / Guarantor "
            "remittances enforce strict compensatory fees for late payoff/delinquency reporting."
        ),
        "custodial": (
            "Freddie Mac Guide Chapter 8302 requires P&I custodial account balance >= required remittance "
            "obligation at all times, with NSF reversals and in-transit wires documented on Form 59."
        ),
        "advancing": (
            "Scheduled/Scheduled pools require mandatory servicer P&I advancing on delinquent loans "
            "(including foreclosure and trial mods) until loan removal or repurchase."
        ),
    },
    "pls": {
        "ppis": (
            "Private Label MBS (PSA) generally mandates servicer-funded Compensating Interest up to the "
            "monthly servicing fee cap for payoff interest shortfalls."
        ),
        "remittance": (
            "PLS Trustee Remittance (typically 18th determination / 25th distribution) requires clean "
            "Principal & Interest waterfall segregation and strict PSA advancing/recovery reporting."
        ),
        "custodial": (
            "Pooling & Servicing Agreement (PSA) prohibits T&I escrow commingling in the P&I Collection "
            "Account and requires immediate clearing of NSF reversals prior to Trustee Determination Date."
        ),
        "advancing": (
            "PSA Stop-Advance rule: once a loan is deemed Non-Recoverable, servicer MUST stop advancing "
            "and cease booking new P&I advances to avoid overstating trustee collections."
        ),
    },
}


def _investor_key(investor_name: str) -> str:
    low = investor_name.lower()
    if "ginnie" in low or "gnma" in low:
        return "gnma"
    if "fannie" in low or "fnma" in low:
        return "fnma"
    if "freddie" in low or "fhlmc" in low:
        return "fhlmc"
    return "pls"


# ---------------- Specialist 1 Tools: Custodial Cash & Remittance ----------------
@tool
def reconcile_custodial_bank(case_id: str) -> str:
    """Reconcile Trial Balance expected cash vs Custodial Bank Statement ending balance and itemize variances."""
    case = _get_case(case_id)
    cb = case["custodial_bank"]
    expected = float(cb["trial_balance_expected_cash"])
    bank = float(cb["bank_statement_ending_cash"])
    raw_gap = round(expected - bank, 2)

    nsf = float(cb.get("nsf_reversals", 0.0))
    in_transit = float(cb.get("in_transit_payoff_wires", 0.0))
    unidentified = float(cb.get("unidentified_deposits", 0.0))
    commingled = float(cb.get("ti_escrow_commingled", 0.0))

    # Expected cash minus bank cash:
    # + nsf (reduces bank cash -> explains positive expected - bank)
    # + in_transit (cash not yet settled in bank -> explains positive expected - bank)
    # - unidentified (extra cash in bank not on trial balance)
    # - commingled (T&I cash sitting in P&I bank account not belonging to P&I trial balance)
    explained_net = round(nsf + in_transit - unidentified - commingled, 2)
    unexplained_residual = round(raw_gap - explained_net, 2)

    return json.dumps(
        {
            "pool_id": case["pool_id"],
            "account_number": cb["account_number"],
            "trial_balance_expected_cash": expected,
            "bank_statement_ending_cash": bank,
            "gross_variance_expected_minus_bank": raw_gap,
            "reconciling_items": {
                "nsf_reversals_reducing_bank": nsf,
                "in_transit_payoff_wires_pending": in_transit,
                "unidentified_deposits_in_bank": unidentified,
                "ti_escrow_commingled_in_pi": commingled,
            },
            "explained_net_variance": explained_net,
            "unexplained_residual_variance": unexplained_residual,
            "status": "BALANCED_WITH_RECONCILING_ITEMS"
            if abs(unexplained_residual) < 1.0
            else "OUT_OF_BALANCE_RESIDUAL",
        },
        indent=2,
    )


@tool
def calculate_remittance_funding(case_id: str) -> str:
    """Compute required investor remittance wire, available custodial cash, and corporate funding shortfall/surplus."""
    case = _get_case(case_id)
    cb = case["custodial_bank"]
    payoffs_total = sum(
        float(l["upb_impact"]) for l in case["loans"] if l["event_type"].lower() == "payoff"
    )
    curtailments_total = sum(
        float(l.get("curtailment_amount", 0.0)) for l in case["loans"] if l["event_type"].lower() == "curtailment"
    )
    sched_prin = float(case["scheduled_principal"])
    sched_int_net = float(case["scheduled_interest_net"])
    advances_required = sum(float(l.get("scheduled_pi_advance_required", 0.0)) for l in case["loans"])

    required_remittance = round(sched_prin + sched_int_net + payoffs_total + curtailments_total, 2)
    available_clean_pi_cash = round(
        float(cb["bank_statement_ending_cash"])
        - float(cb.get("unidentified_deposits", 0.0))
        - float(cb.get("ti_escrow_commingled", 0.0)),
        2,
    )
    projected_cash_after_transit = round(
        available_clean_pi_cash + float(cb.get("in_transit_payoff_wires", 0.0)), 2
    )
    funding_gap = round(required_remittance - projected_cash_after_transit, 2)

    return json.dumps(
        {
            "pool_id": case["pool_id"],
            "remittance_type": case["remittance_type"],
            "components": {
                "scheduled_principal": sched_prin,
                "scheduled_interest_net": sched_int_net,
                "payoffs_principal": payoffs_total,
                "curtailments_principal": curtailments_total,
                "delinquent_pi_advances_included": advances_required,
            },
            "required_investor_remittance": required_remittance,
            "clean_pi_bank_cash_now": available_clean_pi_cash,
            "projected_pi_cash_with_in_transit": projected_cash_after_transit,
            "net_corporate_funding_gap_or_surplus": funding_gap,
            "action": "CORPORATE_ADVANCE_REQUIRED" if funding_gap > 0 else "SUFFICIENT_CUSTODIAL_CASH",
        },
        indent=2,
    )


# ---------------- Specialist 2 Tools: Payoff, Curtailment & Pool Math ----------------
@tool
def audit_payoff_and_curtailments(case_id: str) -> str:
    """Audit payoffs for Prepayment Interest Shortfall (PPIS) and check curtailments for misapplication."""
    case = _get_case(case_id)
    inv_key = _investor_key(case["investor"])
    sec_rate = float(case["security_rate"]) / 100.0
    requires_full_month = inv_key in ("gnma", "fhlmc", "pls")

    payoff_findings = []
    total_ppis = 0.0
    curtailment_findings = []

    for loan in case["loans"]:
        etype = loan["event_type"].lower()
        if etype == "payoff":
            upb = float(loan["upb_impact"])
            days_collected = int(loan.get("interest_collected_days", 30))
            shortfall_days = max(0, 30 - days_collected) if requires_full_month else 0
            # Monthly security interest shortfall on 30/360 basis
            ppis = round(upb * sec_rate * (shortfall_days / 360.0), 2)
            total_ppis = round(total_ppis + ppis, 2)
            status_mismatch = loan["servicing_status"] != loan["investor_reported_status"]
            payoff_findings.append(
                {
                    "loan_id": loan["loan_id"],
                    "payoff_upb": upb,
                    "payoff_date": loan.get("payoff_date"),
                    "interest_days_collected": days_collected,
                    "full_month_interest_required": requires_full_month,
                    "shortfall_days": shortfall_days,
                    "calculated_ppis_dollars": ppis,
                    "status_mismatch": status_mismatch,
                    "servicing_status": loan["servicing_status"],
                    "investor_reported_status": loan["investor_reported_status"],
                }
            )
        elif etype == "curtailment":
            amt = float(loan.get("curtailment_amount", 0.0))
            applied_ok = bool(loan.get("curtailment_applied_correctly", True))
            curtailment_findings.append(
                {
                    "loan_id": loan["loan_id"],
                    "curtailment_amount": amt,
                    "applied_correctly": applied_ok,
                    "issue_note": loan.get("issue_note", ""),
                }
            )

    return json.dumps(
        {
            "pool_id": case["pool_id"],
            "investor_regime": inv_key.upper(),
            "security_rate_pct": case["security_rate"],
            "payoffs_audited": payoff_findings,
            "total_servicer_ppis_exposure": total_ppis,
            "curtailments_audited": curtailment_findings,
        },
        indent=2,
    )


@tool
def verify_pool_upb_variance(case_id: str) -> str:
    """Reconcile Beginning UPB minus Scheduled Principal, Payoffs, and Curtailments against Reported Ending UPB."""
    case = _get_case(case_id)
    beg = float(case["beginning_upb"])
    sched_prin = float(case["scheduled_principal"])
    payoffs = sum(float(l["upb_impact"]) for l in case["loans"] if l["event_type"].lower() == "payoff")
    curtailments = sum(
        float(l.get("curtailment_amount", 0.0))
        for l in case["loans"]
        if l["event_type"].lower() == "curtailment"
    )
    expected_ending_upb = round(beg - sched_prin - payoffs - curtailments, 2)
    reported_ending_upb = float(case["reported_ending_upb"])
    upb_variance = round(reported_ending_upb - expected_ending_upb, 2)

    return json.dumps(
        {
            "pool_id": case["pool_id"],
            "beginning_upb": beg,
            "less_scheduled_principal": sched_prin,
            "less_payoffs": payoffs,
            "less_curtailments": curtailments,
            "expected_ending_upb": expected_ending_upb,
            "reported_ending_upb": reported_ending_upb,
            "pool_upb_variance": upb_variance,
            "pool_factor_expected": round(expected_ending_upb / beg, 6) if beg else 0.0,
            "pool_factor_reported": round(reported_ending_upb / beg, 6) if beg else 0.0,
            "status": "MATCHED" if abs(upb_variance) < 1.0 else "POOL_TO_SECURITY_UPB_MISMATCH",
        },
        indent=2,
    )


# ---------------- Specialist 3 Tools: Delinquency, Loss-Mit & Advancing ----------------
@tool
def audit_delinquency_and_loss_mit(case_id: str) -> str:
    """Compare servicing system delinquency/loss-mit statuses against investor reported statuses."""
    case = _get_case(case_id)
    mismatches = []
    for loan in case["loans"]:
        serv = loan.get("servicing_status", "")
        inv = loan.get("investor_reported_status", "")
        if serv != inv or loan.get("delinquency_days", 0) >= 30 or loan.get("issue_note"):
            mismatches.append(
                {
                    "loan_id": loan["loan_id"],
                    "event_type": loan["event_type"],
                    "delinquency_days": loan.get("delinquency_days", 0),
                    "forbearance_flag": loan.get("forbearance_flag", False),
                    "servicing_status": serv,
                    "investor_reported_status": inv,
                    "status_mismatch": serv != inv,
                    "issue_note": loan.get("issue_note", ""),
                }
            )
    return json.dumps(
        {
            "pool_id": case["pool_id"],
            "investor": case["investor"],
            "exception_loans_count": len(mismatches),
            "exceptions": mismatches,
        },
        indent=2,
    )


@tool
def calculate_servicer_advancing(case_id: str) -> str:
    """Verify P&I advancing obligations under Actual/Actual vs Scheduled/Scheduled vs Stop-Advance PSA rules."""
    case = _get_case(case_id)
    inv_key = _investor_key(case["investor"])
    is_actual_actual = "actual/actual" in case["remittance_type"].lower()

    advances = []
    total_required_advance = 0.0
    for loan in case["loans"]:
        dpd = int(loan.get("delinquency_days", 0))
        req_adv = float(loan.get("scheduled_pi_advance_required", 0.0))
        serv = loan.get("servicing_status", "").lower()
        stop_advance = "non-recoverable" in serv or "stop advance" in serv
        if dpd >= 30 or req_adv > 0 or stop_advance:
            effective_adv = 0.0 if (is_actual_actual or stop_advance) else req_adv
            total_required_advance = round(total_required_advance + effective_adv, 2)
            advances.append(
                {
                    "loan_id": loan["loan_id"],
                    "delinquency_days": dpd,
                    "servicing_status": loan["servicing_status"],
                    "stop_advance_triggered": stop_advance,
                    "reported_advance_amount": req_adv,
                    "compliant_advance_amount": effective_adv,
                    "issue_note": loan.get("issue_note", ""),
                }
            )

    return json.dumps(
        {
            "pool_id": case["pool_id"],
            "investor_regime": inv_key.upper(),
            "remittance_type": case["remittance_type"],
            "pi_advancing_applicable": not is_actual_actual,
            "total_compliant_pi_advance": total_required_advance,
            "loan_advancing_audit": advances,
        },
        indent=2,
    )


# ---------------- Specialist 4 Tools: Investor Guidelines & SLA Risk ----------------
@tool
def lookup_investor_guideline(investor: str, topic: str) -> str:
    """Look up official investor reporting rules for GNMA, FNMA, FHLMC, or PLS on topics: ppis, remittance, custodial, advancing."""
    inv_key = _investor_key(investor)
    rules = INVESTOR_RULEBOOK[inv_key]
    topic_low = topic.lower()
    matched = {k: v for k, v in rules.items() if k in topic_low or topic_low in k}
    if not matched:
        matched = rules
    return json.dumps({"investor_regime": inv_key.upper(), "guidelines": matched}, indent=2)


@tool
def assess_compensatory_fee_and_sla(case_id: str) -> str:
    """Evaluate days to investor cutoff, reporting exception count, and compensatory fee / audit risk tier."""
    case = _get_case(case_id)
    days = int(case.get("days_to_cutoff", 3))
    cb = case["custodial_bank"]
    raw_cash_gap = abs(float(cb["trial_balance_expected_cash"]) - float(cb["bank_statement_ending_cash"]))
    commingled = float(cb.get("ti_escrow_commingled", 0.0))
    status_mismatches = sum(
        1 for l in case["loans"] if l["servicing_status"] != l["investor_reported_status"]
    )
    unapplied_curtailments = sum(
        1 for l in case["loans"] if not l.get("curtailment_applied_correctly", True)
    )

    risk_score = 0
    if days <= 2:
        risk_score += 3
    if raw_cash_gap > 10_000:
        risk_score += 3
    if commingled > 0:
        risk_score += 3
    risk_score += status_mismatches * 2 + unapplied_curtailments * 2

    risk_tier = "CRITICAL" if risk_score >= 8 else ("HIGH" if risk_score >= 5 else "MEDIUM")
    est_comp_fee = round(status_mismatches * 250.0 + unapplied_curtailments * 300.0 + (500.0 if commingled > 0 else 0.0), 2)

    return json.dumps(
        {
            "pool_id": case["pool_id"],
            "investor": case["investor"],
            "reporting_period": case["reporting_period"],
            "days_to_cutoff": days,
            "gross_custodial_variance": round(raw_cash_gap, 2),
            "ti_commingled_amount": commingled,
            "status_mismatch_count": status_mismatches,
            "unapplied_curtailment_count": unapplied_curtailments,
            "risk_score": risk_score,
            "risk_tier": risk_tier,
            "estimated_compensatory_fee_exposure": est_comp_fee,
        },
        indent=2,
    )
