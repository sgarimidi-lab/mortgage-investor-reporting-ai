"""Realistic Mortgage Banking -> Investor Reporting cycle scenarios & custom CSV parser."""

from __future__ import annotations

import csv
import io
import json
from typing import Any


SCENARIOS: dict[str, dict[str, Any]] = {
    "GNMA Pool-to-Security Shortfall & Cutoff Audit": {
        "case_id": "GNMA-2026-11-784210",
        "investor": "Ginnie Mae (GNMA)",
        "remittance_type": "MBS Pool-to-Security (Fixed Remittance on 19th)",
        "reporting_period": "November 2026 (Cutoff: Nov 30, 2026 | RFS Due: Dec 02 | Remittance: Dec 19)",
        "days_to_cutoff": 2,
        "pool_id": "GN-784210",
        "security_rate": 5.50,
        "servicing_fee_bps": 44,
        "beginning_upb": 42_500_000.00,
        "reported_ending_upb": 41_185_400.00,
        "scheduled_principal": 148_200.00,
        "scheduled_interest_net": 179_270.83,
        "custodial_bank": {
            "account_number": "PI-CUST-88412",
            "trial_balance_expected_cash": 1_512_470.83,
            "bank_statement_ending_cash": 1_489_945.83,
            "unidentified_deposits": 4_200.00,
            "nsf_reversals": 6_850.00,
            "in_transit_payoff_wires": 0.00,
            "ti_escrow_commingled": 1_125.00,
        },
        "loans": [
            {
                "loan_id": "LN-904112",
                "event_type": "Payoff",
                "upb_impact": 612_000.00,
                "payoff_date": "2026-11-12",
                "interest_collected_days": 12,
                "note_rate": 6.00,
                "servicing_status": "Paid in Full",
                "investor_reported_status": "Paid in Full",
                "delinquency_days": 0,
                "forbearance_flag": False,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
            {
                "loan_id": "LN-904388",
                "event_type": "Payoff",
                "upb_impact": 540_000.00,
                "payoff_date": "2026-11-24",
                "interest_collected_days": 24,
                "note_rate": 6.25,
                "servicing_status": "Paid in Full",
                "investor_reported_status": "Active - Pending Cutoff",
                "delinquency_days": 0,
                "forbearance_flag": False,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
            {
                "loan_id": "LN-905104",
                "event_type": "Curtailment",
                "upb_impact": 14_400.00,
                "payoff_date": None,
                "interest_collected_days": 30,
                "note_rate": 5.875,
                "servicing_status": "Current",
                "investor_reported_status": "Current",
                "delinquency_days": 0,
                "forbearance_flag": False,
                "curtailment_amount": 14_400.00,
                "curtailment_applied_correctly": False,
                "issue_note": "Borrower principal curtailment of $14,400 posted to suspense instead of UPB reduction before cutoff.",
            },
            {
                "loan_id": "LN-905771",
                "event_type": "Delinquency / Loss-Mit",
                "upb_impact": 0.0,
                "payoff_date": None,
                "interest_collected_days": 0,
                "note_rate": 6.125,
                "servicing_status": "60+ DPD - Active Forbearance",
                "investor_reported_status": "30 DPD - No Loss Mit",
                "delinquency_days": 65,
                "forbearance_flag": True,
                "scheduled_pi_advance_required": 2_410.00,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
        ],
        "analyst_notes": (
            "Monthly RFS reconciliation shows $22,525 custodial cash variance and an unresolved pool "
            "ending UPB difference. Two November payoffs may trigger GNMA full-month prepayment interest "
            "shortfall obligations. Need immediate pre-cutoff root cause bridge and remittance funding plan."
        ),
    },
    "FNMA Actual/Actual Custodial Bank Out-of-Balance": {
        "case_id": "FNMA-2026-11-339014",
        "investor": "Fannie Mae (FNMA)",
        "remittance_type": "Actual/Actual (Daily Payoff Remittance + Monthly P&I)",
        "reporting_period": "November 2026 (Cutoff: Nov 30, 2026 | SURF Due: Dec 01)",
        "days_to_cutoff": 1,
        "pool_id": "FN-339014",
        "security_rate": 5.25,
        "servicing_fee_bps": 25,
        "beginning_upb": 68_400_000.00,
        "reported_ending_upb": 67_512_500.00,
        "scheduled_principal": 195_000.00,
        "scheduled_interest_net": 285_000.00,
        "custodial_bank": {
            "account_number": "FNMA-AA-10294",
            "trial_balance_expected_cash": 1_218_750.00,
            "bank_statement_ending_cash": 1_191_250.00,
            "unidentified_deposits": 8_500.00,
            "nsf_reversals": 4_900.00,
            "in_transit_payoff_wires": 31_100.00,
            "ti_escrow_commingled": 0.00,
        },
        "loans": [
            {
                "loan_id": "LN-441082",
                "event_type": "Payoff",
                "upb_impact": 485_000.00,
                "payoff_date": "2026-11-28",
                "interest_collected_days": 28,
                "note_rate": 6.50,
                "servicing_status": "Paid in Full",
                "investor_reported_status": "Paid in Full",
                "delinquency_days": 0,
                "forbearance_flag": False,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
            {
                "loan_id": "LN-441990",
                "event_type": "Curtailment",
                "upb_impact": 207_500.00,
                "payoff_date": None,
                "interest_collected_days": 30,
                "note_rate": 5.75,
                "servicing_status": "Current",
                "investor_reported_status": "Current",
                "delinquency_days": 0,
                "forbearance_flag": False,
                "curtailment_amount": 207_500.00,
                "curtailment_applied_correctly": False,
                "issue_note": "Large bulk curtailment posted in bank account Nov 29 but omitted from SURF LAR batch.",
            },
            {
                "loan_id": "LN-442310",
                "event_type": "Delinquency / Loss-Mit",
                "upb_impact": 0.0,
                "payoff_date": None,
                "interest_collected_days": 0,
                "note_rate": 6.00,
                "servicing_status": "90+ DPD - Trial Mod Active",
                "investor_reported_status": "90+ DPD - No Mod Reported",
                "delinquency_days": 95,
                "forbearance_flag": False,
                "scheduled_pi_advance_required": 0.0,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
        ],
        "analyst_notes": (
            "Custodial bank reconciliation is out of balance by $27,500 ahead of Fannie Mae SURF cutoff tomorrow. "
            "One payoff wire ($31,100) is in transit, an $8,500 unidentified ACH credit appeared, and a $207,500 "
            "curtailment may have missed the LAR file."
        ),
    },
    "FHLMC Scheduled/Scheduled Advancing & Mod Audit": {
        "case_id": "FHLMC-2026-11-552901",
        "investor": "Freddie Mac (FHLMC)",
        "remittance_type": "Scheduled/Scheduled (Gold Cash / Guarantor)",
        "reporting_period": "November 2026 (Cutoff: Nov 30, 2026 | EDR Due: Dec 03)",
        "days_to_cutoff": 3,
        "pool_id": "FH-552901",
        "security_rate": 5.75,
        "servicing_fee_bps": 25,
        "beginning_upb": 51_200_000.00,
        "reported_ending_upb": 50_692_000.00,
        "scheduled_principal": 168_000.00,
        "scheduled_interest_net": 234_666.67,
        "custodial_bank": {
            "account_number": "FHLMC-SS-44902",
            "trial_balance_expected_cash": 742_666.67,
            "bank_statement_ending_cash": 729_466.67,
            "unidentified_deposits": 0.00,
            "nsf_reversals": 3_400.00,
            "in_transit_payoff_wires": 9_800.00,
            "ti_escrow_commingled": 0.00,
        },
        "loans": [
            {
                "loan_id": "LN-771204",
                "event_type": "Payoff",
                "upb_impact": 340_000.00,
                "payoff_date": "2026-11-18",
                "interest_collected_days": 18,
                "note_rate": 6.375,
                "servicing_status": "Paid in Full",
                "investor_reported_status": "Paid in Full",
                "delinquency_days": 0,
                "forbearance_flag": False,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
            {
                "loan_id": "LN-771855",
                "event_type": "Delinquency / Loss-Mit",
                "upb_impact": 0.0,
                "payoff_date": None,
                "interest_collected_days": 0,
                "note_rate": 6.125,
                "servicing_status": "120+ DPD - Foreclosure Referred",
                "investor_reported_status": "90 DPD - Delinquent",
                "delinquency_days": 128,
                "forbearance_flag": False,
                "scheduled_pi_advance_required": 3_150.00,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
            {
                "loan_id": "LN-772019",
                "event_type": "Delinquency / Loss-Mit",
                "upb_impact": 0.0,
                "payoff_date": None,
                "interest_collected_days": 0,
                "note_rate": 5.875,
                "servicing_status": "60 DPD - Flex Mod Trial Period",
                "investor_reported_status": "60 DPD - Standard Delinquent",
                "delinquency_days": 62,
                "forbearance_flag": False,
                "scheduled_pi_advance_required": 2_280.00,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
        ],
        "analyst_notes": (
            "Freddie Mac S/A pool has a $13,200 bank-to-trial-balance gap and two delinquency/EDR reporting "
            "mismatches on a foreclosure referral and Flex Modification trial. Verify P&I advancing obligations "
            "and compensatory fee exposure prior to EDR lock."
        ),
    },
    "PLS Non-Agency Servicer Advance & Waterfall Audit": {
        "case_id": "PLS-2026-11-RMBS09",
        "investor": "Private Label MBS (PLS)",
        "remittance_type": "Scheduled/Actual Trustee Waterfall (25th Distribution)",
        "reporting_period": "November 2026 (Determination Date: Dec 15 | Trustee Wire: Dec 24)",
        "days_to_cutoff": 5,
        "pool_id": "RMBS-2025-09",
        "security_rate": 6.00,
        "servicing_fee_bps": 37.5,
        "beginning_upb": 95_000_000.00,
        "reported_ending_upb": 94_020_000.00,
        "scheduled_principal": 265_000.00,
        "scheduled_interest_net": 445_312.50,
        "custodial_bank": {
            "account_number": "TR-PLS-99021",
            "trial_balance_expected_cash": 1_425_312.50,
            "bank_statement_ending_cash": 1_408_812.50,
            "unidentified_deposits": 2_100.00,
            "nsf_reversals": 9_400.00,
            "in_transit_payoff_wires": 5_000.00,
            "ti_escrow_commingled": 4_200.00,
        },
        "loans": [
            {
                "loan_id": "LN-310044",
                "event_type": "Payoff",
                "upb_impact": 715_000.00,
                "payoff_date": "2026-11-15",
                "interest_collected_days": 15,
                "note_rate": 6.875,
                "servicing_status": "Paid in Full",
                "investor_reported_status": "Paid in Full",
                "delinquency_days": 0,
                "forbearance_flag": False,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
            },
            {
                "loan_id": "LN-310889",
                "event_type": "Delinquency / Loss-Mit",
                "upb_impact": 0.0,
                "payoff_date": None,
                "interest_collected_days": 0,
                "note_rate": 7.125,
                "servicing_status": "150+ DPD - Non-Recoverable Stop Advance",
                "investor_reported_status": "150+ DPD - Advancing Active",
                "delinquency_days": 154,
                "forbearance_flag": False,
                "scheduled_pi_advance_required": 0.0,
                "curtailment_amount": 0.0,
                "curtailment_applied_correctly": True,
                "issue_note": "PSA requires stop-advance once appraisal shows non-recoverable, but servicer still advanced $4,820.",
            },
        ],
        "analyst_notes": (
            "Trustee waterfall reconciliation shows $16,500 custodial variance including $4,200 T&I escrow commingling "
            "and a non-recoverable loan still marked for P&I advancing. Validate PSA remittance waterfall compliance."
        ),
    },
}


def parse_custom_csv_or_json(raw_text: str, base_scenario: dict[str, Any]) -> dict[str, Any]:
    """Build a scenario dict from uploaded JSON or loan-level CSV overlaid onto a base template."""
    stripped = raw_text.strip()
    if stripped.startswith("{"):
        parsed = json.loads(stripped)
        if "pool_id" in parsed and "loans" in parsed and "custodial_bank" in parsed:
            return parsed

    reader = csv.DictReader(io.StringIO(stripped))
    loans = []
    for row in reader:
        loans.append(
            {
                "loan_id": row.get("loan_id", "LN-CUSTOM").strip(),
                "event_type": row.get("event_type", "Payoff").strip(),
                "upb_impact": float(row.get("upb_impact", 0) or 0),
                "payoff_date": row.get("payoff_date") or None,
                "interest_collected_days": int(float(row.get("interest_collected_days", 30) or 30)),
                "note_rate": float(row.get("note_rate", 6.0) or 6.0),
                "servicing_status": row.get("servicing_status", "Current").strip(),
                "investor_reported_status": row.get("investor_reported_status", "Current").strip(),
                "delinquency_days": int(float(row.get("delinquency_days", 0) or 0)),
                "forbearance_flag": str(row.get("forbearance_flag", "false")).lower() == "true",
                "scheduled_pi_advance_required": float(row.get("scheduled_pi_advance_required", 0) or 0),
                "curtailment_amount": float(row.get("curtailment_amount", 0) or 0),
                "curtailment_applied_correctly": str(
                    row.get("curtailment_applied_correctly", "true")
                ).lower()
                == "true",
                "issue_note": row.get("issue_note", "").strip(),
            }
        )
    if not loans:
        raise ValueError("Uploaded file could not be parsed as JSON scenario or non-empty loan CSV.")

    updated = json.loads(json.dumps(base_scenario))
    updated["case_id"] = base_scenario["case_id"] + "-CUSTOM"
    updated["loans"] = loans
    return updated
