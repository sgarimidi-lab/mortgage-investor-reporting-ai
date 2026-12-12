# Mortgage Investor Reporting AI Copilot

A multi-agent **Mortgage Banking -> Investor Reporting** application powered by **LangGraph**, **Groq (`openai/gpt-oss-120b`)**, and **Streamlit**.

## Problem Solved
Monthly Investor Reporting (GNMA Pool-to-Security, FNMA Actual/Actual, FHLMC Scheduled/Scheduled, Private Label MBS) requires analysts to reconcile custodial bank statements against servicing trial balances, compute Prepayment Interest Shortfalls (PPIS), audit pool Ending UPB and curtailments, validate delinquency/loss-mitigation reporting codes, verify P&I advancing rules, and enforce pre-cutoff audit sign-off.

## Multi-Agent Architecture (4 Combined Patterns)
1. **Router (`investor_router`)**: Classifies the Investor Reporting regime (`GNMA`, `FNMA`, `FHLMC`, `PLS`) and cutoff severity.
2. **Orchestrator-Worker (`orchestrator_planner` -> parallel `Send`)**: Dispatches up to **4 isolated Level-2 tool-using specialists** concurrently:
   - **Custodial Cash & Remittance Specialist** (`reconcile_custodial_bank`, `calculate_remittance_funding`)
   - **Payoff, Curtailment & Pool Math Specialist** (`audit_payoff_and_curtailments`, `verify_pool_upb_variance`)
   - **Delinquency, Loss-Mit & Advancing Specialist** (`audit_delinquency_and_loss_mit`, `calculate_servicer_advancing`)
   - **Investor Guidelines & SLA Specialist** (`lookup_investor_guideline`, `assess_compensatory_fee_and_sla`)
3. **Supervisor / Controller (`controller_synthesizer`)**: Synthesizes verified tool evidence into an executive Monthly Remittance & Exception Sign-Off Package.
4. **Maker-Checker Parallel Audit Panel (`reviewer_worker` x 3 -> `review_gate`)**: Three independent auditors (Financial Accuracy, GSE/Investor Compliance, Operational Actionability) vote `PASS`/`FAIL` in parallel, triggering a revision loop if needed.

## Run Locally
```bash
uv sync
uv run streamlit run app.py
```

Create `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example` (already gitignored):
```toml
GROQ_API_KEY = "gsk_..."
```

## Deploy to Streamlit Community Cloud
1. Push this repository to GitHub (never commit `.streamlit/secrets.toml`).
2. Go to [share.streamlit.io](https://share.streamlit.io) -> **New app**.
3. Select your repository, branch `main`, and main file path `app.py`.
4. Open **Advanced settings -> Secrets** and paste the contents of `.streamlit/secrets.toml`:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```
5. Click **Deploy**.
