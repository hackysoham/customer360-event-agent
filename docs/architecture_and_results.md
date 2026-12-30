# Customer 360 Event Agent: Architecture & Evaluation Results

This document breaks down the target architecture, what is currently implemented versus mocked, and the verified benchmark results produced by running the offline mock pipeline across all three evaluation scenarios.

---

## 1. Architectural Overview

The system is structured as an event-driven pipeline that consumes customer activity chronologically rather than operating as a reactive chatbot.

### 1.1 Ingestion & Hard Guardrails (Fast Path)
Before any model touches an event, it passes through `Guardrail` (`app/guardrails/hard_stops.py`):
- **Why?** Legal threats, explicit fraud, and takeover signals require deterministic halting and human escalation without LLM latency or hallucination risk.
- **Current Implementation:** Pre-compiled case-insensitive regex patterns scan nested payload *string values* (ignoring dictionary keys to prevent false positives such as `"fraud_check": "cleared"`). Matches immediately emit `compliance_fraud_hold` with `hitl_status="escalated"`, update `board.last_update`, and log a complete halt trace.
- **Roadmap:** PII redaction/tokenization prior to external LLM calls and mid-pipeline escalation hooks.

### 1.2 Domain Specialists (Perception Layer)
Cleared events pass through four specialists writing structured updates to `CustomerStateBoard` (`app/state/board.py`):
- `UsageAgent`: records `last_login` from `web_app_events`.
- `SupportAgent`: stores recent ticket context from `support_logs`.
- `TransactionAgent`: aggregates `card_payments`, `instant_payments`, `ach_wire`, and `core_banking_ledger` amounts—separating `total_spend` from `total_inflow` (`deposit`, `refund`, `interest_credit`, `inbound_transfer`) and rejecting non-numeric/boolean values.
- `KYCAgent`: stores structured updates from `loan_kyc`.

*(Current code executes these synchronously; async parallel fan-out and additional `trading_brokerage` / `social_signal_consented` specialists are documented roadmap items.)*

### 1.3 State Board & Memory Hierarchy
The target design separates memory into three tiers inspired by *MemGPT* and *Generative Agents*:
- **Working Memory** (`board.working_memory`): session-scoped container *(scaffolded; not yet compacted/evicted automatically)*.
- **Episodic Memory** (`board.episodic_memory`): per-customer history container *(scaffolded; recency × importance × relevance retrieval is on the roadmap)*.
- **Semantic Memory**: live policy/eligibility RAG *(roadmap)*.

Active fields today are `features`, `specialist_findings`, and persisted `life_events`, updated by `LifeEventInferenceAgent` whenever findings are present on the board (`findings_count >= 1` in the mock prototype; target design triggers at `>= 2` correlated findings across domains).

### 1.4 Action Selection, Eligibility, Drafting & Routing
- **Action Selection (`app/orchestration/pipeline.py`):** Rule-based placeholder mapping inferred states (`distress`/`loss`/`hardship` → `support_intervention`; `child`/`marriage` → `personalized_offer`; others → `proactive_retention_outreach`). Scoped Retention-vs-Upsell debate is planned on top of this stage.
- **Eligibility Gate (`app/orchestration/pipeline_utils.py`):** Blocks `personalized_offer` when `total_spend < 100`.
- **ActionComposer & CritiqueRefiner:** Simplified drafting and cost-rubric gate (`cost_estimate > 100` rejects). Persistent Reflexion-style rejection storage is roadmap work.
- **HITL Router (`Router.route`):** Deterministic non-LLM routing—escalates when `confidence == "low"` or `cost > 40`, otherwise auto-approves.

---

## 2. Evaluation Harness & Metrics

`Evaluator` (`app/evaluation/scorer.py`) aligns internal chronological predictions against `ground_truth.json` checkpoints using causal matching: for each ground-truth timestamp `t_gt`, it selects the latest prediction with `pred.as_of_time <= t_gt`.

- **Implemented Metrics:** State Accuracy, State Macro F1, Action Accuracy, Action Macro F1, per-class `classification_report`, matched/unmatched counts, and UTC timestamp normalization (handling `Z`/`z` and naive timestamps safely on Python 3.9+).
- **Deduplication:** Matched predictions are tracked by list index rather than timestamp string, preventing miscounts when two events share the same timestamp.
- **Outputs:** Exports `trajectory_predictions.jsonl`, `evaluation_matches.csv`, and `checkpoint_predictions.json` into `outputs/<scenario>/artifacts/` (gitignored), and returns a structured summary dictionary.
- **Roadmap Metrics:** Cross-entropy / log loss, Brier score, calibration error, and detection-delay timeliness (require probabilistic model outputs).

---

## 3. Verified Mock Baseline Results

Executed end-to-end across all three scenarios in `customer_360_dataset/` (**1,368 total events**: 1,070 history + 298 live; **8/8 checkpoints matched**):

| Scenario | History | Live | Total | GT Matched | State Acc | State Macro F1 | Action Acc | Action Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_01` (`major_medical_event`) | 375 | 116 | 491 | 3 / 3 | 0.3333 | 0.2500 | 1.0000 | 1.0000 |
| `scenario_02` (`new_child`) | 296 | 110 | 406 | 2 / 2 | 0.5000 | 0.3333 | 1.0000 | 1.0000 |
| `scenario_03` (`churn_risk`) | 399 | 72 | 471 | 3 / 3 | 0.0000 | 0.0000 | 0.3333 | 0.1667 |

### Per-Scenario Analysis

- **Scenario 01 (Major Medical Event):**
  - Checkpoints 1–2 match `no_action` on action (`no_significant_event` predicted vs. `medical_hardship` expected).
  - Checkpoint 3 (`2026-03-26T00:00:00Z`) detects `medical_hardship` at `2026-03-25T16:58:00Z` and routes to `support_intervention`. *(Before the `"hardship"` routing fix in `app/orchestration/pipeline.py`, checkpoint 3 was misrouted to `proactive_retention_outreach`, giving Action Accuracy 0.67 / Macro F1 0.33.)*
- **Scenario 02 (New Child Life Event):**
  - Checkpoint 1 matches `no_action` (`no_significant_event` predicted vs. `new_child_life_event` expected).
  - Checkpoint 2 detects `new_child_life_event` and proposes `personalized_offer`, matching ground truth on both state and action.
- **Scenario 03 (Churn Risk):**
  - The keyword-based mock LLM emits `no_significant_event` / `no_action` across all three checkpoints because multi-signal churn risk is not captured by simple medical/child keyword matching.

### Conclusion
The replay engine, deterministic guardrail path, transaction inflow/spend separation, causal timestamp alignment, and automated evaluation exports are validated by unit tests and end-to-end scenario replay. Lifting state-inference accuracy—especially on complex multi-signal scenarios like `churn_risk`—requires plugging a live structured-output LLM adapter behind `LLMProvider`.
