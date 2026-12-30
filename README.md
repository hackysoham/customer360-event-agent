# Customer 360 Event Agent

*Event-driven multi-agent prototype for proactive banking intervention, deterministic compliance guardrails, and temporal checkpoint evaluation.*

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/hackysoham/customer360-event-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/hackysoham/customer360-event-agent/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-13%20passed-brightgreen.svg)](tests/test_pipeline.py)

> Built originally for the **Inter IIT Tech Meet 15.0 / Prepathon 2026** NLP problem statement (*Agentic Customer 360 — Proactive Intervention Desk*).

---

## At a Glance

- **Problem:** Retail banking signals (transactions, support tickets, app usage, KYC updates) live in siloed streams. Detecting life events early—such as medical hardship, a new child, or churn risk—requires correlating events chronologically rather than waiting for a customer to complain.
- **Why Not a Monolithic Chatbot?** A chatbot waits for a user prompt; this system is **ambient and event-driven**. Separating deterministic safety rules, domain specialists, and typed state transitions prevents context poisoning and keeps hard compliance stops outside any LLM.
- **Core Pattern:** Pre-LLM hard-stop guardrail → specialist fan-out → per-customer state board → life-event inference → action routing, eligibility gating, drafting/critique → deterministic HITL gateway.
- **Dataset & Harness:** Replays **3 synthetic banking scenarios** (**1,368 total events**: 1,070 history + 298 live) with **8 ground-truth temporal checkpoints**, evaluated using `event_time`-sorted ingestion and `pred_time <= gt_time` alignment.

---

## Architecture & Trust Boundaries

The diagram below distinguishes what is **deterministic / wired in code**, **mocked behind an interface**, and **planned on the roadmap**.

```mermaid
flowchart TD
    SRC["Chronological Event Stream\n(history_seed + live_stream JSONL)"] --> GR

    subgraph GR["Deterministic Hard Guardrail (Implemented)"]
        GRX["Pre-compiled regex scan\non payload string values"]
    end

    GR -- "legal / fraud match" --> HALT["HALT\ncompliance_fraud_hold\n(HITL: escalated)"]
    GR -- "clear" --> ING

    subgraph ING["1. Domain Specialists — Sync Fan-Out (Implemented)"]
        direction LR
        A1["UsageAgent\n(web_app_events)"]
        A2["SupportAgent\n(support_logs)"]
        A3["TransactionAgent\n(card / instant / ach_wire / ledger)"]
        A4["KYCAgent\n(loan_kyc)"]
    end

    ING --> BOARD

    subgraph BOARD["2. Per-Customer State Board (Core Implemented)"]
        WM["features + specialist_findings\n+ persisted life_events"]
        MEM["working_memory / episodic_memory\n(containers scaffolded; retrieval roadmap)"]
        LE["LifeEventInferenceAgent\n(via LLMProvider — Mock Baseline)"]
        WM --> LE
    end

    BOARD --> ACT["3. Action Selection & Eligibility Gate\n(rule-based placeholder for scoped debate)"]
    ACT --> DRAFT["4. ActionComposer + CritiqueRefiner\n(scaffolded rubric gate)"]
    DRAFT --> ROUTE{"5. Deterministic HITL Router\n(low confidence or cost > 40)"}
    ROUTE -- "auto_approved" --> AUTO["Automated Dispatch"]
    ROUTE -- "escalated" --> HITL["Human-in-the-Loop Queue"]
```

---

## Quickstart

Requires **Python 3.9+**.

```bash
# 1. Clone and install
git clone https://github.com/hackysoham/customer360-event-agent.git
cd customer360-event-agent
pip install -e ".[dev]"   # or: pip install -r requirements.txt

# 2. Replay and evaluate a scenario (outputs go to outputs/<scenario>/)
python main.py --scenario customer_360_dataset/scenario_01 --evaluate

# 3. Run the test suite
python -m unittest discover tests -v
# or: pytest -v
```

### CLI Options

```text
python main.py --scenario <path> [--output-dir outputs] [--evaluate]
```

- `--scenario`: Path to a scenario folder containing `history_seed.jsonl`, `live_stream.jsonl`, and (for `--evaluate`) `ground_truth.json`.
- `--output-dir`: Base directory for exported `predictions.json`, `traces.json`, and `artifacts/` (default: `outputs`, gitignored).
- `--evaluate`: Aligns predictions against ground-truth checkpoints and writes `evaluation_matches.csv`, `checkpoint_predictions.json`, and `trajectory_predictions.jsonl`.

---

## Evaluation Results (Mock LLM Baseline)

All metrics below are reproduced by running `main.py --scenario <path> --evaluate` against the deterministic mock `LLMProvider`.

| Scenario | History Events | Live Events | Total | GT Matched | State Acc | State Macro F1 | Action Acc | Action Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `scenario_01` — Major Medical Event | 375 | 116 | 491 | 3 / 3 | 0.33 | 0.25 | **1.00** | **1.00** |
| `scenario_02` — New Child Life Event | 296 | 110 | 406 | 2 / 2 | 0.50 | 0.33 | **1.00** | **1.00** |
| `scenario_03` — Churn Risk | 399 | 72 | 471 | 3 / 3 | 0.00 | 0.00 | 0.33 | 0.17 |
| **Total** | **1,070** | **298** | **1,368** | **8 / 8** | — | — | — | — |

> **Important caveat:** These numbers measure the **deterministic keyword-only mock baseline**, not a live frontier LLM. They validate chronological replay, guardrail isolation, action routing, and temporal checkpoint alignment (`pred_time <= gt_time`).
> - `scenario_01`: Detects `medical_hardship` on the final checkpoint and correctly routes to `support_intervention` (after fixing the `"hardship"` routing branch).
> - `scenario_02`: Detects `new_child_life_event` on the second checkpoint and correctly routes to `personalized_offer`.
> - `scenario_03`: Defaults to `no_significant_event` / `no_action` because the mock LLM does not model multi-signal churn patterns.

---

## Implementation Status Matrix

To keep the repository honest for reviewers, each component's current code state is mapped explicitly:

| Component | Status | Location | Notes |
|---|---|---|---|
| Typed event / checkpoint / enum schemas | **Implemented** | `app/utils/models.py` | 14 inferred states, 6 actions, 5 HITL statuses, 3 confidence bands |
| Chronological JSONL ingestion | **Implemented** | `app/ingestion/loader.py` | UTF-8 loading, `(event_time, event_id)` sorting, malformed-line counter |
| Pre-LLM hard-stop guardrail | **Implemented** | `app/guardrails/hard_stops.py` | Pre-compiled legal/fraud regexes scanning payload string values (not dict keys) |
| 4 domain specialists | **Implemented (v1)** | `app/agents/specialists.py` | Sync fan-out; `TransactionAgent` handles `ach_wire` and separates spend vs inflow |
| Per-customer state board | **Partial** | `app/state/board.py` | `features`, `specialist_findings`, `life_events` active; `working_memory` / `episodic_memory` containers unused |
| LLM provider interface | **Mocked** | `app/utils/llm.py` | Deterministic keyword baseline; `mock_mode=False` raises `NotImplementedError` |
| Action routing, eligibility, drafting, critique | **Simplified / Rule-Based** | `app/orchestration/` | Placeholder rules for scoped Retention-vs-Upsell debate and Reflexion critique loop |
| Deterministic HITL router | **Implemented (v1)** | `app/orchestration/pipeline_utils.py` | Thresholds on `confidence == "low"` or `cost > 40` |
| Replay engine & temporal evaluator | **Implemented** | `app/replay/engine.py`, `app/evaluation/scorer.py` | Injectible `LLMProvider`, UTC ISO normalization, index-based dedup, CSV/JSONL export, structured summary dict |
| PII redaction, CDC RAG, memory decay, calibration | **Roadmap** | — | Documented in design notes under `docs/`; not yet wired in code |

---

## Project Structure

```text
.
├── app/
│   ├── agents/specialists.py          # Usage, Support, Transaction, KYC & LifeEventInference agents
│   ├── evaluation/scorer.py           # Temporal checkpoint alignment & scikit-learn metrics
│   ├── guardrails/hard_stops.py       # Pre-LLM deterministic regex guardrail
│   ├── ingestion/loader.py            # JSONL loader with event_time sorting & validation
│   ├── orchestration/
│   │   ├── pipeline.py                # End-to-end event processing pipeline
│   │   └── pipeline_utils.py          # EligibilityGate, ActionComposer, CritiqueRefiner, Router
│   ├── replay/engine.py               # Chronological scenario replay & artifact export
│   ├── state/board.py                 # Per-customer CustomerStateBoard state & memory containers
│   └── utils/
│       ├── llm.py                     # Swappable LLMProvider abstraction (mock baseline)
│       └── models.py                  # Pydantic schemas & bounded domain enums
├── customer_360_dataset/              # 3 synthetic banking scenarios + schema guide
├── docs/
│   ├── architecture_and_results.md    # Deep dive into components & evaluation breakdown
│   ├── system_architecture.md         # Full target architecture specification
│   ├── research_log.md                # Paper notes & architectural decision log
│   ├── findings_and_approach.md       # One-page mid-term approach summary
│   └── reference/problem_statement.pdf
├── tests/test_pipeline.py             # 13 unit & end-to-end scenario tests
├── .github/workflows/ci.yml           # GitHub Actions (ruff + pytest on Python 3.9 & 3.12)
├── main.py                            # CLI entrypoint for replay & evaluation
├── pyproject.toml                     # Package metadata, dependencies, pytest & ruff config
├── requirements.txt                   # Runtime dependency pins
└── LICENSE                            # MIT License
```

---

## Design Tradeoffs & Research Grounding

| Design Choice | Tradeoff Accepted | Grounding |
|---|---|---|
| Hard-stop guardrail outside the LLM | Higher risk of brittle keyword misses vs. zero LLM latency/hallucination on legal threats | *Constitutional AI* (Bai et al., 2022) — keep hard safety outside soft rubrics |
| Specialist fan-out → state board | Extra serialization & per-customer state management vs. avoiding single-prompt context poisoning | *Building Effective Agents* (Anthropic, 2024) |
| Tiered memory schema (roadmap: recency × importance × relevance) | Added retrieval complexity vs. preventing old high-importance flags from being drowned out | *MemGPT* (Packer et al., 2023); *Generative Agents* (Park et al., 2023) |
| Debate scoped to Retention vs. Upsell only | Less general-purpose critique vs. lower token cost where incentives actually conflict | Du et al. (2023); Liang et al. (2023); Smit et al. (2024) |
| `event_time` sorting + mock-first `LLMProvider` | Offline determinism over live semantic accuracy during harness validation | Streaming feature freshness principles (Uber Michelangelo / DoorDash) |

Full paper notes and design rationale live in [docs/research_log.md](docs/research_log.md).

---

## Limitations & Next Steps

1. **Live LLM Adapter & Structured Outputs:** Implement a provider adapter (OpenAI, Gemini, or Anthropic) behind `LLMProvider.generate(prompt, schema)` with strict Pydantic schema validation and retry/backoff.
2. **Memory Weighting & Multi-Signal Triggering:** Activate `working_memory` / `episodic_memory` with recency × importance × relevance retrieval, switch life-event triggering from `>= 1` to `>= 2` correlated findings, and add `trading_brokerage` / `social_signal_consented` specialists.
3. **Real Scoped Debate, Reflexion & HITL Loop:** Replace the placeholder rule-based branches with bounded Retention-vs-Upsell deliberation, store structured critique rejections, and write human overrides back to the board.
4. **Probabilistic Calibration & PII Redaction:** Emit class probability distributions to compute cross-entropy/Brier scores and detection delay, and add PII redaction before any external model call.

---

## Documentation & License

- [Architecture & Evaluation Results](docs/architecture_and_results.md)
- [Target System Architecture](docs/system_architecture.md)
- [Research Log](docs/research_log.md)
- [Findings & Approach Summary](docs/findings_and_approach.md)
- [Dataset Schema](customer_360_dataset/README_dataset_schema.md)
- Licensed under the [MIT License](LICENSE).
