import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from app.agents.specialists import TransactionAgent
from app.evaluation.scorer import Evaluator, parse_iso
from app.guardrails.hard_stops import Guardrail
from app.ingestion.loader import StreamLoader
from app.orchestration.pipeline import Pipeline
from app.replay.engine import ReplayEngine
from app.state.board import CustomerStateBoard
from app.utils.llm import LLMProvider
from app.utils.models import Event


def _make_event(
    event_id: str,
    customer_id: str = "c1",
    source_system: str = "web_app_events",
    event_type: str = "login",
    payload=None,
    event_time: datetime = None,
) -> Event:
    ts = event_time or datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    return Event(
        event_id=event_id,
        event_time=ts,
        ingestion_time=ts,
        customer_id=customer_id,
        source_system=source_system,
        event_type=event_type,
        payload=payload if payload is not None else {},
    )


class TestGuardrail(unittest.TestCase):
    def setUp(self):
        self.guardrail = Guardrail()

    def test_triggers_on_legal_or_fraud_value(self):
        evt = _make_event(
            "g1",
            source_system="support_logs",
            event_type="ticket_created",
            payload={"raw_text": "I will file a lawsuit for fraud"},
        )
        self.assertEqual(self.guardrail.check_event(evt), "HALT_LEGAL_FRAUD_ESCALATION")

    def test_ignores_dict_keys_and_benign_text(self):
        evt = _make_event(
            "g2",
            source_system="loan_kyc",
            event_type="kyc_update",
            payload={"fraud_check": "cleared", "notes": "Standard renewal"},
        )
        self.assertIsNone(self.guardrail.check_event(evt))

    def test_scans_nested_payload_values(self):
        evt = _make_event(
            "g3",
            source_system="support_logs",
            event_type="ticket_created",
            payload={"messages": [{"body": "My account was hacked yesterday"}]},
        )
        self.assertEqual(self.guardrail.check_event(evt), "HALT_LEGAL_FRAUD_ESCALATION")


class TestTransactionAgent(unittest.TestCase):
    def test_separates_spend_and_inflow_and_supports_ach_wire(self):
        agent = TransactionAgent()
        board = CustomerStateBoard("c1")

        agent.process_event(
            _make_event(
                "t1",
                source_system="ach_wire",
                event_type="outbound_transfer",
                payload={"amount": 12000},
            ),
            board,
        )
        agent.process_event(
            _make_event(
                "t2",
                source_system="core_banking_ledger",
                event_type="deposit",
                payload={"amount": 5000},
            ),
            board,
        )
        agent.process_event(
            _make_event(
                "t3",
                source_system="card_payments",
                event_type="refund",
                payload={"amount": 250},
            ),
            board,
        )
        agent.process_event(
            _make_event(
                "t4",
                source_system="card_payments",
                event_type="purchase",
                payload={"amount": None},
            ),
            board,
        )
        agent.process_event(
            _make_event(
                "t5",
                source_system="card_payments",
                event_type="purchase",
                payload={"amount": True},
            ),
            board,
        )

        self.assertEqual(board.features["total_spend"], 12000)
        self.assertEqual(board.features["total_inflow"], 5250)


class TestStreamLoader(unittest.TestCase):
    def test_sorts_out_of_order_events_and_counts_malformed_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            hist = Path(tmp) / "history.jsonl"
            live = Path(tmp) / "live.jsonl"
            e_late = _make_event("e2", event_time=datetime(2026, 3, 2, 10, 0, tzinfo=timezone.utc))
            e_early_b = _make_event("e1b", event_time=datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc))
            e_early_a = _make_event("e1a", event_time=datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc))

            hist.write_text(e_late.model_dump_json() + "\n{bad json\n", encoding="utf-8")
            live.write_text(
                e_early_b.model_dump_json() + "\n" + e_early_a.model_dump_json() + "\n",
                encoding="utf-8",
            )

            loader = StreamLoader(str(hist), str(live))
            ordered = loader.get_all_events_sorted()

            self.assertEqual([e.event_id for e in ordered], ["e1a", "e1b", "e2"])
            self.assertEqual(loader.skipped_count, 1)


class TestEvaluator(unittest.TestCase):
    def test_parse_iso_handles_lowercase_z_and_naive(self):
        self.assertEqual(parse_iso("2026-03-01T12:00:00z"), parse_iso("2026-03-01T12:00:00+00:00"))
        self.assertEqual(parse_iso("2026-03-01T12:00:00").tzinfo, timezone.utc)

    def test_temporal_alignment_and_duplicate_timestamp_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "gt.json"
            preds_path = Path(tmp) / "preds.json"
            artifacts_dir = Path(tmp) / "artifacts"

            gt_path.write_text(
                json.dumps(
                    {
                        "checkpoints": [
                            {
                                "as_of_time": "2026-03-02T00:00:00Z",
                                "expected_inferred_state": "medical_hardship",
                                "expected_action": "support_intervention",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            preds_path.write_text(
                json.dumps(
                    [
                        {
                            "as_of_time": "2026-03-01T10:00:00Z",
                            "inferred_state": "no_significant_event",
                            "confidence_band": "medium",
                            "action": "no_action",
                            "hitl_status": "auto_approved",
                        },
                        {
                            "as_of_time": "2026-03-01T10:00:00Z",
                            "inferred_state": "medical_hardship",
                            "confidence_band": "high",
                            "action": "support_intervention",
                            "hitl_status": "auto_approved",
                        },
                    ]
                ),
                encoding="utf-8",
            )

            summary = Evaluator(str(gt_path), str(preds_path), str(artifacts_dir)).evaluate(
                verbose=False
            )
            self.assertEqual(summary["matched_count"], 1)
            self.assertEqual(summary["unmatched_pred_count"], 1)
            self.assertEqual(summary["state_accuracy"], 1.0)
            self.assertEqual(summary["action_accuracy"], 1.0)

    def test_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            evaluator = Evaluator(
                str(Path(tmp) / "missing_gt.json"),
                str(Path(tmp) / "missing_preds.json"),
                str(Path(tmp) / "artifacts"),
            )
            with self.assertRaises(FileNotFoundError):
                evaluator.evaluate(verbose=False)


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.llm = LLMProvider(mock_mode=True)
        self.pipeline = Pipeline(self.llm)

    def test_guardrail_halt_updates_board_and_trace(self):
        evt = _make_event(
            "t1",
            customer_id="c1",
            source_system="support_logs",
            event_type="ticket_created",
            payload={"raw_text": "I will file a lawsuit for fraud"},
        )
        res = self.pipeline.process_event(evt)
        self.assertEqual(res["checkpoint"].action, "compliance_fraud_hold")
        self.assertEqual(res["checkpoint"].hitl_status, "escalated")
        self.assertEqual(res["trace"]["customer_id"], "c1")
        self.assertEqual(res["trace"]["trigger_event_id"], "t1")
        self.assertEqual(self.pipeline.get_board("c1").last_update, evt.event_time)

    def test_normal_ingestion(self):
        evt = _make_event(
            "t2",
            customer_id="c2",
            source_system="web_app_events",
            event_type="login",
            payload={"feature_or_page": "dashboard"},
        )
        res = self.pipeline.process_event(evt)
        self.assertNotEqual(res["checkpoint"].action, "compliance_fraud_hold")
        self.assertEqual(res["checkpoint"].inferred_state, "no_significant_event")

    def test_medical_hardship_routes_to_support_intervention(self):
        evt = _make_event(
            "t3",
            customer_id="c3",
            source_system="support_logs",
            event_type="ticket_created",
            payload={"raw_text": "Admitted to hospital for medical emergency"},
        )
        res = self.pipeline.process_event(evt)
        self.assertEqual(res["checkpoint"].inferred_state, "medical_hardship")
        self.assertEqual(res["checkpoint"].action, "support_intervention")

    def test_new_child_offer_respects_spend_eligibility(self):
        self.pipeline.process_event(
            _make_event(
                "t4a",
                customer_id="c4",
                source_system="card_payments",
                event_type="purchase",
                payload={"amount": 200},
            )
        )
        res = self.pipeline.process_event(
            _make_event(
                "t4b",
                customer_id="c4",
                source_system="loan_kyc",
                event_type="dependents_change",
                payload={"new_value": "new baby"},
            )
        )
        self.assertEqual(res["checkpoint"].inferred_state, "new_child_life_event")
        self.assertEqual(res["checkpoint"].action, "personalized_offer")


class TestScenariosEndToEnd(unittest.TestCase):
    def test_all_three_scenarios_replay_and_evaluate(self):
        dataset_root = Path("customer_360_dataset")
        if not dataset_root.is_dir():
            self.skipTest("Dataset directory not present")

        expected_counts = {
            "scenario_01": (491, 3),
            "scenario_02": (406, 2),
            "scenario_03": (471, 3),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, (exp_events, exp_gt) in expected_counts.items():
                scenario_dir = dataset_root / name
                engine = ReplayEngine(
                    str(scenario_dir / "history_seed.jsonl"),
                    str(scenario_dir / "live_stream.jsonl"),
                )
                engine.run()
                preds_path = Path(tmp) / name / "predictions.json"
                engine.export_results(str(preds_path))
                summary = Evaluator(
                    str(scenario_dir / "ground_truth.json"),
                    str(preds_path),
                    str(Path(tmp) / name / "artifacts"),
                ).evaluate(verbose=False)
                self.assertEqual(summary["prediction_count"], exp_events)
                self.assertEqual(summary["gt_count"], exp_gt)
                self.assertEqual(summary["matched_count"], exp_gt)


if __name__ == "__main__":
    unittest.main()
