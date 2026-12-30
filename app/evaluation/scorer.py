import csv
import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

from sklearn.metrics import accuracy_score, classification_report, f1_score


def parse_iso(ts: str) -> datetime:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC datetime (Python 3.9+ safe)."""
    normalized = ts.strip()
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class Evaluator:
    """Temporal checkpoint evaluator aligning predictions where pred_time <= gt_time."""

    def __init__(
        self,
        ground_truth_path: str,
        predictions_path: str,
        artifacts_dir: str = "outputs/artifacts",
    ):
        self.ground_truth_path = ground_truth_path
        self.predictions_path = predictions_path
        self.artifacts_dir = artifacts_dir
        os.makedirs(self.artifacts_dir, exist_ok=True)

    @staticmethod
    def load_json(path: str) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def evaluate(self, verbose: bool = True) -> Dict[str, Any]:
        gt_data = self.load_json(self.ground_truth_path)
        raw_preds = self.load_json(self.predictions_path)

        gt_checkpoints = sorted(
            gt_data.get("checkpoints", []),
            key=lambda item: parse_iso(item["as_of_time"]),
        )
        preds_data = sorted(raw_preds, key=lambda item: parse_iso(item["as_of_time"]))
        pred_times = [parse_iso(item["as_of_time"]) for item in preds_data]

        # Write trajectory predictions
        trajectory_path = os.path.join(self.artifacts_dir, "trajectory_predictions.jsonl")
        with open(trajectory_path, "w", encoding="utf-8") as f:
            for pred in preds_data:
                f.write(json.dumps(pred) + "\n")

        matches: List[Dict[str, Any]] = []
        matched_indices = set()
        unmatched_gt: List[Dict[str, Any]] = []

        for gt in gt_checkpoints:
            gt_time = parse_iso(gt["as_of_time"])
            best_idx = None
            for idx, pred_time in enumerate(pred_times):
                if pred_time <= gt_time:
                    best_idx = idx
                else:
                    break
            if best_idx is not None:
                matched_indices.add(best_idx)
                matches.append({"gt": gt, "pred": preds_data[best_idx]})
            else:
                unmatched_gt.append(gt)

        unmatched_preds = [
            pred for idx, pred in enumerate(preds_data) if idx not in matched_indices
        ]

        if len(matches) + len(unmatched_gt) != len(gt_checkpoints):
            raise ValueError(
                "Every ground-truth row must be either matched or explicitly unmatched."
            )
        for match in matches:
            if parse_iso(match["pred"]["as_of_time"]) > parse_iso(match["gt"]["as_of_time"]):
                raise ValueError("Matched prediction timestamp must be <= ground-truth timestamp.")

        csv_rows = [
            [
                "gt_as_of_time",
                "pred_as_of_time",
                "gt_inferred_state",
                "pred_inferred_state",
                "gt_action",
                "pred_action",
                "gt_hitl",
                "pred_hitl",
            ]
        ]
        checkpoint_preds: List[Dict[str, Any]] = []

        if verbose:
            print(f"Number of ground truth rows: {len(gt_checkpoints)}")
            print(f"Number of prediction rows (internal trajectory): {len(preds_data)}")
            print(f"Number of matched checkpoints: {len(matches)}")
            print(f"Unmatched ground-truth rows: {len(unmatched_gt)}")
            print(f"Unmatched prediction rows: {len(unmatched_preds)}")
            print("\n--- MATCHED CHECKPOINT TABLE ---")
            print(
                f"{'GT Time':<22} | {'Pred Time':<26} | {'GT State':<24} | "
                f"{'Pred State':<24} | {'GT Action':<30} | {'Pred Action'}"
            )

        for match in matches:
            gt = match["gt"]
            pr = match["pred"]
            if verbose:
                print(
                    f"{gt['as_of_time']:<22} | {pr['as_of_time']:<26} | "
                    f"{gt['expected_inferred_state']:<24} | {pr['inferred_state']:<24} | "
                    f"{gt['expected_action']:<30} | {pr['action']}"
                )
            csv_rows.append(
                [
                    gt["as_of_time"],
                    pr["as_of_time"],
                    gt["expected_inferred_state"],
                    pr["inferred_state"],
                    gt["expected_action"],
                    pr["action"],
                    gt.get("expected_hitl_status", ""),
                    pr["hitl_status"],
                ]
            )
            checkpoint_preds.append(pr)

        matches_csv_path = os.path.join(self.artifacts_dir, "evaluation_matches.csv")
        with open(matches_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(csv_rows)

        checkpoint_preds_path = os.path.join(self.artifacts_dir, "checkpoint_predictions.json")
        with open(checkpoint_preds_path, "w", encoding="utf-8") as f:
            json.dump(checkpoint_preds, f, indent=2)

        summary: Dict[str, Any] = {
            "gt_count": len(gt_checkpoints),
            "prediction_count": len(preds_data),
            "matched_count": len(matches),
            "unmatched_gt_count": len(unmatched_gt),
            "unmatched_pred_count": len(unmatched_preds),
            "state_accuracy": None,
            "state_macro_f1": None,
            "action_accuracy": None,
            "action_macro_f1": None,
        }

        if not matches:
            if verbose:
                print("No matches found to evaluate.")
            return summary

        y_true_state = [m["gt"]["expected_inferred_state"] for m in matches]
        y_pred_state = [m["pred"]["inferred_state"] for m in matches]
        y_true_action = [m["gt"]["expected_action"] for m in matches]
        y_pred_action = [m["pred"]["action"] for m in matches]

        summary["state_accuracy"] = float(accuracy_score(y_true_state, y_pred_state))
        summary["state_macro_f1"] = float(
            f1_score(y_true_state, y_pred_state, average="macro", zero_division=0)
        )
        summary["action_accuracy"] = float(accuracy_score(y_true_action, y_pred_action))
        summary["action_macro_f1"] = float(
            f1_score(y_true_action, y_pred_action, average="macro", zero_division=0)
        )

        if verbose:
            print("\n--- METRICS ---")
            print(f"State Accuracy: {summary['state_accuracy']:.4f}")
            print(f"State Macro F1: {summary['state_macro_f1']:.4f}")
            print("\nState Classification Report:")
            print(classification_report(y_true_state, y_pred_state, zero_division=0))
            print(f"Action Accuracy: {summary['action_accuracy']:.4f}")
            print(f"Action Macro F1: {summary['action_macro_f1']:.4f}")
            print(
                "\nMetrics note: log loss, Brier score, and calibration require "
                "probabilistic outputs which are not yet produced by the mock LLM."
            )

        return summary
