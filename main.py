import argparse
from pathlib import Path

from app.evaluation.scorer import Evaluator
from app.replay.engine import ReplayEngine


def main():
    parser = argparse.ArgumentParser(description="Customer 360 Event Agent CLI")
    parser.add_argument("--scenario", type=str, required=True, help="Path to scenario directory")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to write predictions, traces, and evaluation artifacts",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run temporal checkpoint evaluation after replay",
    )

    args = parser.parse_args()

    scenario_dir = Path(args.scenario)
    if not scenario_dir.is_dir():
        parser.error(f"Scenario directory does not exist: {scenario_dir}")

    history_path = scenario_dir / "history_seed.jsonl"
    live_path = scenario_dir / "live_stream.jsonl"
    gt_path = scenario_dir / "ground_truth.json"

    for required in (history_path, live_path):
        if not required.is_file():
            parser.error(f"Missing required scenario file: {required}")

    output_dir = Path(args.output_dir) / scenario_dir.name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_preds = output_dir / "predictions.json"
    output_traces = output_dir / "traces.json"

    print(f"Loading scenario from {scenario_dir}...")
    engine = ReplayEngine(str(history_path), str(live_path))

    print("Running replay engine...")
    engine.run()

    engine.export_results(str(output_preds))
    engine.export_traces(str(output_traces))
    print(f"Results exported to {output_preds} and {output_traces}")

    if args.evaluate:
        if not gt_path.is_file():
            parser.error(f"Missing ground truth file for evaluation: {gt_path}")
        print("Running evaluation...")
        evaluator = Evaluator(
            str(gt_path),
            str(output_preds),
            artifacts_dir=str(output_dir / "artifacts"),
        )
        evaluator.evaluate()


if __name__ == "__main__":
    main()
