"""CLI entry point for regime detection system."""

import argparse
import sys
from pathlib import Path

# Ensure src is in path
sys.path.insert(0, str(Path(__file__).parent.parent))


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Regime Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run the regime detection pipeline")
    run_parser.add_argument("--config", type=str, default="config/default.yaml",
                           help="Path to configuration file")
    run_parser.add_argument("--streaming", action="store_true",
                           help="Run in streaming mode")

    # Backtest command
    bt_parser = subparsers.add_parser("backtest", help="Run historical backtest")
    bt_parser.add_argument("--config", type=str, default="config/backtest.yaml",
                          help="Path to backtest configuration")
    bt_parser.add_argument("--start", type=str, default="2015-01-01",
                          help="Start date (YYYY-MM-DD)")
    bt_parser.add_argument("--end", type=str, default="2024-12-31",
                          help="End date (YYYY-MM-DD)")

    # Calibrate command
    cal_parser = subparsers.add_parser("calibrate", help="Calibrate model hyperparameters")
    cal_parser.add_argument("--model", type=str, default="hmm",
                           choices=["hmm", "kmeans", "threshold"],
                           help="Model to calibrate")

    args = parser.parse_args()

    if args.command == "run":
        from scripts.run_pipeline import main as run_main
        sys.argv = ["run_pipeline.py", "--config", args.config]
        if args.streaming:
            sys.argv.append("--streaming")
        run_main()

    elif args.command == "backtest":
        from scripts.backtest import main as bt_main
        sys.argv = ["backtest.py", "--start", args.start, "--end", args.end,
                   "--config", args.config]
        bt_main()

    elif args.command == "calibrate":
        from scripts.calibrate import main as cal_main
        sys.argv = ["calibrate.py", "--model", args.model]
        cal_main()

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
