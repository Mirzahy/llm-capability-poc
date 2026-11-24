"""CLI for independent, reproducible pipeline phases."""
from __future__ import annotations
import argparse
import traceback
from .data import RESULTS, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download", "inspect", "preprocess", "train-classical", "train-distilbert", "evaluate", "route", "report", "run"])
    parser.add_argument("--skip-neural", action="store_true", help="Explicitly omit neural training in run; report records absent artifacts")
    args = parser.parse_args()
    from .data import download, inspect
    commands = {"download": download, "inspect": inspect}
    if args.command not in commands:
        from .prepare import prepare
        from .experiments import train_classical, evaluate, simulate
        from .report import report
        commands.update({"preprocess": prepare, "train-classical": train_classical, "evaluate": evaluate, "route": simulate, "report": report})
    if args.command == "train-distilbert" or (args.command == "run" and not args.skip_neural):
        from .neural import train_neural
        commands["train-distilbert"] = train_neural
    try:
        if args.command == "run":
            for name in ["train-classical"] + ([] if args.skip_neural else ["train-distilbert"]) + ["evaluate", "route", "report"]:
                commands[name]()
        else:
            commands[args.command]()
    except Exception:
        save_json(RESULTS / f"failure_{args.command}.json", {"command": args.command, "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
