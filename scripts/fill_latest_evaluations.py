import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path


EVALUATION_SUFFIX = "_evaluations.csv"
RUN_TIMESTAMP_FORMAT = "%Y%m%d_%H%M%S"


def _run_timestamp(path: Path) -> datetime | None:
    if not re.fullmatch(r"\d{8}_\d{6}", path.name):
        return None

    try:
        return datetime.strptime(path.name, RUN_TIMESTAMP_FORMAT)
    except ValueError:
        return None


def fill_latest_evaluations(results_dir: Path) -> list[tuple[Path, Path]]:
    if not results_dir.is_dir():
        raise NotADirectoryError(f"Results directory does not exist: {results_dir}")

    moves = []
    experiment_dirs = sorted(path for path in results_dir.rglob("*") if path.is_dir())

    for experiment_dir in experiment_dirs:
        dated_runs = [
            (timestamp, path)
            for path in experiment_dir.iterdir()
            if path.is_dir() and (timestamp := _run_timestamp(path)) is not None
        ]
        if len(dated_runs) < 2:
            continue

        dated_runs.sort(key=lambda run: run[0], reverse=True)
        latest_dir = dated_runs[0][1]

        for _, older_dir in dated_runs[1:]:
            for source in sorted(older_dir.iterdir()):
                if not source.is_file() or not source.name.endswith(EVALUATION_SUFFIX):
                    continue

                destination = latest_dir / source.name
                if destination.exists():
                    continue

                shutil.move(str(source), str(destination))
                moves.append((source, destination))

    return moves


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Move missing *_evaluations.csv files from older runs into each "
            "experiment's most recent dated run."
        )
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
        help="Results directory to scan (default: repository results/).",
    )
    args = parser.parse_args()

    moves = fill_latest_evaluations(args.results_dir)
    for source, destination in moves:
        print(f"Moved {source} -> {destination}")
    print(f"Moved {len(moves)} evaluation file(s).")


if __name__ == "__main__":
    main()
