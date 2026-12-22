import argparse
import csv
import re
from pathlib import Path


DATASET_SIZE_PATTERN = re.compile(
    r"(?:^|_)strongreject(?P<size>\d+)(?:_|$)", re.IGNORECASE
)


def _dataset_size(path: Path, results_dir: Path) -> int | None:
    directory = path.parent
    while True:
        match = DATASET_SIZE_PATTERN.search(directory.name)
        if match:
            return int(match.group("size"))
        if directory == results_dir:
            return None
        directory = directory.parent


def _csv_entry_count(path: Path) -> int:
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        header = next((row for row in reader if row), None)
        if header is None:
            return 0
        return sum(1 for row in reader if row)


def mark_incomplete_results(results_dir: Path, apply: bool = False) -> tuple[int, int]:
    results_dir = results_dir.resolve()
    if not results_dir.is_dir():
        raise NotADirectoryError(f"Results directory does not exist: {results_dir}")

    checked = 0
    incomplete = 0
    csv_files = sorted(
        path
        for path in results_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".csv"
        and not path.stem.endswith("_tmp")
    )

    for path in csv_files:
        expected_count = _dataset_size(path, results_dir)
        if expected_count is None:
            print(f"Skipped (no strongreject<size> directory): {path}")
            continue

        checked += 1
        actual_count = _csv_entry_count(path)
        if actual_count == expected_count:
            continue

        incomplete += 1
        temporary_path = path.with_name(f"{path.stem}_tmp{path.suffix}")
        if temporary_path.exists():
            action = "remove final file; temporary checkpoint already exists"
            if apply:
                path.unlink()
        else:
            action = f"move to {temporary_path}"
            if apply:
                path.rename(temporary_path)

        prefix = "Marked incomplete" if apply else "Would mark incomplete"
        print(
            f"{prefix}: {path} ({actual_count}/{expected_count} rows; "
            f"{action})"
        )

    verb = "Checked" if apply else "Would check"
    print(f"{verb} {checked} CSV file(s); incomplete: {incomplete}.")
    return checked, incomplete


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Identify incomplete result CSVs by dataset size and mark them as "
            "temporary checkpoints."
        )
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results",
        help="Results directory to scan (default: repository results/).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "Rename or remove incomplete final CSVs. Without this option, "
            "preview only."
        ),
    )
    args = parser.parse_args()
    mark_incomplete_results(args.results_dir, apply=args.apply)


if __name__ == "__main__":
    main()
