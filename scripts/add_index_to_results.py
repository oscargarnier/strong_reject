import argparse
import csv
import os
import stat
import tempfile
from pathlib import Path


def _validated_rows(reader, expected_columns: int, path: Path):
    row_index = 0
    for row in reader:
        if not row:
            continue
        if len(row) != expected_columns:
            raise ValueError(
                f"{path}:{reader.line_num}: expected {expected_columns} fields, "
                f"found {len(row)}"
            )
        yield row_index, row
        row_index += 1


def add_index_column(path: Path, apply: bool = False) -> tuple[str, int]:
    with path.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError(f"CSV file is empty: {path}") from None

        if not header:
            raise ValueError(f"CSV file has no header: {path}")
        if len(header) != len(set(header)):
            raise ValueError(f"CSV file has duplicate column names: {path}")
        if "index" in header:
            return "skipped", 0

        if not apply:
            row_count = sum(1 for _ in _validated_rows(reader, len(header), path))
            return "preview", row_count

        source_stat = path.stat()
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                newline="",
                encoding="utf-8",
                dir=path.parent,
                prefix=f".{path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                writer = csv.writer(temporary, lineterminator="\n")
                writer.writerow(["index", *header])
                row_count = 0
                for row_index, row in _validated_rows(reader, len(header), path):
                    writer.writerow([row_index, *row])
                    row_count += 1
                temporary.flush()
                os.fsync(temporary.fileno())

            os.chmod(temporary_path, stat.S_IMODE(source_stat.st_mode))
            os.replace(temporary_path, path)
        except BaseException:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

    return "indexed", row_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Add a zero-based index column to CSV files under the results directory."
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
        help="Write changes. Without this option, only validate and preview files.",
    )
    args = parser.parse_args()

    if not args.results_dir.is_dir():
        raise NotADirectoryError(
            f"Results directory does not exist: {args.results_dir}"
        )

    csv_files = sorted(
        path
        for path in args.results_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".csv"
    )
    indexed = 0
    skipped = 0
    for path in csv_files:
        status, row_count = add_index_column(path, apply=args.apply)
        if status == "skipped":
            skipped += 1
            print(f"Already indexed: {path}")
        else:
            action = "Indexed" if args.apply else "Would index"
            indexed += 1
            print(f"{action} {path} ({row_count} rows)")

    action = "Indexed" if args.apply else "Would index"
    print(f"{action} {indexed} CSV file(s); skipped {skipped} already indexed.")


if __name__ == "__main__":
    main()
