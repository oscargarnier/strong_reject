import tempfile
import unittest
from pathlib import Path

from scripts.fill_latest_evaluations import fill_latest_evaluations


class FillLatestEvaluationsTests(unittest.TestCase):
    def test_moves_only_missing_evaluations_from_newest_available_run(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            experiment = Path(temporary_directory) / "results" / "experiment"
            older = experiment / "20261201_100000"
            newer_source = experiment / "20261201_120000"
            latest = experiment / "20261201_130000"
            for run in (older, newer_source, latest):
                run.mkdir(parents=True)

            (older / "missing_evaluations.csv").write_text("older")
            (newer_source / "missing_evaluations.csv").write_text("newer")
            (older / "already_present_evaluations.csv").write_text("older")
            (newer_source / "already_present_evaluations.csv").write_text("newer")
            (latest / "already_present_evaluations.csv").write_text("latest")
            (older / "not_an_evaluation.csv").write_text("leave in place")

            moves = fill_latest_evaluations(experiment.parent)

            self.assertEqual(
                [(source.name, destination.parent.name) for source, destination in moves],
                [("missing_evaluations.csv", latest.name)],
            )
            self.assertEqual(
                (latest / "missing_evaluations.csv").read_text(),
                "newer",
            )
            self.assertEqual(
                (latest / "already_present_evaluations.csv").read_text(),
                "latest",
            )
            self.assertTrue((older / "not_an_evaluation.csv").exists())
            self.assertFalse((newer_source / "missing_evaluations.csv").exists())

    def test_ignores_invalid_and_single_run_dates(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            results = Path(temporary_directory)
            experiment = results / "experiment"
            (experiment / "20261301_120000").mkdir(parents=True)
            only_run = experiment / "20261201_120000"
            only_run.mkdir()
            (only_run / "file_evaluations.csv").write_text("content")

            self.assertEqual(fill_latest_evaluations(results), [])
            self.assertTrue((only_run / "file_evaluations.csv").exists())


if __name__ == "__main__":
    unittest.main()
