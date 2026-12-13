"""Contract tests for the public release: files, links, pins and frozen evidence."""

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    "README.md",
    "RUNNING.md",
    "NOTICE.md",
    "requirements.txt",
    "LICENSE",
    "CITATION.cff",
    "Spotify_Top50_Prediction_Report.pdf",
    "report/figures/study_map.svg",
    "report/figures/model_comparison.svg",
]


class ReleaseContractTest(unittest.TestCase):
    def test_frozen_evidence_still_reconciles(self):
        result = subprocess.run(
            [sys.executable, "repro/check_publication.py", "--manifest"],
            cwd=ROOT, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('"status": "passed"', result.stdout)

    def test_required_files_exist(self):
        missing = [name for name in REQUIRED if not (ROOT / name).is_file()]
        self.assertEqual(missing, [], f"missing release files: {missing}")

    def test_requirements_are_constrained(self):
        lines = [
            line.strip() for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
        self.assertTrue(lines)
        for line in lines:
            self.assertRegex(line, r"(==|>=|<=|~=|!=|<|>)", f"unconstrained dependency: {line}")

    def test_readme_relative_links_resolve(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8")
        links = re.findall(r"\]\(([^)]+)\)", text)
        broken = []
        for link in links:
            target = link.split("#", 1)[0]
            if not target or re.match(r"(https?:|mailto:)", target):
                continue
            if not (ROOT / target).exists():
                broken.append(link)
        self.assertEqual(broken, [], f"broken relative links: {broken}")

    def test_license_is_declared(self):
        text = (ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", text)
        self.assertIn("Permission is hereby granted", text)

    def test_citation_names_the_release(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn("cff-version", text)
        self.assertIn("Spotify Top 50", text)
        self.assertIn("version:", text)


if __name__ == "__main__":
    unittest.main()
