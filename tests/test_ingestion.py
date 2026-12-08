"""Unit tests for Stage 1 structure-aware ingestion pipeline."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.ingestion import ingest_directory, write_chunks_jsonl

REQUIRED_METADATA_FIELDS = {
    "chunk_id",
    "doc_id",
    "section_header",
    "effective_date",
    "authority_level",
    "content",
    "chunk_type",
}


class IngestionPipelineTests(unittest.TestCase):
    def test_markdown_preserves_table_and_attaches_metadata(self) -> None:
        md_content = """---
doc_id: SOP-TEST-01
title: Test Dosing SOP
effective_date: 2024-05-10
authority_level: internal_sop
---
# Renal Dosing Protocol

## Overview
Adjust dosage based on creatinine clearance before administration.

## Dosing Table
| CrCl (mL/min) | Dose | Frequency |
| --- | --- | --- |
| >= 60 | 500 mg | q12h |
| 30 - 59 | 250 mg | q12h |
| < 30 | 250 mg | q24h |
"""
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            raw_dir.mkdir()
            (raw_dir / "dosing.md").write_text(md_content, encoding="utf-8")

            chunks, file_count = ingest_directory(raw_dir, max_chars=200, overlap_chars=30)
            self.assertEqual(file_count, 1)
            self.assertGreaterEqual(len(chunks), 2)

            for ch in chunks:
                self.assertTrue(REQUIRED_METADATA_FIELDS.issubset(ch.keys()))
                self.assertEqual(ch["doc_id"], "SOP-TEST-01")
                self.assertEqual(ch["effective_date"], "2024-05-10")
                self.assertEqual(ch["authority_level"], "internal_sop")

            table_chunks = [c for c in chunks if c["chunk_type"] == "table"]
            self.assertEqual(len(table_chunks), 1)
            self.assertEqual(table_chunks[0]["section_header"], "Dosing Table")
            self.assertIn("| CrCl (mL/min) | Dose | Frequency |", table_chunks[0]["content"])
            self.assertIn("| < 30 | 250 mg | q24h |", table_chunks[0]["content"])

    def test_html_table_converted_to_markdown(self) -> None:
        html_content = """<!doctype html>
<html>
<head>
  <meta name="doc_id" content="FDA-ADV-2025">
  <meta name="effective_date" content="2025-01-15">
  <meta name="authority_level" content="regulatory">
</head>
<body>
  <h1>Safety Bulletin</h1>
  <h2>Contraindications</h2>
  <p>Review interactions prior to dispensing.</p>
  <table>
    <tr><th>Drug</th><th>Interaction</th><th>Action</th></tr>
    <tr><td>DrugA</td><td>QT prolongation</td><td>Avoid combination</td></tr>
    <tr><td>DrugB</td><td>Bleeding risk</td><td>Monitor INR</td></tr>
  </table>
</body>
</html>
"""
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            raw_dir.mkdir()
            (raw_dir / "advisory.html").write_text(html_content, encoding="utf-8")

            chunks, file_count = ingest_directory(raw_dir)
            self.assertEqual(file_count, 1)
            table_chunks = [c for c in chunks if c["chunk_type"] == "table"]
            self.assertEqual(len(table_chunks), 1)
            tbl = table_chunks[0]
            self.assertEqual(tbl["doc_id"], "FDA-ADV-2025")
            self.assertEqual(tbl["section_header"], "Contraindications")
            self.assertEqual(tbl["effective_date"], "2025-01-15")
            self.assertEqual(tbl["authority_level"], "regulatory")
            self.assertIn("| Drug | Interaction | Action |", tbl["content"])
            self.assertIn("| --- | --- | --- |", tbl["content"])
            self.assertIn("| DrugA | QT prolongation | Avoid combination |", tbl["content"])

    def test_long_prose_splits_with_overlap_and_writes_jsonl(self) -> None:
        para = "Clinical monitoring requires documented baseline labs and follow-up review. " * 12
        md_content = f"""---
doc_id: GUIDE-009
effective_date: 2023-08-01
authority_level: clinical_guideline
---
## Monitoring
{para}
"""
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            out_file = Path(tmp) / "processed" / "chunks.jsonl"
            raw_dir.mkdir()
            (raw_dir / "guide.md").write_text(md_content, encoding="utf-8")

            chunks, _ = ingest_directory(raw_dir, max_chars=250, overlap_chars=40)
            self.assertGreater(len(chunks), 1)
            write_chunks_jsonl(chunks, out_file)

            lines = out_file.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), len(chunks))
            parsed = [json.loads(line) for line in lines]
            self.assertTrue(all(p["section_header"] == "Monitoring" for p in parsed))

    def test_empty_raw_directory_returns_zero_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            raw_dir.mkdir()
            chunks, file_count = ingest_directory(raw_dir)
            self.assertEqual(file_count, 0)
            self.assertEqual(chunks, [])


if __name__ == "__main__":
    unittest.main()
