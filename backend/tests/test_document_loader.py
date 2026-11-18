"""Tests for historical incident loading and document conversion."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.documents import Document

from app.rag.document_loader import (
    DocumentLoaderError,
    EmptyDatasetError,
    InvalidIncidentRecordError,
    HistoricalIncidentLoader,
    MissingRequiredColumnsError,
    UnsupportedFileFormatError,
)
from app.rag.document_schema import IncidentDocument


def incident_record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "incident_id": "INC-TEST-001",
        "company": "Example Corp",
        "date": "2026-01-02",
        "title": "API latency",
        "severity": "MEDIUM",
        "service_stack": ["API", "PostgreSQL"],
        "categories": ["LATENCY"],
        "symptom_logs": "Requests timed out.",
        "root_cause_analysis": "A database connection pool was exhausted.",
        "breaking_config_code": None,
        "remediation_patch": "Increased the connection pool size.",
        "prevention_checklist": ["Monitor pool utilization."],
        "source_url": "https://example.test/incident/1",
        "metadata": {"status": "resolved", "sequence": 4},
    }
    record.update(overrides)
    return record


class HistoricalIncidentLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.root = Path(self.temporary_directory.name)

    def write_csv(
        self, name: str, records: list[dict[str, Any]]
    ) -> Path:
        path = self.root / name
        columns = list(records[0]) if records else ["incident_id", "title"]
        with path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
        return path

    def test_loads_csv_records(self) -> None:
        path = self.write_csv("incidents.csv", [incident_record()])
        loader = HistoricalIncidentLoader(path)

        records = loader.load()

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["incident_id"], "INC-TEST-001")
        self.assertEqual(loader.get_loading_summary()["loading_status"], "SUCCESS")

    def test_normalizes_serialized_csv_lists_and_dictionaries(self) -> None:
        record = incident_record(
            service_stack="['Actions' 'GitHub Actions' 'Git' 'REST API']",
            categories="['QUEUE_DELAY' 'PIPELINE_EXECUTION_FAILURE']",
            prevention_checklist=(
                "['Validate health checks'\n 'Monitor dependency errors']"
            ),
            metadata="{'status': 'resolved', 'region': {'name': 'west'}}",
        )
        path = self.write_csv("serialized.csv", [record])
        loader = HistoricalIncidentLoader(path)

        loaded = loader.load()
        document = loader.convert_to_documents(loaded)[0]

        self.assertEqual(
            loaded[0]["service_stack"],
            ["Actions", "GitHub Actions", "Git", "REST API"],
        )
        self.assertEqual(
            loaded[0]["categories"],
            ["QUEUE_DELAY", "PIPELINE_EXECUTION_FAILURE"],
        )
        self.assertEqual(
            loaded[0]["prevention_checklist"],
            ["Validate health checks", "Monitor dependency errors"],
        )
        self.assertEqual(
            json.loads(document.metadata["source_metadata"]),
            {"region": {"name": "west"}, "status": "resolved"},
        )
        self.assertIn(
            'Service Stack:\n["Actions", "GitHub Actions", "Git", "REST API"]',
            document.page_content,
        )

    def test_loads_jsonl_records(self) -> None:
        path = self.root / "incidents.jsonl"
        path.write_text(
            json.dumps(incident_record()) + "\n", encoding="utf-8"
        )
        loader = HistoricalIncidentLoader(path)

        records = loader.load()

        self.assertEqual(records[0]["incident_id"], "INC-TEST-001")
        self.assertEqual(records[0]["service_stack"], ["API", "PostgreSQL"])

    def test_loads_parquet_records(self) -> None:
        path = self.root / "incidents.parquet"
        pd.DataFrame([incident_record()]).to_parquet(path, index=False)
        loader = HistoricalIncidentLoader(path)

        records = loader.load()

        self.assertEqual(records[0]["incident_id"], "INC-TEST-001")
        self.assertEqual(records[0]["service_stack"], ["API", "PostgreSQL"])

    def test_converts_records_to_standard_documents(self) -> None:
        path = self.root / "incidents.csv"
        loader = HistoricalIncidentLoader(path)

        document = loader.convert_to_documents([incident_record()])[0]

        self.assertIsInstance(document, Document)
        self.assertEqual(document.id, "INC-TEST-001")
        self.assertEqual(document.metadata["document_id"], "INC-TEST-001")
        self.assertIn("Incident ID: INC-TEST-001", document.page_content)
        self.assertIn("Incident Title:\nAPI latency", document.page_content)
        self.assertIn(
            "Root Cause Analysis:\nA database connection pool was exhausted.",
            document.page_content,
        )
        self.assertIn(
            "Remediation:\nIncreased the connection pool size.",
            document.page_content,
        )
        self.assertTrue(document.page_content.strip())

    def test_legacy_schema_export_aliases_langchain_document(self) -> None:
        self.assertIs(IncidentDocument, Document)

    def test_preserves_metadata_using_supported_scalar_values(self) -> None:
        loader = HistoricalIncidentLoader(self.root / "incidents.csv")

        document = loader.convert_to_documents([incident_record()])[0]

        self.assertEqual(document.metadata["incident_id"], "INC-TEST-001")
        self.assertEqual(document.metadata["source_file"], "incidents.csv")
        self.assertEqual(document.metadata["source_format"], "CSV")
        self.assertEqual(
            document.metadata["source_url"], "https://example.test/incident/1"
        )
        self.assertEqual(
            json.loads(document.metadata["service_stack"]), ["API", "PostgreSQL"]
        )
        self.assertEqual(
            json.loads(document.metadata["source_metadata"]),
            {"sequence": 4, "status": "resolved"},
        )
        self.assertTrue(document.metadata["has_root_cause"])
        self.assertTrue(document.metadata["has_remediation"])
        self.assertTrue(
            all(
                isinstance(value, (str, int, float, bool))
                for value in document.metadata.values()
            )
        )

    def test_missing_root_cause_is_explicit_and_counted(self) -> None:
        path = self.write_csv(
            "incidents.csv",
            [incident_record(root_cause_analysis=None)],
        )
        loader = HistoricalIncidentLoader(path)
        records = loader.load()

        document = loader.convert_to_documents(records)[0]
        summary = loader.get_loading_summary()

        self.assertIn(
            "A confirmed root cause was not provided.", document.page_content
        )
        self.assertFalse(document.metadata["has_root_cause"])
        self.assertEqual(summary["records_without_root_cause"], 1)
        self.assertEqual(summary["missing_root_cause_count"], 1)

    def test_missing_remediation_is_explicit_and_counted(self) -> None:
        path = self.write_csv(
            "incidents.csv",
            [incident_record(remediation_patch="")],
        )
        loader = HistoricalIncidentLoader(path)
        records = loader.load()

        document = loader.convert_to_documents(records)[0]
        summary = loader.get_loading_summary()

        self.assertIn("Remediation:\nNot provided.", document.page_content)
        self.assertFalse(document.metadata["has_remediation"])
        self.assertEqual(summary["missing_remediation_count"], 1)

    def test_invalid_records_are_counted_and_skipped(self) -> None:
        path = self.write_csv(
            "incidents.csv",
            [
                incident_record(),
                incident_record(
                    incident_id="",
                    title="",
                    symptom_logs=None,
                    root_cause_analysis=None,
                ),
            ],
        )
        loader = HistoricalIncidentLoader(path)

        records = loader.load()

        self.assertEqual(len(records), 1)
        self.assertEqual(loader.get_loading_summary()["invalid_records"], 1)
        self.assertEqual(loader.get_loading_summary()["loading_status"], "PARTIAL")

    def test_duplicate_ids_keep_first_record_and_count_duplicates(self) -> None:
        path = self.write_csv(
            "incidents.csv",
            [
                incident_record(),
                incident_record(title="Different description, same ID"),
            ],
        )
        loader = HistoricalIncidentLoader(path)

        records = loader.load()

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["title"], "API latency")
        self.assertEqual(loader.get_loading_summary()["duplicate_records"], 1)

    def test_document_id_is_stable_across_conversions(self) -> None:
        record = incident_record()
        first = HistoricalIncidentLoader(
            self.root / "first.csv"
        ).convert_to_documents([record])[0]
        second = HistoricalIncidentLoader(
            self.root / "second.csv"
        ).convert_to_documents([record])[0]

        self.assertEqual(first.id, second.id)
        self.assertEqual(first.metadata["document_id"], second.metadata["document_id"])

    def test_conversion_rejects_invalid_record(self) -> None:
        loader = HistoricalIncidentLoader(self.root / "incidents.csv")

        with self.assertRaises(InvalidIncidentRecordError):
            loader.convert_to_documents(
                [incident_record(incident_id="", title="", symptom_logs="")]
            )

    def test_document_metadata_contains_no_nested_values(self) -> None:
        loader = HistoricalIncidentLoader(self.root / "incidents.csv")
        document = loader.convert_to_documents([incident_record()])[0]

        self.assertTrue(
            all(
                isinstance(value, (str, int, float, bool))
                for value in document.metadata.values()
            )
        )

    def test_invalid_jsonl_line_is_counted(self) -> None:
        path = self.root / "incidents.jsonl"
        path.write_text(
            json.dumps(incident_record()) + "\n{not valid json}\n",
            encoding="utf-8",
        )
        loader = HistoricalIncidentLoader(path)

        records = loader.load()

        self.assertEqual(len(records), 1)
        self.assertEqual(loader.get_loading_summary()["total_records_detected"], 2)
        self.assertEqual(loader.get_loading_summary()["invalid_records"], 1)

    def test_empty_dataset_raises_and_marks_failure(self) -> None:
        path = self.write_csv("empty.csv", [])
        loader = HistoricalIncidentLoader(path)

        with self.assertRaises(EmptyDatasetError):
            loader.load()

        self.assertEqual(loader.get_loading_summary()["loading_status"], "FAILED")

    def test_zero_byte_csv_is_an_empty_dataset(self) -> None:
        path = self.root / "zero-byte.csv"
        path.touch()
        loader = HistoricalIncidentLoader(path)

        with self.assertRaises(EmptyDatasetError):
            loader.load()

        self.assertEqual(loader.get_loading_summary()["loading_status"], "FAILED")

    def test_missing_required_columns_raises(self) -> None:
        path = self.root / "missing-columns.csv"
        pd.DataFrame([{"title": "API latency"}]).to_csv(path, index=False)
        loader = HistoricalIncidentLoader(path)

        with self.assertRaises(MissingRequiredColumnsError):
            loader.load()

    def test_malformed_csv_fails_explicitly(self) -> None:
        path = self.root / "malformed.csv"
        path.write_text("incident_id,title\nINC-1,API failure,extra\n", encoding="utf-8")
        loader = HistoricalIncidentLoader(path)

        with self.assertRaises(DocumentLoaderError):
            loader.load()

        self.assertEqual(loader.get_loading_summary()["loading_status"], "FAILED")

    def test_unreadable_parquet_fails_explicitly(self) -> None:
        path = self.root / "invalid.parquet"
        path.write_bytes(b"not a parquet file")
        loader = HistoricalIncidentLoader(path)

        with self.assertRaises(DocumentLoaderError):
            loader.load()

        self.assertEqual(loader.get_loading_summary()["loading_status"], "FAILED")

    def test_unsupported_extension_raises(self) -> None:
        loader = HistoricalIncidentLoader(self.root / "incidents.txt")

        with self.assertRaises(UnsupportedFileFormatError):
            loader.load()

    def test_missing_file_raises(self) -> None:
        loader = HistoricalIncidentLoader(self.root / "missing.csv")

        with self.assertRaises(FileNotFoundError):
            loader.load()


if __name__ == "__main__":
    unittest.main()
