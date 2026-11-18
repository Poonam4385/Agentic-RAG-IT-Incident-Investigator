"""Load historical incident records as standardized documents."""

from __future__ import annotations

import ast
import csv
import json
import logging
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

DEFAULT_SOURCE_RELATIVE_PATH = Path(
    "data", "historical_incidents", "raw", "incidentdb.csv"
)
REQUIRED_COLUMNS = frozenset({"incident_id"})
DESCRIPTION_COLUMNS = ("title", "symptom_logs", "root_cause_analysis")
CONTENT_FIELDS = (
    ("company", "Company"),
    ("date", "Date"),
    ("title", "Incident Title"),
    ("severity", "Severity"),
    ("service_stack", "Service Stack"),
    ("categories", "Categories"),
    ("symptom_logs", "Symptoms and Logs"),
    ("root_cause_analysis", "Root Cause Analysis"),
    ("breaking_config_code", "Breaking Configuration"),
    ("remediation_patch", "Remediation"),
    ("prevention_checklist", "Prevention Checklist"),
    ("source_url", "Source"),
)


class DocumentLoaderError(Exception):
    """Base exception for historical incident loading failures."""


class UnsupportedFileFormatError(DocumentLoaderError):
    """Raised when the source file extension is not supported."""


class EmptyDatasetError(DocumentLoaderError):
    """Raised when a source contains no records."""


class MissingRequiredColumnsError(DocumentLoaderError):
    """Raised when a tabular source lacks required incident fields."""


class InvalidIncidentRecordError(DocumentLoaderError):
    """Raised when a record cannot be converted into a valid document."""


class HistoricalIncidentLoader:
    """Load one selected CSV, JSONL, or Parquet incident dataset.

    Relative source paths are resolved from the backend directory, independent
    of the current working directory. HISTORICAL_INCIDENTS_PATH can override
    the default CSV path.
    """

    SUPPORTED_FORMATS = {
        ".csv": "CSV",
        ".jsonl": "JSONL",
        ".parquet": "PARQUET",
    }

    def __init__(self, source_path: str | Path | None = None) -> None:
        backend_root = Path(__file__).resolve().parents[2]
        configured_path = source_path or os.environ.get(
            "HISTORICAL_INCIDENTS_PATH"
        )
        if configured_path is None:
            configured_path = DEFAULT_SOURCE_RELATIVE_PATH

        path = Path(configured_path).expanduser()
        self.source_path = (
            path.resolve() if path.is_absolute() else (backend_root / path).resolve()
        )
        self.source_format = self.SUPPORTED_FORMATS.get(
            self.source_path.suffix.lower(), "UNKNOWN"
        )
        self._summary: dict[str, Any] = self._empty_summary()

    def load(self) -> list[dict[str, Any]]:
        """Read, validate, and deduplicate incident records from the source."""
        self._summary = self._empty_summary()
        if self.source_format == "UNKNOWN":
            error = UnsupportedFileFormatError(
                f"Unsupported incident dataset format: "
                f"{self.source_path.suffix or '<no extension>'}"
            )
            self._fail(error)
            raise error

        if not self.source_path.is_file():
            error = FileNotFoundError(
                f"Historical incident dataset not found: {self.source_path}"
            )
            self._fail(error)
            raise error

        try:
            records, total_records, invalid_records = self._read_records()
            self._summary["total_records_detected"] = total_records
            self._summary["invalid_records"] = invalid_records
            if total_records == 0:
                raise EmptyDatasetError(
                    f"Historical incident dataset is empty: {self.source_path}"
                )

            columns = {
                str(key)
                for record in records
                if isinstance(record, Mapping)
                for key in record
            }
            mapping_records = [
                record for record in records if isinstance(record, Mapping)
            ]
            if mapping_records and (
                not REQUIRED_COLUMNS.issubset(columns)
                or not any(column in columns for column in DESCRIPTION_COLUMNS)
            ):
                missing = sorted(REQUIRED_COLUMNS.difference(columns))
                if not any(column in columns for column in DESCRIPTION_COLUMNS):
                    missing.append("one of " + ", ".join(DESCRIPTION_COLUMNS))
                raise MissingRequiredColumnsError(
                    "Historical incident dataset is missing required columns: "
                    + ", ".join(missing)
                )

            valid_records: list[dict[str, Any]] = []
            seen_incident_ids: set[str] = set()
            for record_number, record in enumerate(records, start=1):
                if not isinstance(record, Mapping):
                    self._record_invalid(
                        f"Record {record_number} is not a JSON object or table row"
                    )
                    continue

                normalized = {
                    str(key): self._normalize_value(value)
                    for key, value in record.items()
                }
                if not self.validate_record(normalized):
                    self._record_invalid(
                        f"Record {record_number} has no incident ID or "
                        "meaningful description"
                    )
                    continue

                incident_id = self._field_text(normalized.get("incident_id"))
                if incident_id in seen_incident_ids:
                    self._summary["duplicate_records"] += 1
                    logger.warning(
                        "Skipping duplicate incident ID %s in %s",
                        incident_id,
                        self.source_path.name,
                    )
                    continue

                seen_incident_ids.add(incident_id)
                valid_records.append(normalized)

            self._summary["successfully_loaded"] = len(valid_records)
            self._update_content_counts(valid_records)
            self._update_loading_status()
            logger.info(
                "Loaded %d of %d incident records from %s",
                len(valid_records),
                total_records,
                self.source_path.name,
            )
            return valid_records
        except DocumentLoaderError as error:
            self._fail(error)
            raise
        except Exception as error:
            self._fail(error)
            raise DocumentLoaderError(
                f"Unable to read historical incident dataset "
                f"{self.source_path.name}: {error}"
            ) from error

    def validate_record(self, record: Mapping[str, Any]) -> bool:
        """Return whether a record has an ID and at least one description."""
        if not self._has_content(record.get("incident_id")):
            return False
        return any(
            self._has_content(record.get(field_name))
            for field_name in DESCRIPTION_COLUMNS
        )

    def convert_to_documents(
        self, records: Sequence[Mapping[str, Any]]
    ) -> list[Document]:
        """Convert incident records into stable-ID LangChain documents."""
        documents: list[Document] = []
        empty_documents = 0
        self._summary["documents_created"] = 0
        self._summary["empty_documents"] = 0
        for record_number, record in enumerate(records, start=1):
            normalized = {
                str(key): self._normalize_value(value)
                for key, value in record.items()
            }
            if not self.validate_record(normalized):
                raise InvalidIncidentRecordError(
                    f"Record {record_number} has no incident ID or "
                    "meaningful description"
                )

            incident_id = self._field_text(normalized["incident_id"])
            sections = [
                f"Incident ID: {incident_id}",
                *(
                    f"{label}:\n{self._document_field(normalized, field_name)}"
                    for field_name, label in CONTENT_FIELDS
                ),
            ]
            content = "\n\n".join(sections).strip()
            if not content:
                empty_documents += 1
                raise InvalidIncidentRecordError(
                    f"Record {record_number} produced empty page_content"
                )

            metadata = self._document_metadata(normalized)
            metadata["document_id"] = incident_id
            documents.append(
                Document(
                    id=incident_id,
                    page_content=content,
                    metadata=metadata,
                )
            )

        self._summary["documents_created"] = len(documents)
        self._summary["empty_documents"] = empty_documents
        return documents

    def get_loading_summary(self) -> dict[str, Any]:
        """Return a copy of the current loading statistics."""
        return dict(self._summary)

    def _read_records(self) -> tuple[list[Any], int, int]:
        suffix = self.source_path.suffix.lower()
        if suffix == ".csv":
            self._validate_csv_structure()
            try:
                frame = pd.read_csv(
                    self.source_path, dtype=object, on_bad_lines="error"
                )
            except pd.errors.EmptyDataError as error:
                raise EmptyDatasetError(
                    f"Historical incident dataset is empty: {self.source_path}"
                ) from error
            records = frame.to_dict(orient="records")
            return records, len(records), 0

        if suffix == ".parquet":
            frame = pd.read_parquet(self.source_path)
            records = frame.to_dict(orient="records")
            return records, len(records), 0

        records: list[Any] = []
        total_records = 0
        invalid_records = 0
        with self.source_path.open("r", encoding="utf-8-sig") as source_file:
            for line_number, line in enumerate(source_file, start=1):
                if not line.strip():
                    continue
                total_records += 1
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    invalid_records += 1
                    logger.warning(
                        "Skipping invalid JSONL record at line %d in %s: %s",
                        line_number,
                        self.source_path.name,
                        error.msg,
                    )
        return records, total_records, invalid_records

    def _validate_csv_structure(self) -> None:
        """Reject rows with inconsistent field counts before Pandas can coerce."""
        try:
            with self.source_path.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source_file:
                reader = csv.reader(source_file, strict=True)
                header = next((row for row in reader if row), None)
                if header is None:
                    raise EmptyDatasetError(
                        f"Historical incident dataset is empty: "
                        f"{self.source_path.name}"
                    )

                expected_fields = len(header)
                for row in reader:
                    if row and len(row) != expected_fields:
                        raise DocumentLoaderError(
                            f"Malformed CSV record near line {reader.line_num} "
                            f"in {self.source_path.name}: expected "
                            f"{expected_fields} fields, found {len(row)}"
                        )
        except csv.Error as error:
            raise DocumentLoaderError(
                f"Malformed CSV data in {self.source_path.name}: {error}"
            ) from error

    def _document_metadata(
        self, record: Mapping[str, Any]
    ) -> dict[str, str | int | float | bool]:
        metadata: dict[str, str | int | float | bool] = {}
        for field_name in (
            "incident_id",
            "company",
            "date",
            "title",
            "severity",
            "service_stack",
            "categories",
            "source_url",
        ):
            value = record.get(field_name)
            if self._has_content(value):
                metadata[field_name] = self._metadata_value(value)

        original_metadata = record.get("metadata")
        if self._has_content(original_metadata):
            metadata["source_metadata"] = self._metadata_value(original_metadata)

        metadata["source_file"] = self.source_path.name
        metadata["source_format"] = self.source_format
        metadata["has_root_cause"] = self._has_content(
            record.get("root_cause_analysis")
        )
        metadata["has_remediation"] = self._has_content(
            record.get("remediation_patch")
        )
        return metadata

    def _document_field(
        self, record: Mapping[str, Any], field_name: str
    ) -> str:
        value = record.get(field_name)
        if not self._has_content(value):
            if field_name == "root_cause_analysis":
                return "A confirmed root cause was not provided."
            return "Not provided."
        return self._display_value(value)

    @classmethod
    def _normalize_value(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            structured_value = cls._parse_serialized_value(value)
            if structured_value is not value:
                return cls._normalize_value(structured_value)
            return value
        if isinstance(value, Mapping):
            return {
                str(key): cls._normalize_value(item) for key, item in value.items()
            }
        if isinstance(value, (list, tuple, set)):
            return [cls._normalize_value(item) for item in value]

        if hasattr(value, "tolist"):
            return cls._normalize_value(value.tolist())
        if hasattr(value, "item"):
            scalar = value.item()
            if scalar is not value:
                return cls._normalize_value(scalar)
        if hasattr(value, "isoformat"):
            return value.isoformat()

        try:
            missing = pd.isna(value)
        except (TypeError, ValueError):
            missing = False
        if not hasattr(missing, "__len__") and bool(missing):
            return None
        if isinstance(value, (bool, int, float)):
            return value
        return str(value)

    @staticmethod
    def _parse_serialized_value(value: str) -> Any:
        """Parse JSON/Python structured values found in CSV exports."""
        stripped = value.strip()
        if not stripped.startswith(("[", "{")):
            return value

        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            pass

        if stripped.startswith("[") and stripped.endswith("]"):
            body = stripped[1:-1]
            matches = list(
                re.finditer(
                    r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"",
                    body,
                )
            )
            if matches:
                gaps = [body[: matches[0].start()]]
                gaps.extend(
                    body[left.end() : right.start()]
                    for left, right in zip(matches, matches[1:])
                )
                gaps.append(body[matches[-1].end() :])
                if all(not gap.strip(" ,\t\r\n") for gap in gaps):
                    try:
                        return [ast.literal_eval(match.group()) for match in matches]
                    except (SyntaxError, ValueError):
                        pass
        try:
            return ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            pass
        return value

    @classmethod
    def _has_content(cls, value: Any) -> bool:
        normalized = cls._normalize_value(value)
        if normalized is None:
            return False
        if isinstance(normalized, str):
            return bool(normalized.strip())
        if isinstance(normalized, Mapping):
            return any(cls._has_content(item) for item in normalized.values())
        if isinstance(normalized, list):
            return any(cls._has_content(item) for item in normalized)
        return True

    @classmethod
    def _field_text(cls, value: Any) -> str:
        normalized = cls._normalize_value(value)
        if isinstance(normalized, str):
            return normalized.strip()
        return cls._display_value(normalized).strip()

    @classmethod
    def _display_value(cls, value: Any) -> str:
        normalized = cls._normalize_value(value)
        if isinstance(normalized, (Mapping, list)):
            return json.dumps(normalized, ensure_ascii=False, default=str)
        return str(normalized)

    @classmethod
    def _metadata_value(cls, value: Any) -> str | int | float | bool:
        normalized = cls._normalize_value(value)
        if isinstance(normalized, (str, int, float, bool)):
            return normalized
        return json.dumps(normalized, ensure_ascii=False, sort_keys=True, default=str)

    def _empty_summary(self) -> dict[str, Any]:
        return {
            "source_filename": self.source_path.name,
            "source_format": self.source_format,
            "total_records_detected": 0,
            "successfully_loaded": 0,
            "invalid_records": 0,
            "duplicate_records": 0,
            "records_with_confirmed_rca": 0,
            "records_without_root_cause": 0,
            "records_with_remediation": 0,
            "missing_root_cause_count": 0,
            "missing_remediation_count": 0,
            "documents_created": 0,
            "empty_documents": 0,
            "loading_status": "FAILED",
        }

    def _update_content_counts(
        self, records: Sequence[Mapping[str, Any]]
    ) -> None:
        with_root_cause = sum(
            self._has_content(record.get("root_cause_analysis"))
            for record in records
        )
        with_remediation = sum(
            self._has_content(record.get("remediation_patch"))
            for record in records
        )
        self._summary.update(
            {
                "records_with_confirmed_rca": with_root_cause,
                "records_without_root_cause": len(records) - with_root_cause,
                "records_with_remediation": with_remediation,
                "missing_root_cause_count": len(records) - with_root_cause,
                "missing_remediation_count": len(records) - with_remediation,
            }
        )

    def _update_loading_status(self) -> None:
        if self._summary["successfully_loaded"] == 0:
            self._summary["loading_status"] = "FAILED"
        elif self._summary["invalid_records"] or self._summary["duplicate_records"]:
            self._summary["loading_status"] = "PARTIAL"
        else:
            self._summary["loading_status"] = "SUCCESS"

    def _record_invalid(self, message: str) -> None:
        self._summary["invalid_records"] += 1
        logger.warning("%s in %s", message, self.source_path.name)

    def _fail(self, error: Exception) -> None:
        self._summary["loading_status"] = "FAILED"
        logger.error(
            "Historical incident loading failed for %s (%s)",
            self.source_path.name,
            type(error).__name__,
        )


def _print_summary(summary: Mapping[str, Any]) -> None:
    """Print the loading summary in a human-readable format."""
    print("HISTORICAL INCIDENT DOCUMENT LOADING")
    print(f"\nSource: {summary['source_filename']}")
    print(f"Format: {summary['source_format']}")
    print(f"Total records: {summary['total_records_detected']}")
    print(f"Successfully loaded: {summary['successfully_loaded']}")
    print(f"Invalid records: {summary['invalid_records']}")
    print(f"Duplicate records: {summary['duplicate_records']}")
    print(f"Records with root cause: {summary['records_with_confirmed_rca']}")
    print(f"Records without root cause: {summary['records_without_root_cause']}")
    print(f"Records with remediation: {summary['records_with_remediation']}")
    print(f"Documents created: {summary['documents_created']}")
    print(f"Empty documents: {summary['empty_documents']}")
    print(f"Missing root cause count: {summary['missing_root_cause_count']}")
    print(f"Missing remediation count: {summary['missing_remediation_count']}")
    print(f"Loading status: {summary['loading_status']}")


def main() -> int:
    """Load the configured dataset, print a summary and two previews."""
    loader = HistoricalIncidentLoader()
    try:
        records = loader.load()
        documents = loader.convert_to_documents(records)
    except (DocumentLoaderError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        _print_summary(loader.get_loading_summary())
        return 1

    _print_summary(loader.get_loading_summary())
    for index, document in enumerate(documents[:2], start=1):
        print(f"\n--- Sample document {index} ---")
        preview = document.page_content[:1200]
        print(preview + ("..." if len(document.page_content) > len(preview) else ""))
        print(f"Metadata: {document.metadata}")

    return 0 if loader.get_loading_summary()["loading_status"] == "SUCCESS" else 2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
