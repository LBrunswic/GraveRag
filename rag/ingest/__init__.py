"""Ingestion: load heterogeneous spreadsheets into normalized, typed rows."""
from rag.ingest.spreadsheet_loader import (  # noqa: F401
    discover_files,
    load_folder,
    load_file,
)
