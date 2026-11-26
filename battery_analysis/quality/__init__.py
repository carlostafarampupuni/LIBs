"""Quality checks on batches of cells: incoming inspection (IQC)."""
from .iqc import IQCResult, Metric, Spec, inspect, load_spec, read_table, report_markdown, write_report

__all__ = ["IQCResult", "Metric", "Spec", "inspect", "load_spec", "read_table", "report_markdown", "write_report"]
