"""Evaluate ingestion success against a versioned knowledge-source inventory."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from rag.ingestion import load_markdown_documents

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = Path(__file__).with_name("ingestion_manifest.json")


def load_manifest(path: Path) -> tuple[str, ...]:
    """Read expected knowledge-root-relative Markdown paths."""
    sources = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(sources, list) or not sources:
        raise ValueError("Manifest must contain a non-empty list of source paths.")
    for source in sources:
        if not isinstance(source, str) or not source:
            raise ValueError("Manifest entries must be non-empty strings.")
        relative = PurePosixPath(source)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or "\\" in source
            or relative.as_posix() != source
            or relative.suffix.lower() != ".md"
        ):
            raise ValueError(f"Invalid knowledge-relative Markdown path: {source}")
    if len(set(sources)) != len(sources):
        raise ValueError("Manifest contains duplicate source paths.")
    return tuple(sources)


@dataclass(frozen=True)
class IngestionReport:
    expected: tuple[str, ...]
    ingested: tuple[str, ...]
    missing: tuple[str, ...]
    unexpected: tuple[str, ...]
    error: str | None = None

    @property
    def success_rate(self) -> float:
        """Percentage of expected sources returned by the ingestion loader."""
        return 100.0 * len(self.ingested) / len(self.expected)

    @property
    def passed(self) -> bool:
        return not self.missing and self.error is None


def evaluate_ingestion(
    knowledge_root: Path = PROJECT_ROOT / "knowledge",
    manifest_path: Path = DEFAULT_MANIFEST,
) -> IngestionReport:
    """Run the actual loader and compare returned paths to expected sources.

    The manifest declares valid required documents independently of the loader,
    so missing or empty files cannot disappear from the denominator.
    """
    expected = set(load_manifest(manifest_path))
    root = knowledge_root.resolve()
    error = None
    try:
        documents = load_markdown_documents(root)
        actual = {
            Path(document.source).relative_to(root).as_posix()
            for document in documents
        }
    except (OSError, UnicodeError) as exc:
        # The batch loader returns nothing when it aborts.
        actual = set()
        error = f"{type(exc).__name__}: {exc}"

    return IngestionReport(
        expected=tuple(sorted(expected)),
        ingested=tuple(sorted(actual & expected)),
        missing=tuple(sorted(expected - actual)),
        unexpected=tuple(sorted(actual - expected)),
        error=error,
    )


def format_report(report: IngestionReport) -> str:
    lines = [
        "=== SentinelOps: Document Ingestion Evaluation ===",
        f"Expected valid documents: {len(report.expected)}",
        f"Successfully ingested:    {len(report.ingested)}",
        f"Missing/failed documents: {len(report.missing)}",
        f"Ingestion success rate:   {report.success_rate:.2f}%",
        "Pass threshold:           100.00%",
        f"Result:                   {'PASS' if report.passed else 'FAIL'}",
    ]
    if report.missing:
        lines.extend(["Missing/failed sources:", *report.missing])
    if report.unexpected:
        lines.extend([
            "Additional ingested sources (not in manifest; update inventory):",
            *report.unexpected,
        ])
    if report.error:
        lines.append(f"Loader error: {report.error}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--knowledge-root", type=Path, default=PROJECT_ROOT / "knowledge"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    try:
        report = evaluate_ingestion(args.knowledge_root, args.manifest)
    except (OSError, ValueError, UnicodeError) as exc:
        parser.exit(2, f"Evaluation configuration error: {exc}\n")
    print(format_report(report))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
