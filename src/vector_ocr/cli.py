"""Command-Line Interface (CLI) for vector-ocr."""

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .config import OCRConfig
from .exceptions import OCRProcessingError
from .pipeline import OCRPipeline


def setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def create_parser() -> argparse.ArgumentParser:
    epilog_text = """
examples:
  # Basic text extraction to stdout
  vector-ocr document.png

  # Output full structured JSON (bounding boxes, reading order, key-values)
  vector-ocr document.png --json

  # Specify OCR language and engine backend
  vector-ocr document.png --lang en --engine auto

  # Enable verbose debug logging
  vector-ocr document.png --verbose

  # Save output directly to a file
  vector-ocr document.png -o result.json --json
"""
    parser = argparse.ArgumentParser(
        prog="vector-ocr",
        description="Vector OCR - Modular document OCR and layout understanding pipeline.",
        epilog=epilog_text,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"vector-ocr {__version__}",
    )
    parser.add_argument("file", help="Path to input document (image file or PDF)")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON with bounding boxes, confidence scores, and reading order",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Save extracted output to the specified file path",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging",
    )
    parser.add_argument(
        "--lang",
        default="en",
        help="OCR recognition language code (e.g. 'en', 'ch', 'fr', 'es', default: 'en')",
    )
    parser.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "paddle"],
        help="OCR recognition engine backend (default: 'auto')",
    )

    return parser


def main(args: list[str] | None = None) -> int:
    # If first argument is 'process', strip it for compatibility
    if args is not None:
        raw_args = list(args)
        if raw_args and raw_args[0] == "process":
            raw_args = raw_args[1:]
    else:
        raw_args = sys.argv[1:]
        if raw_args and raw_args[0] == "process":
            raw_args = raw_args[1:]

    parser = create_parser()
    parsed_args = parser.parse_args(raw_args)

    doc_file = parsed_args.file

    if not doc_file:
        parser.print_help()
        return 1

    setup_logging(parsed_args.verbose)

    file_path = Path(doc_file)
    if not file_path.exists():
        print(f"Error: File not found: {doc_file}", file=sys.stderr)
        return 1

    config = OCRConfig(
        languages=[parsed_args.lang],
        ocr_engine=parsed_args.engine,
    )
    pipeline = OCRPipeline(config=config)

    try:
        result = pipeline.process(file_path)
    except OCRProcessingError as exc:
        print(f"Error processing document: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error processing document: {exc}", file=sys.stderr)
        return 1

    if parsed_args.json:
        output_str = json.dumps(result.to_dict(), indent=2)
    else:
        output_str = result.full_text

    if parsed_args.output:
        out_path = Path(parsed_args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_str, encoding="utf-8")
        print(f"Output saved to: {out_path}")
    else:
        print(output_str)

    return 0


if __name__ == "__main__":
    sys.exit(main())
