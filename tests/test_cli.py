"""Test vector-ocr CLI."""

import json
from typing import Any

import pytest
from PIL import Image

from vector_ocr.cli import create_parser, main
from vector_ocr.exceptions import OCRProcessingError
from vector_ocr.schemas import OCRResult, PageResult


def _create_dummy_image(path):
    Image.new("RGB", (100, 100), color="white").save(path)


class FakePipeline:
    def __init__(self, result: OCRResult | None = None, error: Exception | None = None) -> None:
        self._result = result
        self._error = error
        self.received_config: Any = None
        self.received_path: Any = None

    def process(self, path: Any) -> OCRResult:
        self.received_path = path
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "vector-ocr" in captured.out
    assert "--model" not in captured.out
    assert "--schema" not in captured.out
    assert "mock" not in captured.out

    parser = create_parser()
    engine_action = next(a for a in parser._actions if a.dest == "engine")
    assert engine_action.choices is not None
    assert "mock" not in engine_action.choices


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "vector-ocr" in captured.out


def test_cli_missing_file(tmp_path, capsys):
    missing = tmp_path / "does_not_exist.png"

    exit_code = main([str(missing)])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "File not found" in captured.err


def test_cli_process_text_output(tmp_path, monkeypatch, capsys):
    img_path = tmp_path / "test_doc.png"
    _create_dummy_image(img_path)

    fake_result = OCRResult(
        document={"page_count": 1, "status": "success"},
        pages=[PageResult(page_number=1, text="Hello OCR")],
        full_text="Hello OCR",
    )
    fake = FakePipeline(result=fake_result)

    def factory(config=None):
        fake.received_config = config
        return fake

    monkeypatch.setattr("vector_ocr.cli.OCRPipeline", factory)

    exit_code = main([str(img_path)])

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Hello OCR" in captured.out
    assert fake.received_path == img_path


def test_cli_process_json_output(tmp_path, monkeypatch, capsys):
    img_path = tmp_path / "test_doc.png"
    _create_dummy_image(img_path)

    fake_result = OCRResult(
        document={"page_count": 1, "status": "success"},
        pages=[PageResult(page_number=1, text="JSON OCR")],
        full_text="JSON OCR",
    )
    monkeypatch.setattr("vector_ocr.cli.OCRPipeline", lambda config=None: FakePipeline(fake_result))

    exit_code = main(["process", str(img_path), "--json"])

    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["document"] == {"page_count": 1, "status": "success"}
    assert payload["full_text"] == "JSON OCR"


def test_cli_process_output_file(tmp_path, monkeypatch, capsys):
    img_path = tmp_path / "test_doc.png"
    out_path = tmp_path / "nested" / "result.json"
    _create_dummy_image(img_path)

    fake_result = OCRResult(
        document={"page_count": 1, "status": "success"},
        pages=[PageResult(page_number=1, text="Saved OCR")],
        full_text="Saved OCR",
    )
    monkeypatch.setattr("vector_ocr.cli.OCRPipeline", lambda config=None: FakePipeline(fake_result))

    exit_code = main([str(img_path), "--json", "-o", str(out_path)])

    assert exit_code == 0
    assert out_path.exists()
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["document"]["status"] == "success"
    assert payload["full_text"] == "Saved OCR"
    captured = capsys.readouterr()
    assert str(out_path) in captured.out


def test_cli_process_ocr_processing_error(tmp_path, monkeypatch, capsys):
    img_path = tmp_path / "test_doc.png"
    _create_dummy_image(img_path)

    failing = FakePipeline(error=OCRProcessingError("No OCR engine configured."))
    monkeypatch.setattr("vector_ocr.cli.OCRPipeline", lambda config=None: failing)

    exit_code = main([str(img_path)])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "No OCR engine configured." in captured.err


@pytest.mark.parametrize(
    "legacy_args",
    [
        ["--model", "gpt-4o"],
        ["--schema", "invoice"],
        ["--engine", "mock"],
    ],
)
def test_cli_rejects_legacy_flags(tmp_path, legacy_args):
    img_path = tmp_path / "test_doc.png"
    _create_dummy_image(img_path)

    with pytest.raises(SystemExit) as exc_info:
        main([str(img_path), *legacy_args])

    assert exc_info.value.code != 0
