"""Test vector-ocr CLI."""

import pytest
from PIL import Image

from vector_ocr.cli import main


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "vector-ocr" in captured.out


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "vector-ocr" in captured.out


def test_cli_process(tmp_path, capsys):
    img_path = tmp_path / "test_doc.png"
    img = Image.new("RGB", (100, 100), color="white")
    img.save(img_path)

    exit_code = main([str(img_path), "--engine", "mock"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert len(captured.out) > 0


def test_cli_process_json(tmp_path, capsys):
    img_path = tmp_path / "test_doc.png"
    img = Image.new("RGB", (100, 100), color="white")
    img.save(img_path)

    exit_code = main(["process", str(img_path), "--engine", "mock", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert '"document"' in captured.out


def test_cli_process_with_schema(tmp_path, capsys):
    img_path = tmp_path / "test_doc.png"
    img = Image.new("RGB", (100, 100), color="white")
    img.save(img_path)

    exit_code = main([str(img_path), "--engine", "mock", "--schema", "invoice", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert '"extraction"' in captured.out
